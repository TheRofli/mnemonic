# step32 — partial GPU offload (2026-12-10)

Question: why "the last N layers + LM head on the GPU" looked slower than the CPU, and whether it can make GPU Assist
tiers under 2 GB that also speed up generation.

Setup: RTX 4070 SUPER, Ryzen 7 5800XT, llama-server (srv_bench.py), 8K context, ub 256 unless noted, -t 4, 2.4K-token
natural-text prompts, 160 new tokens, mean of runs 2–4. VRAM = dedicated usage of the process. Raw rows: srv_tiers.jsonl.

## Causes of the earlier "partial offload is broken"

1. My `-ot output\.weight=Vulkan0` was unanchored: llama.cpp matches with regex_search, so it also moved every
   `blk.N.attn_output.weight`. Anchored `^output\.weight` fixes it.
2. llama-bench splits `-ot` on `,` into separate test configs (`;` separates patterns); llama-server takes `,`.
3. The MiniCPM5 arms ran with the app's CPU plan, i.e. mneme-kv on. In partial mode the CPU layers then need mneme-kv,
   and the app turns it off in resident modes; with stock attention MiniCPM5's CPU layers are much slower.

## Qwen4 e6 Q3_K (llama.cpp n_layer 41 incl. MTP block; -ngl N = last N-1 blocks)

| GPU part | VRAM MiB | gen tok/s | prompt tok/s |
| --- | ---: | ---: | ---: |
| none (LITE-like, -ngl 0) | 346 | 10.72 | 355 |
| head only | 739 | 10.79 | 369 |
| head + last 9 blocks | 1080 | 12.28 | 358 |
| head + last 19 | 1500 | 14.72 | 400 |
| head + last 23 | 1664 | 16.29 | 424 |
| head + last 28 | 1866 | 18.39 | 446 |
| head + last 28, ub 512 | 1924 | 18.55 | 707 |
| head + last 33 | 2067 | 20.52 | 448 |
| all blocks (2.4 GB, over the cap) | 2438 | 32.64 | 484 |
| planner GENERATE: last 14, ub 512 | 1356 | 13.55 | 628 |
| planner MAX: last 26, ub 512 | 1875 | 17.12 | 698 |

Each block moved saves ~1.37 ms/token. Planner model: VRAM = stream budget(ub) + head + blocks x (dense + KV share) +
mask (estimate minus measured: -12..+33 MiB over these rows); decode = CPU ms - 0.9 x blocks/41 x (CPU ms - all-blocks ms).

## MiniCPM5 Q4_K (28 blocks)

mneme-kv on (app CPU path): CPU 22.33, head only 23.6 (489 MiB), head + last 7 17.68, head + last 13 20.18.
mneme-kv off, -fa on (what resident modes run): CPU 14.68, head 15.30, last 7 17.93, last 13 20.08, last 19 24.32
(987 MiB), all 34.59 (1231 MiB). Partial never beats the mneme-kv CPU path by much below the full dense part, which
already fits GENERATE (1.1–1.4 GB). Planner: partial only where the CPU path does not use mneme-kv, or Qwen4 (QSA).

Head on the GPU in a streaming preset: ub 256 489 MiB +6% (23.6 vs 22.3); ub 1024 835 vs 436 MiB, +2% (22.14 vs
21.69). Dropped from the presets.

## Pinned logits (engine patch, not shipped)

`pinned_logits.diff`: allocate the output buffer in the head's GPU host memory when -ot puts the head on a GPU.
Qwen4 max 17.65 vs 17.12, gen 13.33 vs 13.55, head-only 10.89 vs 10.79 (noise; head-only VRAM 627 vs 739); MiniCPM5
head-only with mneme-kv 25.41 vs 23.6 (+8%). Only pays for a "LITE + head" MiniCPM5 tier (~490 MiB), which the presets
do not have; reverted, engine sources back to v6.8.3 and all builds rebuilt (check_bins ALL OK).

## Shipped in the app (v6.8.4 candidate)

GgufModelInfo.OutputBytes; GpuPlanner partial dense (PartialDenseVramMib, LargestPartialLayers, PartialDenseAllowed,
MinPartialLayers = n/4), ub 512; args `-ngl L+1 -ot exps=CPU,^output\.weight=Vulkan0`, f16 KV; RAM accounting for the
CPU blocks' dense part and KV; decode forecast PredictPartialDenseTps; partial preset locked "CPU AS FAST" when the
forecast is under 1.10 x the CPU path. Tests: V684PartialGpuTests (7), 70/70 pass.

## step32b — long contexts (v6.8.5)

User report: at a 128K context Qwen4's GENERATE / MAX stayed locked and the buttons read "~4.1 GB · NEEDS ~4.5 GB".
Cause: resident modes keep the KV cache in VRAM; at 128K it alone is ~2.5 GB (Qwen4) / 3.5 GB (MiniCPM5 f16).

llama-server, plans exported from the app at 128K (plans_128k.json: Balanced, mneme-kv 20% RAM / 80% NVMe), 2.4K
prompts. Rows: srv_128k.jsonl.

| run | VRAM MiB | gen tok/s | prompt tok/s |
| --- | ---: | ---: | ---: |
| MiniCPM5 CPU (-t 3) | 0 | 18.32 | 128 |
| MiniCPM5 -ngl 99 -nkvo, mneme-kv on, ub 512 | 1054 | 23.49 | 411 |
| MiniCPM5 same, ub 1024 | 1156 | 23.41 | 418 |
| Qwen4 CPU (-t 4) | 0 | 9.86 | 73 |
| Qwen4 last 30 blocks + head, -nkvo, mneme-kv | 1856 | 7.22 | 389 |
| same + recurrent states on the GPU (rs_offload.diff) | 1908 | 7.22 (noisy) | 424 |
| same at a 16K context | 1854 | 14.18 | 437 |
| Qwen4 last 18 + head, f16 KV in VRAM, 32K context | 246 (!) | 3.14 | 57 |

-nkvo keeps mneme-kv on (it disables itself only when a layer's KV is offloaded). llama-bench at depth 2048 (small
context): Qwen4 CPU mkv 11.16, last 30 -nkvo mkv 13.87, + recurrent states on the GPU 18.20, last 30 KV in VRAM 21.25.
So Qwen4's GPU paths degrade with the context size (16K 14.2, 128K 7.2; the 32K KV-in-VRAM run 3.1 with only 246 MiB of
VRAM in use): not isolated. Shipped: MiniCPM5 KV-in-RAM plan at long contexts, Qwen4 partial only up to 8K, locked
buttons show their ceiling and "CONTEXT ≤nK". Engine unchanged (rs_offload.diff not shipped).
