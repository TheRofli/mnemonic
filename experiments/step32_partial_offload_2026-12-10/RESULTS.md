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

## step32c - Qwen4 at long contexts: engine fix (v6.8.6)

**Correction to step32b.** The Qwen4 32K run (3.1 tok/s, 246 MiB) and the noisy 128K runs above were taken while other
programs held most of the RAM (a 14 GB process, the user's own engine, 5.9 GB memory compression). On an idle PC (52 GB
free) the same 32K layout (last 18 blocks + head, f16 KV in VRAM, q32_app_max) gives 14.65 tok/s at 1843 MiB, prompt
~600, vs 11.39 on the CPU. Measure only with free RAM checked and no other llama-server running.

**Cause of the KV-in-RAM slowdown** (GGML_SCHED_DEBUG split listing, `--verbose`, srv_splits.py): with -nkvo the QSA
indexer cache (a separate llama_kv_cache, "idx_", full kv_size even with mneme-kv) lives in RAM, and its ops in every GPU
attention layer made the scheduler copy `cache_idx_k_lN (view)` (63 MiB at 128K) to Vulkan twice per layer and token.
Fix (engine/kv_in_ram.patch, qwen4exp.cpp build_qsa_sel): under !offload_kqv the indexer cache writes, gathers, the
lightning indexer and top-k run on the CPU backend; only the indexer query crosses over. Plus
llama-memory-recurrent.cpp: LLAMA_RS_OFFLOAD=1 keeps the recurrent states of GPU layers in VRAM under -nkvo.

llama-server, Qwen4 e6, 2.4K prompts, 160 new tokens, plans_128k.json env (mneme-kv 20/80), idle PC:

| run | ctx | VRAM MiB | gen tok/s | prompt tok/s |
| --- | ---: | ---: | ---: | ---: |
| CPU | 128K | 0 | 11.43 | 79 |
| last 30 + head, -nkvo | 128K | 1864 | 7.01 | - |
| + recurrent states on the GPU | 128K | 1908 | 7.97 | - |
| + indexer on the CPU (kv_in_ram.patch) | 128K | 1953 | **17.2** | 455 |
| CPU | 8K | 0 | 9.75 | 72 |
| last 30 + head, -nkvo, kv_in_ram | 8K | 1843 | 14.29 | 439 |
| last 17 + head, -nkvo, kv_in_ram | 8K | 1383 | 12.08 | 414 |
| last 26 + head, f16 KV in VRAM (mneme-kv off) | 8K | 1875 | **17.04** | 648 |

Rows: srv_128k.jsonl, srv_8k_kvram.jsonl. Greedy text, CPU vs KV-in-RAM at 128K (kvram_text.py): both coherent and on
topic, common prefix 90 / 43 characters (GPU vs CPU numerics), kvram_text.jsonl.

**Planner (v6.8.6).** KV-in-RAM allowed for mneme-kv paths and Qwen4; partial with the KV in VRAM only where the CPU
path does not use mneme-kv (Qwen4: up to 8K) and while it keeps >= 0.8 of the blocks the KV-in-RAM variant would take;
partial KV-in-RAM: `-ngl L+1 -ot exps=CPU,^output\.weight=Vulkan0 -nkvo`, env LLAMA_RS_OFFLOAD=1. VRAM = Stream(ub) +
head + 40 + L x (block + 2 MiB state), + 0.9 MiB per 1K tokens of context above 128K (Qwen4 grew 110 MiB from 8K to
128K). Gain over the CPU path 1 + c x dense share x L/n (c 0.55, Qwen4 0.75). The 8K cap of v6.8.5 is removed.

The app's own plans at 128K (export_plans_v686.fsx -> plans_v686.json, srv_v686_app.jsonl), idle PC:

| plan | VRAM MiB (est) | gen tok/s | prompt tok/s |
| --- | ---: | ---: | ---: |
| Qwen4 CPU | 0 | 11.57 | 72 |
| Qwen4 GENERATE, last 15 + head, KV in RAM | 1412 (1403) | **14.65** | 444 |
| Qwen4 MAX, last 27 + head, KV in RAM | 1845 (1857) | **17.99** | 466 |
| MiniCPM5 MAX, all dense, KV in RAM | 1276 / 1054 repeat (1076) | 30.16 / 31.11 | 412 |
| MiniCPM5 same, v6.8.5 env (no VK_VISIBLE / RS_OFFLOAD) | 1054 | 30.54 | 418 |

MiniCPM5 KV-in-RAM now 30-31 tok/s on the idle PC (the 23.5 of step32b was taken under load); no fresh CPU baseline
at 128K, so not reported in UPDATES. Tests: V684PartialGpuTests (10), 73/73 pass; engines rebuilt, check_bins ALL OK
(LLAMA_RS_OFFLOAD present in every llama-server / llama-cli).

## step32d - v6.8.6 release test, the MTP-draft VRAM bug (v6.8.7), quality

**Matrix** (export_plans_matrix.fsx -> plans_matrix.json, the app's own plans with the dist engines, srv_matrix.jsonl,
idle PC): both models x 8K / 32K / 128K x CPU / GENERATE / MAX; tables in docs/BENCHMARKS.md section 9 (docs_tables.py /
fill_docs.py). All GENERATE / MAX runs within their ceilings; largest estimate miss MiniCPM5 MAX 8K (ub 2048) 1653 vs 1434.
MiniCPM5 at 32K: KV in VRAM (MAX) 38.6 vs KV in RAM (GENERATE) 29.5: attention on the CPU costs ~8 ms/token.
Ceiling (srv_matrix_ceiling.jsonl): Qwen4 128K, all 41 dense layers + head on the GPU, KV in RAM: 24.9 tok/s at 2407 MiB
(MAX 18.2 at 1845).

**MTP draft bug** (Qwen4 with mtp-Qwen4-35B-A3B-Q4_0.gguf, plans_mtp.json, SRV_KEEP_SPEC=1): no -ngld -> llama.cpp's
-ngld auto put the draft on the GPU: Q8 LITE 1748 MiB (cap 384), MAX 3132 MiB at 25.5 tok/s (srv_mtp.jsonl). -ngld 0
alone: LITE 668 MiB, the draft context's Vulkan compute buffer 187 MiB (-lv 4, mtp_loadlog.py). -devd none -ngld 0:
LITE 339 MiB = no draft. After the fix (srv_mtp_fixed.jsonl): 8K LITE 14.6 / GEN 14.0 / MAX 20.8, 128K 14.8 / 14.0 / 18.8;
CPU + MTP 13.5 / 14.2 (no MTP: 11.8 / 12.4). GENERATE + MTP no faster than CPU + MTP: the planner does not model the draft.

**LITE at 128K (Qwen4)**, with or without the draft: 413 MiB vs 384 target (compute buffer 159 -> 233 MiB from 8K to
128K; PROMPT ub 1024: 408 -> 455, within 768). Likely the QSA indexer ops op-offloaded during prompt streaming (the
kv_in_ram.patch keeps them on the CPU only under -nkvo). Not fixed in v6.8.7.

**Quality** (kld_v686.py, llama-perplexity --kl-divergence, wiki_demo.txt, ctx 4096, base -dev none, test the app's
128K MAX layout, same env; kld_v686.jsonl): MiniCPM5 Balanced + mneme-kv PPL 15.67 vs 16.33, KLD 0.093, top-1 84.6%;
Qwen4 5.99 vs 6.07, 0.199, 83.1%; MiniCPM5 Lossless without mneme-kv 14.76 vs 14.86, 0.013, 93.5%. Greedy text at 128K
(text_check_v686.log): Qwen4 coherent both; MiniCPM5 diverges at token 2, one GPU answer loops (single sample).
