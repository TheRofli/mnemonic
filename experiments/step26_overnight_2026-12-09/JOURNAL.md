# step26 overnight — 2026-12-09 (MiniCPM5-15B-A2.5B Q4_K_exps, Ryzen 7 5800XT, DDR4-3200, Win11)

All numbers below trace to files in this folder. One machine. Screening runs unless stated.

## P0a — KV ablation, 16K depth (13.8K prefix, 128 teacher-forced tokens), Full-RAM, -t 6 -tb 14
Raw: `kv_ablation_raw/*.json`, summaries `kv_ablation.jsonl`, pairwise matrix `kv_matrix.json` (`kv_matrix.py`).
Determinism: llama_fp16 repeated -> KLD 0.00000 (noise floor is exactly 0).

KLD vs gold reference (llama.cpp, F32 KV, no flash-attn):

| arm | KLD mean | top-1 | decode tok/s @13.8K | prefill tok/s |
|---|---:|---:|---:|---:|
| llama F16 KV, no FA | 0.0254 | 96.1% | 10.34 | 60.3 |
| llama F16 KV + FA (old "stock" reference) | 0.0295 | 95.3% | 8.48 | 75.7 |
| **mneme-kv FP16 dense** | 0.0282 | 95.3% | 12.31 | 71.0 |
| llama q8_0/q8_0 + FA | 0.0314 | 96.9% | 6.64 | 27.8 |
| **mneme-kv K8V8 dense** | 0.0328 | 96.1% | **13.49** | 74.5 |
| llama q8_0/q4_0 + FA | 0.0573 | 93.0% | 5.26 | **19.9** |
| **mneme-kv K8V4 dense** | 0.0551 | 90.6% | 13.54 | 74.7 |
| **mneme-kv K8V4 dense + Hadamard** | 0.0495 | 91.4% | 13.53 | 74.2 |

Findings:
1. No mneme-kv kernel bug: mneme-kv is as accurate as llama.cpp in every matched pair (FP16 0.0282 vs 0.0295; K8V4 0.0551 vs 0.0573).
   The "10x worse than PR #7412" claim is refuted: PR #7412 numbers are short-context; at 14K depth stock q8_0/q4_0 = 0.057.
2. FP16 KV storage itself costs ~0.025 KLD at 14K depth for this model (F16-noFA vs F32-noFA). This is the practical floor.
3. K8 is nearly free (+0.002..0.005 over FP16). V4 is the expensive part (+0.025). Hadamard cuts K8V4 error by ~10% (flag works; step25 had0==had1 was a script artifact).
4. Speed: llama.cpp quantized KV on CPU is a trap (q8/q4: decode 5.3, prefill 19.9 tok/s vs F16 8.5/75.7).
   mneme-kv dense K8V8 = 13.5 tok/s decode at 14K (1.59x over stock F16+FA, 2.56x over stock q8/q4) with ~F16 quality.
Decision (proposed): default KV = mneme-kv dense **K8V8** (quality mode, 1.88x smaller than F16); K8V4+Hadamard = memory mode; sparse = opt-in >64K.

## P0b — prefill profile (where TTFT goes). `prefill_profile.jsonl`, MiniCPM5 Q4_K_exps, -t 6, FA on, F16 KV unless noted
pp tok/s for a 2048-token chunk at depth 0 and at depth 8K (identical tokens per config; one run each = screening).

| config | pp @0 | pp 2K->8K | pp @8K | @0/@8K |
|---|---:|---:|---:|---:|
| tb6 ub512 (≈ app default: -tb = zero-lag threads) | 107.8 | 66.2 | 47.2 | 2.28 |
| tb8 ub512 | 129.6 | 83.7 | 60.8 | 2.13 |
| tb16 ub512 (SMT) | 141.7 | 91.3 | 63.4 | 2.23 |
| **tb8 ub2048** | 137.2 | 84.3 | 63.1 | 2.18 |
| tb8 ub2048, repack (no -nr) | 112.3 | 75.7 | 57.0 | 1.97 |
| tb8 ub2048, OpenMP build | 142.5 | 88.5 | 59.8 | 2.38 |
| tb8 ub2048, KV q8_0/q4_0 | 65.4 | 21.1 | 12.5 | 5.24 |
| SSD 4600M, tb8 ub512 | 103.6 | 70.0 | 53.5 | 1.94 |
| **SSD 4600M, tb8 ub2048** | 122.9 | 79.2 | 58.1 | 2.12 |
| SSD 4600M, tb8 ub4096 | 123.9 | 79.2 | 58.2 | 2.13 |

Findings:
1. Attention dominates long prompts: per-token prefill cost is ~2.2x higher at 8K depth than at 0 (O(n^2)); at 24K the
   average depth is 12K -> TTFT is minutes no matter how fast the MoE GEMMs are. => the #1 TTFT lever is not recomputing
   prefixes (P1), not faster expert kernels.
2. Cheap, free wins applied to the app (RunPlanCalculator): -tb = physical cores (+20% @0, +29% @8K vs -tb 6),
   -ub/-b 2048 (+6% Full-RAM, +19% SSD-mode vs 512; 4096 adds nothing), keep -nr (repack -18%).
3. llama.cpp quantized KV on CPU: prefill 5x slower at 8K depth. Removed from the app's non-mneme fallback.
4. Load-to-ready: 5.1 s Full-RAM (8.5 GB), 2.3 s SSD-mode.

## P1 — persistent prefix KV for mneme-kv (new C++), `prefix_snapshot.jsonl`, `snapshot_mneme_console.log`
Problem found: with LLAMA_MNEME_KV=1 llama-server keeps 32-row scratch K/V tensors but full-size cell metadata, so
`/slots?action=save` would read past the tensors (save/restore of slots was unusable with mneme-kv).
Fix (engine/mneme_kv + engine/step26_mneme_kv_state.patch): MnemeKVEngine::save_state/load_state (pages from RAM pool or
NVMe slab + tail pages + Quest min/max, Q8 summaries rebuilt; restore replays the append-time pin/unpin order), C API
mneme_kv_save_state/load_state, bridge state_save/state_load, and llama_kv_cache::state_write_data/state_read_data branch.

MiniCPM5, 16,000-token prefix, mneme-kv dense K8V8, Full-RAM, server restarted between phases:

| | cold (full prefill) | after restart + restore |
|---|---:|---:|
| P+S1 wall | 229.9 s | 2.45 s (prompt_n = 1) |
| P+S2 (new suffix) wall | 228.8 s | **2.94 s** (prompt_n = 13) -> 78x |
| output identical to cold | — | **yes (S1 and S2, greedy 32 tok)** |
| snapshot size / save / restore | — | 302.5 MB / 0.57 s / 0.25 s |

=> TTFT for any repeated prefix (harness system prompt + tools, previously read files, resumed sessions) drops from
minutes to ~seconds, bit-exactly. GO.
