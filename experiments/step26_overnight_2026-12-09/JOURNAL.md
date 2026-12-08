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
