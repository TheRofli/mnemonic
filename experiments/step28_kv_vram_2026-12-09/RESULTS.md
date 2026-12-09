# step28: KV cache vs VRAM budget for GPU Assist "generate" (2026-12-09)

RTX 4070 SUPER, Ryzen 7 5800XT, llama-bench (clang-vulkan build), -lm dio, -t 4, pp512 + tg128 at each depth, -r 1.
Generate = dense weights + KV on the GPU (-ngl 99 -ot exps=CPU), experts in RAM. Raw: kv_budget.jsonl.

## Point 1: KV type on the GPU (ub 2048, -fa on)

| model | KV | tg @0 / 8K / 32K / 128K | pp @0 / 128K | peak dedicated (128K run) |
| --- | --- | --- | --- | ---: |
| MiniCPM5 | f16 | 29.7 / 28.7 / 25.2 / 22.9 | 1546 / 624 | 5756 MiB |
| MiniCPM5 | q8_0 | 28.9 / 28.4 / 26.3 / 22.3 | 1552 / 550 | 4216 MiB |
| MiniCPM5 | q8_0 K + q4_0 V | 29.1 / 28.7 / 25.3 / 22.8 | 1561 / 531 | 3487 MiB |
| Qwen4 | f16 | 24.9 / 23.9 / 22.9 / 22.0 | 1153 / 652 | 6570 MiB |
| Qwen4 | q8_0 | 24.3 / 22.5 / 24.5 / 23.8 | 1134 / 756 | 5635 MiB |
| Qwen4 | q8_0 K + q4_0 V | 24.1 / 21.8 / 24.7 / 24.5 | 1136 / 767 | 5336 MiB |

CPU only, mneme-kv Balanced: MiniCPM5 tg 22.2 / 17.5 (@0 / 8K), pp 86 / 56; Qwen4 tg 11.7 / 11.3, pp 57 / 52.
Generate with f16 KV at 8K, ub 1024: MiniCPM5 1320 MiB dedicated (tg 29.9 / 29.0), Qwen4 2554 MiB (tg 25.6 / 23.9).

Quality (llama-perplexity --kl-divergence vs f16 KV, wiki_demo.txt, ctx 8192; MiniCPM5 2 chunks, Qwen4 1 chunk; kld_*.log):

| model | KV | mean KLD | 99% KLD | same top-1 | PPL(Q)/PPL(f16) |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniCPM5 | q8_0 | 0.0027 | 0.021 | 96.8% | 1.0000 |
| MiniCPM5 | q8_0 K + q4_0 V | 0.021 | 0.132 | 92.4% | 1.0125 |
| Qwen4 | q8_0 | 0.041 | 0.354 | 90.8% | 1.0063 |
| Qwen4 | q8_0 K + q4_0 V | 0.052 | 0.515 | 89.3% | 1.0081 |

## Point 2: KV + attention in mneme-kv on the CPU, weights on the GPU (-nkvo 1; mneme-kv only attaches when KV is not offloaded)

| arm | tg @0 / 8K | pp @0 / 8K | dedicated |
| --- | --- | --- | ---: |
| MiniCPM5 2a (dense on GPU) | 22.3 / 14.3 | 634 / 91 | 1356 MiB |
| MiniCPM5 2b (o_proj, gate, ffn_norm, router on CPU too) | 19.0 / 11.7 | 619 / 125 | 873 MiB |
| MiniCPM5 stock KV on CPU (-nkvo, FA) | 24.8 / 18.2 | 1486 / 1393 | 1208 MiB |
| Qwen4 2a | 13.1 / 11.8 | 722 / 372 | 2356 MiB |

Attention on the CPU costs CPU<->GPU round trips every layer and token: at 8K decode is slower than the CPU-only mneme-kv
path (14.3 vs 17.5) and half of KV-on-GPU (28.7). Not viable without moving attention to the GPU (point 3).
(The first "2a/2b" rows in kv_budget.jsonl without -nkvo ran stock f16 KV on the GPU; the first 2b also swept six single
-ot values because llama-bench splits "," into a sweep.)

## v6.8.1 presets under the 2 GiB ceiling (llama-server, the app's plans: step27/preset_plans_v681.json, gpu_preset_live.jsonl "+v681")

| plan | KV | ub | est MiB | dedicated MiB | prompt tok/s | gen tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 4K generate | f16 | 1024 | 1272 | 1175 | 2056 / 2041 | 26.5 / 28.8 |
| MiniCPM5 4K max | q8_0 | 2048 | 1351 | 1341 | 2876 / 2772 | 27.2 / 27.1 |
| MiniCPM5 16K generate | q8_0 | 512 | 1369 | 1220 | 1293 / 1279 | 26.0 / 26.3 |
| MiniCPM5 32K max | q8_0 | 1024 | 1750 | 1606 | 1992 / 2035 | 26.5 / 27.0 |
| Qwen4 4K prompt | - | 1024 | 515 | 399 | 1000 / 1008 | 8.7 / 8.8 |
MiniCPM5 128K: generate/max locked (est 3377 / 2929 MiB), falls back to prompt streaming; Qwen4 generate/max locked (~2.3 GB).
