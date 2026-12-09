# step27 — фаза 0: GPU (Vulkan) на RTX 4070 SUPER, итоги

Стенд: RTX 4070 SUPER, PCIe ~15 GB/s, llama-bench из build-mnemo-vulkan (b12499 + наши патчи), `-fa on -r 2`.
Prefill: `-p 2048 -n 0 -t 8 -ub 256,512,2048`. Decode: `-p 0 -n 64 -t 4 -d 0,8192[,32768]`.
CPU-база = стоковый KV llama.cpp (НЕ mneme-kv приложения). Данные: gpu_bench.jsonl, gpu_vram_ub.jsonl;
таблица: phase0_gpu_results.csv. Строки 4–9 и 16–19 gpu_bench.jsonl исключены (регекс `output\.weight` без `^` цеплял attn_output).
Повторы усреднены (CPU и F MiniCPM5: 2 прогона; разброс CPU decode @8K 7.27–9.14, т.е. ~±12% — шум).

## Decode, tok/s (× к CPU), VRAM decode MiB
| модель | arm | d0 | d8K | d32K | VRAM |
|---|---|---|---|---|---|
| MiniCPM5 | A_cpu | 20.84 | 8.21 | 2.25 | 0 |
| MiniCPM5 | B Vulkan есть, -ngl 0 | 20.18 (0.97) | 9.05 (1.10) | – | 873 |
| MiniCPM5 | C lm_head | 17.72 (0.85) | 9.54 (1.16) | – | 875 |
| MiniCPM5 | D lm+router+shexp | 15.98 (0.77) | 8.06 (0.98) | – | 957 |
| MiniCPM5 | E ~512MB (+attn 0–14) | 16.98 (0.81) | 8.67 (1.06) | – | 1169 |
| MiniCPM5 | F все dense + KV | 23.12 (1.11) | 26.76 (3.26) | 26.17 (11.63) | 2332 |
| MiniCPM5 | G attn + KV | 15.95 (0.77) | 18.28 (2.23) | 15.26 (6.78) | 2218 |
| Qwen4 | A_cpu | 10.08 | 9.64 | – | 0 |
| Qwen4 | B | 8.77 (0.87) | 8.14 (0.84) | – | 1085 |
| Qwen4 | C | 9.72 (0.96) | 8.32 (0.86) | – | 1086 |
| Qwen4 | D | 7.54 (0.75) | 7.08 (0.73) | – | 1234 |
| Qwen4 | F | 19.72 (1.96) | 21.98 (2.28) | – | 2802 |
| Qwen4 | G | 14.48 (1.44) | 16.40 (1.70) | – | 2553 |

## Prefill 2048 ток., tok/s (× к CPU)
| модель | arm | ub256 | ub512 | ub2048 |
|---|---|---|---|---|
| MiniCPM5 | A_cpu | 101 | 104 | 106 |
| MiniCPM5 | B стриминг | 305 (3.0) | 571 (5.5) | 1889 (17.7) |
| Qwen4 | A_cpu | 75 | 67 | 80 |
| Qwen4 | B стриминг | 189 (2.5) | 363 (5.4) | 910 (11.4) |

## VRAM vs ub (MiniCPM5, prefill-стриминг, gpu_vram_ub.jsonl)
ub128 396 MiB 163 t/s · ub256 473 MiB 287 t/s · ub512 613 MiB 564 t/s · ub1024 895 MiB 1009 t/s · ub2048 1668 MiB 1617 t/s.
Compute buffer (277→1510 MiB) — основная часть VRAM. Оверхед Vulkan-контекста 6.9 MiB (vk_bench).

## Go / no-go
- Prefill-стриминг с ub по бюджету VRAM — GO (512 MB ≈ ub256 ≈ ×2.8–3; 1 GB ≈ ub1024 ≈ ×9).
- Разбросанные веса на GPU для decode (lm_head / router / shexp / часть attn) — NO-GO (0.75–0.96× на d0).
- Целые dense-слои + KV на GPU (F) — GO при ≥2.4 GB (MiniCPM5) / ≥2.9 GB (Qwen4); выигрыш растёт с контекстом.
- Только attn + KV (G) — NO-GO, F лучше.
- Сам факт активного Vulkan-бэкенда стоит decode −3% (MiniCPM5) … −13% (Qwen4) — причина не установлена, нужен разбор.
Ограничения: один стенд, сильная GPU; слабые карты не мерены; CPU-база без mneme-kv.

# Доп. замеры M1–M4 (gpu_extra.py → gpu_extra.jsonl, таблица phase0_extra_results.csv)

## M3 — «штраф» decode при активном Vulkan (decode d0, -r 3, порядок A, B, B -nopo, B --no-host, A)
| модель | A_cpu | B | B -nopo | B --no-host | A_cpu снова | разброс A |
|---|---|---|---|---|---|---|
| MiniCPM5 | 21.58 | 19.81 | 19.41 | 21.25 | 19.78 | 8.7% |
| Qwen4 | 8.85 | 7.52 | 9.75 | 8.56 | 10.66 | 18.6% |
MiniCPM5: штрафа не видно (в пределах разброса A). Qwen4: B = 0.77 от среднего A, -nopo = 1.00 — возможный штраф от op-offload, но разброс A 19% → не установлено.
`--no-host` убивает стриминг prefill (веса уходят в CPU_REPACK, который не host → не стримится): MiniCPM5 ub512 99 t/s (= CPU), Qwen4 162 vs 363. Держим host-буфер.

## M4 — Qwen4 VRAM на ub (prefill 2048, -ngl 0)
ub128 673 MiB ×1.48 · ub256 816 ×2.48 · ub512 1097 ×4.66 · ub1024 1639 ×7.11 · ub2048 2768 ×11.69 (CPU 74 t/s).
Пол Qwen4 ~670 MiB (крупный буфер под тензор экспертов слоя + логиты) → в 512 MB не помещается.

## M1 — часть плотных слоёв + их KV на GPU (decode, × к стоковому CPU)
| модель | слои на GPU | VRAM | d0 | d8K |
|---|---|---|---|---|
| MiniCPM5 | 7/28 | 1036 | 0.99 | 1.21 |
| MiniCPM5 | 14/28 | 1214 | 0.95 | 1.29 |
| MiniCPM5 | 21/28 | 1393 | 1.00 | 1.89 |
| Qwen4 | 10/41 | 1424 | 0.87 | 0.87 |
| Qwen4 | 20/41 | 1847 | 1.14 | 1.28 |
| Qwen4 | 31/41 | 2306 | 0.78 | 1.55 |
Выигрыш только на длинном контексте, и он меньше, чем у mneme-kv на CPU (21/28 @8K = 0.91 от mneme-kv) → NO-GO.

## M2 — честная база: MiniCPM5 decode на глубине
| | 8K | 16K |
|---|---|---|
| стоковый CPU | 8.21 (фаза 0) | 5.31 |
| mneme-kv Balanced, CPU (путь приложения) | 16.93 | 13.72 |
| F: все dense + KV на GPU (VRAM 1.87 GB) | 28.33 | 26.13 |
F / mneme-kv = ×1.67 @8K, ×1.90 @16K. mneme-kv активен по скорости (×2.06 / ×2.58 к стоку); строка лога не сохранена.

## Решения для фазы 1
- Prefill-стриминг: GO, ub по бюджету (MiniCPM5 от ~400 MiB, Qwen4 от ~670 MiB).
- F (все dense + KV на GPU): GO, когда бюджет ≥ dense + KV(ctx) + буфер; mneme-kv в этом режиме выключен (стоковый KV на GPU).
- Частичные слои: NO-GO. Разбросанные веса: NO-GO. --no-host: NO-GO.
- Штраф decode от Vulkan: не установлен, проверить на сборке приложения.

# Фаза 1 — проверки (build-mnemo-{clang-,}vulkan с gpu_mode.patch)

## LM head на CPU + LLAMA_N_OUTPUTS_MAX=80 (gpu_verify_bench.jsonl, prefill 2048, пиковая VRAM)
MiniCPM5: ub128 237 MiB 170 t/s · ub256 271 317 · ub512 318 581 · ub1024 ~416 1050 · ub2048 630 1649 (CPU 111.6). Апстрим ub512: 613 MiB, та же скорость.
Qwen4: ub128 275 114 · ub256 309 195 · ub512 367 348 · ub1024 492 566 · ub2048 719 853 (CPU 78.3). Апстрим ub512: 1097 MiB.
Compute buffer ≈ T (макс. тензор экспертов слоя) + 0.19–0.20 MiB/токен; пик ≈ cb + ~1.3 T.
CPU compute buffer (gpu_cpu_outcap.jsonl, ub512): MiniCPM5 276 → 137 MiB, Qwen4 516 → 111 MiB.

## mneme-kv + стриминг (V2): MiniCPM5 CPU mkv 95 t/s; стрим ub512 197, ub1024 180, ub2048 147 → ub 512 для mkv.

## llama-server (gpu_server_check.jsonl, gpu_live_check.jsonl — аргументы из планировщика приложения)
- Первый запрос после старта медленнее в 2.4–2.8 раза (компиляция пайплайнов Vulkan) → приложение делает прогрев до READY.
- Гейт /mnemo/gpu: стрим MiniCPM5 318 → 111–127 MiB при выключении (остаток ~110 MiB — пайплайны/драйвер), включение возвращает.
- Balanced/Turbo (tail-skip) + стрим падал на GGML_ASSERT(id >= 0 && id < n_expert) в sched_copy_experts → исправлено: батчи ≥32 токенов при op-offload идут с точной маршрутизацией.
- L1 MiniCPM5 Balanced, ctx 4K, бюджет 512 MB (stream, mkv, ub512): prompt 278–285 t/s (гейт выкл: 121), decode 18.5, VRAM 334 MiB.
- L2 MiniCPM5 Lossless, ctx 16K, бюджет 3 GB (dense, ub2048): prompt 2009–3410 t/s (гейт выкл: 204), decode 23.6–25.5, VRAM 1773–2039 MiB.
- L3 Qwen4 Balanced, ctx 4K, бюджет 512 MB (stream, ub512): prompt 681–766 t/s (гейт выкл: 74), decode 10.0, VRAM 375–395 MiB.
- SSD-режим + стрим: 84 → 96 t/s (эксперты из пула не стримятся).
- ngram-mod копирование со капом 80: 154/154 драфтов приняты (MiniCPM5 CPU 71 t/s, L1 108, L2 150; Qwen4 CPU 47, L3 65).

## Phase 2: mneme-kv v4.3 prompt tiles (2026-12-09)

Kernel: prefill attention in 32-key blocks, transposed-K scoring (2 queries x 32 keys per step), V dequantized once per
block, P.V in 8 YMM accumulators per 64 dims. Library tests 28/28 (test 28: FP16, nth 4, chunks 256/200/77/67 vs FP64
reference, max err 2.8e-7).

bench_prefill (mneme-kv repo, MSVC, 8 threads, T 2048, 32Q/2KV d128, K8V4), ms per layer:
ub 128 / 256 / 512 / 1024 / 2048 = 140 / 101 / 112 / 142 / 154.

llama-bench, MiniCPM5 Balanced + mneme-kv, prefill 2048, -t 8, clang-vulkan build, prompt tok/s
(V2 = v4.2 in gpu_verify_bench.jsonl, T1 = tiles without kT in gpu_mkv_tiles.jsonl, T2/T3 = final in gpu_mkv_tiles2/3.jsonl):

| arm | v4.2 (V2) | T1 | v4.3 (T2/T3) | VRAM MiB |
| --- | ---: | ---: | ---: | ---: |
| CPU ub 512 | 95.0 | 104.6 | 108.9 | 0 |
| CPU ub 1024 | | | 113.8 | 0 |
| CPU ub 512, noomp, --repack 0 | | | 130.5 | 0 |
| stream ub 128 | | | 131.8 | 233 |
| stream ub 256 | | | 210.3 | 266 |
| stream ub 512 | 196.8 | 256.8 | 292.3 | 318 |
| stream ub 1024 | 180.2 | 314.0 | 365.9 | 417 |
| stream ub 1024, noomp, --repack 0 | | | 374.3 | 417 |
| stream ub 2048 | 146.6 | 302.8 | 360.4 | 626 |

Live server, the app's L1 plan (noomp-vulkan, -nr, -lm dio), 1677-token prompt (gpu_live_v43.jsonl; v4.2 = gpu_live_check.jsonl L1):
- ub 512: prompt 471 tok/s (v4.2: 278-285), gate off (CPU) 156 (v4.2: 121), decode 18.8-19.5, VRAM 334 / gate off 127 MB.
- ub 1024: prompt 456-500 tok/s, gate off 149, decode 19.2-20.7, VRAM 432 / gate off 127 MB.

Planner (v6.7.1): with mneme-kv, stream ub capped at 1024 (was 512); CPU mkv estimate = 0.97 x CPU stock; stream mkv
estimate = CPU mkv x 1.2 / 1.9 / 2.65 / 3.3 at ub 128 / 256 / 512 / 1024+ (capped by the stock stream estimate).

Friend kit (friend_kit/mnemonic_gpu_check.ps1), checked here on the packaged v6.7.1 engine, 1782-token prompt:
cpu_mneme_kv 135.6, gpu_stream_mkv_ub512 426.9 (334 MB), gpu_stream_mkv_ub1024 465.7 (432 MB) tok/s.
On the v6.7.0 engine the same kit gave gpu_stream_mkv_ub512 307.5 tok/s. The first kit draft (no -lm dio, -tb = logical
threads, no Balanced env) gave 214.9 tok/s there; which flag mattered was not isolated. The kit now uses the app's flags
(-lm dio, --moe-ssd-mb 0, -tb = physical cores, Balanced env).

## Phase 3: GPU Assist presets and generation on the GPU (v6.8.0, 2026-12-09)

Why "more VRAM changed nothing" (user report, Qwen4 128K, RAM 8 GB): the slider only enabled streaming (prompt), generation
needed >= 5.6 GB (dense at 128K), and in SSD mode the prompt estimate ignored that pool experts are not streamed.

llama-bench, -t 4, tg 64, stock routing (gpu_hybrid.jsonl, H1/H2; gpu_hybrid_spill*.json):
- MiniCPM5 tg: CPU 20.8, dense (-ot exps=CPU) 26.1, 14 of 27 expert layers in VRAM 50.8 (-ot, plain RAM) / 47.5 (--n-cpu-moe,
  Vulkan_Host pinned), full model 28.6 (spilled).
- Qwen4 tg: CPU 10.7, dense 22.3, 10 of 41 layers 29.6 (-ot) / 25.0 (--n-cpu-moe).
- Balanced tail-skip env with experts in VRAM: slower (MiniCPM5 38.9, Qwen4 19.9) and GPU kernels would see -1 ids: max
  uses exact routing.
- Spill: this PC gave one process only ~5.1-6.0 GB dedicated although Vulkan / DXGI report 11.2 GB free; beyond that Windows
  puts allocations in shared memory (MiniCPM5 18 layers: 0.9 GB shared, tg 45.6; 22 layers: 1.8 GB, tg 34.0).

llama-server with the app's own plans (preset_plans.json from the planner, gpu_preset_live.jsonl; no ngram drafts; 1.7K
prompt + 128 tokens, two requests): see the README table. Notes:
- With -lm dio, llama.cpp keeps RAM-side weights in pinned (Vulkan_Host) memory: shared usage = those weights (MiniCPM5
  dense 7.5 GB). --no-host keeps decode equal but halves prompt speed (dense 1361 vs 2806; max 1864 vs 3315): keep pinned.
- Spill rule (shared - weights in RAM > 350 MiB and dedicated < 0.85 x plan - 200) separates all measured cases: fit
  M gen (1376/7530 vs plan 1701, host 7419), M max 11 layers, Q gen, Q max 5 layers; spill M max 24 layers (5975/2973),
  Q max 16 layers (5750/10546).
- C# guard end-to-end (vram_guard_live.txt): max planned 24 layers -> spilled (6001 MiB dedicated, 3063 shared) -> cap
  5873 -> 14 layers: 5222 dedicated, 3830 shared (host 3639), no spill; that plan: prompt 3422-3945, gen 39.5-40.1.
- Run 1 (gpu_preset_live_run1_ngram.jsonl) kept --spec-type ngram-mod: generation speed then depended on the text (Qwen4
  7.7 vs 26.3 on two requests); discarded.
