# AGENTS.md — `mnemonic` (`mnemo`) / `moe-ssd-cpu`

## Что это за проект (состояние на 5 декабря 2026)

Самостоятельный инженерно-исследовательский проект **`mnemonic` (`mnemo`)** по запуску крупных разреженных MoE-моделей (`24B–80B+`) с **50–96% экспертов на NVMe SSD** и **4–50% горячих экспертов в RAM** в узкой незанятой нише: **чистый CPU (без GPU, не нагружая видеокарту) + 16 ГБ RAM (с запасом под браузер/VS Code) + обычный NVMe SSD + Windows**.

- **Северная звезда (`mnemo v5`):** **`20+ tok/s` при 0% потери качества** на чистом CPU (`Ryzen 5 5600 + 16 ГБ RAM`) для современной разреженной MoE-модели (`~2B–3B` активных, большой total) за счёт связки **`Q4_K_M` + онлайн-репак `Q4_K_8x8` в горячем кэше + сборка `clang-cl` + Speculative Decoding (`MTP` / `EAGLE-3` / лёгкий draft) с batch-decode (`n_tokens ≤ 8`) поверх Direct I/O**.
- Полные доказательства и таблицы: `REPORT.md`, обзор моделей 2026 под `mnemo`: `literature/MNEMO-2026-MOE-MODEL-SURVEY.md`, обзор литературы: `literature/CLAUDE-SCIENCE-LIT-REVIEW-2026-12-04.md`.

---

## Закрытые и подтверждённые гипотезы (НЕ тратить ресурсы на закрытое!)

1. **Гипотеза A — «Обученная крошечная нейросеть-предсказатель / нейровытеснитель для MoE»: ТВЁРДЫЙ NO-GO (ЗАКРЫТА).**
   - Шаг 0 (`experiments/step0/step0_results.json`): обученные MLP-префетчеры `P1`/`P2` (2 seeds) проиграли бесплатному `Naive1L` (`68.7%/67.8%` против `76.5%` ID / `77.4%` OOD).
   - Шаг 0.5 (`experiments/step05/step05_flashmoe_evict.json`): 106 КБ MLP-вытеснитель в стиле FlashMoE дал `~0.0 мс` поверх `LFU-decay + Naive1L`.
   - **Не обучать новые нейропрефетчеры/нейровытеснители для MoE**, пока не появится принципиально новый сигнал.

2. **Гипотеза B — «Системный lossless C++ движок поверх `llama.cpp` (`ggml`) для CPU + NVMe (и GPU+CPU+NVMe) на Windows БЕЗ обучения»: ПОСТРОЕН И ПОДТВЕРЖДЁН (`v5.1` / `Clang 23.1.7`).**
   - Реализован `ggml-moe-ssd v5.1` (`experiments/step08_stage4_cpp/ggml-moe-ssd.h`, `ggml-moe-ssd.cpp`, `moe_ssd_llama_b12499.patch` поверх `llama.cpp b12499` + upstream `qwen4` pre-tokenizer `74e7f44650`), собирается портативным **LLVM 23.1.7 `clang-cl` + `lld-link`** (`D:\Research\moe-ssd-cpu\tools\llvm\`) в двух статических вариантах: `build-mnemo-clang` (`GGML_OPENMP=ON`, лучший режим **`KMP_BLOCKTIME=1 -t 5`**) и `build-mnemo-noomp` (`-DGGML_OPENMP=OFF`, `--prio -1 --poll 0 -t 5`), плюс `build-cpu` (MSVC) и `build-hybrid` (`ggml-cuda.dll`).
   - Ядро `v5.1`: **4-поточный Win32 IOCP `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` Direct I/O (`3slice_QD6 == 1blob_QD2`, 0 перепаковки GGUF)** + **фиксированный pre-touched `VirtualAlloc` послойный `LFU-decay` пул** + **исправления `F1/F2/F4/F5` (ноль mutex-spin в `finish_op`/prefill, `seq_cst` против lost-wakeup, автоподавление низкоточного `Naive1L` на `qwen4exp` под MTP `+12.5%`, `CancelIoEx` таймаут выхода)** + **барьер `GGML_OP_ARGSORT` для `2 ≤ n_tokens ≤ 8`** + **пропуск неиспользуемого `blk.40` (`-566 MiB` RAM при `-md`)** + **`FR-Spec d2t` (`65,536`-строчная `output.weight` `72 MiB` в `qwen4exp.cpp`, 8,000 кириллических BPE)** + **нормировка знаменателя `LLAMA_MOE_NORM_K2` (`arXiv 2609.04575` в `llama-graph.cpp`)** + **защита split-GGUF в `init_mappings`** + **защита `op_offload`**.
   - **100% Bit-Exactness:** **66/66 прогонов** (`30/30` CPU `Qwen3.6-35B`, `10/10` CPU `Qwen3-Next-80B`, `5/5` GPU hybrid v4.2, `2/2` CPU `mnemo v5`, `12/12` `llama-completion -t 5` + `4/4` `-t 1` `mnemo v5.1` на `Qwen4-35B-A3B`, `3/3` CPU `mnemo v5.2` на `MiniCPM5-15B-A2.5B` + `100.000%` Same top-1 KLD на prefill) совпали **бит-в-бит по SHA-256**.
   - **Живой результат `mnemo v5.2` на `MiniCPM5-15B-A2.5B-Q4_K_M` (`8.49 GiB`, `90.1%` routed, `1,502 MiB/ток` активных) vs плотная тернарная `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`7.37 GiB`, `7,166 MiB/ток`) (`experiments/step13_minicpm5_bonsai/step13_results.json`):**
     - Портирован upstream PR `#32644` (`minicpm5_moe`, `experiments/step08_stage4_cpp/minicpm5-moe.cpp`) с перекрытием `ARGSORT -> ffn_shexp`; `-nr` быстрее `8x8` репака на `+10.9%` из-за узких `512`-строчных экспертов; `-t 4` (50% CPU свободно) быстрее `-t 5` и даёт `0` дропов UI!
     - **Full-RAM (`build-mnemo-noomp -nr --prio -1 --poll 50`, `0` дропов UI):** **`20.10 tok/s` на `-t 4` (`100%` lossless!)**, **`20.5/20.6/19.6 tok/s` на `-t 5`**, **`22.2 tok/s` (`top-12 k2=16`, `PPL +1.14%`)**, **`27.9 tok/s` (`top-8 k2=16`)**.
     - **Строго `Peak WS = 3.98 GiB` (`--moe-ssd-mb 3100`, `38.8%` кэш, `-t 4`, `Naive1L` `99.6–99.8%` on-time, `0` дропов UI):** **`12.0/11.5/11.8 tok/s` (`top-16` lossless)**, **`14.8/14.8/12.3 tok/s` (`top-12 k2=16`, `PPL +1.14%`, `Mean KLD 0.071`)**, **`16.2 tok/s` (`top-10`)**, **`18.3–19.2 tok/s` (`top-8`, быстрее Full-RAM по wall-clock!)**.
     - **`5.47 GiB` WS (`--moe-ssd-mb 4600`, `58.1%` кэш, `-t 4`, `0` дропов UI):** **`15.8 tok/s` (lossless)**, **`18.5 tok/s` (`top-12 k2=16`, `decode_wait 9.5 мс`)**, **`19.7 tok/s` (`top-10`)**, **`21.8 tok/s` (`top-8`)**.
     - **Строгий лимитер `4.53 GiB` (`mem_load=94%`, `-t 4`):** Stock `-lm mmap` вылезает до **`7.15 GiB` WS**, вешает Windows UI на **`210.6 мс` (`2` фриза)** и идёт `wall 26.5 с`, тогда как **`mnemo 3100 MiB`** держит **`3.98 GiB` WS**, `0` дропов UI (`max 7.5–15.9 мс`) и финиширует за **`24.3 с` (`top-16`) / `20.5 с` (`top-12`, на `6 с` быстрее стока!)**.
     - **Дуэль с `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (плотная 27B `1.76 bpw`, `7.84–8.31 GiB` WS):** `3.30` (`-t 4`) / `3.70` (`-t 5 NO-SPEC`) / **`3.90 tok/s`** (`-t 5 MTP n=1 p=0.6`) — в **`3.1×–4.5×` медленнее `MiniCPM5` в `3.98 GiB` RAM** и в **`2.1×–2.4×` медленнее `Qwen4-35B-A3B` в `7.95 GiB` RAM**, что окончательно доказывает преимущество Sparse MoE + NVMe над плотными тернарными моделями на DDR4 CPU.
   - **Живой результат `mnemo v5.1` на `Qwen4-35B-A3B-UD-Q4_K_M` в строгих `≤ 8.0 GiB` WS без лагов Windows (`experiments/step12_qwen4_opt/`):**
     - **Устранение лагов Windows (`E1`):** переход с `-t 7 ACTIVE` (`7.70 tok/s`, `UI max 19.2 мс`, `2` дропа) на **`omp -t 5 KMP_BLOCKTIME=1`** дал **`9.40 tok/s` (`+22.1%` бесплатно!)** и **`UI p99=5.8 мс, max=8.4 мс (0 дропов)`** (`noomp -t 5 --prio -1 --poll 0 --cpu-mask 0x554`: `9.20 tok/s`, `0` дропов).
     - **Глубина MTP (`E2` + `F4`):** `n_max=1, p_min=0.0, pf=0` (`8.20 tok/s`) разгромил `n_max=2` (`7.60`) и `n_max=3` (`6.10`); отключение `Naive1L` под MTP дало **`+12.5%`** (`7.20 → 8.10`).
     - **`FR-Spec 65k d2t` (`E3`, `mtp-Qwen4-35B-A3B-Q4_0-65k.gguf`, `820 MiB`, `72 MiB` head, `8.3 мс/draft`, `72.2%` acc, 0% потери качества):** Full-RAM **`11.00 tok/s` (`+13.4%` vs `248k`, `0` дропов UI)**; строго **`Peak WS = 7.95 GiB`** (`--moe-ssd-mb 3650`, `0` дропов UI `>16.6 мс` во всех прогонах): **`7.80` (проза `ompBT1`), `8.30` (C++ `noomp`), `7.70` (русский `noomp`, `+11.6%` vs `248k`)**.
     - **`top-k2` нормировка (`E7`, честный `llama-perplexity --kl-divergence`, `4,096` токенов):** **победитель — `k2 = k_train = 8`** (а НЕ `16`!): **`top-6 (k2=8)`** дал `PPL = 5.8203` vs `5.7788` (**`+0.72%`** против `+5.16%` у `top-6 std`), `-37.7%` Mean KLD (`0.1176 → 0.0733`), `-44.5%` p99 KLD (`1.255 → 0.696`), `Same top-1 = 86.9%`, и в строгих **`7.95 GiB` WS** выдал **`9.10 tok/s` (проза), `9.00 tok/s` (C++), `8.20 tok/s` (русский)** (`95.8%` от Full-RAM, на `9.3 с` быстрее Full-RAM по wall-clock, `0` дропов UI!). **`top-4 (k2=8)`** срезал ошибку PPL в `4.8×` (`+26.9% → +5.6%`) и дал **`9.50 tok/s`** в `7.95 GiB` WS.
   - **Живой результат `mnemo v5` (`LFM2.5-24B-A2B` и 16 ГБ лимитеры, `experiments/step11_mnemo_v5/mnemo_v5_live_results.json`):**
     - **`LFM2.5-24B-A2B-Q4_K_M` (`13.53 GiB`) + локально сжатый `DSpark-Q4_K_M` (`190.4 MiB`, `3.32×` меньше `F16`):** Full-RAM = **`21.6 / 21.9 tok/s` (`-t 7`)** и **`20.4 / 21.0 tok/s` (`-t 5`, R5 5600 sim — быстрее `-t 7`!)**; `mnemo 8000MB` = **`13.3–14.2 tok/s`** (`ws=8.98 GiB`); `mnemo 6000MB` = **`10.30 tok/s`** на ОБОИХ `-t 7` и `-t 5` (`ws=6.96 GiB`); в строгом лимитере `4.68 GiB` (`-t 5`): **`5.40 tok/s`, `ws=3.72 GiB`, `TTFT ~8.0 с`** против стока `mmap` `3.80 tok/s`, `ws=7.58 GiB`, `TTFT ~25.3 с` (**`1.42×` decode, `3.16×` TTFT, `2.0×` меньше RAM**).
     - **`Qwen4-35B-A3B-UD-Q4_K_M` (`32.77 GiB` = `22.04 GiB` MoE + `10.73 GiB` 20B Engram) + локально сжатый `MTP-Q4_0` (`1.00 GiB`):** Full-RAM = **`9.70 / 9.50 tok/s` (`-t 7`)** и **`8.80 / 9.50 tok/s` (`-t 5`)**; `mnemo 8000MB` = **`8.00 / 8.70 tok/s`** (`decode_wait = 10.7–12.2 мс/токен`, быстрее Full-RAM по wall-clock!); `mnemo 6000MB` = **`7.4–7.8 / 7.3–8.0 tok/s` (`-t 7`)** и **`7.60 / 7.10 tok/s` (`-t 5`)** (`98.7%` от `Full-RAM NO-SPEC`); Парето `top-6` = **`8.80 tok/s` (`+18.9%`)** при почти идентичной связности текста; в строгом лимитере `4.68 GiB`: `mnemo auto NO-SPEC` = **`4.20 tok/s`, `ws=4.06 GiB`, `TTFT ~9.9 с`** против стока `mmap` `3.30 tok/s`, `ws=7.69 GiB`, `TTFT ~27.7 с` (**`1.27×` decode, `2.80×` TTFT, `6.1×` меньше Standby**).
     - **Закрыто в v5:** онлайн-репак `Q4_K_8x8` холодных промахов на IOCP-потоках (`+24.6 мс/токен` задержки под Clang 23.1.7, где сырой `Q4_K` уже равен `98.4%` от `8x8`!) — выключен по умолчанию (`--moe-ssd-repack 0`).
   - **Живой результат на `Qwen3.6-35B-A3B` (`20.6 GiB` GGUF, тот же MSVC бинарь):**
     - `4800 MiB` (`25.4%` кэш): `7.83–8.31` / `7.41–7.60 tok/s` (`ws=7.31 GiB`).
     - `1400 MiB` (`7.0%` кэш): `6.19–6.36` / `5.91–5.98 tok/s` (`ws=3.94 GiB`).
     - `750 MiB` (`3.9%` кэш): `5.49–5.56` / `5.42–5.55 tok/s` (`ws=3.37 GiB`).
     - В жёстком лимитере `5.05–5.09 GiB` RAM: сток `-lm mmap -nr` проседает до `5.14 / 3.89 tok/s` (`TTFT 16.2–24.6 с`, `ws 8.4–9.1 GiB`, `standby 8.17 GiB`), наш v4.1 `1400 MiB` держит **`5.52 / 5.27 tok/s`** (`TTFT 5.3–7.2 с`, `ws 3.94 GiB`, **`1.35×` decode и `3.4×` TTFT**), а `--moe-ssd-mb auto` (`750 MiB`) — **`5.27 / 4.69 tok/s`** (`ws 3.37 GiB`).
   - **Живой результат на `Qwen3-Next-80B-A3B-Instruct-Q4_K_M` (`45.09 GiB` GGUF, `96.70%` routed, 48 слоёв × 512 экспертов, `top-10`, `experiments/step09_qwen3_80b/qwen3_80b_live_results.json`):**
     - Full-RAM потолок (`80 ГБ` хост, `-t 8`): `10.99 / 11.27 tok/s` (`ws 21.9–28.5 GiB`).
     - Direct I/O sweep (`-t 7`): `4000 MiB` (`8.8%` кэш, `ws 5.63 GiB`) = **`5.70 / 6.38 tok/s`**; `2000 MiB` (`4.3%` кэш, `ws 3.66 GiB`) = **`5.26 / 5.46 tok/s`**; `1100 MiB` (`2.3%` кэш, `ws 2.80 GiB`) = **`4.61 / 4.79 tok/s`** (`Naive0.5L` точность **`96.0%–97.7%`**, `RA=1.006–1.012×`!).
     - В жёстком лимитере `6.48 GiB` RAM (занятый 16 ГБ ПК): сток `-lm mmap -nr` падает до **`3.10 / 3.02 tok/s`** (`TTFT 25.31–37.25 с`, `ws 8.33–9.29 GiB`, `standby 7.68–7.87 GiB`), наш v4.1 `--moe-ssd-mb auto` держит **`5.64 / 5.85 tok/s`** (**`1.82×–1.94×` decode**, **`3.18×–3.78×` TTFT (`7.97–9.86 с`)**, **`ws 5.77–6.14 GiB`**, **`standby 0.44–0.49 GiB` = `16×` меньше**)!
     - В лимитере `8.55 GiB` RAM (чистый 16 ГБ ПК): сток `4.48 / 4.05 tok/s` (`TTFT 24.6–38.1 с`, `ws 12.4–13.2 GiB`) vs наш `auto` **`6.65 / 7.02 tok/s`** (`TTFT 8.86–10.34 с`).
   - **Живой результат GPU (`1.8–2.5 GiB` VRAM, 0 экспертов в VRAM) + RAM + NVMe Hybrid (`experiments/step10_gpu_hybrid/gpu_hybrid_live_results.json`, v4.2):**
     - `Qwen3-Next-80B-A3B` (**`1839 MiB = 1.80 GiB` VRAM**): `8500 MiB` (`ws 9.24 GiB`, `18.8%` кэш) = **`9.07–10.01 / 9.64–10.89 tok/s`** (`TTFT 6.46–10.32 с`, **100% bit-exact**); `4000 MiB` (`ws 4.88 GiB`) = **`7.43 / 8.02 tok/s`**; `2000 MiB` (`ws 2.91 GiB`) = **`6.01 / 6.12 tok/s`**. Против стокового `GPU+CPU mmap` в лимитере (`7.77 / 6.53 tok/s`, `TTFT 40.4–48.6 с`, `ws 17 GiB`, `standby 16.9 GiB`): `MOE-SSD v4.2` даёт `9.85 / 11.20 tok/s`, **`4.0×–6.0×` быстрее TTFT (`6.77–10.20 с`)**, `standby 0.11–0.52 GiB`.
     - `Qwen3.6-35B-A3B` (**`2565 MiB = 2.50 GiB` VRAM**): `8500 MiB` (`ws 9.47 GiB`, `44.9%` кэш) = **`16.47 / 14.22 tok/s`** (`TTFT 4.93–6.77 с`, **100% bit-exact**); `4000 MiB` (`ws 5.11 GiB`) = **`11.64 / 9.66 tok/s`**.
   - **Закрытые ветки (NO-GO):** `KEEP` (сломался и на 64-экспертной `OLMoE` `+57%…+932%` PPL, и на 256-экспертной `Qwen3.6` `+21.9%…+65.4%` PPL), наивный RTN `HOBBIT Q2` (`+13%…+21%` PPL), глобальный пул кэша (`+6…+8 мс` хуже per-layer), DP-распределение слоёв (`-0.1…-0.2 мс`).

---

## Золотые архитектурные правила `mnemonic` (`20+ tok/s` на чистом CPU + `4–8 GiB` RAM + `0` лагов UI)

1. **Активные байты/ток `≤ 1.5 GiB` (Закон DDR4):** потолок `20+ tok/s` на DDR4-3200 (`~40 GB/s`) достижим только при `≤ 1.5 GiB/ток` активных весов (`MiniCPM5-15B-A2.5B`, `LFM2.5-24B-A2B`); плотная тернарная 27B (`7.17 GiB/ток` → `3.3–3.9 tok/s`) и `Q8_0`-плотные слои `Qwen4` (`3.04 GiB/ток`) упираются в память.
2. **Доля routed-экспертов `≥ 85–90%`, плотный остаток `≤ 1.0 GiB`:** обеспечивает высокий cache-hit даже в `3.98 GiB` RAM (`MiniCPM5`: `90.1%` routed → `38.8%` кэш, `~89%` hit+pf).
3. **Разгруженный CPU (`-t 4` / `-t 5`, `noomp --prio -1 --poll 50` или `omp KMP_BLOCKTIME=1`):** 4–5 потоков насыщают DDR4, оставляя 30–50% CPU свободными → **`0` дропов UI `> 16.6 мс`** (на узких `512`-строчных экспертах `-nr` быстрее `8x8` на `+10.9%`).
4. **Адаптивный префетч + `LLAMA_MOE_NORM_K2 = k_train`:** `Naive0.5L` при длинном attention, `Naive1L` при быстром слое (`99.8%` on-time на `MiniCPM5`), отключение низкоточного `Naive1L` под MTP (`+12.5%`); знаменатель `k2 = k_train` режет ошибку PPL при срезе 25% экспертов в `5.3×–7.2×` (`+0.72%…+1.14%` PPL).

---

## Критические системные правила Windows (НЕ нарушать!)

1. **НИКОГДА не открывать `CreateFileMappingA` (`mmap`/`lazy-mmap`) на том же файле GGUF, по которому идёт `FILE_FLAG_NO_BUFFERING` Direct I/O!** В Windows `ntfs.sys` наличие `DataSectionObject` заставляет сериализовать асинхронные `QD=6` чтения до `QD=1` (`-2.4×` скорость I/O, доказано на v4). Даже остаточный Standby от *предыдущего* `mmap`-процесса тормозит `ReadFile` первого Direct I/O прогона (`162–225` вместо `30–44 мс/токен`). Для split-GGUF с `TENSOR_READ_LAZY` (`Qwen4-35B-A3B`) в `llama-model-loader.cpp::init_mappings()` обязательно пропускать `llama_mmap` для файлов с `lazy.for_file(idx).empty()`.
2. **Всегда использовать пул из `N_IO_WORKERS=4` IOCP-потоков** и отпускать мьютексы `cache_mu`/`io_mu` перед системным вызовом `ReadFile()`: под высоким давлением RAM (`mem_load ≥ 93%`) одиночный `ReadFile()` задерживается на `~0.28 мс` в ядре Windows.
3. **В GPU-гибриде всегда запрещать `op_offload` для `moe_ssd`-тензоров** (`!ggml_moe_ssd_has_tensor(src)` в `ggml-backend.cpp:1387`, иначе краш `0xC0000005` при `n_tokens ≥ 32`) и **не перестраивать граф `selected_experts` для GPU-резидентного `ffn_shexp`** (сохраняет fused CUDA `top_k_moe` и 100% bit-exactness).
4. **Честное измерение RAM-лимита на 80 ГБ хосте:** использовать `ZeroCommitRAMLimiter` (`bench_part2_mmap_16gb.py`, read-only `MapViewOfFile` + `QUOTA_LIMITS_HARDWS_MIN_ENABLE`, 0 commit-нагрузки, 0 записи на SSD). Всегда оговаривать отличие `Ryzen 7 5800XT + 80 ГБ (лимитер)` от `Ryzen 5 5600 + 16 ГБ`.
5. **Windows PerfMon счётчик для диска `D:`:** `\PhysicalDisk(1 D: E:)\Disk Read Bytes/sec` (НЕ `1 D:`!).
6. **Диск `C:` критически ограничен (~30 ГБ):** все модели GGUF и `.hf_cache` хранить **строго на `D:\Research\moe-ssd-cpu\models\`**.

---

## Правила работы и ресурсы

- **Глобальный научный плагин (`mneme-science`):** использовать скиллы `ssd-inference-benchmark`, `statistical-analysis`, `mneme-research-protocol` и профильных агентов при проверках.
- **Локальный ПК автора:** на `D:\Research\moe-ssd-cpu\models\` сейчас лежат согласованные модели 2026 (`lfm25/` + `DSpark-Q4_K_M`, `qwen4/` + `MTP-Q4_0` + `FR-Spec 65k`, `minicpm5/` `MiniCPM5-15B-A2.5B-Q4_K_M`, `bonsai25/` `Ternary-Bonsai-2.5-27B-Q2_0-mtp`, свободное место на `D:` ~`53 GiB`, на `C:` ~`28 GiB`). Не запускать тяжёлое обучение и не скачивать новые многогигабайтные модели без согласия автора.
- **GitHub:** приватный репозиторий `https://github.com/TheRofli/mnemonic` (`origin main`, без моделей/бинарей/инструментов).
- **Colab:** доступен через `C:\Users\kanal\.local\bin\colab.exe`. Всегда останавливать только свои сессии; **не трогать чужие/параллельные активные сессии** (включая `lego0a2`).
- **Следующие шаги:** описаны в `NEXT-STEPS.md`.
