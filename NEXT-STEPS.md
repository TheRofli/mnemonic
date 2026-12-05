# План продолжения (`moe-ssd-cpu`)

Обновлено: **5 декабря 2026**.

---

## Выполнено и подтверждено (Этапы 1–4)

- [x] **Этап 1 (Симулятор v2 на `OLMoE-1B-7B`):** `experiments/step05/step05_v2_results.json` — исправлена физика `QD1/QD2`, добавлен внутрислойный конвейер и хирургический `Naive1L` (`79.45 → 35.84 мс`, `RA=1.041×`, precision `90.5%`).
- [x] **Этап 2 (Локальный аудит `Qwen3.6-35B-A3B` GGUF + стена Windows `mmap`):** `experiments/step07_stage2_local/` — доказано `3slice_QD6 == 1blob_QD2` (`3.32 GB/s`, 0 перепаковки), 60-с термостабильность `3.37 GB/s`, измерена стена Windows `mmap` `1.09–1.90 мс/MiB` (`4.38/3.13 tok/s` на `5.28 GiB`, `3.50/2.82 tok/s` на `4.22 GiB`).
- [x] **Этап 3 (Реальные трассы `Qwen3.6-35B-A3B-FP8` в Colab A100):** `experiments/step06_qwen36/` — открыт `Naive0.5L` (`77.3% ID / 83.5% OOD`), закрыт `KEEP` (`+21.9%…+65.4%` PPL).
- [x] **Этап 4 (Живой C++ движок `ggml-moe-ssd` v4.1 поверх `llama.cpp b12499`):** `experiments/step08_stage4_cpp/` — 4-поточный Win32 IOCP Direct I/O, CLI-флаги `--moe-ssd-mb <MB|auto>`, `--moe-ssd-prefetch`, `--moe-ssd-stats`, **100% bit-exactness (40/40 по 35B + 80B)**, живое ускорение до `1.35×` decode и `3.4×` TTFT на `Qwen3.6` внутри лимитера `5.05 GiB`.
- [x] **Фаза C (Живое доказательство на `Qwen3-Next-80B-A3B-Instruct-Q4_K_M`, `45.09 GiB`):** `experiments/step09_qwen3_80b/qwen3_80b_live_results.json` — в лимитере занятого 16 ГБ ПК (`6.48 GiB`) v4.1 `--moe-ssd-mb auto` обогнал сток `-lm mmap -nr` в **`1.82×–1.94×` по decode** (`5.64 / 5.85` против `3.10 / 3.02 tok/s`), в **`3.18×–3.78×` по TTFT** (`7.97–9.86 с` против `25.31–37.25 с`), в `1.5×` меньше RAM (`5.77–6.14` против `8.33–9.29 GiB`) и в `16×` меньше Standby (`0.44–0.49` против `7.68–7.87 GiB`); `Naive0.5L` точность `95.9%–97.7%` (`RA=1.006–1.015×`); даже при `2.80 GiB` RAM (`2.3%` кэш) модель держит `4.61–4.79 tok/s`!
- [x] **Шаг 10 (Гибрид GPU `1.8–2.5 GiB` VRAM + RAM + NVMe SSD, `ggml-moe-ssd v4.2`):** `experiments/step10_gpu_hybrid/gpu_hybrid_live_results.json` — плотные слои + KV на GPU (`0` экспертов в VRAM), `INT8` host-зеркала роутеров (`48 MiB`), защита `op_offload` (`-558 MiB` VRAM), нативный fused CUDA `top_k_moe` (**100% bit-exact 45/45 по всему проекту**). На `Qwen3-Next-80B-A3B` (`1.80 GiB` VRAM + `9.24 GiB` RAM): **`9.07–10.89 tok/s`** (`TTFT 6.46–10.32 с`); на `Qwen3.6-35B-A3B` (`2.50 GiB` VRAM + `9.47 GiB` RAM): **`14.22–16.47 tok/s`** (`TTFT 4.93–6.77 с`); против стокового `GPU+CPU mmap` — **`4.0×–6.0×` быстрее TTFT** и до **`1.72×` быстрее decode** при в `30×–60×` меньшем Windows Standby.

- [x] **Шаг 11 (`mnemo v5` — Pure CPU `Clang 23.1.7` + 2026 флагманы `LFM2.5-24B-A2B` и `Qwen4-35B-A3B` + `DSpark`/`MTP` + 16 ГБ лимитер + `-t 5` R5 5600 sim):** `experiments/step11_mnemo_v5/mnemo_v5_live_results.json` — установлен портативный LLVM 23.1.7 на `D:`, реализован `batch_decode` (`1..8`), защита split-GGUF `init_mappings` под 20B Engram, upstream-патч `qwen4` (`74e7f44650`), сжаты драфтеры `DSpark-Q4_K_M` (`190.4 MiB`) и `MTP-Q4_0` (`1.00 GiB`), доказана **100% SHA-256 bit-exactness (`47/47`)**. `LFM2.5-24B-A2B`: **`21.6–21.9 tok/s` Full-RAM (`20.4–21.0 tok/s` на `-t 5`)**, **`10.3–14.2 tok/s` на SSD**, **`5.40` vs `3.80 tok/s`** (`3.16×` TTFT, `2.0×` меньше RAM) в жёстком `4.68 GiB` лимитере. `Qwen4-35B-A3B` (`32.77 GiB`): **`8.0–8.7 tok/s` (`8000 MiB`) / `7.1–8.0 tok/s` (`6000 MiB`, включая `-t 5` `7.60 tok/s`)**, Парето `top-6` = **`8.80 tok/s`**, в жёстком `4.68 GiB` лимитере **`4.20` vs `3.30 tok/s`** (`2.80×` TTFT, `6.1×` меньше Standby, `ws=4.06 GiB`).

---

## Дальнейшие шаги — Дорожная карта **`mnemonic` (`mnemo v5.1`)**

Фокус зафиксирован строго на **чистом CPU + 16 ГБ RAM** (свободная память для браузера и VS Code, GPU не трогаем).

1. **`Naive1L` во время `batch_decode` (`2 ≤ n_tokens ≤ 8`, `n_experts ≤ 128`):** на `LFM2.5-24B-A2B` + `DSpark-Q4_K_M` `decode_wait` составляет `22.8–33.7 мс/токен`, потому что `Naive1L` отключается при `n_tokens > 1`. Запуск `Naive1L` по батчу (где окно вычисления слоя в `2–4×` длиннее!) должен дать `~100% ontime` и поднять `LFM2.5` на SSD с `13.3–14.2` до **`15–17+ tok/s` lossless**.
2. **Проверка официальных суб-4-битных квантов (по согласованию с автором):** `LiquidAI/LFM2.5-24B-A2B-QAD-Q2_K_L.gguf` (`8.88 GiB` — почти целиком помещается в `6–8 GiB` RAM, давая **`18–22+ tok/s` на 16 ГБ ПК**!) и `unsloth/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (`16.03 GiB`, переиспользует уже скачанный `00002` Engram!).
3. **Экономия RAM на `Qwen4` (`-1.5 GiB` WS):** отключение дублирующей загрузки встроенного `blk.40` (или прямая перепаковка встроенного `blk.40` + `output.weight` под `MTP`), чтобы `Qwen4 + MTP` укладывался в `≤ 8.5 GiB` WS при `6000 MiB` кэша.
4. **Натурная проверка на целевом `Ryzen 5 5600 + 16 ГБ RAM`:** перенос статического бинаря `build-mnemo-clang` на реальную 16 ГБ машину для подтверждения симуляции `-t 5` + RAM-лимитера.
5. **Direct I/O для `token_embd.weight` (`GGML_OP_GET_ROWS`, `-344…-515 MiB` RAM)** и автоматический порог отключения `batch_decode` при `slots/layer < 20`.
