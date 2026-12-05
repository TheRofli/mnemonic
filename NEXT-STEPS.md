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

---

## Дальнейшие шаги — Дорожная карта **`mnemonic` (`mnemo v5`, Pure CPU `20+ tok/s`)**

Фокус зафиксирован строго на **чистом CPU + 16 ГБ RAM** (свободная память для браузера и VS Code, GPU не трогаем). Обзор новейших моделей 2026: `literature/MNEMO-2026-MOE-MODEL-SURVEY.md`.

1. **Выбор целевой модели 2026** (по согласованию с автором перед скачиванием): `LiquidAI/LFM2.5-24B-A2B` (`24B/2.0–2.3B`, `top-4`), `Qwen/Qwen4-35B-A3B` (`57B/3B`, встроенный MTP + 20B Engram), или `Qwen3.6-35B-A3B-MTP` (`35B/3B`, встроенный MTP / `~1.51 GiB` sidecar).
2. **Онлайн-репак `Q4_K → Q4_K_8x8` в горячем кэше `ggml-moe-ssd`:** перепаковка экспертов на IOCP-потоке при промоуте + вызов нативных AVX2 ядер `ggml_gemv_q4_K_8x8_q8_K` / `ggml_gemm_q4_K_8x8_q8_K` (`+10–20%` CPU, 100% lossless, 0 перепаковки GGUF на диске).
3. **Сборка `clang-cl` / LLVM на Windows (`+6–8%` к MSVC).**
4. **Режим `batch_decode` (`1 ≤ n_tokens ≤ 8`) в `ggml-moe-ssd` + Speculative Decoding (`--spec-type draft-mtp` / `draft-eagle3` / лёгкий draft):** убрать уход верификации батча в медленное prefill-кольцо, параллельно грузить уникальные промахи всего батча через 4 IOCP-потока при `QD=6`.
5. **Полная Парето-проверка под `Ryzen 5 5600 + 16 ГБ RAM`** (`Q4_K_M` lossless vs `IQ3_XXS`/`Q3_K_S` vs dynamic Top-P, при рабочем наборе процесса `≤ 6–8 GiB` RAM) + опциональное Direct I/O чтение `token_embd.weight` в `GGML_OP_GET_ROWS` (`-515 MiB` RAM).
