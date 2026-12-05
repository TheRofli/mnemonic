# `mnemonic` (`mnemo`) — Обзор новейших разреженных MoE-моделей (2025–2026) под Pure CPU + 16 ГБ RAM

Дата: **5 декабря 2026**.  
Цель проекта **`mnemonic` (`mnemo`)**: запуск крупных разреженных MoE-моделей на **чистом CPU + 16 ГБ RAM** (оставляя свободной память под Windows, браузер и VS Code — рабочий набор модели `~5–8 GiB`) с выходом на **`20+ tok/s`** при **нулевой потере качества** (плюс честная Парето-кривая с `Q3`/`IQ3` и динамической обрезкой для сравнения).

---

## 1. Кандидаты 2025–2026 (все архитектуры уже есть в нашем `third_party/llama.cpp b12499`)

| # | Модель (Hugging Face) | Год / архитектура в `llama.cpp` | Total / Active | Эксперты / `top-K` | Размер `Q4_K_M` (`Q3`/`IQ3`) | MTP / Speculative Draft | Прогноз на `Ryzen 5 5600 + 16 ГБ RAM` (`mnemo v5`: `clang-cl` + repack + spec) |
|---|---|---|---|---|---|---|---|
| **1** | **`LiquidAI/LFM2.5-24B-A2B`** (`LFM2.5-24B-A2B-GGUF`) | 2026 / `lfm2moe.cpp` (30 conv + 10 GQA, 131K ctx) | **`24B` / `2.0–2.3B`** | `64` / **`top-4`** | `~14.4 GiB` (`~10.5 GiB`) | `LFM2.5-350M` (`~250 МБ`, нужно проверить conv-rollback) / `DSpark` / `ngram-mod` | База: `~13–15 tok/s`; с `v5` lossless: **`~20–26 tok/s`** (`~6–8 GiB` RAM = `~45–50%` кэша!) |
| **2** | **`Qwen/Qwen4-35B-A3B`** (`unsloth/Qwen4-35B-A3B-GGUF`) | Дек 2026 / `qwen4exp.cpp` (DeltaNet + QSA + 20B Engram, 1M ctx) | **`~57B`** (`35B` MoE + `20B` Engram + `2B` MTP) / **`3.0–3.8B`** | `256` / `top-8 + 1 sh` | `~35.2–37.3 GiB` (`UD-IQ3_XXS ~28.7 GiB`) | **Встроенный родной `2B` MTP** (`--spec-type draft-mtp`) | С `v5` + `MTP`: **`~12–17 tok/s`** (`Q4_K_M`) / **`~16–21 tok/s`** (`IQ3_XXS`); идеальная демонстрация `mnemo` (файл 37 ГБ > RAM!) |
| **3** | **`Qwen3.6-35B-A3B-MTP`** (`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`) | 2026 / `qwen35moe.cpp` (уже проверено на `D:`!) | **`35B` / `3.0B`** | `256` / `top-8 + 1 sh` | `~22.7 GiB` (`UD-IQ3_XXS ~14.1 GiB`, отдельный MTP sidecar `~1.51 GiB`) | **Встроенный родной MTP** (`--spec-type draft-mtp`); внешний `Qwen3.5-0.8B` даёт регресс `-3…-12%` | С `v5` + `MTP`: **`~14–18 tok/s`** (`Q4_K_M`) / **`~18–23 tok/s`** (`IQ3_XXS`) |
| **4** | **`inclusionAI/Ling-mini-2.0`** | 2025–2026 / MoE | **`16B` / `1.4B`** | — | `~9–10 GiB` | Опционально | База уже **`~18–22 tok/s`**, с `v5`: **`~22–28+ tok/s`** в `4–5 GiB` RAM |
| **5** | **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B`** / **`GLM-4.7-Flash`** / **`Qwen3-30B-A3B`** | 2026 / `nemotron-h-moe.cpp`, `glm4-moe.cpp`, `qwen3moe.cpp` | `30–31B` / `3.0–3.3B` | Mamba-2 / MLA / Attn + MoE | `~18–25 GiB` | Для `Qwen3-30B-A3B` есть готовые **`EAGLE-3`** (`Tengyunw/qwen3_30b_moe_eagle3`, `AngelSlim/Qwen3-a3B_eagle3`) | С `v5` + `EAGLE-3`: **`~14–20 tok/s`** |

*(Также в `D:\Research\moe-ssd-cpu\models\` уже лежат `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (`20.61 GiB`, без MTP-головы) и `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf` (`45.09 GiB`, без MTP-головы).)*

---

## 2. Технический план **`mnemo v5`** (Pure CPU, путь к `20+ tok/s` без потери качества)

1. **Онлайн-репак `Q4_K → Q4_K_8x8` в горячем RAM-кэше (`ggml-moe-ssd.cpp` + `ggml-cpu/repack.cpp`):**
   - После Direct I/O чтения слайса с NVMe перепаковывать `Q4_K` в `block_q4_Kx8` прямо на фоновом IOCP-потоке (1 раз при промоуте в LFU-кэш, 0 перепаковки GGUF на диске).
   - Вызывать нативные AVX2 ядра `ggml_gemv_q4_K_8x8_q8_K` (`n_tokens=1`) и `ggml_gemm_q4_K_8x8_q8_K` (`n_tokens=2..8`) → **`+10–20%` чистой скорости CPU, 100% lossless**.
2. **Сборка `clang-cl` / LLVM (AVX2 + FMA + F16C + BMI2):**
   - Установить LLVM (`clang-cl.exe`) и собрать `build-mnemo-clang` → **`+6–8%` к MSVC**.
3. **Поддержка Speculative / MTP батчей (`n_tokens = 2..8`) в `ggml-moe-ssd`:**
   - Сейчас `op_is_decode = (n_tokens == 1)` отправляет батч верификации (`n_tokens = 2..8`) в медленную prefill-ветку (кольцо `QD=2` без LFU).
   - Добавить режим `batch_decode` (`1 <= n_tokens <= 8`): объединение уникальных экспертов всего батча верификации, параллельная догрузка промахов через 4 IOCP-потока при `QD=6`, обновление LFU и расчёт через `ggml_gemm_q4_K_8x8_q8_K`.
4. **Интеграция `--spec-type draft-mtp` / `draft-eagle3` / `draft-simple`:**
   - Проверить вживую на выбранной модели (`LFM2.5-24B-A2B`, `Qwen3.6-35B-A3B-MTP` или `Qwen4-35B-A3B`) + снять полную Парето-таблицу (`Q4_K_M` lossless vs `IQ3_XXS`/`Q3_K_S` vs dynamic Top-P) в режиме эмуляции `Ryzen 5 5600` (`-t 5` + `ZeroCommitRAMLimiter` `6–8 GiB` под процесс) и затем на реальном `Ryzen 5 5600 + 16 ГБ RAM`.
