# step35: скорость генерации на длинном контексте (32K / 128K): состояние и план

Состояние на 2026-12-11, 20:00 (Perth). Работу вёл Claude. Продолжение: Gleb + Gemini.
Папка: `D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11\`.

## 1. Цель

Запрос Gleb: генерация не должна так сильно падать на длинном контексте.

| Цель | Было (v6.9.0) | Хочется |
| --- | ---: | ---: |
| MiniCPM5, GPU `MAX`, 128K | 13.1 | 35–38 |
| MiniCPM5, SSD без GPU, 128K | 11.1 | 19–20 |
| Qwen4, полностью в RAM без GPU, 128K | 10.5 | 12–13 |
| Qwen4, GPU `MAX`, 128K | 4.0 | 26–28 |

Разрешённый объём работы: этапы 0–3 целиком, коммит после каждого этапа с прогрессом.

Ограничения, которые нельзя нарушать:
- Потолки VRAM: LITE 384, PROMPT 768, GENERATE 1536, MAX 2048 MiB, Qwen4 MAX 2560 MiB.
- Качество (по умолчанию): KLD против dense не хуже текущего Balanced более чем на 10%. NIAH и multi-key без потерь.
- Замеры только на простаивающем ПК, по одной ветке за раз, без второго llama-server.
- Публичные репозитории чистые: без `experiments/`, без следов общения с ИИ, без трейлеров `Co-Authored-By: Claude` / `Claude-Session`.
- Релизный процесс mnemonic:
  1. Локальный коммит, эксперименты через `git add -f`.
  2. Публичный коммит = дерево HEAD минус `experiments/`, родитель `origin/main`, push в main.
  3. GitHub release: installer exe, zip и SHA256SUMS.
- Заметки к релизу пишутся в `UPDATES.md`, не в README.

Базовые цифры v6.9.0, tok/s (`experiments\step34_v690_2026-12-11\models_v690.jsonl`, бенч без n-gram драфтов):

| | short | 32K | 128K |
| --- | ---: | ---: | ---: |
| M_ssd | 20.8 | 11.95 | 11.06 |
| M_ram | 23.45 | 12.77 | 11.8 |
| M_max | 40.4 | 31.6 | 13.1 |
| Q_ssd | 12.3 | 12.3 | 10.5 |
| Q_ram | 13.7 | 13.45 | 10.5 |
| Q_max | 29.8 | 10.2 | 4.0 |

## 2. Что сделано

### Этап 0: диагностика (готово)
- `GGML_SCHED_PROF=N` (`ggml-backend.cpp`): профиль сплитов планировщика. Время каждого бэкенда, копии, топ-8 сплитов. `GGML_SCHED_PROF_ALL=1` печатает все сплиты по порядку.
- `LLAMA_MNEMO_KV_PROF=1`: каждые 32 шага печатает фазы mnemo-kv в мс на шаг (prep, score, select+io, spans, attend, post). Новый C API `mnemo_kv_get_profile()`, ABI структуры stats не изменён.
- Находки:
  - Qwen4 MAX 32K. MTP-граф делал dense FA по всему KV на CPU: 37 мс на граф, растёт линейно с контекстом. Первые 4 слоя на CPU стоят 14 мс на граф. Каждый QSA-слой внимания передаёт данные между CPU и GPU 5 раз. `indexer_top_k` на CPU: 0.42 мс на слой, растёт с контекстом. GPU-слои linear attention на 32K медленнее, чем на short: 1.05 против 0.7 мс. Причина не найдена.
  - MiniCPM5 CPU 32K. Около 37 мс на токен уходило в mnemo-kv: чтение страниц KV с NVMe около 18 мс (RAM_FRAC 0.2), attention около 15 мс.
  - MiniCPM5 MAX 128K. Трёхуровневый KV (7 слоёв с dense FA по 128K на GPU) стоит 1.5–2.1 мс на слой против 0.4–0.6 мс у обычного слоя, лишние 8–11 мс на токен. mnemo-kv: 30 мс на токен.
  - Покрытие внимания на 128K плохое. uncov mean 0.13–0.26 / worst 0.37–0.57, cov_warn почти на каждом quest. Это вопрос качества текущего Balanced.
  - Потолки VRAM уже нарушались в v6.9.0: M_max@128 2075/2048 (пик после prefill), Q_lite@32 523/384.

### Этап 1: KV в RAM и MTP Qwen4 (готово, измерено)
- App, `RunPlanCalculator.cs`: если план полностью в RAM и весь кэш mnemo-kv помещается, кэш целиком остаётся в RAM: `RAM_FRAC 1.00`, без `MAX_RAM_PAGES` и без NVMe. В SSD-планах по-прежнему 0.20/256. Тест: `app\Tests\V691Tests.cs`.
- Engine, `qwen4exp.cpp`: QSA-внимание MTP-слоя читает только выбранные строки через `flash_attn_ext_rows`. Включено по умолчанию, отключается `LLAMA_QSA_ROWS=0`.
- Результаты (`diag_s1a.jsonl`):
  - Q_max@32: 11.92 → 18.01 (rows) → 20.46 (+ план v691). Первые 12 токенов совпадают.
  - M_ram@32: 12.75 → 17.23. Выход совпадает побитно: первые 48 токенов во всех 4 ходах.
  - Q_ram@32: 13.45 → 14.26.

### Этап 2: ускорение mnemo-kv 5.1 (сделан код, частично измерено)
Изменения в трёх копиях исходников:
- `third_party\llama.cpp\src\mnemo_kv\`
- `engine\mnemo_kv\`
- `D:\Research\mneme-kv\src`, `include`

Что изменено:
- `LLAMA_MNEMO_KV_DECODE_THREADS` (раньше было жёстко 1): размер собственного пула mnemo-kv. В app он равен числу физических ядер, в ключ prompt-cache не входит.
- Scoring Quest шага декода идёт на пуле (`mt_score_nth_`, `kv_engine.cpp`), побитно то же самое.
- Внимание декода на пуле в режиме split-K (`run_attend_splitk`). Каждая задача берёт все q-головы KV-головы на своей доле страниц, части сливаются по (m, l). Отключается `MNEMO_KV_SPLITK=0`. Ядро получило параметры `part_m/part_l`.
- `use_vacc` в `sparse_gqa_attend_group_avx2`: P·V в декоде накапливается в регистрах блоками по 32 токена, как в prefill. Побитно то же самое.
- Шаг D покрытия в `finalize_select_mt` (`quest_index.hpp`): построчный проход вместо страничного с разбросанными чтениями.
- `SpinThreadPool`: воркеры крутятся около 100 мкс перед сном (`avx2_kernels.cpp`).

Микробенч `attn_bench\`: одна KV-голова, 130 страниц, 1 поток.

| Вариант | мс на слой | нс на ключ × q-голову |
| --- | ---: | ---: |
| Старое ядро, конфиг движка (n_q 4) | 2.29 | 14 |
| + vacc | 1.96 | |
| split-K, n_q 16 | 1.37 | 10 |

Разница 4e-8.

Измерения:
- M_ram@128: 11.8 → **17.75** (`diag_s2b.jsonl`).
- M_max@128 (с профилем): 13.1 → **17.69** (`diag_s2c.jsonl`, split7). mnemo-kv на 21 слоях: 30.5 → 11.2 мс на токен (score 7.3→3.5, select 2.9→1.8, attend 20→5.7).
- M_ram@32: 19.7 (DT8, старое ядро), 18.7 (DT8, новое, split-K), 18.0 (то же, `MNEMO_KV_SPLITK=0`). Внутри одного окна split-K даёт +3.7%. Абсолютная разница между прогонами в пределах шума фона ПК.
- Q_max@32 (DT8): 20.88, VRAM 2258.
- Тесты библиотеки: build_lib_v5, 28/28 OK. Тесты app: 87/87 OK. `check_patch_series`: 0 проблем.

Код Qwen4, который собран, но **ещё не измерен**:
- `ops.cpp`: `top_k` через `nth_element` (O(n), при равенстве выигрывает меньший индекс).
- Lightning indexer с тайлами по 64 ключа для любого размера батча. Должен сильно ускорить и prefill Qwen4: раньше каждый ключ конвертировался заново для каждого токена.
- `ggml-cpu.c`: под тайл увеличен work buffer.
- `qwen4exp.cpp`: порядок графа. q/k/v/gate и обе проекции индексатора идут до CPU-операций индексатора. `sel_idx` остаётся на CPU. Цель: одна передача на слой вместо 4–5.

Всё это собрано в `engine\longctx_decode.patch`, он добавлен в README в порядок применения.

### Этап 3 (GPU): не начат
Только анализ, см. план ниже.

## 3. Прогоны, которые нужно запустить первыми (Neon)

**Состояние:** цепочки остановлены в 20:04 по просьбе Gleb. Из `run_s2c.ps1` успели только два прогона:
- `M_max@short_s2c_prof`: 29.84 tok/s, VRAM 1578, с профилировщиком.
- `M_max@128_s2c_split7`: 17.69 tok/s, VRAM 1585, с профилировщиком.

Прогон M_max@128 без KV split прерван на заполнении контекста. Остальное из s2c и вся s2d не запускались.

**Что сделать (Neon):**
1. ПК должен простаивать, второго llama-server быть не должно.
2. Удалить недописанный кэш: `Remove-Item D:\tmp\mb_cache_nosplit -Recurse -Force; New-Item -ItemType Directory D:\tmp\mb_cache_nosplit`. Кэш `D:\tmp\mb_cache\M128_ram` и `M128_max` целый, его можно переиспользовать.
3. Запустить обе цепочки через WMI. s2c сама пересоберёт движки, s2d стартует после `s2c.done`. Займёт около 1 ч 10 мин.
   ```
   cd D:\Research\moe-ssd-cpu\experiments\step35_longctx_2026-12-11
   Remove-Item s2c.done, s2d.done -EA 0
   foreach ($s in 'run_s2c.ps1','run_s2d.ps1') { Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File $PWD\$s"; CurrentDirectory = "$PWD" } }
   ```
4. Затем шаг A ниже.

Что делают цепочки (результаты пишутся в папку step35):
- `run_s2c.ps1` → `diag_s2c.jsonl`, `kld_s2.jsonl`, `s2c_*.log`. Содержимое:
  - M_max@128 без KV split (`LLAMA_KV_GPU_LAYERS=0`), кэш `D:\tmp\mb_cache_nosplit`.
  - Q_max@32: новый порядок графа, затем `-ngl 41`, затем `-t 8`.
  - M_ram@128 после восстановления.
  - **KLD base128** для ядер 5.1: качество против dense, сравнить с step29 `b_mkv_cpu_flat` = 0.119.
- `run_s2d.ps1` (стартует после `s2c.done`, сначала пересобирает движки) → `diag_s2d.jsonl`:
  - M_ssd@128 по плану.
  - M_ssd@128 с KV целиком в RAM.
  - M_ssd@128 с KV в RAM и пулом экспертов 2970 MB, то есть с тем же объёмом RAM.
  - Q_max@32 и Q_max@128 с тайловым индексатором.

Остановить при необходимости:
```
Get-CimInstance Win32_Process | ? { $_.CommandLine -match 'run_s2[cd]\.ps1|diag_bench|kld_s2' } | % { Stop-Process -Id $_.ProcessId -Force }; Get-Process llama-server -EA 0 | Stop-Process -Force
```

Посмотреть результаты:
```
Get-Content diag_s2c.jsonl, diag_s2d.jsonl | % { $j = $_ | ConvertFrom-Json; "{0,-28} gen={1} vram={2} err={3}" -f $j.arm, $j.gen_tps, $j.vram_mib, $j.error }
Get-Content kld_s2.jsonl
```

## 4. Честный прогноз против целей

| Цель | Сейчас | Реально с планом ниже | Что мешает |
| --- | ---: | ---: | --- |
| M MAX 128K → 35–38 | 17.7 (с профилем) | 20–24 | Short MAX = 25 мс на токен. На 128K остаются ~10–13 мс mnemo-kv на CPU и ~4 мс передач CPU↔GPU на 28 слоях. Нужны GPU sparse attention и меньше quest-вызовов |
| M SSD 128K → 19–20 | не мерили (11.1) | 15–17 | Short SSD = 20.8. Цель означает почти нулевую цену KV на 128K |
| Q RAM 128K → 12–13 | не мерили (10.5) | 12–13, вероятно | Индексатор на 128K: тайлы + top_k уже сделаны |
| Q MAX 128K → 26–28 | не мерили (4.0) | 20–25 | Индексатор, первые 4 слоя на CPU (VRAM), передачи CPU↔GPU в QSA-слоях |

## 5. План дальше (по шагам)

### Шаг A. Разобрать результаты s2c/s2d (после запуска из раздела 3)
1. Сравнить `diag_s2c` M_max@128 split0 и split7. Если без split быстрее и VRAM ниже, в планировщике отключить KV split при mnemo-kv на длинном контексте (`GpuPlanner.KvSplitAllowed` / `ResidentWith`). Это заодно убирает превышение 2048 MiB.
2. Qwen4, порядок графа (s2c_4). Проверить, что `gen_head` совпадает с s2b (`Q_max@32_s2b_dt8`): должен совпадать побитно. Прогнать сплит-профиль `GGML_SCHED_PROF=16;GGML_SCHED_PROF_ALL=1` и убедиться, что у QSA-слоя один CPU-сплит.
3. `-ngl 41` (s2c_5). Если VRAM ≤ 2560 и прирост заметный, откалибровать `LayerDenseMib`/`KvInRamDenseVramMib` для Qwen4 и дать MAX все 41 слой.
4. `-t 8` (s2c_6). Если быстрее, поднять `-t` у GPU-планов Qwen4.
5. KLD base128 (s2c_8). Gate: ≤ 1.10 × 0.119 и top1 ≈ 89%. При провале проверить split-K и vacc по отдельности: `MNEMO_KV_SPLITK=0`, затем `KLD_ENV=...`.
6. M_ssd (s2d 1–3). Выбрать правило для SSD-плана: держать KV в RAM, когда он меньше ~25–30% RAM-бюджета, и уменьшать пул экспертов на столько же.
7. Q_max@128 (s2d_5): цифра и профиль 128K, сколько теперь стоит индексатор.

### Шаг B. Ещё ускорить mnemo-kv (этап 2, по KLD-гейту)
Каждый вариант — `kld_s2.py <arm>`. Отдельный префилл 128K занимает около 12 минут.
1. Реже Quest: `LLAMA_MNEMO_KV_STEP_REUSE=8` (сейчас 4). Ожидаемо score −40%, select −40%.
2. Меньше страниц: `EXPAND_MAX 112/96`, `COV_TARGET 0.85` (заготовки `noexp128`, `cov85_128`, `p64_128` уже в `ARMS`).
3. Score всё ещё 3.5 мс на 128K и 14 вызовов на шаг. Идеи: проверять повторное использование по косинусу для каждой головы; считать бюджет scoring от покрытия; векторизовать `quest_softmax_probs_accum`.
4. K-скан в attention: векторизация по 8 ключам (hadd по блокам) даёт оценочно −40% K-части (5.4 → ~2–3 нс на ключ × q). V-часть сейчас около 4 нс при плотном V.
5. В бенче M_ram@32 часть не-mnemo медленнее на 3–5 мс, чем в старом билде. Это шум либо интерференция пула. Проверить чистым A/B на простаивающем ПК: подряд `DECODE_THREADS=1/8`, `MNEMO_KV_SPLITK=0/1`.

### Шаг C. Этап 3, GPU
1. MiniCPM5 MAX: KV split выключен на длинном контексте (см. A1). Q4_0 KV не помещается под 2048 MiB вместе с весами.
2. Qwen4 MAX: 41 слой на GPU (A3), порядок графа (A2), индексатор (тайлы и top_k).
3. Qwen4 LITE: VRAM 523 при потолке 384. Найти, что растёт с контекстом при `-ngl 0 -ub 256`: скорее всего op offload большого батча для MTP/QSA. Закрепить эти операции на CPU, как сделано для индексатора.
4. Большой пункт (опционально, несколько дней). GPU sparse attention для MAX:
   - Q-скоринг страниц на CPU как сейчас.
   - Пул выбранных страниц в VRAM, около 144 страниц × 28 слоёв × 16 KiB ≈ 64 MB.
   - Догрузка промахов set_rows, FA по собранным страницам на GPU.
   - Оценка: −5…−8 мс на токен у MiniCPM5 MAX 128K. Число передач CPU↔GPU на слой не уменьшится.

### Шаг D. Финал
1. Финальные прогоны всех 12 клеток таблицы README (M/Q × SSD/MAX × short/32K/128K) и 4 целей, плюс Q_ram@128, на простаивающем ПК.
   - MiniCPM5 128K можно восстанавливать из `D:\tmp\mb_cache\<план>` через `MB_CACHE`.
   - Qwen4 из кэша не восстанавливается: prompt cache не сохраняет состояние с MTP. Каждый прогон — полный префилл.
2. Версии: mnemonic v6.9.1 или v6.10.0, mnemo-kv v5.1.0 (UPDATES.md в обоих репозиториях). README: новые цифры, без раздела «New in».
3. Синхронизация и проверки:
   - `powershell -File sync_engine.ps1` (копии исходников + `engine\longctx_decode.patch`).
   - `step34_v690_2026-12-11\check_patch_series.ps1`: должно быть 0 проблем.
   - `build_lib_v5.bat`, `dotnet test` в `app\Tests`.
4. Релиз по процессу из раздела 1. Публиковать без лишних вопросов (так решил Gleb).

## 6. Инструменты

| Что | Как |
| --- | --- |
| Сборка всех движков | `experiments\step31_decode_speedup_2026-12-10\build_all_engines.bat` (incremental) |
| Сборка одного | `build_one.bat build-mnemo-noomp` |
| Бенч | `python diag_bench.py M_ram@32` (арм = `{M,Q}_{ssd,ram,max,lite,prompt,gen}@{short,32,128}`), планы `plans_v691.json` |
| Переменные бенча | `MB_PLANS`, `MB_OUT`, `MB_TAG`, `MB_ENV="K=V;..."`, `MB_ARGS="-flag=val;..."`, `MB_NOSPEC=1`, `MB_CACHE=D:\tmp\mb_cache` (скретч prompt cache для 128K, только MiniCPM5), `MB_EXE` |
| Качество | `python kld_s2.py base128[,noexp128,...]`, `KLD_ENV="LLAMA_MNEMO_KV_DECODE_THREADS=8"`. Эталоны: step29 `arm_b_dense_gpu.json` (128K) и `dense32` (32K, считается здесь) |
| Микробенч ядра | `attn_bench\build.bat <kernel.cpp> <out.exe> [/DAB_SPLITK]`, `attn_bench.exe <pages> <q_std> <reps>` |
| Проверка синтаксиса mnemo-kv | `attn_bench\syntax.bat` |
| Синхронизация патчей | `sync_engine.ps1`, затем `check_patch_series.ps1` |
| Планы app | `export_plans_v691.fsx` → `plans_v691.json`; после изменений планировщика экспортировать заново |

Длинные цепочки запускать через WMI (`Invoke-CimMethod Win32_Process Create`), иначе их убьёт перезапуск Claude/IDE.
