# mneme: смысл есть, но не в новом предсказателе. Что известно о выносе экспертов MoE на SSD и об AMD MEXT (декабрь 2026)

Проект не бессмысленный. Однако сама идея «предсказывать экспертов MoE и заранее подтягивать их с SSD» уже хорошо изучена: только за 2024–2026 годы вышли десятки работ. Незанятой остаётся узкая ниша: CPU без GPU, мало RAM, обычный NVMe, Windows, точная маршрутизация (модель считает то же, что и без выноса) и честные замеры. Литература подтверждает главный вывод аудита Шага 0: точность предсказателя почти ничего не даёт, а выигрыш даёт уменьшение числа байт, читаемых с диска на токен.

## TL;DR

- **Новизны в предсказании экспертов нет, в нише «CPU + мало RAM + NVMe» она есть.** Почти все системы (HOBBIT, ProMoE, Fate, MoE-CORE, Tideway, llama.cpp `--moe-cache-mib`) кэшируют экспертов в видеопамяти GPU, а запас держат в RAM. На чистом CPU с SSD работают единицы: MatMoE на Raspberry Pi 5, отчасти FlashMoE и SSD-LLaMA. Готового движка под Windows/CPU, где собраны неравномерный кэш, хорошее вытеснение и смешанная точность, я не нашёл.
- **AMD MEXT — реальный продукт, но решает другую задачу.** Это AMD MEXT Predictive Memory Software: AMD купила стартап MEXT 15 июня 2026 года и выпустила продукт в ноябре 2026-го. Работает только на Linux как модуль ядра. ИИ-движок предсказывает обращения к страницам памяти и заранее переносит их с NVMe в DRAM. По данным AMD, при половине DRAM сохраняется 99,7% производительности на смеси агентных нагрузок. Для MoE этот подход слабее специализированного: роутер сам почти точно сообщает, какие эксперты понадобятся.
- **Продолжать стоит, но как «MoE-знающий менеджер памяти + честный бенчмарк», а не как «лучший предсказатель».** Измеримый выигрыш по литературе дают вытеснение, близкое к оракулу Belady (в 2,1 раза меньше копирований, чем LRU), низкая точность для холодных экспертов (HOBBIT: до 3,2 раза быстрее при потере точности ≤1%) и выбор набора экспертов на весь запрос (KEEP: ≥99% качества при 50% экспертов). Предсказание на один слой вперёд даже при идеальной точности дало лишь 5%.

## Key Findings

1. **Аудит Шага 0 подтверждён независимыми работами.** Работа о вытеснении экспертов (arXiv 2611.15842, NeurIPS 2026 workshop) использует ту же модель, что и автор, OLMoE-1B-7B, и приходит к той же формуле: «мс/токен = вычисление + копирований на токен × время копирования».\[1\] Работа Kernel-Managed Tiering (arXiv 2608.12103) измерила, что предсказание роутером следующего слоя при recall 64,7% меняет медианное время на 0,3%, а идеальная подсказка на один слой вперёд — на 5,0%.\[2\]
2. **Вытеснение — главный «обучаемый» рычаг, но обучение закрывает лишь треть разрыва.** Если вытеснять эксперта, который понадобится позже всех (правило Belady), копирований становится в 2,1 раза меньше, чем у LRU: 4,6 против 9,6 на токен. Этому оракулу хватает знания следующих 16 токенов, чтобы получить 96% выигрыша. Правила на основе прошлых обращений и вероятностей роутера, включая обученные, получают лишь 27–33% выигрыша.\[1\]
3. **Обученное вытеснение на SSD работает умеренно.** FlashMoE (arXiv 2601.17063) с сетью на 113 КБ, которая подражает Belady, поднял скорость генерации на 22% на OLMoE и на 7% на Qwen3-30B-A3B относительно LRU.\[3\]
4. **Бесплатный «роутер следующего слоя» — сильная база, её трудно обойти.** Fate заявляет точность префетча 97,15% без обучения.\[4\] У ProMoE (arXiv 2410.22134v3) обученный предсказатель — двухслойный MLP примерно на 2 млн параметров на слой, обучаемый менее чем за 1–2 часа на одном GPU, — даёт в среднем 84,7%. У автора обученный MLP дал recall 68%, а бесплатный способ — 76,5%. Это согласуется с литературой.
5. **Равное деление кэша по слоям действительно неравномерно по попаданиям, но выигрыш от перераспределения зависит от политики.** MoE-CORE на DeepSeek-V4-Flash показал, что при одинаковом числе слотов разброс попаданий между слоями составляет 7,6–12,1 п.п.\[5\] А в работе 2608.12103 общий пул и равное деление при LRU разошлись не более чем на 2,7 п.п.\[2\]
6. **Самое большое сокращение байт дают способы, которые меняют вычисление (с небольшой потерей качества).** Это смешанная точность (HOBBIT, MatMoE, EdgeMoE) и выбор набора экспертов на запрос (KEEP). Маршрутизация с учётом кэша без дообучения на малом кэше даёт мало: у PSR при 25% экспертов на GPU ускорение всего в 1,25 раза.\[6\]

## Details

### 1. AMD MEXT — что это на самом деле

**Название и владелец (проверено по первоисточнику, страница AMD).** Продукт называется AMD MEXT Predictive Memory Software.\[7\] Его создал стартап MEXT, основанный в 2023 году Гэри Смердоном (Gary Smerdon).\[8\] AMD объявила о покупке 15 июня 2026 года, официальный запуск продукта — ноябрь 2026-го.\[9\]\[10\] Страница AMD: «AMD MEXT begins by offloading cold memory pages to flash. The AMD MEXT AI engine… continually predict[s] which pages in flash are likely to be requested by the application soon and transparently moves them back to DRAM».\[11\]

**Как устроено (по product brief и white paper AMD, их прочитал субагент).**
- Драйвер: «Low-overhead Linux kernel module». Он собирает телеметрию по процессам и страницам и передаёт её ИИ-движку.\[12\]\[13\]
- ИИ-движок — пользовательский процесс на одном ядре CPU, GPU не нужен. В white paper он описан так: «family of models… combining extremely lightweight heuristic predictors with more powerful neural-network models. For any given workload, it automatically adjusts to use the model or group of models that performs best». Движок предсказывает последовательности будущих обращений к страницам.\[13\]
- Всего требуется 2 ядра: одно под ИИ-движок, одно под демон.\[7\]
- Требования: только Linux (RHEL, Ubuntu, Debian и др.), отдельный NVMe, выключенный swap. Целевые нагрузки — те, которым нужно больше 64 ГБ DRAM.\[7\]
- **Не найдено:** размер страницы (4 КБ или huge pages), размер модели, горизонт предсказания в микросекундах. В white paper сказано лишь, что предсказание занимает «under a fraction of a second».\[13\] Сам продукт закрыт: Phoronix пишет, что драйвер не open-source.\[14\] Патент заявлен как «patent-pending», самой заявки субагент не нашёл.\[15\]

**Заявленные числа (тесты AMD, не независимые).**
- Конфигурация: 2× EPYC 9996, 1 ТиБ DRAM на сокет, MEXT v1.2.\[13\]
- Пять агентов параллельно (среднее геометрическое): при 50% DRAM сохраняется 99,7% производительности, при 25% DRAM — 85,3%.\[13\]
- Один «memory-hungry» агент: 89,7% при 50% DRAM и 88,4% при 25%.\[13\]
- Synopsys PrimeTime (product brief): ~87% при 50% DRAM. В прессе фигурируют 95% — видимо, более новый тест.\[12\]\[16\]
- До покупки, на FMS 2025: Memcached, Neo4j и Redis — 94–96% при 50% DRAM.\[8\]
- Внутреннее внедрение у AMD: 145 серверов и $4,9 млн экономии на DRAM. Это число из вторичных источников (TechPowerUp, BigGo).\[9\]\[17\]
- Метрика «производительность на доллар DRAM» в документах AMD не учитывает стоимость NVMe и лицензии.\[12\]\[13\]

**Что переносится на mneme.**
1. MEXT собирает ансамбль «от простой эвристики до трансформера» и для каждой нагрузки выбирает лучший вариант.\[12\]\[13\] Это признание того, что обученная модель не всегда побеждает эвристику.
2. Похожий вывод давно сделан в Kleio (HPDC 2019) для гибридной DRAM/NVM-памяти. Нейросеть (RNN) там применяют только к небольшому подмножеству страниц, которые эвристика размещает неправильно. Так Kleio закрывает в среднем 80% разрыва между эвристикой «по истории» и оракулом.\[18\]
3. У MoE-менеджера сигнал заметно лучше, чем у MEXT. Единица хранения — эксперт размером в мегабайты, а не страница в 4 КБ. Структура слоёв известна заранее. Роутер следующего слоя на текущем скрытом состоянии даёт почти готовый прогноз. Поэтому формула «MEXT для экспертов» сводится к тирингу на уровне экспертов, где роль «ИИ-движка» играет сам роутер. Обучение здесь нужно для вытеснения и распределения бюджета, а не для прогноза.

**Не проверено в этой сессии:** Google far memory/zswap, Meta TMO, TPP, HeMem, Leap, Pond, DAMON. MGLRU упоминается только в работе 2608.12103 — как стандартный механизм вытеснения в ядре.\[2\]

### 2. Работы и движки: что проверено и с какими числами

Пометки: **[целиком]** — прочитан полный текст или его большая часть; **[аннотация]** — аннотация или фрагменты; **[вторичный]** — обзор или пересказ; **[не проверено]** — первоисточник в этой сессии не открывался.

**Ближе всего к нише автора (SSD и/или CPU):**
- **FlashMoE, arXiv 2601.17063, 2026 [целиком].**
  - Эксперты хранятся на SSD, в DRAM свободен ~1 ГБ.\[3\] Стенд: Ryzen 9600X, RTX 5070 Ti, PCIe 5.0 SSD 7,4 ГБ/с. Модели: OLMoE-1B-7B и Qwen3-30B-A3B. Кэш по слоям (per-layer).\[3\]
  - Вытеснение: сеть прямого распространения на 113 КБ, обученная имитировать Belady по признакам давности и частоты. Обучение занимает ~2 часа.\[3\]
  - Результаты: попадания выше, чем у LRU, на 21% и выше, чем у LFU, на 51%; объём I/O меньше на 22% и 35% соответственно. Попадания выше, чем у ARC, на 28% и выше, чем у LeCaR, на 21%. Скорость генерации +22% (OLMoE) и +7% (Qwen3-30B).\[3\]
  - На одной из трасс Belady даёт 86% попаданий, LRU — 73%.\[3\]
  - Вычисление FFN занимает 158 мкс против ~3 мс на загрузку эксперта с SSD, то есть вычисление полностью прячется под загрузкой.\[3\]
- **Fewer Expert Transfers Without Changing Routing, arXiv 2611.15842 [целиком].** OLMoE, на GPU 32 из 64 экспертов в 8 из 16 слоёв, L40S.\[1\]
  - Скорость: все эксперты на GPU — 49,0 ток/с; LRU — 38,3 ток/с.\[1\]
  - Вытеснение «самый поздний следующий запрос» (Belady): 4,6 копирования на токен против 9,6 у LRU, это в пределах 3,5% от нижней границы.\[1\]
  - Знание 16 следующих токенов даёт 96% этого выигрыша; затухающие счётчики — 27%; обученный скорер с вероятностями роутера — 32–33%.\[1\]
  - Политики, которые фиксируют набор экспертов (Dwell, Static, обученный контроллер), ускоряют работу только ценой +0,067…0,350 нат к NLL.\[1\]
  - Дообучение роутера через GRPO под попадания в кэш не уменьшило копирования: 32 050 против 31 915.\[1\]
  - Код: github carbonforgeAI/moe-expert-eviction.\[1\]
- **Who Should Own the Expert Cache? arXiv 2608.12103 [целиком, первые разделы].** По сути это проверка подхода MEXT на MoE: можно ли отдать кэш экспертов страничному кэшу ОС.\[2\]
  - LRU за весь кэш хоста не уступает оракулу «статическая частота» при бюджете от 32 экспертов на слой. На триллионной модели LRU достигает ~70% от Belady.\[2\]
  - При смене домена статическая таблица падает до 21–45% попаданий, LRU держится на 70–71%.\[2\]
  - Общий пул и равное деление по слоям различаются не более чем на 2,7 п.п.\[2\]
  - Локальность у Qwen3-30B-A3B: эксперт повторяется с предыдущим токеном (W1) в 38–45% случаев, в пределах последних 64 токенов (W64) — в 95–96%. На очень малом кэше (8 слотов при top-8) LRU «трэшится», то есть постоянно вытесняет то, что сразу же понадобится, и LFU лучше.\[2\]
- **MatMoE, arXiv 2611.01704 [аннотация/фрагмент].** Raspberry Pi 5 (CPU + SSD), Qwen3-30B-A3B. В кэше все не-экспертные веса и 25% экспертов в 4 битах. Эксперт хранится как «матрёшка» из битовых плоскостей: чтобы перейти с 2 бит на 4, нужно дочитать только две плоскости. Результат 243,8–579,7 мс/токен против 493,1–661,2 мс у HOBBIT, то есть в 1,1–2,0 раза быстрее. HOBBIT здесь — симулятор, потому что код HOBBIT не опубликован.\[19\] Это единственная найденная работа, где режим «CPU + SSD + 25% экспертов» измерен прямо.
- **SSD-LLaMA, arXiv 2609.18110 [аннотация].** Трёхуровневая иерархия SSD → RAM → VRAM, упаковка экспертов на диске («expert pack»), сжатие холодных экспертов без потерь, PCIe 5.0 NVMe. Декодирование в 2,10–15,58 раза быстрее базовых систем; в одном из режимов 0,465 ток/с, это в 17,2 раза быстрее llama.cpp.\[20\] Нужен GPU.
- **ZipMoE, arXiv 2601.21198 [аннотация].** Сжатие без потерь плюс распаковка на многоядерном CPU вместо ожидания I/O. NVMe на 2 ГБ/с.\[21\]
- **Tideway, arXiv 2611.14848 [аннотация].** VRAM, RAM и SSD на потребительском ПК. Задержка от запроса до ответа лучше в 1,97 раза, скорость декодирования — в 1,61 раза. Код: Afterglow231/Tideway.\[22\]
- **EdgeMoE, arXiv 2308.14352 [аннотация + первоисточник, IEEE TMC].** Первый движок для устройств: эксперты на внешней памяти, битность подбирается под каждого эксперта (INT2…INT8), предзагрузка по статистике путей.\[23\]\[24\] По первоисточнику, 20% самых частых путей активации дают более 99% всех случаев активации для всех токенов. На SAMsum перевод всех экспертов в 2 бита стоит 5,82% потери; ≤2% — это результат смешанной битности при допуске EdgeMoE по умолчанию в 2%, а не чистого INT2.

**Префетч, кэш и точность (в основном GPU-кэш, запас в RAM):**
- **HOBBIT, arXiv 2411.01433 [фрагменты PDF].** Пропущенный неважный эксперт подменяется копией в INT4/INT2. Важность определяется весом гейта.\[25\]\[26\]
  - Ускорение декодирования в среднем в 3,21 раза (Mixtral-8x7B) и в 3,29 раза (Phi-MoE) против MoE-Offloading; в 2,30 и 3,92 раза против MoE-Infinity; максимум 9,93 раза на Jetson AGX Orin.\[27\]\[28\]
  - Потеря точности ≤1%.\[28\]
  - Отдельные вклады (HOBBIT v2): динамическая точность даёт 1,19–1,57 раза, префетч с Float16+Int4 — примерно 1,05 раза сверху на обеих моделях, Mixtral-8x7B и Phi-MoE.
  - Кэш учитывает LRU, LFU и отдельную политику для высокоточных копий («LHU»).\[28\]\[29\]
- **AdapMoE, arXiv 2408.10284, ICCAD 2024 [аннотация + вторичный].** Адаптивный гейтинг по чувствительности слоя: по вторичному источнику, на 25% меньше активируемых экспертов против top-2. Префетч на несколько слоёв вперёд. Распределение кэша по слоям — динамическим программированием. Код: PKU-SEC-Lab/AdapMoE.\[30\]\[31\]\[32\] Числа ускорения из первоисточника не извлекал.
- **Fate, arXiv 2502.12224 [введение целиком].** Вход гейта копируется на CPU и подаётся в гейт следующего слоя. Заявлено: точность префетча 97,15%, с кэшем «shallow-favoring» (больше места ранним слоям) — 99,08% попаданий. Декодирование в 4,1 раза быстрее загрузки по требованию и в 2,2 раза быстрее метода EAP. Модели — Qwen1.5-MoE и похожие с мелкими экспертами.\[4\] Метрика «точность» не равна recall@top-8 у автора, поэтому прямо сравнивать с 76,5% нельзя.
- **ProMoE, arXiv 2410.22134 [фрагменты].** Двухслойный MLP примерно на 2 млн параметров на каждый слой, предсказание на слой i+1 во время слоя i−1, средняя точность 84,7%, обучение менее чем за 1–2 часа на одном GPU. По аннотации v3 (сентябрь 2025): против открытых систем выноса prefill быстрее в среднем в 2,20 раза (до 3,21), декодирование — в 2,07 раза (до 5,02); против вручную подобранных кэшей декодирование быстрее в 1,34 раза (до 1,79). В ранней версии аннотации для декодирования фигурировало 2,84 раза.
- **MoE-CORE, arXiv 2610.01950 (Huawei) [целиком, первые разделы].** Неравномерный кэш по слоям по кривым попаданий (слоты переходят от «доноров» к «реципиентам»), начальное заполнение кэша по домену, вытеснение RHAC с учётом истории маршрутизации и оценок роутера, префетч через роутер следующего слоя. На DeepSeek-V4-Flash-W4A8 — до 1,75 раза против загрузки по требованию; на GLM-5.2 — 1,15 раза. Лучший результат — 21,5 мс/токен с MTP и приблизительной подменой экспертов. Железо — NPU.\[5\] Код открыт.\[5\]
- **Prefetch-Steered Routing, arXiv 2610.34721 [аннотация/фрагменты].** При 50% экспертов на GPU — 10,7 мс/токен против 24,7 мс у LRU с точной маршрутизацией.\[33\] При 25% — только в 1,25 раза быстрее. Обычный выбор с учётом кэша делает вывод модели зависимым от того, когда пришли данные; авторы исправляют это детерминированным «логическим кэшем».\[6\] Спекулятивное декодирование с блочным черновиком на Qwen3.6 дало ускорение в 2,1–2,9 раза.\[34\]
- **Specter (arXiv 2511.14102; текущая v3 называется так, а не MoE-SpeQ) [аннотация].** Квантованная модель-черновик заглядывает на несколько шагов вперёд. TPOT лучше в среднем в 1,50 раза, максимум в 1,88 раза.\[35\]
- **SP-MoE, arXiv 2510.10302 [аннотация].** Спекулятивный префетч экспертов, TPOT лучше в 1,07–3,5 раза.\[36\]
- **KEEP, arXiv 2611.36547 (Kleinegger, Alistarh) [аннотация].** После prefill для каждого слоя выбирается набор экспертов на весь ответ. Качество: ≥99% при отключении 50% экспертов и 90–97% при 75%. Модели от 35B до 749B, включая Qwen3.6-35B-A3B. До 3 раз быстрее FreeToken и llama.cpp. Код: IST-DASLab/keep-engine.\[37\]\[38\]
- **Not All Models Suit Expert Offloading, ICLR 2026, arXiv 2505.16056 (Liang et al., Fudan; v4 от 28 февраля 2026) [аннотация].** Общие (shared) эксперты и локальная балансировка нагрузки снижают повторяемость маршрутизации. По анализу 20 MoE-моделей, большинство из них балансирует эффективность и затраты кэша при размере примерно вдвое больше числа активных экспертов.

**llama.cpp.** В master принят PR #29887 (am17an, влит 7 октября 2026) [вторичные описания и страница PR].\[39\]
- Это LRU-кэш экспертов в **видеопамяти** для экспертов, лежащих в RAM. Работает для батчей до 32 токенов. Префетч из PR #28414 в него не включили.\[40\]\[41\]\[42\]
- Замеры: RTX 4090 — 40,7 ток/с (в 1,62 раза быстрее), 77% попаданий; RTX 5090 — в 2,20 раза быстрее, 89% попаданий. Рекомендуемый размер — ~10% объёма экспертов.\[40\]
- Независимое исследование на ноутбуке с 8 ГБ (AbhayXplor/moe-expert-cache-study): при покрытии 11% объёма экспертов у Qwen3.6-35B-A3B скорость падает на 64%. Авторы делают вывод, что кэш выгоден, только если вмещает примерно треть объёма экспертов.\[43\]
- Кэша «SSD → RAM» с предсказанием в llama.cpp нет: на CPU он полагается на mmap и страничный кэш ОС. Указанные в задании PR 25294, issue 20757 и `src/llama-moe-cache.cpp` **проверить не удалось**.

**Не проверено в этой сессии (только упомянуты в чужих списках литературы или не найдены):** InferSSD, Slipstream, Jakevin/moe-offload, Strata (известно лишь со слов README стороннего патча), MoE-Infinity, Pre-gated MoE, ExpertFlow, MoE-Lightning, Fiddler, PagedMoE, DeepInfer-Mac, Ostinato, S2-MoE, SlackTier, Engram, DALI, Mira, PDScope, FreeToken.

### 3. Рычаги, которые реально уменьшают простой

**(а) Распределение кэша по слоям.** Методы: DP в AdapMoE, перенос слотов по кривым попаданий в MoE-CORE, «больше места ранним слоям» в Fate, глобальный пул. Неравномерность реальна: у MoE-CORE разброс 7,6–12,1 п.п. между слоями.\[5\] Но при LRU общий пул и равное деление расходятся ≤2,7 п.п. (2608.12103).\[2\] У автора разница между per-layer и общим пулом огромная (62,8 против 47,4 мс), но получена на **оракуле** при 20% кэша. Нужно проверить, сохраняется ли она для LRU и LFU-decay.

**(б) Вытеснение.** Разрыв LRU до Belady — 1,3–2,1 раза по числу копирований. Обучение закрывает 27–33% этого разрыва (2611.15842), FlashMoE даёт +22% скорости.\[1\]\[3\] Подход Kleio подсказывает гибрид: эвристика плюс обучение только там, где эвристика ошибается.\[44\]

**(в) Предсказание.** Бесплатный роутер следующего слоя ≥ обученного MLP: у автора 76,5% против 68%. Отдача мала: 0,3% при recall 64,7%, 5% даже при идеальной подсказке на один слой (2608.12103).\[2\] Предсказание через скрытое состояние полезно скорее как источник признаков для вытеснения на 16 токенов вперёд, чем как префетч.

**(г) Меньше байт.**
- HOBBIT: смешанная точность, ≤1% потери на GSM8K и TruthfulQA; замена эксперта float16 на int4 ускоряет загрузку до 4 раз.
- MatMoE: битовые плоскости, переключение 2↔4 бита без лишних чтений.\[19\]
- EdgeMoE: перевод всех экспертов в 2 бита стоит 5,82% потери на SAMsum; смешанная битность укладывается в допуск 2%.
- Сжатие без потерь: SSD-LLaMA, ZipMoE.\[20\]
- Отсечение экспертов через REAP: Qwen3.6-35B-A3B с 25% экспертов теряет заметно — HumanEval 85,4% против 94,5% (карточка модели на HF, [вторичный]).\[45\]

**(д) Амортизация чтений.** Спекулятивное декодирование: PSR с блочным черновиком — в 2,1–2,9 раза, Specter — в 1,5 раза.\[34\]\[35\] Но это всё на GPU. На CPU проверка нескольких токенов не бесплатна, и чтобы оценить смысл, нужна трасса.

**(е) Маршрутизация с учётом кэша.** На малом кэше выигрыш скромный: PSR при 25% — 1,25 раза.\[6\] Проблема воспроизводимости вывода реальна. По README стороннего патча, в Strata опция STRATA_ROUTE_PRIOR выключена по умолчанию из-за повторов в длинных сессиях [вторичный].\[46\] Дообучение роутера под кэш в 2611.15842 копирований не уменьшило.\[1\]

**(ж) Ввод-вывод.** Замер CrystalDiskMark под Windows для Samsung 970 EVO Plus 1 ТБ (ssd-tester.com): последовательное чтение блоками 1 МиБ — 2 959 МБ/с при глубине очереди 1 (QD1) и 3 571 МБ/с при QD8.\[47\] *Расчёт:* эксперт 3,5 МиБ = 3,67 МБ → 1,24 мс при QD1 и 1,03 мс при QD8. Принятые автором 1,30 мс реалистичны, а за счёт параллельной очереди можно выиграть ~17%. Замеров именно IoRing или FILE_FLAG_NO_BUFFERING на Windows не нашёл.

**(з) Набор экспертов на запрос.** KEEP — ≥99% качества при 50% экспертов.\[38\] MoE-CORE делает начальное заполнение по домену. Но статический набор не переносится между доменами: пересечение Jaccard 0,066–0,454 у Qwen3-30B (2608.12103).\[2\]

### 4. Модели для режима «CPU + мало RAM + NVMe»

| Модель | Слоёв | Экспертов/слой, top-k | Общие (shared) | Эксперт в Q4 (оценка) | Объём экспертов | Комментарий |
|---|---|---|---|---|---|---|
| OLMoE-1B-7B | 16 | 64, top-8 | нет | 3,5 МиБ (данные автора) | ~3,5 ГиБ | Стенд для экспериментов, не цель: помещается в RAM |
| Qwen3-30B-A3B | 48 | 128, top-8 | нет | ~2,9 МБ (расчёт: 17,6 ГБ / 6 144) | 17,6 ГБ (по 2608.12103) | W1 38–45%, W64 95–96%; LRU 75% попаданий при 32 экспертах на слой\[2\] |
| Qwen3.6-35B-A3B | 40 | 256, top-8 | 1 | ~1,9 МБ (расчёт: 19,57 ГБ / 10 240) | 19,57 ГБ в GGUF [вторичный] | Главный кандидат для 16–32 ГБ RAM\[48\] |
| Gemma 4 26B A4B | 30 | 128, top-8 | 1 + плотный FFN | ~3,0–3,3 МБ (расчёт: 3×704×2816 параметров) | файл Q4_0 ~15,6 ГБ [вторичный] | Всегда активная часть больше, чем у Qwen\[49\]\[50\]\[51\] |
| gpt-oss-20b | н/п | 32, top-4 | нет | н/п | н/п | Крупные эксперты (ширина 2880)\[52\] |
| DeepSeek-V4-Flash | 43 | 256, top-6 | 1 | н/п | 284B всего / 13B активных | Только SSD, при 16 ГБ RAM — медленно\[53\] |
| Qwen3.8-Flash-Next | 48 | 512, top-10 | 1 | н/п | 125B / 6B | Только SSD\[53\] |

*Расчёт для Qwen3.6-35B-A3B при 25% экспертов в RAM.* На токен нужно 40 × 8 = 320 обращений к экспертам. Если попаданий 75% (как у LRU для Qwen3-30B при 25%), с диска читается 80 экспертов × 1,9 МБ ≈ 152 МБ. При 3 ГБ/с это ≈ 51 мс чтения на токен, то есть потолок около 20 ток/с, если всё чтение спрятано под вычислением. При 50% промахов, как у автора на OLMoE, — ≈ 101 мс, около 10 ток/с. Экономия RAM: ~15 ГБ из ~21 ГБ. Вывод: для Ryzen 5 5600 с 16 ГБ это осмысленный режим. На машине автора с 80 ГБ все модели этого класса и так помещаются в RAM.

### 5. Честная оценка

**Что уже сделано готовыми движками:** GPU-кэш экспертов (llama.cpp, HOBBIT, ProMoE, Fate, MoE-CORE), трёхуровневые иерархии с GPU (SSD-LLaMA, Tideway), набор экспертов на запрос (KEEP).

**Чего не нашёл:**
1. Движка для CPU без GPU под Windows, где вместе собраны неравномерный кэш, вытеснение, близкое к Belady, и смешанная точность холодных экспертов.
2. Честных замеров «холодный старт против прямого чтения» на обычном ПК при ограниченной RAM в сравнении с базовым llama.cpp + mmap. Работа 2608.12103 показывает, что страничный кэш ОС — сильный соперник: на Linux при достаточной ёмкости он работает на уровне оракульной статической таблицы.\[2\]
3. Менеджера «в духе MEXT», где роутер служит предсказателем, а обучение отвечает за бюджет и вытеснение.

**Где обучение даёт измеримый выигрыш:**
- Вытеснение: 27–33% разрыва до Belady, +7…22% скорости.\[1\]\[3\]
- Выбор точности по важности: HOBBIT, в 1,2–1,6 раза от этого компонента.
- Выбор набора на запрос: KEEP, калиброванный предсказатель.\[38\]

**Где не даёт:**
- Префетч на один слой: потолок 5%.\[2\]
- Дообучение роутера под кэш: 0%.\[1\]
- Контроллеры, которые «держат набор»: теряют качество.\[1\]

## Recommendations

**Решение: продолжать.** Форма: открытый движок или патч плюс воспроизводимый бенчмарк «CPU + NVMe + ограниченная RAM», плюс короткая статья для workshop. Сначала убедиться, что проект обгоняет llama.cpp с mmap. Конфигурации ниже упорядочены от дешёвых к дорогим.

1. **Базовая линия: llama.cpp + mmap при искусственно ограниченной RAM.** Модель — Qwen3.6-35B-A3B Q4, RAM ограничить, например, ВМ на 16 ГБ. *Ожидание:* неизвестно, это и есть главный пробел. *Эксперимент:* один вечер на ПК автора. Если ОС уже даёт около 10 ток/с, планку для mneme задаёт она.
2. **Точная маршрутизация + общий пул + вытеснение, близкое к Belady.** Сеть на ~100 КБ в духе FlashMoE на признаках давности, частоты и прогноза роутера на 1–3 слоя вперёд. *Ожидание (расчёт по 2611.15842):* закрыть ~30% разрыва LFU-decay → Belady у автора: (77,4 − 62,8) × 0,3 ≈ 4–5 мс, то есть ~72 мс без префетча. *Эксперимент:* обучение на имеющихся трассах OLMoE за пару часов на CPU или Colab, прогон в симуляторе. Отдельно проверить общий пул против per-layer при LRU и LFU-decay.
3. **Смешанная точность холодных промахов (HOBBIT/MatMoE).** *Расчёт:* если половину промахов (с малым весом гейта) читать в Q2 (~0,58 от байт Q4_K), объём на токен составит 0,5 + 0,5 × 0,58 = 0,79 → ~61 мс вместо 77 мс. *Эксперимент:* в Colab имитировать квантование OLMoE с подменой экспертов с малым весом на 2-битные копии, затем ΔPPL и симуляция байт. По литературе потеря ≤1%.
4. **Набор экспертов на запрос (KEEP) как необязательный режим с потерей качества.** *Ожидание:* при 75% отключённых экспертов набор целиком помещается в 25% RAM, и простой при декодировании близок к нулю. Качество — 90–97% от исходного, для OLMoE не проверено. *Эксперимент:* на трассах посчитать, какая доля выборов при декодировании покрывается топ-25% экспертов из prefill, затем PPL с маской роутера в Colab.
5. **Амортизация: два и более токенов за проход.** *Расчёт:* при повторе 40% экспертов между соседними токенами объединение для двух токенов — 12,8 эксперта на слой вместо 16, то есть −20% чтений на токен при принятом черновике. *Эксперимент:* только по трассам, обучение не нужно. Делать, только если 2–4 не дадут <40 мс.

Ввод-вывод: читать с глубиной очереди 4–8 через overlapped I/O с небуферизованными чтениями; по CDM это даёт ~17%. Упаковать экспертов слоя подряд, как «expert pack» в SSD-LLaMA. Время вычисления 32 мс/токен — допущение; его нужно **измерить** на CPU автора.

## Caveats

- Почти все числа об ускорении получены на GPU-кэше с запасом в RAM, где одно копирование занимает ~0,5 мс.\[1\] Для SSD при ~1–1,3 мс на эксперта соотношения сдвигаются в пользу сокращения байт, а не префетча.
- Числа AMD MEXT — внутренние тесты AMD на серверах EPYC. Независимых замеров нет, код закрыт.\[14\]\[54\] Размер страницы, размер модели и горизонт предсказания не опубликованы.
- Многие работы 2026 года — свежие препринты без рецензии. Числа Fate (97%) и ProMoE (2,07 раза для декодирования в v3 против 2,84 раза в ранней версии) сравнивать с метриками автора напрямую нельзя.
- Данные о моделях взяты частично из вторичных источников (размеры GGUF, Gemma 4); расчёты автора отчёта помечены как расчёт.
- Не проверены первоисточники InferSSD, Slipstream, Strata, MoE-Infinity, Pre-gated MoE, ExpertFlow, MoE-Lightning, Fiddler, PagedMoE, DeepInfer-Mac, Ostinato, S2-MoE, SlackTier, а также указанные PR и issue llama.cpp. Для системного тиринга (TMO, TPP, HeMem, Leap, Pond, DAMON) выводы в этом отчёте не делались.
- Список источников с прямыми ссылками прикладывается отдельным шагом; arXiv-номера указаны в тексте, по ним все работы находятся однозначно.

## Источники

1. [Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading](https://arxiv.org/pdf/2611.15842)
2. <https://arxiv.org/pdf/2608.12103>
3. [FlashMoE: Reducing SSD I/O Bottlenecks via ML-Based Cache Replacement for Mixture-of-Experts Inference on Edge Devices](https://arxiv.org/pdf/2601.17063v1)
4. [Accurate Expert Predictions in MoE Inference via Cross-Layer Gate](https://arxiv.org/html/2502.12224v1)
5. [MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference](https://arxiv.org/pdf/2610.01950)
6. [Prefetch-Steered Routing: Deterministic Cache-Aware Expert Selection for Offloaded Mixture-of-Experts Decoding](https://arxiv.org/pdf/2610.34721)
7. [AMD MEXT Predictive Memory Software](https://www.mext.ai/technology)
8. <https://files.futurememorystorage.com/proceedings/2025/20250806_BMKT-202-1_Smerdon_v2.pdf>
9. [AMD Launches MEXT Predictive Memory Software, Cutting DRAM Requirements by Up to 75% — BigGo Finance](https://finance.biggo.com/news/f9e406ab-2eff-4853-a940-8455b2b9cb6f)
10. [AMD Shatters the AI Memory Bottleneck with Predictive MEXT Technology](https://tgdaily.com/technology/amd-shatters-the-ai-memory-bottleneck-with-predictive-mext-technology/)
11. [AMD MEXT Predictive Memory Software](https://www.amd.com/en/products/software/mext.html)
12. <https://www.amd.com/content/dam/amd/en/documents/mext-docs/amd-mext-product-brief.pdf>
13. <https://www.amd.com/content/dam/amd/en/documents/epyc-business-docs/white-papers/amd-mext-white-paper-agentic-ai-in-6th-gen-amd-epyc.pdf>
14. [AMD Talks Up Their MEXT Software Amid RAM Crisis - Linux Support But Not Open-Source - Phoronix](https://www.phoronix.com/news/AMD-MEXT)
15. [MEXT Introduces AI-Driven Memory Optimization to Help Curb Rising Infrastructure Costs](https://www.texastechnologydigest.com/article/904310586-mext-introduces-ai-driven-memory-optimization-to-help-curb-rising-infrastructure-costs)
16. [Affordable memory, delivered: AMD's MEXT software promises half the DRAM on Venice servers, while new power controls fit more of them in every rack](https://itwire.com/business-it-news/data/affordable-memory-delivered-amds-mext-software-promises-half-the-dram-on-venice-servers-while-new-power-controls-fit-more-of-them-in-every-rack)
17. [AMD Zen 6 Technical Deep Dive - AMD MEXT](https://www.techpowerup.com/review/amd-zen-6-technical-deep-dive/12.html)
18. [ADDING MACHINE INTELLIGENCE TO HYBRID MEMORY MANAGEMENT A Dissertation](https://repository.gatech.edu/server/api/core/bitstreams/36fdc88a-4438-4f3a-acf1-9d54a485b0cb/content)
19. [MatMoE: Matryoshka Mixture-of-Experts with Dynamic Mixed-Precision Quantization for Efficient Inference](https://arxiv.org/pdf/2611.01704)
20. [SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC](https://arxiv.org/html/2609.18110v1)
21. [ZipMoE: Efficient On-Device MoE Serving via Lossless Compression and Cache-Affinity Scheduling](https://arxiv.org/html/2601.21198)
22. [Tideway: Phase-Aware Tiered Memory Management for MoE Inference on Consumer Devices (arXiv:2611.14848)](https://paperswithcode.co/paper/2611.14848)
23. [Paper page - EdgeMoE: Fast On-Device Inference of MoE-based Large Language Models](https://huggingface.co/papers/2308.14352)
24. [EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices](https://www.alphaxiv.org/abs/2308.14352)
25. [HOBBIT: Ein gemischtpräzises Expertenausslagerungssystem für schnelle MoE-Inferenz](https://www.alphaxiv.org/de/abs/2411.01433)
26. [Mixed-Precision Quantization for Language Models: Techniques and Prospects](https://arxiv.org/pdf/2510.16805)
27. [HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](https://www.alphaxiv.org/overview/2411.01433v1)
28. [\[width=0.05\]figures/hobbit2-1.png HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference](https://arxiv.org/pdf/2411.01433)
29. [A Survey on Inference Optimization Techniques for Mixture of Experts Models](https://arxiv.org/pdf/2412.14219)
30. [\[2408.10284\] AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference](https://arxiv.org/abs/2408.10284)
31. [AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference](https://www.alphaxiv.org/abs/2408.10284)
32. [Papers with Code - AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference](https://paperswithcode.com/paper/adapmoe-adaptive-sensitivity-based-expert)
33. [Prefetch-Steered Routing: Deterministic Cache-Aware Expert Selectionfor Offloaded Mixture-of-Experts Decoding](https://arxiv.org/html/2610.34721)
34. [Prefetch-gesteuertes Routing: deterministische, cachebewusste Expertenauswahl für das Decoding ausgelagerter Mixture-of-Experts-Modelle](https://www.alphaxiv.org/de/abs/2610.34721)
35. [Specter: Fast MoE Inference via Quantization-Enabled Multi-Step Speculative Offloading](https://arxiv.org/abs/2511.14102)
36. [SP-MoE: Speculative Decoding and Prefetching for Accelerating MoE-based Model Inference](https://arxiv.org/abs/2510.10302)
37. [\[2611.36547\] KEEP: Dynamic Expert Sparsification for Mixture-of-Experts Models](https://arxiv.org/abs/2611.36547)
38. [KEEP: Dynamic Expert Sparsification for Mixture-of-Experts Models (arXiv:2611.36547)](https://paperswithcode.co/paper/2611.36547)
39. [llama.cpp MoE Cache Explained (2026): 2.2x on an RTX 5090](https://openclawdc.com/blog/llama-cpp-moe-cache-explained/)
40. [llama : add a GPU cache for MoE experts kept in host memory by am17an · Pull Request #29887 · ggml-org/llama.cpp · GitHub](https://github.com/ggml-org/llama.cpp/pull/29887)
41. [llama.cpp MoE cache (--moe-cache-mib): 94 GB on a 24 GB GPU](https://cloudmash.blog/posts/moe-expert-offload-lru-cache-consumer-gpu/)
42. [llama.cpp merges GPU caching for MoE experts in RAM](https://magica.com/news/llama-cpp-gpu-cache-host-memory-moe-experts)
43. [GitHub - AbhayXplor/moe-expert-cache-study: Controlled study of llama.cpp MoE expert-weight caching on an 8 GB laptop: -64% on a 256-expert 35B, +216% on a pruned variant, with the break-even rule that predicts which. · GitHub](https://github.com/AbhayXplor/moe-expert-cache-study)
44. [Kleio: A Hybrid Memory Page Scheduler with Machine Intelligence](https://www.blagodurov.net/files/hpdc002-doudaliA.pdf)
45. [IAmTheRealGumbo/Qwen3.6-35B-A3B-REAP-64-experts · Hugging Face](https://huggingface.co/IAmTheRealGumbo/Qwen3.6-35B-A3B-REAP-64-experts)
46. [GitHub - CJohnsonOwns/deepseek-fast-routing: Cache-aware expert routing for Strata's DeepSeek V4.1 Flash engine: fewer SSD waits, faster writing on 12-16 GB GPUs. Opt-in patch + Windows build. · GitHub](https://github.com/CJohnsonOwns/deepseek-fast-routing)
47. [TEST: Samsung 970 EVO Plus 1TB M.2 SSD](https://ssd-tester.com/samsung_970_evo_plus_1tb.html)
48. [Best Way to Run Qwen 3.6 35B MoE Locally: VRAM, Speed, Setup](https://insiderllm.com/guides/best-way-run-qwen-3-6-35b-moe-locally/)
49. [Aman's AI Journal • Primers • Gemma 4](https://aman.ai/primers/gemma-4/)
50. [Google's Gemma 4 launches in four sizes (E2B–A4B), publishing Gemini 3–derived reasoning under Apache 2.0](https://lilting.ch/en/articles/google-gemma-4-open-model-family)
51. [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
52. [An Empirical Study of Parameter-Efficient Fine-Tuning for Mixture-of-Experts LLMs](https://arxiv.org/pdf/2610.26370)
53. [Beyond Expert Rankings: Contrast Calibration for Mixed-Precision MoE Quantization](https://arxiv.org/pdf/2610.20353)
54. [AMD Uses Flash Storage to Cut DRAM Costs](https://wisevoter.com/world/us/2026/11/25/amd-mext-flash-storage-dram-costs)
