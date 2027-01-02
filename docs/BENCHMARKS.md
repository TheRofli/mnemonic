# Benchmarks

Every number in the [README](../README.md) and where it comes from. All runs on one PC: AMD Ryzen 7 5800XT (8 cores),
80 GB DDR4-3200, Samsung 970 EVO Plus NVMe, NVIDIA RTX 4070 SUPER 12 GB (Vulkan), Windows 11. Tokens per second.

## v9.8.1: the first minutes after a start

The same PC, 2 January 2027. **Qwen4's lookup table.** A part of every token is looked up in an 11.5 GB table that stays on the SSD: 16 rows a token,
about 100,000 reads of 4 KB for a document of 6K tokens. Three different documents, each read twice, `Q3_K`, OVERLOAD, 16K, tokens per second
of the prompt. *From the SSD*: the table dropped from Windows' file cache before the start. *Read before*: as the app does it now after every start
(6 s on this drive).

| Document | From the SSD | Read before | The same document again |
|---|---:|---:|---:|
| 6,030 tokens | 1,327 | 2,766 | 3,164–3,268 |
| 6,033 tokens | 1,883 | 3,042 | 3,066–3,187 |
| 6,885 tokens | 1,952 | 3,056 | 3,243–3,302 |

**The driver's shader cache.** The NVIDIA driver keeps what it compiles in one cache for every OpenGL and Vulkan program, and stores nothing more when
that is full (1 GB here). v9.8.1 gives a model that compiles at every start a folder of its own. Muse Glimmer 1.5 30B at `IQ3_XXS`, seconds after the start of the engine:

| | Shared cache, full, every start | Own folder, first start | Own folder, next starts |
|---|---:|---:|---:|
| Loaded | 15.2 | 6.2 | 6.4 |
| First prompt, 126 tokens | 21.8 | 47.3 | 0.3 |
| First chat reply, 128 tokens | 18.0 | 43.7 | 3.7 |

**Muse Glimmer 1.5 30B, [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) `IQ3_XXS`** (12.6 GB), the client of the README
numbers, OVERLOAD, Exact, 16K, two starts unless it says otherwise:

| Plan | Forecast | Generation, median (range, replies) | Prompt, median (runs) | After the prompt |
|---|---:|---:|---:|---:|
| All in VRAM, no drafter | 42 | 40.0 (38.8–43.3, 16) | 1,337 (4) | 127.9 |
| 51 of 52 layers in VRAM (10.7 GB free), no drafter, one start | 33 | 33.1 (32.0–35.6, 8) | 934 (2) | 91.1 |
| 35 of 52 layers and its DFlash drafter in VRAM, two replies | 20 | 5.0 and 7.3 | - | - |

At `UD-Q4_K_XL` the same model gives 8.9 (below): 15.7 GB do not fit, and there the drafter pays, because at 4.8 bits the layers on the CPU wait for the
RAM and check several drafted tokens at the cost of one. At 2.9 bits they wait for the cores.

## v9.8.0: forecasts before the download

The Hub's forecast for a new chat, made from the file's header on the Hub, and what the same file then gave on this PC: the client of the
README numbers below, OVERLOAD, Exact, 16K context, tokens per second, 2 January 2027, two starts of the engine each.

| Model | File | Forecast | Generation, median (range, replies) | Prompt, median (runs) | After the prompt | How it runs |
|---|---|---:|---:|---:|---:|---|
| Qwen3-Coder-30B-A3B | `UD-Q3_K_XL` 13.8 GB | 132 | 140.4 (117.5–149.6, 16) | 4,846 (4) | 117.0 | expert cache |
| LFM2.5-24B-A2B | `UD-Q4_K_XL` 14.9 GB | 130 | 114.5 (105.1–126.7, 16) | 4,612 (4) | 110.0 | expert cache |
| Gemma 4 E4B | `UD-Q4_K_XL` 5.1 GB | 230 | 202.1 (164.6–239.9, 16) | 8,855 (4) | 191.7 | all in VRAM, its assistant drafts 3 tokens |
| Inkling-2-Mini | `UD-Q3_K_XL` 13.6 GB | 51 | 49.1 (44.7–51.5, 16) | 1,092 (4) | 42.9 | expert cache, 48 passes of 24 layers |
| Nemotron 3.5 Lightning 30B-A3B | `UD-Q4_K_XL` 25.5 GB | 67, v9.8.2: 50 | 51.0 (47.8–54.9, 16) | 2,863 (4) | 42.8 | expert cache, 32% of the experts in it |
| Ornith 1.5 122B | `UD-Q2_K_XL` 44.5 GB | 36 | 29.4 (27.6–30.8, 16) | 1,641 (4) | 28.8 | expert cache, 12% of the experts in it |

- **Inkling 2.** Its experts are stored as NVFP4 and 12 of its 24 layers run three times. The expert cache of engine 1.0.6 did not take them: 11.0 tok/s.
  Engine 1.0.7 runs them from the cache; llama.cpp's own `-fit` split on the same engine gives 32.9 and 771 on the prompt. Its DSpark drafter does not
  pay on 12 GB (47.4 with 3 tokens, 47.3 with up to 6), because its memory leaves the cache.
- **Ornith's own draft block** does not pay on 12 GB: 25.9 tok/s with one drafted token, 29.4 without (one start, 8 replies). Its experts are `Q8_0`.
  llama.cpp's own split gave 13.1 in the app's tuning, where the planner's plan gave 26.5.
- **NemoChonk's separate draft head** (`mtp-...-Q8_0.gguf`, 3.5 GB) does not pay either: 75% of its tokens are accepted, but a step takes longer
  than it saves, 37.0 tok/s instead of 59.7.
- **Tuning** these models in the app found no faster plan than the planner's.

## v9.6.0: models the app had never seen

The same PC and client as the README numbers below, on 2 January 2027: models the planner had no rules for, downloaded from
[unsloth](https://huggingface.co/unsloth) and [NVIDIA](https://huggingface.co/nvidia) and started by the app as they are. OVERLOAD, Exact,
16K context, tokens per second. *v9.5.5, short test*: what the previous version gave them, two texts of 2,000 tokens with 160 tokens of
answer each. *llama.cpp `-fit`*: the same engine with llama.cpp's own placement and no draft model, one round.

| Model | File | v9.5.5, short test | llama.cpp `-fit`, generation / prompt | v9.6.0, generation, median (range, replies) | Prompt, median (runs) | After the prompt | How it runs |
|---|---|---:|---:|---:|---:|---:|---|
| Gemma 4 12B | `UD-Q4_K_XL` 7.4 GB | 3.9 | 56.5 / 2,241 | 115.4 (83.9–134.4, 16) | 2,543 (4) | 104.6 | all in VRAM, its assistant drafts 3 tokens |
| Gemma 4 26B-A4B | `UD-Q3_K_XL` 12.9 GB | crashed | 59.8 / 2,259 | 129.1 (119.8–143.8, 16) | 3,860 (4) | 120.5 | expert cache, its assistant drafts 2 |
| Qwen3.6-35B-A3B | `UD-Q3_K_XL` 17.2 GB | 91.1 | 55.8 / 1,621 | 128.5 (124.6–136.2, 16) | 3,637 (4) | 125.9 | expert cache, its own draft block, 1 token |
| Nemotron 3.5 Bolt 74B-A9B | `24GB` 22.0 GB | crashed | 29.4 / 762 | 46.9 (43.8–48.8, 16) | 1,412 (4) | 45.2 | expert cache |
| Qwen3.8-27B | `UD-Q3_K_XL` 13.1 GB | 1.9 | 7.6 / 538 | 8.4 (7.0–8.6, 8) | 443 (2) | 7.4 | 49 of 65 layers in VRAM |
| Muse-Glimmer 1.5 30B | `UD-Q4_K_XL` 15.7 GB | 2.8 | 5.0 / 358 | 8.9 (7.3–11.8, 16) | 252 (4) | 13.5 | 24 of 52 layers in VRAM, its DFlash drafter |

- The two models that are larger than the card read their last layers in RAM: Qwen3.8 has 49 of its 65 layers in VRAM, Muse 24 of 52 and its drafter.
  A reply that repeats much of its prompt, a summary or a list of quotes, comes faster: Muse 13.5 tok/s after the documents.
- **Draft models do not change the answer**: every drafted token is checked by the model. How many to draft was measured, tok/s:
  Gemma 4 12B 52 without, 79 / 99 / 103 / 59 with 1 / 2 / 3 / 4 tokens; Gemma 4 26B-A4B 85 without, 107 / 117 / 105 with 1 / 2 / 3;
  Qwen3.6-35B-A3B 91 without, 126 / 124 / 116 with 1 / 2 / 3.
- **A gate on the drafts.** Where the CPU computes a part of the layers, a draft ends at the first token its drafter gives less than 50%. Muse, chat
  replies: 5.7 tok/s without the gate, 7.1 at 30%, 8.9 at 50%, 8.8 at 70%. With every layer on the card it gains nothing (Qwen4 132 -> 122).
- **The expert cache and Gemma 4.** Its experts carry a scale of their own. With the cache and without it the KL divergence is 0.000000 over
  4,096 tokens (largest 0.000068).
- **Qwen4's prompt.** Its draft block read the prompt in steps of 64 tokens; with 512 a prompt of 11,000 tokens goes from 1,368 to 3,013 tok/s.

## v9.5.0: the README numbers

RTX 4070 SUPER 12 GB, Ryzen 7 5800XT, 80 GB DDR4-3200, Samsung 970 EVO Plus, Windows 11; mnemonic v9.5.0 (engine
1.0.5), the app's own plan for each model without a VRAM limit: OVERLOAD, Exact, 16K context. One client for every model
and engine, over the OpenAI chat API with streaming, temperature 0, no prompt reuse, on 23 December 2026 on an idle PC:

- **Generation**: 8 different chat prompts, 256 new tokens each, per round; tokens after the first over the time from
  the first to the last token. Median over all rounds (two, three for the Qwen4 files: 16 or 24 replies).
- **Prompt**: two different documents of about 32,000 characters (5,837 to 6,569 tokens, by model) with a question,
  128 new tokens; prompt tokens over the time to the first token. Median of 4 (6).

Qwen4 thinks before it answers; its reasoning tokens count as generated tokens.

| Model | File | Generation, median (range, replies) | Prompt, median (runs) | Generation after the prompt |
|---|---|---:|---:|---:|
| LFM2-8B-A1B | `Q4_K_M` 5.0 GB | 325.6 (286.8–328.8, 16) | 14,587 (4) | 301.6 |
| mneme-1 Preview | `Q4_K` 8.6 GB | 191.2 (180.2–200.5, 16) | 7,172 (4) | 176.3 |
| gpt-oss-20b | `MXFP4` 12.1 GB | 129.5 (125.1–135.3, 16) | 4,295 (4) | 128.8 |
| Qwen3-30B-A3B-Instruct-2507 | `UD-Q4_K_XL` 17.7 GB | 108.7 (93.3–126.7, 16) | 4,464 (4) | 93.3 |
| GLM-4.7-Flash | `UD-Q4_K_XL` 17.5 GB | 72.3 (48.5–74.7, 16) | 2,210 (4) | 65.0 |
| granite-4.0-h-small | `UD-Q4_K_XL` 18.8 GB | 30.9 (28.9–34.3, 16) | 1,842 (4) | 28.6 |
| Qwen4-35B-A3B | `Q3_K` 28.0 GB | 131.9 (103.5–150.6, 24) | 2,859 (6) | 139.3 |
| Qwen4-35B-A3B | `UD-Q3_K_XL` 30.9 GB | 108.6 (96.8–138.1, 24) | 2,770 (6) | 122.1 |
| Qwen4-35B-A3B | `UD-Q4_K_XL` 36.2 GB | 95.1 (80.0–114.9, 24) | 2,494 (6) | 99.4 |
| NemoChonk-Nano-95B-A7B Preview | `UD-Q2_K_XL` 38.3 GB | 60.2 (55.1–62.3, 24) | 1,793 (6) | 60.8 |
| NemoChonk-Nano-95B-A7B Preview | `UD-Q4_K_XL` 53.4 GB | 42.5 (40.8–44.9, 16) | 1,568 (4) | 44.3 |

Sizes are bytes on disk in GB (10^9), every part of the file; the Qwen4 files hold an 11.5 GB per-layer embedding table
in their second part. In the first round the Qwen4 `Q3_K` file read its two
documents at 1,735 and 1,829 tok/s, in the other two at 2,851 to 2,914: the first time the table's rows came from the SSD (see v9.8.1).

NemoChonk `UD-Q2_K_XL` was measured on 2 January 2027 with v9.6.0 on the idle PC, three rounds: 60.2, 60.6 and 60.1 tok/s. The engine of
v9.5.5 in the same hour gave 60.1, 59.9 and 60.2. With other work on the PC it is
slower: 53.2 to 54.0 in three starts an hour earlier, 59.5 and 50.9 on 23 December.

**Under a VRAM limit.** The same client, v9.5.2's plans with OVERLOAD's VRAM slider set lower, one round each in the same
daytime hours, so these are rough:

| Model | File | VRAM limit | Generation, median (range, replies) | Prompt, median (runs) |
|---|---|---:|---:|---:|
| NemoChonk-Nano-95B-A7B Preview | `UD-Q4_K_XL` | 6 GB | 18.6 (17.7–19.2, 8) | 576 (2) |
| Qwen4-35B-A3B | `UD-Q4_K_XL` | 6 GB | 49.4 (26.0–56.1, 8) | 1,371 (2) |
| Qwen4-35B-A3B | `UD-Q4_K_XL` | 5 GB | 42.0 (41.1–44.5, 8) | 1,878 (2) |
| Qwen4-35B-A3B | `UD-Q4_K_XL` | 4.5 GB | 38.3 (37.4–40.7, 8) | 1,518 (2) |
| Qwen4-35B-A3B | `UD-Q3_K_XL` | 4.5 GB | 43.5 (35.9–45.5, 8) | 1,768 (2) |
| Qwen4-35B-A3B | `UD-Q3_K_XL` | 4 GB | 35.1 (32.3–35.9, 8) | 1,757 (2) |

**128K.** Qwen4 with MTP, the app's 128K plan (expert cache, `q8_0` KV cache, ubatch 1024), one prompt of 123,264 tokens
and 256 new tokens, two runs: `UD-Q4_K_XL` prompt 1,330 / 1,332, generation 75.1 / 76.5 tok/s; `UD-Q3_K_XL` 1,683 / 1,683 and
84.5 / 89.4. With v9.4.2: `UD-Q4_K_XL` 846 and 49.2.

**What made the difference.** The same PC, the app's plans, one change at a time:

| Change | Result, tok/s |
|---|---|
| Every expert within reach of the GPU: past Windows' shared GPU memory the engine pins ordinary host memory | NemoChonk 29.8 (six expert layers on the CPU) -> 34.6 |
| The copies beside the matmuls (`GGML_VK_MEC_SPREAD`) and, on NemoChonk, before the attention (`LLAMA_MEC_EARLY`) | NemoChonk 34.7 -> 40.1 |
| A prompt copies only the experts it picked (`LLAMA_MEC_PROMPT_GATHER`) | 9K-token prompt: Qwen4 1,330 -> 1,870, NemoChonk 440 -> 755 |
| They stream through a ring of three slots, each group beside the matmul of the group before (`LLAMA_MEC_STREAM`) | NemoChonk 927 -> 1,025, Qwen4 +5%, gpt-oss +5% |
| Prompt batch 8192 instead of 2048, the prompt's buffer lent to the banks between prompts (`LLAMA_MEC_BORROW`) | prompt: NemoChonk 1,020 -> 1,450, Qwen4 `UD-Q4_K_XL` 1,915 -> 2,660, Qwen3-30B 3,450 -> 4,310, GLM 1,670 -> 1,775; generation the same |
| The same at 128K, ubatch 4096 instead of 1024 | prompt 1,017 -> 999: not used above 32K, where the attention takes the time |
| A copy queue of its own beside the compute queue | the NVIDIA driver loses the device when a second compute queue runs next to cooperative-matrix products: not used |
| Guessing the next layer's experts and copying them early | no gain: the guesses cost as much PCIe as they save |

**Quality.** The cache, the copies and the order of the work do not change the answer: with the kernel fusion off the KL
divergence against engine 1.0.4 is 0.000000 (Qwen4 `UD-Q4_K_XL`, 2,044 positions, three tokens at a time), and the ring and the
borrowed buffer give the same text as without them. Fused kernels and other batch sizes round differently. Against an `f32`
reference:

| | KLD, 1.0.4 | KLD, 1.0.5 |
|---|---:|---:|
| Qwen4 `UD-Q4_K_XL`, generation | 0.0218 | 0.0223 |
| Qwen4 `UD-Q4_K_XL`, prompt | 0.0160 | 0.0159 |
| NemoChonk `UD-Q4_K_XL` | 0.0007 | 0.0009 |
| mneme-1 Preview `Q4_K` | 0.0021 | 0.0014 |

## How it compares

The same PC and client as above, 16K context, 23 December unless noted. Each engine runs as it sets itself up:

| Engine | Version | Weights | Set-up |
|---|---|---|---|
| mnemonic | v9.5.0, engine 1.0.5 (NemoChonk `UD-Q2_K_XL`: v9.6.0, engine 1.0.6), Vulkan | `UD-Q2_K_XL`, `UD-Q3_K_XL`, `UD-Q4_K_XL` | the app's plan: expert cache (`-ot exps=Vulkan0_Sysmem`), `-ub 8192`, f16 KV cache, MTP drafts of 2 on Qwen4, `-t 4` |
| llama.cpp | b13559 (`6a72ead81`), the official Windows CUDA 13.5 and Vulkan builds | the same files | `-c 16384 -fa on --moe-cache-fit`, on Qwen4 also `--spec-type draft-mtp --spec-draft-n-max 2` |
| Strata | 0.2.36 desktop, CUDA 13 | its Compact packs: Qwen4 15.3 GB and its `Q8_0` per-layer embedding table 21.8 GB; NemoChonk 38.2 GB | the arguments its app writes for this card |

| Engine | Weights | Generation, median (range, replies) | Prompt, median (runs) | Generation after the prompt |
|---|---|---:|---:|---:|
| mnemonic | Qwen4 `UD-Q3_K_XL` | 108.6 (96.8–138.1, 24) | 2,770 (6) | 122.1 |
| mnemonic | Qwen4 `UD-Q4_K_XL` | 95.1 (80.0–114.9, 24) | 2,494 (6) | 99.4 |
| llama.cpp, CUDA | Qwen4 `UD-Q3_K_XL` | 101.8 (83.8–116.6, 8) | 1,482 (2) | 106.0 |
| llama.cpp, CUDA | Qwen4 `UD-Q4_K_XL` | 85.5 (73.2–100.7, 16) | 1,833 (4) | 84.0 |
| llama.cpp, Vulkan | Qwen4 `UD-Q4_K_XL` | 35.8 (28.1–45.3, 8) | 688 (2) | 41.3 |
| Strata | Qwen4 Compact pack | 61.3 (37.2–91.6, 16) | 2,450 (4) | 53.3 |
| mnemonic | NemoChonk `UD-Q4_K_XL` | 42.5 (40.8–44.9, 16) | 1,568 (4) | 44.3 |
| llama.cpp, CUDA | NemoChonk `UD-Q4_K_XL` | 37.2 (34.8–37.8, 16) | 1,054 (4) | 37.5 |
| llama.cpp, Vulkan | NemoChonk `UD-Q4_K_XL` | 15.4 (13.6–16.6, 8) | 135 (2) | 13.0 |
| mnemonic | NemoChonk `UD-Q2_K_XL` | 60.2 (55.1–62.3, 24) | 1,793 (6) | 60.8 |
| Strata | NemoChonk Compact pack | 50.1 (48.0–51.3, 16) | 2,609 (4) | 50.7 |

**The files are not the same size.** Bits a weight, the file over the model's 95.2 billion weights: NemoChonk `UD-Q4_K_XL` 53.4 GB 4.5,
`UD-Q2_K_XL` 38.3 GB 3.2, Strata's Compact pack 38.2 GB 3.2 (Strata's own words for it: part of the experts re-coded to 3 and 2 bits). A smaller expert is
a shorter copy over PCIe, which is most of a NemoChonk token. On Qwen4 the Compact pack is 15.3 GB without the table;
`UD-Q3_K_XL` is 19.4 and `UD-Q4_K_XL` 24.7. Only the speed was measured, not which file answers better.

Two rows are from 21 December, the same PC and client: Strata's Qwen4 pack is no longer on this PC, and llama.cpp's
Vulkan build ran Qwen4 at 5.9 tok/s in both starts of this night, so the table keeps its better run. Basalt was not run: it needs an NVIDIA Blackwell GPU (sm_120 or sm_121), and this card is an Ada (sm_89).

The feature table in the README is drawn from each project's own documentation: Strata's
[README](https://github.com/Niko1221/Strata) and [DETAILS](https://github.com/Niko1221/Strata/blob/master/docs/DETAILS.md)
and its release files (a CUDA, HIP, SYCL or Metal build per card family), Basalt's
[README](https://github.com/jesdga95/basalt), and `llama-server --help` of b13559.

## v9.3.0: mnemonic (engine) 1.0.0 on llama.cpp `752103e95`

The engine moved from `llama.cpp` `401563f` (`b12499`) to `752103e95` with every mnemonic part carried over (one patch,
[engine](../engine/README.md)), plus the changes in the last table.

**Quality.** `llama-perplexity` on 8 x 512 tokens of the evaluation text, KL divergence against the logits of a
reference run:

| Model | Measure | v9.2.0 engine | 1.0.0 |
|---|---|---:|---:|
| Qwen4-35B-A3B `UD-Q4_K_XL`, GPU | KLD against the CPU reference (v9.2.0, CPU) | 0.0260 (same top token 91.5%) | 0.0254 (91.1%) |
| | perplexity (CPU reference 5.7835) | 5.7829 | 5.7585 |
| Qwen4 `UD-Q4_K_XL`, CPU | perplexity / KLD against v9.2.0 on the CPU | 5.7835 | 5.7404 / 0.0200 |
| mneme-1 Preview `Q3_K_M` | perplexity / KLD against v9.2.0 | 8.517 | 8.503 / 0.0033 |
| Nanbeige4.3-3B `Q4_K_M` | perplexity / KLD against v9.2.0 | 8.084 | 8.060 / 0.0019 |

On the GPU the new engine is as close to the CPU reference as v9.2.0's. Each engine is deterministic: a second run of
the same engine gives KL divergence 0 and the same tokens. The perplexity estimate on 8 chunks is good to about +/-0.33.

`test-backend-ops` (Vulkan, release build): 27,247 of 27,250 pass. The three misses are tolerance misses in ops no
mnemonic model uses: `CONV_2D` (error 0.0011 against 0.0005) and two `f8_e4m3` matmul epilogues (0.00054 and 0.00057).

**Speed.** RTX 4070 SUPER, Ryzen 7 5800XT, 80 GB DDR4-3200, the app's own plans, OVERLOAD unless the row says *Safe*;
v9.2.0's engine against 1.0.0 in alternating order, median of three runs, tokens per second (generation / prompt):

| Model | Plan | Context | v9.2.0 | 1.0.0 |  |
|---|---|---|---:|---:|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | OVERLOAD | 16K, 12 prompts | 70.2 / 1,024 | **74.1** / 1,049 | +5.6% |
| Qwen4-35B-A3B `UD-Q3_K_XL` + MTP | OVERLOAD | 16K, 12 prompts | 82.6 / 1,213 | **90.4** / 1,246 | +9.4% |
| Qwen4-35B-A3B `UD-Q4_K_XL`, no MTP | OVERLOAD | 16K, 4 prompts | 55.4 / 1,072 | **61.3** / 1,112 | +10.7% |
| Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | OVERLOAD | 128K, filled to 120K | **55.3** / 769 | 53.2 / **863** | -3.9%, prompt +12.3% |
| Qwen4-35B-A3B `UD-Q3_K_XL` + MTP | OVERLOAD | 128K, filled to 120K | 71.8 / 895 | **81.3** / **982** | +13.2% |
| Qwen3.8-Flash-Next `UD-Q2_K_XL` + MTP | OVERLOAD | 16K | 25.5 / 517 | **28.1** / 532 | +10.3%, two runs |
| mneme-1 Preview `Q3_K_M` | OVERLOAD | 16K, 4 prompts | 150.1 / 6,654 | **184.1** / 7,034 | +22.6% |
| mneme-1 Preview `Q4_K` | OVERLOAD | 32K, filled to 30K | 132.1 / 4,650 | **135.4** / 4,827 | +2.5% |
| Nanbeige4.3-3B `Q4_K_M` + DFlash2 | OVERLOAD | 32K | 106.2 / 4,858 | **133.8** / 4,942 | +26% |
| Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | Safe | 16K, 2 prompts | 19.7 / 430 | **21.4** / 441 | +8.9% |
| Qwen4-35B-A3B `Q3_K` (e6) + MTP | Safe | 16K, 2 prompts | 35.4 / 564 | **35.8** / 583 | +1.2% |

Qwen3.8-Flash-Next was measured with two runs each, on 1.0.0 before its last two changes (the prompt graph order and
the dense flash attention below). At 128K the answers are the same tokens on both engines; a 120K prompt and 160 tokens
took 159 s with v9.2.0 and 142 s with 1.0.0 for `UD-Q4_K_XL`.

**What did and did not pay.** Qwen4 `UD-Q4_K_XL` + MTP at 16K unless the row says otherwise:

| Change | Result |
|---|---|
| Deferred MTP catch-up (`LLAMA_MTP_DEFER`) | +2.8% with 2 drafts, +3.7% with 3; same tokens |
| Expert-cache uploads from pinned memory (`LLAMA_MEC_PIN`) | host time per decode step 1.39 -> 0.06 ms; Q4 67.1 -> 69.5, Q3 86.0 -> 90.3; same tokens |
| Prompt graphs in their own order (`GGML_VK_GRAPH_OPTIMIZE_MAX_ROWS`, default 64) | mneme-1 Q4 32K prompt ~470 -> ~4,800 tok/s in the runs where the reordering hit (most of them), the same tokens; 12 prompts: Q4 73.5 -> 74.1, Q3 89.8 -> 90.4 |
| Flash attention's dense path instead of the sparse one (`GGML_VK_FA_SPARSE`, off) | 128K filled to 120K, expert-cache headroom 1100 MiB: Q3 39.5 with the sparse path and upstream's graph order, 63.1 and 82.3 with the sparse path alone (banks partly pushed out of VRAM), 81.3 dense; Q4 53.2 dense, no spill in 5 runs each, the same tokens. Keeping the sparse path took a 1.2 GB larger headroom and gave Q3 77.4, Q4 52.9. 16K and 32K: within noise |
| Gather each missed expert once per verify batch | same tokens, no change (66.9 against 66.9): the bank already holds the experts that neighbouring tokens share |
| MTP head over the first 98,304 token ids only | +2.2% Q4, +3.2% Q3 on English, but only ~46% of Russian and ~49% of Chinese tokens fall in that range: not shipped |
| Expert-cache window 16 or 24 instead of 8, 4 swaps per layer, no swaps | within 1%, or slower (no swaps: -3.8% once the uploads are pinned): defaults kept |
| llama.cpp's own MoE cache (`-cmoe --moe-cache-fit`) on Vulkan | 6.0 tok/s: the expert cache stays |

## v9.2.3: what the KV cache type costs in OVERLOAD

mneme-1 Preview `Q4_K_exps`, OVERLOAD layer hybrid, the app's own plans on the v9.2.0 engine. A 32K context filled with
30,720 tokens of text, then 160 tokens greedy; two runs per arm in alternating order (`bench_v9.py`, depth runs).

| VRAM ceiling | Mode | KV cache | Expert layers in VRAM | Batch | Generation | Prompt |
|---|---|---|---:|---:|---:|---:|
| none | Exact | `q8_0` | 27 / 27 | 2048 | 128.9, 133.1 | 4,537, 4,672 |
| none | for comparison | `q8_0/q4_0` | 27 / 27 | 2048 | 130.1, 132.0 | 4,099, 4,057 |
| 8.75 GB | Exact | `q8_0` | 26 / 27 | 1024 | 111.8, 116.8 | 3,900, 4,024 |
| 8.75 GB | Fast | `q8_0/q4_0` | 27 / 27 | 512 | **127.3, 132.8** | 1,920, 1,774 |

With every layer in VRAM the KV type made no difference to generation (131.0 against 131.1 on average) and `q8_0/q4_0`
read prompts 11% slower. The forecast had counted the cache by its bytes (115.4 against 123.7); since v9.2.3 it costs the
same for every type, and a smaller cache pays only by the expert layers or banks it frees: the last row, one layer more,
+14% generation. The same runs at 16K are left out: their texts diverged and only the `q8_0/q4_0` runs drafted (78
drafted tokens, 64 accepted).

## v9.2.0: page caps that grow with the context, the second drive as an accelerator, where Qwen3.8's misses go

**mnemo-kv at 128K.** mneme-1 Preview `Q4_K_exps`, 128K context filled with text, then 512 tokens teacher-forced against
the same model with dense FP16 attention (its own reference run). Balanced settings (budget 12.5%, caps 96 / 144 / 16
pages, coverage 90%, adaptive top-p 0.85, picks reused for 4 steps), one setting changed per row. KL divergence over all
512 tokens and over the retrieval spans, perplexity gap, top-1 agreement, mean pages per step, decode step of the
teacher-forced run:

| Setting | KL divergence | retrieval spans | perplexity gap | top-1 | pages per step | step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced, fixed caps (v9.1) | 0.1468 | 0.1898 | +9.6% | 90.91% | 141.5 | 122.4 ms |
| picks re-scored every step | 0.1453 | 0.1906 | +9.8% | 91.52% | 141.5 | 131.0 ms |
| coverage target 95%, adaptive top-p 0.95 | 0.1630 | 0.2229 | +11.0% | 91.11% | 142.7 | 115.3 ms |
| budget 25% | 0.1577 | 0.2013 | +12.3% | 89.29% | 141.6 | 114.6 ms |
| caps 192 / 288 / 32 | 0.1118 | 0.1388 | +6.8% | 90.30% | 271.1 | 118.9 ms |
| caps 288 / 432 / 48 | 0.0949 | 0.1155 | +2.4% | 91.11% | 381.3 | 131.0 ms |
| caps 384 / 576 / 64 | 0.0693 | 0.0644 | +0.5% | 92.73% | 468.1 | 135.7 ms |
| **mode D: `page_frac` 3/32 on the fixed caps (v9.2)** | **0.0773** | 0.0857 | +0.69% | 90.91% | 433.4 | 133.6 ms |

These are quality runs: other work ran beside some of them, so the step times are rough.

**Gates.** Qwen4 `UD-Q4_K_XL` + MTP with v9.2.0's engine: token-identical to v9.0.5 on 10 prompts x 512 tokens. The
app's 16K / 32K plans (unchanged by v9.2.0) on v9.1.1's release engines against v9.2.0's, interleaved, generation /
prompt tok/s, two runs each:

| Model | v9.1.1 | v9.2.0 |
| --- | ---: | ---: |
| Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | 73.23 / 1,009, 74.49 / 1,011 | 74.46 / 1,010, 74.56 / 1,011 |
| Qwen4-35B-A3B `UD-Q3_K_XL` + MTP | 79.45 / 1,191, 81.26 / 1,194 | 79.76 / 1,191, 81.35 / 1,168 |
| Qwen3.8-Flash-Next `UD-Q2_K_XL` + MTP head | 25.20 / 486, 25.72 / 554 | 25.81 / 556, 25.87 / 558 |
| mneme-1 Preview `Q3_K_M` | 155.96, 150.67 | 150.44, 154.63 |
| Nanbeige4.3-3B + DFlash2, 32K | 111.27, 110.95 | 111.02, 111.21 |

**The accelerator.** Qwen4-35B-A3B `UD-Q3_K_XL` on the CPU (`-ngl 0`, 6 decode threads), experts streamed from the
SSD with the RAM pool given, 4K context, four ~2K-token turns, `bench_v9`, the PC idle. The model is on D: (Samsung 970
EVO Plus), the sparse copy on C: (TEAM TM8FPK001T). "v9.1.1" is v9.1.1's release engine; "one drive" is the v9.2.0
engine without the copy. Generation / prompt tok/s; MiB read per token from D: / C: (Windows disk counters).

| RAM pool | Engine | tok/s | prompt | MiB per token, D: / C: |
| --- | --- | ---: | ---: | ---: |
| 9,000 MiB | v9.1.1 | 9.85, 9.71, 9.82 | 67.4-68.2 | 71.5 / 0 |
| | v9.2.0, one drive | 9.77, 9.84, 9.79 | 67.9-68.2 | 71.5 / 0 |
| | v9.2.0 + copy (7.1 GiB, 7,365 ranges) | 9.86, 9.88, 9.82 | 67.9-68.6 | 42.3 / 29.3 |
| 3,000 MiB | v9.1.1 | 7.67, 7.70 | 59.9-60.0 | 274.2 / 0 |
| | v9.2.0, one drive | 7.64, 7.71 | 59.4-59.6 | 274.2 / 0 |
| | v9.2.0 + copy (8.5 GiB, 7,548 ranges) | **7.94, 8.13** | 59.4-59.5 | 152.4 / 121.8 |

**Qwen3.8-Flash-Next: where should the experts that miss the VRAM banks be multiplied?** `UD-Q2_K_XL`, 16K, no MTP, a
5-token prompt then 128 greedy tokens (one or a few runs each, so a few percent of noise):

| Plan | tok/s |
| --- | ---: |
| The app's: 39 layers' experts pinned (`Vulkan0_Sysmem`) with VRAM banks of 4,047 MiB, misses gathered over PCIe; 9 layers on the CPU | 20.27, 20.39 (20.51, 20.60, 20.71 with `--no-host`, banks of 4,252 MiB) |
| Every expert on the CPU in plain RAM (`--no-host`), no banks, 6 / 8 threads | 14.13 / 14.98, 15.03 (14.89 with `--no-repack`) |
| Every expert in plain RAM, VRAM banks for the hits, the misses multiplied by the CPU (`LLAMA_MEC_CPU=1`, not shipped), 6 / 8 threads. Only 17 of the 48 layers got banks: the CPU repacks the `IQ4_NL` down experts of the other 31, and a bank cannot copy repacked bytes | 13.67 / 17.61, 17.22 |
| The same with `--no-repack`: all 48 layers banked (2,465 experts), 6 / 8 threads | 17.42 / 17.44, 17.37 |
| The app's, plus banks for the 9 CPU layers (their misses on the CPU), a CPU hit weighted 1.0 / 1.6 / 3.0 | 20.08 / 19.98 / 19.97 |
| Every expert on the CPU, loaded with `-lm dio` (pinned as `Vulkan_Host`) | 1.31 |

With `-lm dio` the loader puts CPU-side weights in the GPU's pinned host buffer; that is harmless for mneme-1 (33.0-34.4
tok/s vs 29.6-31.7 in plain RAM) and Qwen4 (23.9 vs 23.0, 22.9 vs 22.8, experts on the CPU, GPU dense), and ruinous for
Qwen3.8's 42.9 GiB of experts. No app plan puts that many there with `-lm dio`.

The all-banked CPU plan is about 9 ms per token slower than the app's. The lines below put 6-7 ms of that on its 78 more
switches between GPU and CPU per token, so the CPU multiplies the misses only a little slower than PCIe gathers them.

**Where Qwen3.8's decode time goes.** The same plans with the routed experts per token cut from 10 to 5, 2 and 1
(`--override-kv qwen4exp.expert_used_count=int:k`: the text turns to nonsense, the rest of the work stays). A straight
line through the decode times separates the part that does not depend on the experts:

| Plan | k = 1 / 2 / 5 / 10, ms per token | Least-squares line |
| --- | ---: | ---: |
| The app's (`--no-host`, 4 threads) | 22.7 / 25.9 / 33.1 / 48.5 | 19.8 + 2.84 k |
| The app's without banks | 24.6 / 29.5 / 45.9 / 73.9 | 18.7 + 5.50 k |
| Every expert on the CPU, 8 threads | 30.3 / 34.0 / 43.7 / 66.5 | 25.5 + 4.02 k |

About 19-20 of the app's 48.5 ms per token do not depend on the experts. Reading the other weights from VRAM is part of
it: 4.1 GiB per token outside the routed experts and the embeddings (attention and linear attention, hyper-connections,
shared experts, routers, the head), at least 8.7 ms at the card's 504 GB/s. The rest is small ops, dispatches and
syncs. Each layer whose experts the CPU multiplies adds two switches between GPU and CPU, about 0.09 ms each: the
all-CPU line starts ~6-7 ms higher for 39 more such layers. Running the CPU alongside the PCIe gather (as Strata does)
can only shrink the expert part, about 29 ms of 48.5.

A profiling build (Vulkan per-op timestamps, about 10% slower: 53.7 ms per token) splits the app's GPU time per token:
15.1 ms gathering the missed experts over PCIe, 12.4 ms dense matrix-vector products, 5.2 ms expert products in VRAM and
4.7 ms in the rest of its ~3,200 ops per token, 37.5 ms in all. At k = 1 the GPU works 19.2 of 27.6 ms. Over k this build
spends 2.9 ms per routed expert, 2.0 of them on the GPU: about 9 ms of a k = 10 token go to the 9 CPU layers while the GPU
waits, and the rest of its idle time to syncs and the host (inflated here, as the build waits for the GPU after every
graph). `llama-bench` (tg128, the same plan) gives 20.36 ± 2.28 tok/s, the server's speed, so the server adds nothing.

The same profile for Qwen4 `UD-Q4_K_XL` (the app's 16K plan without MTP: 54.96 and 56.77 tok/s, 48.72 and 46.84 in the
profiling build): 21.4 ms per token, the GPU busy for 16.6 of them, 6.7 ms in dense products, 3.6 gathering misses,
2.3 in expert products in VRAM and 3.4 ms in 1,736 ops of under 4 µs each (2,805 ops per token in all). With no CPU
layers, the GPU waits for the host the other ~4.8 ms (fewer in the release build, which does not stop after each graph).

In the release build (nvidia-smi every 50 ms, 384 tokens without MTP, two runs) the GPU is busy 83-84% of the time
for Qwen4 `UD-Q4_K_XL` (61.23 and 62.70 tok/s: ~2.6 ms idle per token) and 72-73% for Qwen3.8 `UD-Q2_K_XL` (22.10 and
22.25 tok/s: ~12.5 ms idle per token, ~9 of them the CPU layers). The SM clock stays at 2,805 MHz throughout.

**The app's chat sampling against greedy** (every bench here is greedy): temperature 0.6, top_p 0.95, min_p 0.05, DRY
and the CJK ban, the app's 16K plans with MTP, three prompts x two rounds of 384 tokens. Qwen4 `UD-Q4_K_XL` 67.63 tok/s
against 67.59 greedy; Qwen3.8 `UD-Q2_K_XL` 24.70 against 25.59 (slightly fewer drafts accepted). The text moves the speed
more: a story 60-63 and 21-23 tok/s, code 67-70 and 26-28.

**More Qwen3.8 plans, measured and not shipped** (the app's 16K plan + MTP, `bench_v9`, generation / prompt tok/s). A
smaller physical batch leaves the banks more VRAM: `-ub 2048` (the app's) banks 3,215 MiB, 25.91 / 558, 25.77 / 558;
`-ub 1024` 3,484 MiB, 25.97 / 393, 25.84 / 392; `-ub 512` 3,619 MiB, 26.83 / 242, 26.78 / 242. The 9 CPU layers' experts in
plain RAM (`--no-host`) with 6 threads: 26.24 / 453, 26.23 / 454, 26.22 / 451 against the app's 25.83 / 557, 26.11 / 558,
26.02 / 556. Neither is worth the prompt speed it costs. Two more knobs stay as they are: the experts of 7 CPU layers
instead of 9 give 26.09 / 551 and 25.98 / 552 against 25.92 / 558 and 25.82 / 555, and with 5 the pinned memory runs out
at load. The expert cache's swaps (tuned on Qwen4) against static banks: 25.95, 25.88 by default, 25.99, 25.63 static,
25.48, 25.22 with faster swaps (window 4, 16 a layer, 256 a tick), 25.85, 26.09 with a longer usage memory (decay 0.98).

**Qwen4's MTP block on the CPU** (the app's 16K plans, MTP, two runs each): `UD-Q4_K_XL` pinned 74.06 / 1,012, 73.43 /
1,011, on the CPU 70.45 / 992, 71.78 / 1,000; `UD-Q3_K_XL` pinned 80.58 / 1,193, 80.28 / 1,193, on the CPU 77.50 /
1,176, 76.66 / 1,177.

**Qwen4 at 128K, filled to 120K** (the app's 128K plans on v9.2.0's engine, MTP, one 120K-token turn and then the
question, two runs each, generation / prompt tok/s): `UD-Q4_K_XL` 56.54 / 581 (the first run read 23 GB from the drive),
55.89 / 771, draft acceptance 0.96; `UD-Q3_K_XL` 71.56 / 913, 72.74 / 913. v9.0's table below has 50.2 / 691 and
66.9 / 899 for the same plans.

**Host-cached pinned memory** (`GGML_VK_SYSMEM_CACHED=1`, not shipped; the app's 16K plans, two runs each): Qwen4
`UD-Q4_K_XL` + MTP 74.24 and 74.42 tok/s write-combined, 74.34 and 74.56 cached, a tie. Qwen3.8 `UD-Q2_K_XL` 25.62 and
25.49 write-combined, 1.10 cached (the first 160 tokens of a run that was then stopped), so the switch stays off.

## v9.1.1: the engine sizes its VRAM banks

16K, four ~2K-token chat turns, Exact, `bench_v9`, the PC idle, about 1.1-1.5 GB of the card in use by other apps.
Generation / prompt, tok/s. The app's own plans (`DumpAppPlansAsBenchArms`), v9.1.0's release engines with the banks
v9.1.0 asked for against v9.1.1's, interleaved. v9.1.1 asks for 1,024 MiB more and the engine cuts the request to the
device memory free after its compute buffers, less the prompt copy of the largest expert tensor and 1,100 MiB.

| Model | v9.1.0 banks | v9.1.0 | v9.1.1 banks | v9.1.1 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | 5,600 | 67.77 / 998, 68.86 / 1,007, 68.53 / 992 | 6,473 | **73.26 / 1,009, 74.07 / 1,012, 74.43 / 1,013** |
| Qwen4-35B-A3B `UD-Q3_K_XL` + MTP | 5,792 | 74.85 / 1,172, 76.00 / 1,186 | 6,545 | **79.84 / 1,188, 81.46 / 1,195** |
| Qwen3.8-Flash-Next `UD-Q2_K_XL` + MTP head | 3,232 | 25.16 / 499, 25.12 / 553 | 3,215 | 25.41 / 552, 25.89 / 557 |
| mneme-1 Preview `Q3_K_M` | | 149.88, 151.80 | | 150.80, 150.99 |
| Nanbeige4.3-3B + DFlash2, 32K | | 112.05, 111.70, 111.44, 110.62 | | 112.20, 105.54, 111.62, 110.69 |

Asked for past the cliff: Qwen4 `UD-Q4_K_XL` with 7,200 MiB, cut to 6,473: 73.50 / 997 and 73.55 / 1,006 (v9.1.0's
engine took the 7,200 MiB: 46.0 / 392); Qwen3.8 with 5,000, cut to 3,215: 25.50 / 556, 25.43 / 556. With the banks cut,
Qwen4 `UD-Q4_K_XL` + MTP is token-identical to v9.0.5 on 10 prompts x 512 tokens: what the banks hold never changes an
answer.

**Qwen3.8's split**, the app's plan (banks asked 4,256 MiB, cut to 3,215), two runs each: the last 9 layers' experts on
the CPU and the MTP head pinned (v9.1.0) 25.68, 25.70; the head on the CPU too **26.38, 26.41** (v9.1.1); the last 7
layers and the head on the CPU 25.84, 26.55; the last 6 and the head 23.15; 5 or 0 layers on the CPU fail to allocate the
pinned memory (Windows gives the GPU about half the RAM, 39.96 GiB here).

**A longer, cautious MTP draft** (`--spec-draft-n-max` / `--spec-draft-p-min`, the draft stops at a token below p), the
app's plans, two runs each:

| Draft | Qwen4 `UD-Q4_K_XL` | Qwen3.8 `UD-Q2_K_XL` |
| --- | ---: | ---: |
| 2 tokens (the app's) | **70.23, 70.31** | 25.73, 25.78 |
| up to 3, p >= 0.70 | 61.92, 62.52 | 25.62, 25.45 |
| up to 4, p >= 0.85 | 56.14, 57.06 | 25.79, 25.77 |

**Qwen3.8's CPU layers**, decode threads (`-t`): 4 (the app's) 25.12 / 25.59, 6 25.56 / 25.66, 8 25.44 / 25.89; a third
drafted token (n = 3) 25.24 / 25.58.

## v9.1.0: Qwen3.8-Flash-Next on the expert cache, the VRAM cliff, Qwen4 +6%

16K, four ~2K-token chat turns, Exact, median of three runs after a warm-up (`bench_v9`); the PC idle, about 1.5 GB of
the card in use by other apps. Generation / prompt, tok/s. *Banks* is `LLAMA_MEC_MIB`, the VRAM of the expert cache's
banks; *VRAM* is the process's dedicated VRAM at the end of the run. Both in MiB.

**Qwen3.8-Flash-Next (125B) `UD-Q2_K_XL`**: experts of layers 0-38 pinned in RAM (`Vulkan0_Sysmem`), of layers 39-47 on
the CPU; with the shared MTP head (`--shard`, n = 2) its experts are on the CPU too.

| Banks | No MTP | MTP head | VRAM |
| ---: | ---: | ---: | ---: |
| 2,800 | | 25.46 / 553, 25.26 / 553 | 9,940 |
| 3,200 | | 25.92 / 554, 25.56 / 554 | 10,340 |
| 3,600 | 20.93 / 580, 20.68 / 580 | **26.11 / 553, 26.26 / 554** | 10,125-10,740 |
| 4,000 | 21.30 / 580 | 16.85 / 436 | 10,525-10,804 |
| 4,400 | 13.37 / 302, 13.50 / 332 | 19.10 / 103, 16.88 / 106 | 10,711-10,794 |
| 5,000 | 17.32 / 99, 16.85 / 101, 17.31 / 99, 13.42 / 101 | out of VRAM | |

MTP head draft acceptance 0.68-0.89, mean length 2.4-2.8. With the head's experts pinned next to the others instead of
on the CPU: 18.08 / 109 and 16.46 / 120 at 4,400. Above about 10,500 MiB the process needs more VRAM than is free, the
driver moves buffers to shared memory, and both speeds fall.

**Qwen4-35B-A3B `UD-Q4_K_XL`, MTP n = 2, by bank size**, two runs each, interleaved:

| Banks | Generation | Prompt | VRAM |
| ---: | ---: | ---: | ---: |
| 5,600 | 68.78, 68.90 | 822, 1,005 | 9,849 |
| 6,400 | **73.21, 73.36** | 1,014, 1,014 | 10,650 |
| 6,800 | 63.55, 52.05 | 812, 848 | 10,730-10,762 |
| 7,200 | 45.99, 46.19 | 392, 391 | 10,743-10,744 |

**Engine changes**, 5,600 MiB of banks, v9.0.5 against v9.1.0 interleaved: MTP 65.46 / 65.38 against 69.48 / 68.98
(n = 3 instead of 2: 66.11 / 67.04). Token-identical to v9.0.5 on 10 prompts x 512 tokens, with and without MTP (mean
speed over the 10 answers: no MTP 50.3 -> 51.9 tok/s, MTP 54.5 -> 57.7). Also token-identical: `UD-Q3_K_XL` with MTP.
With MTP against without it (256 tokens), as in v9.0: Qwen4 0 of 10 answers identical, Qwen3.8 2 of 10; the drafted
tokens are checked three at a time, and the answers part at near-ties.

**The app's own plans** (`DumpAppPlansAsBenchArms`, 10,900 MiB of free VRAM assumed), v9.1.0:

| Model | Plan | Generation | Prompt |
| --- | --- | ---: | ---: |
| Qwen4-35B-A3B `UD-Q4_K_XL`, 16K | expert cache + MTP | 68.25 | 991 |
| Qwen4-35B-A3B `UD-Q3_K_XL`, 16K | expert cache + MTP | 75.83 | 1,124 |
| Qwen3.8-Flash-Next `UD-Q2_K_XL`, 16K | expert cache + MTP head, 9 CPU layers | 25.74 | 557 |
| mneme-1 Preview `Q3_K_M`, 16K | every expert layer in VRAM | 153.87 | 6,661 |
| Nanbeige4.3-3B + DFlash2, 32K | dense GPU | 105.63 | 4,858 |

The models the night did not target, v9.0.5's engines (from its release) against v9.1.0's, interleaved: mneme-1 151.26 /
151.62 against 151.51 / 151.32; Nanbeige 112.01 / 112.34 / 110.71 / 109.81 against 112.50 / 107.01 / 110.44 / 104.09
(median -2.4%, inside its run-to-run spread; nothing in its graph changed).

## OVERLOAD with the expert cache (v9.0)

Qwen4-35B-A3B, the app's own OVERLOAD plans on the same files. Four ~2K-token chat turns (mean of turns 2-4) or the
context filled to 120K first, 160 tokens per turn, Exact, first start with the bundled cache profile. About 1.2 GB of
the card was in use by other apps. Generation / prompt.

| Qwen4-35B-A3B | v8.1.3 | v9.0.0 | v9.0.1 |
| --- | ---: | ---: | ---: |
| `UD-Q4_K_XL` (35.2 GB), 16K | 27.4 / 1,183 *(dense: no expert layer fits)* | 64.7 / 708 | **62.4 / 1,002** |
| `UD-Q4_K_XL`, 128K, at 120K | 26.9 / 1,236 *(dense)* | 51.8 / 515 | **50.2 / 691** |
| `UD-Q3_K_XL` (30.9 GB), 16K | 30.8 / 308 *(18 of 41 expert layers in VRAM)* | 72.2 / 843 | **72.3 / 1,187** |
| `UD-Q3_K_XL`, 128K, at 120K | | 67.3 / 612 | **66.9 / 899** |
| `Q3` E6 (26 GB), 16K | 40.5 *(17 of 41)* | 85.5 / 1,095 | **83.1 / 1,200** |

Same build, same 6.2 GB of VRAM, Vulkan, `UD-Q4_K_XL` at 16K, no MTP: llama.cpp's `--moe-cache-mib` 31.6 tok/s (29.6
with half of the misses on the CPU), mnemonic's expert cache 52.7.

Other models in OVERLOAD (no expert cache: every expert layer fits in VRAM, or the experts do not fit in pinned RAM):

| Model | File | Context | Generation | Prompt |
| --- | --- | --- | ---: | ---: |
| mneme-1 Preview (15B-A2.5B) | `Q3_K_M-imatrix-prot` 7.7 GB | 16K | 157.1 | |
| Nanbeige4.3-3B + DFlash2 | `Q4_K_M` 3.3 GB | 32K | 110.8 | |
| Qwen3.8-Flash-Next (125B) | `UD-Q3_K_XL` 89.5 GB | 16K | 11.7 | 198 |
| Qwen3.8-Flash-Next (125B) | `UD-Q4_K_XL` 111.3 GB | 16K | 8.8 | 34 |
| Qwen3.8-Flash-Next (125B), Safe | `UD-Q3_K_XL` | 16K | 5.2 | 31 |

## Safe: a 16 GB budget (v7.0-v7.2)

Fast mode (`Balanced`). *Short*: a 2K-token prompt at the default 4K context. *32K* and *128K*: the context filled with
text, then three more chat turns at that depth. The model is read with direct I/O, so no file cache helps.

| Model | Plan | Memory | Short | 32K | 128K |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B, `Q3_K` 26 GB | SSD | 10.9-15.1 GB RAM | 12.5 | 14.0 | 12.2 |
| | Full RAM | 17.8-23.3 GB RAM | 14.0 | 14.5 | 14.3 |
| | Full RAM + GPU Assist `MAX` | + 2.3-2.5 GB VRAM | 32.3 | 27.8 | 26.1 |
| mneme-1 Preview, `Q4_K` 8.0 GB | SSD | 5.9-6.0 GB RAM | 20.5 | 18.3 | 14.7 |
| | Full RAM | 8.4-10.2 GB RAM | 23.6 | 22.3 | 18.5 |
| | Full RAM + GPU Assist `MAX` | + 1.4-1.7 GB VRAM | 38.3 | 31.7 | 28.7 |
| MiniCPM5-15B-A2.5B, `Q4_K` 8.0 GB | SSD | 5.9-6.0 GB RAM | 21.7 | 19.0 | 15.3 |
| | Full RAM | 8.4-10.1 GB RAM | 25.4 | 21.0 | 21.7 |
| | Full RAM + GPU Assist `MAX` | + 1.3-2.0 GB VRAM | 39.4 | 30.4 | 29.2 |
| Nanbeige4.3-3B, `Q4_K_M` + `DFlash2` | Pure CPU, Lossless / Balanced / Turbo | 3.4-4.6 GB RAM | 20.6 / 21.1 / 22.6 | | |
| | 4 GB GPU, no `DFlash2` | + 2.6 GB VRAM | 52.9 | 51.2 *(24K)* | |
| | GPU + `DFlash2`, Lossless / Balanced / Turbo | + 3.6-4.0 GB VRAM | 140.8 / 147.2 / 156.5 | 71.3 / 84.3 / 88.8-98.0 | 65.9 / 73.8 / 85.0 |

The Nanbeige GPU rows with `DFlash2` were measured in code-edit chats, where long drafts are accepted; prose and freshly
written code run lower.

**Reading the prompt**, tok/s:

| | MiniCPM5, 2K | MiniCPM5, 32K | Qwen4, 2K | Qwen4, 32K |
| --- | ---: | ---: | ---: | ---: |
| SSD | 140 | 103 | 80 | 63 |
| Full RAM | 154 | 113 | 82 | 71 |
| GPU Assist `LITE` | 352 | 183 | 297 | 197 |
| GPU Assist `PROMPT` | 474 | 187 | 497 | 261 |
| GPU Assist `GENERATE` | 1,906 | 154 | 468 | 261 |
| GPU Assist `MAX` | 2,716 | 1,886 | 772 | 279 |

A whole 128K prompt: MiniCPM5 19.8 min in RAM, 15.4 min with `MAX`; Qwen4 40.4 min, 14.6 min.

---

## Archive: `mnemonic v6.0–v6.8` + `mnemo-kv v2.0–v4.3` — Complete Benchmark & Verification Archive

**Date:** December 8, 2026  
**Host Hardware:** `AMD Ryzen 7 5800XT` (8C/16T Zen 3) · Dual-Channel **DDR4-3200** (`~40 GB/s` practical CPU bandwidth) · `Samsung 970 EVO Plus` PCIe 3.0 NVMe · Windows 11 · **Pure CPU (`CUDA_VISIBLE_DEVICES=""`, 0% GPU)** in sections 1-8; section 9 adds GPU Assist (Vulkan)  
**Compiler Toolchain:** Portable `LLVM 23.1.7 clang-cl` + `lld-link` (`AVX2/FMA/F16C/BMI2/LLAMAFILE`) — used identically for `mnemonic`, Stock `llama.cpp`, and `Swap-MoE` builds.

> **Epistemic & Hardware Transparency:**  
> - Every table below is backed verbatim by raw JSON provenance logs in `docs/benchmarks/`.  
> - Tight `16 GB PC` scenarios (`4.5 GiB`, `6.5 GiB`, `8.5 GiB` available RAM) were measured on the 80 GB host using `ZeroCommitRAMLimiter` (read-only `MapViewOfFile` + `QUOTA_LIMITS_HARDWS_MIN_ENABLE`, zero pagefile/commit overhead). Physical multi-rig benchmarks on **DDR5-5600/6000** and a **physical 16 GB RAM Intel i5** PC are scheduled next and will replace the `Est.` DDR5 projections once measured.

---

## 1. Head-to-Head: `mnemonic v6.0` vs. Stock `llama.cpp` vs. `Swap-MoE` vs. `PR #25294`

**Raw JSON:** [`benchmarks/h2h_competitors.json`](benchmarks/h2h_competitors.json)

### 1.1 `llama.cpp PR #25294` (`--moe-stream`, commit `1248fd8`) Windows Code Audit
Direct source inspection of upstream `PR #25294` (`src/llama-moe-stream.cpp:60-72`) shows why it cannot currently match native Win32 Direct I/O on Windows:
1. **No Windows Direct I/O:** Under `_WIN32`, `O_DIRECT` is ignored (`GGML_UNUSED(direct)`) and all expert reads fall back to buffered `fseek` + `fread` through the OS page cache.
2. **Global `QD=1` I/O Serialization:** Expert reads are guarded by a global `static std::mutex io_mtx`, collapsing NVMe queue depth to `QD=1`.
3. **Architecture Coverage:** Commit `1248fd8` predates `qwen4exp` and `minicpm5_moe` architectures.

### 1.2 `Qwen4-35B-A3B` (`32.77 GiB` GGUF, `57B` incl. Engram) — Matched `Swap-MoE` Build Comparison
`Swap-MoE` (`ek15072809/Swap-MoE`, commit `5dbb8cf` on `llama.cpp dd002b91`) was compiled with the **exact same `LLVM 23.1.7 clang-cl` + OpenMP + AVX2/LLAMAFILE toolchain** (`-t 5`, `KMP_BLOCKTIME=1`, `n_predict=128`), adding only the 5-line upstream `qwen4` pre-tokenizer and 4 merged-tensor loader shims so unmodified `Swap-MoE` streaming (`--expert-streaming`, `--expert-prefetch`, `--expert-cache-size`, `--expert-fixation`) ran on our exact `Qwen4-35B-A3B-UD-Q4_K_M` file.

#### Scenario A: Busy 16 GB PC (`~6.5 GiB` Free RAM Limiter, `mem_load = 91–92%`)

| Engine & Configuration | Decode (`tg`) | Prefill (`pp`) | Wall Clock | Peak WS | Peak Standby | Disk Read (Peak) | Hard Faults/s | UI Max (`>16.6ms` drops) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` (`dd002b9`, `mmap -nr`) | `5.1 tok/s` | `3.3 t/s` | `57.3 s` | `10.40 GiB` | `8.49 GiB` | `22.12 GiB` (`0.92 GB/s`) | `109,899/s` | `9.9 ms` (`0`) |
| `Swap-MoE` (`--expert-streaming`) | `3.8 tok/s` | `3.4 t/s` | `63.4 s` | `8.05 GiB` | `5.88 GiB` | `24.09 GiB` (`0.70 GB/s`) | `134,118/s` | `11.3 ms` (`0`) |
| `Swap-MoE` (`+ --expert-prefetch`) | `3.2 tok/s` | `3.3 t/s` | `70.1 s` | `7.40 GiB` | `5.88 GiB` | `52.63 GiB` (`1.79 GB/s`) | `214,943/s` | `7.7 ms` (`0`) |
| `Swap-MoE` (`--expert-cache-size 3200 +prefetch`) | `2.4 tok/s` | `3.0 t/s` | `84.5 s` | `7.59 GiB` | `6.24 GiB` | `49.71 GiB` (`1.88 GB/s`) | `167,861/s` | `14.9 ms` (`0`) |
| `Swap-MoE` (`--expert-fixation 4 +prefetch`)* | `3.0 tok/s` | `1.4 t/s` | `104.3 s` | `8.55 GiB` | `5.93 GiB` | `47.79 GiB` (`0.84 GB/s`) | `136,829/s` | `13.8 ms` (`0`) |
| **`mnemonic v6.0` (exact same orig file, `3200M`, lossless)** | **`5.9 tok/s`** | **`17.1 t/s`** | **`31.5 s`** | **`6.16 GiB`** | `5.44 GiB` | `33.88 GiB` (**`2.36 GB/s`**) | **`1,168/s`** | `14.2 ms` (**`0`**) |
| **`mnemonic v6.0` Full-Stack (`V2a + 65k MTP + Tail p=0.88`)** | **`7.0 tok/s`** | **`12.2 t/s`** | **`29.4 s`** | **`6.80 GiB`** | **`2.64 GiB`** | `25.87 GiB` (`1.69 GB/s`) | **`193/s`** | `9.7 ms` (**`0`**) |

> **Key Takeaways (`6.5 GiB` Limiter):**  
> - On the **exact same unmodified GGUF file** with `NO-SPEC` and `0%` quality loss, `mnemonic v6.0 (3200M)` is **`2.46×` faster decode**, **`5.70×` faster prefill**, **`2.68×` faster wall-clock**, and generates **`144×` fewer hard page faults/s** than `Swap-MoE --expert-cache-size 3200 +prefetch` (`5.9` vs `2.4 tok/s`).  
> - With the full `mnemonic v6.0` stack (`E5 V2a + FR-Spec 65k + Tail-Skip p=0.88`), decode reaches **`7.0 tok/s` (`2.92×` vs `Swap-MoE 3200M`)** in `29.4 s` wall-clock.  
> - `*` See Section 2 for why `Swap-MoE --expert-fixation 4` destroys perplexity (`+1,566%` PPL).

#### Scenario B: Clean 16 GB PC (`~8.5 GiB` Free RAM Limiter, `mem_load = 89%`)

| Engine & Configuration | Decode (`tg`) | Prefill (`pp`) | Wall Clock | Peak WS | Peak Standby | Disk Read (Peak) | Hard Faults/s | UI Max (`>16.6ms` drops) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `llama.cpp` (`dd002b9`, `mmap -nr`) | `4.6 tok/s` | `3.7 t/s` | `56.7 s` | `9.42 GiB` | `8.69 GiB` | `21.81 GiB` (`0.90 GB/s`) | `120,588/s` | `11.7 ms` (`0`) |
| `Swap-MoE` (`--expert-streaming +prefetch`) | `4.4 tok/s` | `3.7 t/s` | `56.9 s` | `9.72 GiB` | `9.20 GiB` | `39.25 GiB` (`1.77 GB/s`) | `199,219/s` | `10.2 ms` (`0`) |
| `Swap-MoE` (`--expert-cache-size 4500 +prefetch`) | `2.7 tok/s` | `3.5 t/s` | `75.1 s` | `8.97 GiB` | `8.05 GiB` | `43.42 GiB` (`1.61 GB/s`) | `160,577/s` | `8.7 ms` (`0`) |
| `Swap-MoE` (`--expert-fixation 4 +prefetch`)* | `3.7 tok/s` | `1.4 t/s` | `98.0 s` | `9.82 GiB` | `9.02 GiB` | `43.55 GiB` (`0.86 GB/s`) | `131,288/s` | `11.5 ms` (`0`) |
| **`mnemonic v6.0` (exact same orig file, `4500M`, lossless)** | **`6.1 tok/s`** | **`16.5 t/s`** | **`32.5 s`** | **`7.47 GiB`** | `7.46 GiB` | `27.52 GiB` (**`2.23 GB/s`**) | **`15,637/s`** | `8.4 ms` (**`0`**) |
| **`mnemonic v6.0` (`V2a + 65k MTP`, `4250M`, lossless top-8)** | **`7.0 tok/s`** | `10.2 t/s` | `32.5 s` | **`7.40 GiB`** | **`1.14 GiB`** | `26.86 GiB` (`1.63 GB/s`) | **`9,282/s`** | `8.6 ms` (**`0`**) |
| **`mnemonic v6.0` Balanced (`V2a + 65k + Tail p=0.88`, `4250M`)** | **`7.7 tok/s`** | `11.3 t/s` | `28.6 s` | **`7.82 GiB`** | **`1.13 GiB`** | `22.77 GiB` (`1.69 GB/s`) | **`7,750/s`** | `7.6 ms` (**`0`**) |
| **`mnemonic v6.0` Turbo-8G (`E6 Q3_K + 65k + Tail p=0.88`, `4450M`)** | **`10.2 tok/s`** | **`14.4 t/s`** | **`22.9 s`** | **`7.63 GiB`** | **`1.07 GiB`** | **`14.41 GiB`** (`1.46 GB/s`) | **`6,571/s`** | `9.1 ms` (**`0`**) |

> **Why `Swap-MoE` Thrashing Happens on Windows:** `Swap-MoE` layers `VirtualUnlock` + `PrefetchVirtualMemory` on top of OS `mmap`. Under tight Windows RAM budgets (`mem_load = 89–92%`), OS eviction fights `PrefetchVirtualMemory`, driving **`160K–215K` hard page-faults/s**, **`39–53 GiB` total SSD reads** (`2×–3×` read amplification), and **`8.0–9.2 GiB` Standby bloat**. `mnemonic v6.0` bypasses the OS page cache completely with Win32 IOCP `FILE_FLAG_NO_BUFFERING`, achieving up to **`3.78×` higher decode (`10.2` vs `2.7 tok/s`), `3.28×` faster wall-clock (`22.9 s` vs `75.1 s`), `3.0×` less SSD read (`14.4` vs `43.4 GiB`), and `8.6×` less Standby RAM (`1.07` vs `9.20 GiB`)**.

### 1.3 `MiniCPM5-15B-A2.5B` (`E5 C2`, `7.96 GiB` GGUF) — Busy 16 GB PC (`4.5 GiB` Limiter, `n=160`)

| Engine & Configuration | Decode (`tg`) | Prefill (`pp`) | Wall Clock | Peak WS | Peak Standby | Hard Faults/s | UI Max (`>16.6ms` drops) | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stock `llama.cpp` (`mmap -nr`, `-t 4`) | `8.4 tok/s` | `6.6 t/s` | `34.5 s` | `6.28 GiB` | `6.32 GiB` | `115,469/s` | **`338.1 ms` (`1` FREEZE!)** | `e2b5b8068e425fb7` |
| **`mnemonic v6.0` (`3100M`, Lossless `top-16`)** | **`11.0 tok/s`** | **`25.0 t/s`** | **`20.4 s`** | **`3.97 GiB`** | `2.35 GiB` | **`3,665/s`** | **`7.9 ms` (`0` drops)** | **`e2b5b8068e425fb7` (EXACT)** |
| **`mnemonic v6.0` (`3100M` + Dynamic Tail-Skip `p=0.85`)** | **`15.1 tok/s`** | **`30.2 t/s`** | **`15.2 s`** | **`3.97 GiB`** | **`0.96 GiB`** | **`422/s`** | **`6.5 ms` (`0` drops)** | `b80203460f7e24a1` |

> **Result:** In `3.97 GiB` fixed RAM (`-2.31 GiB` less than stock spill), `mnemonic v6.0` delivers **`1.80×` decode**, **`4.58×` prefill (`TTFT`)**, **`2.27×` faster wall-clock**, **`6.6×` less Standby**, and **`52×` lower worst-case Windows UI latency (`6.5 ms` vs `338.1 ms` freeze)**.

---

## 2. 4,096-Token KLD Quality Audit: `Swap-MoE --expert-fixation` vs. `mnemonic v6.0` Dynamic Tail-Skip

**Raw JSONs:** [`benchmarks/h2h_competitors.json`](benchmarks/h2h_competitors.json) & [`benchmarks/v60_prefill_and_kld.json`](benchmarks/v60_prefill_and_kld.json) · Metric: `llama-perplexity --kl-divergence` over `eval_kld_corpus.txt` (`4,096` tokens, English + Code + Russian).

### 2.1 `Qwen4-35B-A3B` (`k_train = 8`, `LLAMA_MOE_NORM_K2 = 8`)

| Method / Variant | Base PPL | Variant PPL | ΔPPL (%) | Mean KLD | 99% KLD | Same Top-1 | Avg `k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Swap-MoE --expert-fixation 2` *(orig)* | `5.7450` | **`95.8851`** | **`+1,569.0%`** | **`3.1716`** | `12.1616` | **`36.47%`** | `8.00` (pinned) |
| `Swap-MoE --expert-fixation 4` *(orig)* | `5.7450` | **`95.7374`** | **`+1,566.5%`** | **`3.1566`** | `12.0751` | **`35.93%`** | `8.00` (pinned) |
| `mnemonic` Static `top-6 (k2=8)` *(V2a)* | `5.7178` | `5.8173` | `+1.74%` | `0.0772` | `0.6722` | `87.16%` | `6.00` |
| **`mnemonic v6.0` Dynamic Tail `top_p=0.92, min=4`** *(V2a)* | `5.7178` | `5.7849` | `+1.17%` | **`0.0291`** | **`0.2855`** | **`91.77%`** | `7.69` |
| **`mnemonic v6.0` Dynamic Tail `top_p=0.88, min=4`** *(V2a)* | `5.7178` | **`5.7831`** | **`+1.14%`** | **`0.0422`** | **`0.4027`** | **`90.25%`** | `6.95` |
| **`mnemonic v6.0` Dynamic Tail `top_p=0.85, min=4`** *(V2a)* | `5.7178` | `5.8102` | `+1.62%` | **`0.0490`** | `0.4489` | `88.09%` | `6.81` |
| `mnemonic v6.0` Relative Threshold `tau=0.35, min=4` *(V2a)* | `5.7178` | `5.8045` | `+1.52%` | `0.0511` | `0.5524` | `88.28%` | `7.06` |
| `mnemonic v6.0` `E6 Q3_K` (`top-8`, `-6.92 GiB`) | `5.7178` | `5.8787` | `+2.81%` | `0.1120` | `0.9692` | `80.49%` | `8.00` |
| **`mnemonic v6.0` `E6 Q3_K` + Dynamic Tail `top_p=0.88`** | `5.7178` | `5.9762` | `+4.52%` | **`0.1202`** | **`0.9416`** | **`81.47%`** | `6.95` |
| `mnemonic v6.0` `E6 Q3_K` + Static `top-6` | `5.7178` | `6.0083` | `+5.08%` | `0.1460` | `1.2013` | `78.97%` | `6.00` |

> **Why `Swap-MoE --expert-fixation` Collapses:** Pinning a batch chunk to token 0's experts forces every subsequent token in a `512`-token prefill/eval block through the wrong experts (`Mean KLD 3.16–3.17`). By contrast, `mnemonic v6.0`'s per-token Dynamic Tail-Skip (`top_p=0.88, k2=8`) delivers **`75×` lower KLD** than `Swap-MoE fixation` and **`-45.4%` lower KLD** than static `top-6` (`0.0422` vs `0.0772`).

### 2.2 `MiniCPM5-15B-A2.5B` (`E5 C2`, `k_train = 16`, `LLAMA_MOE_NORM_K2 = 16`)

| Method / Variant | Base PPL | Variant PPL | ΔPPL (%) | Mean KLD | 99% KLD | Same Top-1 | Avg `k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static `top-12 (k2=16)` | `8.1154` | `8.1841` | `+0.85%` | `0.0740` | `0.6009` | `86.86%` | `12.00` |
| **`mnemonic v6.0` Dynamic Tail `top_p=0.90, min=8`** | `8.1154` | **`8.1465`** | **`+0.38%`** | **`0.0392`** | **`0.2901`** | **`89.80%`** | `13.15` |
| **`mnemonic v6.0` Dynamic Tail `top_p=0.88, min=8`** | `8.1154` | `8.1992` | `+1.03%` | `0.0561` | `0.5724` | `88.63%` | `12.59` |
| **`mnemonic v6.0` Dynamic Tail `top_p=0.85, min=8` (Winner)** | `8.1154` | `8.2109` | `+1.18%` | **`0.0718`** | `0.6370` | **`87.30%`** | **`11.80`** |
| `mnemonic v6.0` Dynamic Tail `top_p=0.80, min=8` | `8.1154` | `8.6169` | `+6.18%` | `0.1255` | `1.1425` | `84.46%` | `10.57` |

> **Pareto Dominance:** `top_p=0.85, min=8` (`avg_k=11.80`) strictly dominates static `top-12`: **lower KLD (`0.0718` vs `0.0740`)**, **higher Top-1 agreement (`87.30%` vs `86.86%`)**, AND **faster live SSD decode** (`17.5/17.3` vs `16.8/17.1 tok/s` in `5.45 GiB` WS; `15.4` vs `14.3 tok/s` prose in `3.97 GiB` WS).

---

## 3. Phase B1: `mnemonic v6.0` Engine Upgrades

**Raw JSON:** [`benchmarks/v60_prefill_and_kld.json`](benchmarks/v60_prefill_and_kld.json)

### 3.1 4K Long-Prompt Prefill (`QD=6`, `N_PREFILL_RING=12` + `ub=2048`)
All 3 configs per model produced **100% identical SHA-256 output hashes** (`64d2525ac2d256e3` on `MiniCPM5`; `2078ce10ceb5d617` on `Qwen4`).

| Model (NVMe Tier) | Config | Prefill (`pp`) | Wall Clock | Prefill SSD Read | Prefill I/O Wait | Peak WS | UI Drops |
|---|---|---:|---:|---:|---:|---:|---:|
| `MiniCPM5` (`3100M` SSD) | `v5.4` (`QD=2, ub=512`) | `40.8 tok/s` | `151.4 s` | `64.80 GiB` | `462.3 ms` | `4.25 GiB` | `0` |
| `MiniCPM5` (`3100M` SSD) | `v6.0` (`QD=6, ub=512`) | `44.0 tok/s` | `140.2 s` | `64.80 GiB` | `1.6 ms` (**`289×`↓**) | `4.25 GiB` | `0` |
| **`MiniCPM5` (`3100M` SSD)** | **`v6.0` (`QD=6, ub=2048`)** | **`48.5 tok/s` (`+18.9%`)** | **`130.9 s`** | **`16.89 GiB` (`3.84×`↓)** | **`0.0 ms`** | `4.66 GiB` | **`0`** |
| `Qwen4 V2a` (`4250M` SSD) | `v5.4` (`QD=2, ub=512`) | `34.7 tok/s` | `194.4 s` | `161.18 GiB` | `15,824.9 ms` | `6.97 GiB` | `2` |
| `Qwen4 V2a` (`4250M` SSD) | `v6.0` (`QD=6, ub=512`) | `38.1 tok/s` | `177.4 s` | `161.18 GiB` | `3,460.7 ms` | `6.97 GiB` | `0` |
| **`Qwen4 V2a` (`4250M` SSD)** | **`v6.0` (`QD=6, ub=2048`)** | **`40.3 tok/s` (`+16.1%`)** | **`167.8 s`** | **`57.97 GiB` (`2.78×`↓)** | **`839.2 ms` (`18.9×`↓)** | `7.29 GiB` | **`0`** |

### 3.2 `Qwen4-35B-A3B` Live Decode & Honest DDR4-3200 Physical Ceiling Analysis (`FR-Spec 65k` MTP, `-t 5 KMP_BLOCKTIME=1`)

| Variant & RAM Tier | Mode | Prose `tg` | Code `tg` | Peak WS | Hit+PF | Decode Wait | UI Drops |
|---|---|---:|---:|---:|---:|---:|---:|
| `V2a` Full-RAM (`24.5–25.7 GiB`) | Lossless `top-8` / Static `top-6` | `12.5` / `13.3 tok/s` | `12.8 tok/s` | `25.24 GiB` | — | — | `2` / `0` |
| `V2a` Full-RAM (`24.5 GiB`) | Dynamic Tail `top_p=0.88` | `13.1 tok/s` | `13.0 tok/s` | `24.55 GiB` | — | — | `0` |
| `V2a` `8G` Tier (`4250M` SSD) | Lossless `top-8` | `8.7 tok/s` | `8.2 tok/s` | `7.84 GiB` | `79.3%` | `27.0 ms` | **`0`** |
| `V2a` `8G` Tier (`4250M` SSD) | Dynamic Tail `top_p=0.88` / `0.85` | `9.1` / `9.3 tok/s` | `8.6 tok/s` | `7.84 GiB` | `82.5%` | `21.4 ms` | **`0`** |
| `E6 Q3_K` Full-RAM (`12.3 GiB`) | `top-8` / Dynamic Tail `top_p=0.88` | `12.0` / `11.8 tok/s` | `12.0` / `11.9 tok/s` | `12.34 GiB` | — | — | `0` |
| **`E6 Q3_K` `8G` Tier (`4450M` SSD)** | **`top-8` (all 8 experts)** | **`9.8 tok/s`** | **`10.4 tok/s`** | **`7.81 GiB`** | **`85.2–86.9%`** | **`14.4–16.3 ms`** | **`0`** |
| **`E6 Q3_K` `8G` Tier (`4450M` SSD)** | **Dynamic Tail `top_p=0.88` / `0.85`** | **`10.5` / `11.0 tok/s`** | **`11.0 tok/s`** | **`7.81 GiB`** | **`86.1–87.0%`** | **`13.5–14.6 ms`** | **`0`** |

> **Why `Qwen4-35B` Caps Near `11–13 tok/s` on DDR4-3200:** Even with **100% of weights in RAM**, `Qwen4-35B-A3B` ceilings at `12.0–13.3 tok/s` on Dual-Channel DDR4-3200 (`~40 GB/s`) because each token reads `~3.04 GiB` of active weights (30 DeltaNet layers + `hc_*` + 8 routed experts). Achieving **`10.5–11.0 tok/s` inside `7.81 GiB` RAM** reaches **`87.5%–91.7%` of the physical `E6` Full-RAM DDR4 ceiling** (`12.0 tok/s`). Reaching **`19–21 tok/s`** on `Qwen4-35B` requires DDR5-5600/6000 (`~75–85 GB/s` bandwidth), to be measured on upcoming multi-rig hardware.

### 3.3 Adaptive MTP Gating (`Qwen4 V2a`, Cold `2400M` SSD) & SHA-256 Bit-Exactness
- **Adaptive MTP (`cold 2400M` SSD):** `NO-SPEC = 5.7 tok/s` (`35.9 s`, `4` UI drops) → `FR-Spec 65k MTP n=1 always-on = 6.8 tok/s (+19.3%, 33.2 s, 0 drops)` → `Adaptive 0.70 = 6.7 tok/s (32.8 s, hit+pf 68.0% → 70.4%, 0 drops)` → `Adaptive 0.60 = 6.8 tok/s (32.8 s, 0 drops)`.
- **SHA-256 Bit-Exactness (`v6.0` additions — 0 mismatches across 100+ total runs):**
  - `MiniCPM5` Full-RAM vs `4600M` SSD vs `3100M` SSD: matched bit-for-bit across `lossless_top16` (`3149b6da3539a995`, `d929a14796234ef0`, `bf001716ca1747c9`), `static_top12` (`f09db41ae1961dea`, `5d31ed337204167d`), `tail_topp0.90/0.85/0.80` (`05810351b58d2b21`, `0bc2256e7d250aae`, `d559a5c543112b17`, `64bb88cbf5b2367d`), and 4K prefill (`64d2525ac2d256e3`).
  - `Qwen4 V2a` (`-nr` kernel parity): Full-RAM vs `4250M` SSD matched bit-for-bit (`7b9e2655896e3ee2`); 4K prefill 3-way match (`2078ce10ceb5d617`). `E6 Q3_K` Full-RAM vs `4450M` SSD matched bit-for-bit (`ed611aa7747706a2`, `f378fab76520c44f`, `b30570a444106158`, `55cfb94f1576250a`).

---

## 4. Phase B2 & C: `mnemo-kv v2.0` Live `16K–32K` Speed & Real End-to-End RULER

**Raw JSONs:** [`benchmarks/v20_live_kv.json`](benchmarks/v20_live_kv.json) · [`benchmarks/v20_ruler_eval.json`](benchmarks/v20_ruler_eval.json)  
**Engine Upgrades (`mnemo-kv v2.0`):** `Quest alpha=0.25` + `(b+1)` co-fetch · Group-32 `Q8_0` KV + `Sparse-V` skip (`1.88×` smaller RAM/NVMe) · Cross-step 1-hop `(p+1, p-1)` async neighbor prefetch · Density-ranked Native QSA paging for `Qwen4-35B-A3B` (`12/12` C++ unit tests PASS).

### 4.1 Live `llama.cpp` Speed & Memory (`MiniCPM5` & `Qwen4-35B` Native QSA)

| Model & Context | Configuration | Prefill (`pp`) | Decode (`tg`) | Peak WS | RAM Hit | Prefetch / Sync Reads | SSD Rd / Wr | `io_wait` | NIAH |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `MiniCPM5 16K` | Stock `llama.cpp` FP16 | `66.8 t/s` | `5.7 tok/s` | `8.28 GiB` | — | — | `0` | — | PASS |
| `MiniCPM5 16K` | Stock `llama.cpp` Q8_0 `-fa on` | `20.6 t/s` | `4.4 tok/s` | `8.08 GiB` | — | — (`130` UI drops!) | `0` | — | PASS |
| `MiniCPM5 16K` | **`mnemo-kv v2.0` FP16** | **`77.9 t/s`** | **`11.2 tok/s` (`1.96×`)** | `7.93 GiB` | `87.4%` | `1,044` / `3,784` | `150.9 / 314.8 MiB` | `225.1 ms` | **PASS** |
| **`MiniCPM5 16K`** | **`mnemo-kv v2.0` Q8_0 Sparse-V** | **`77.4 t/s`** | **`11.5 tok/s` (`2.02×` / `2.61×` vs Q8)** | **`7.90 GiB`** | **`87.8%`** | **`1,059` / `3,674`** | **`92.4 / 196.4 MiB`** | `237.1 ms` | **PASS** |
| `MiniCPM5 32K` | Stock `llama.cpp` FP16 | `42.7 t/s` | `3.1 tok/s` | `8.73 GiB` | — | — | `0` | — | PASS |
| `MiniCPM5 32K` | **`mnemo-kv v2.0` FP16** | **`56.7 t/s`** | **`8.6 tok/s` (`2.77×`)** | `8.04 GiB` | `84.5%` | `1,132` / `14,451` | `487.0 / 632.1 MiB` | `709.1 ms` | **PASS** |
| **`MiniCPM5 32K`** | **`mnemo-kv v2.0` Q8_0 Sparse-V** | **`56.1 t/s`** | **`9.1 tok/s` (`2.94×`)** | **`7.98 GiB`** | **`84.6%`** | **`1,129` / `14,343`** | **`302.2 / 394.4 MiB`** | `673.2 ms` | **PASS** |
| **`MiniCPM5 32K`** | **`mnemonic 4600M` + `mnemo-kv v2.0 Q8_0`** | `47.5 t/s` | **`6.1 tok/s` (`1.97×` vs Full-RAM!)** | **`5.65 GiB` (`-3.08 GiB`!)** | **`84.6%`** | `1,129` / `14,343` | `302.2 / 394.4 MiB` | `719.7 ms` | **PASS** |
| `Qwen4 16K` (`4250M` MoE) | Stock Native QSA FP16 | `44.6 t/s` | `5.0 tok/s` | `7.10 GiB` | — | — | `0` KV | — | PASS |
| `Qwen4 16K` (`4250M` MoE) | **`mnemo-kv v2.0` Native QSA FP16** | `43.1 t/s` | **`5.4 tok/s` (`+8.0%`)** | `6.88 GiB` | **`94.9%`** | `540` / `1,190` | `108.1 / 238.2 MiB` | **`94.9 ms`** | **PASS** |
| **`Qwen4 16K` (`4250M` MoE)** | **`mnemo-kv v2.0` Native QSA Q8_0** | `41.7 t/s` | **`5.5 tok/s` (`+10.0%`)** | **`6.84 GiB`** | **`95.0%`** | `540` / `1,173` | **`60.2 / 134.0 MiB`** | **`100.8 ms`** | **PASS** |
| `Qwen4 32K` (`4250M` MoE) | Stock Native QSA FP16 | `42.2 t/s` | `6.0 tok/s` | `7.51 GiB` | — | — | `0` KV | — | PASS |
| `Qwen4 32K` (`4250M` MoE) | `mnemo-kv v2.0` Native QSA Q8_0 | `41.3 t/s` | `5.5 tok/s` | **`6.98 GiB` (`-0.53 GiB`)** | **`92.7%`** | `1,620` / `5,165` | `238.5 / 281.6 MiB` | `320.1 ms` | *(`n=32` verbose cutoff)* |

> **Notes:**  
> 1. Stock `llama.cpp` CPU Q8_0 KV (`-fa on -ctk q8_0 -ctv q8_0`) suffered a severe `-3.2×` prefill regression (`66.8 → 20.6 t/s`) and `130` UI drops, while `mnemo-kv v2.0 Q8_0` achieved `77.4 t/s` prefill and `11.5 tok/s` decode (`2.61×` faster).  
> 2. On `Qwen4-35B` Native QSA, density-ranked page selection cut sync NVMe reads **`55.6×`** (`66,148 → 1,190`) and `io_wait` **`52×`** (`4,932 ms → 94.9 ms`). In the `32K` quick smoke run (`n_predict=32`), `q4_32k_mnemo_qsa_q8` produced a verbose preamble that hit the 32-token cap before printing the catalog ID; see Section 4.2 for the full 4-family RULER accuracy proof.

### 4.2 Real End-to-End `16K–32K` RULER Evaluation (4 Task Families, `n_predict=64`)
Tasks: **S-NIAH** (single needle @ 50% depth), **MK-NIAH** (2 needles @ 22% & 78% depth among 4 distractors), **VT-4hop** (4-hop variable tracking `ALPHA → BETA → GAMMA → OMEGA` across 15%/40%/65%/85% depth), **CWE-top5** (top-5 most frequent tag words dispersed uniformly across the full context).

| Model & Context | Engine | S-NIAH | MK-NIAH | VT-4hop | CWE-top5 | **Mean RULER** | Decode (`tg`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `MiniCPM5 16K` | Stock Dense FP16 | `1.00` | `1.00` | `1.00` | `1.00` | `100.0%` | `7.4–7.7 tok/s` |
| `MiniCPM5 16K` | `mnemo-kv v1.x` (`alpha=1.0`, no co-fetch) | `1.00` | **`0.00` (FAIL!)** | `1.00`* | `1.00` | **`75.0%`** | `14.8–15.3 tok/s` |
| `MiniCPM5 16K` | **`mnemo-kv v2.0` FP16 (`alpha=0.25 + b+1`)** | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`12.0–13.8 tok/s`** |
| **`MiniCPM5 16K`** | **`mnemo-kv v2.0` Q8_0 Sparse-V** | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`8.6–13.4 tok/s`** |
| `Qwen4-35B 16K` | Stock Native QSA FP16 (`4250M` MoE) | `1.00` | `1.00` | `1.00` | `1.00` | `100.0%` | `5.9–6.8 tok/s` |
| **`Qwen4-35B 16K`** | **`mnemo-kv v2.0` Native QSA Q8_0 (25/75 NVMe)** | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`6.4–6.9 tok/s`** |
| `MiniCPM5 32K` | Stock Dense FP16 | — | `1.00` | `1.00` | `1.00` | `100.0%` | `4.7 tok/s` (`307–328 s`) |
| `MiniCPM5 32K` | `mnemo-kv v1.x` (`alpha=1.0`, no co-fetch) | — | `1.00` | `1.00`* | **`0.40` (COLLAPSE!)** | **`80.0%`** | `12.1–13.0 tok/s` |
| **`MiniCPM5 32K`** | **`mnemo-kv v2.0` Q8_0 Sparse-V** | *(PASS in §4.1)* | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`10.6–10.9 tok/s` (`278–292 s`)** |

> `*` Note: On `VT-4hop`, `v1.x` skipped `VAR_GAMMA` in its reasoning chain (`VAR_OMEGA = VAR_BETA = VAR_ALPHA`), whereas `mnemo-kv v2.0` traced all 4 hops identically to Dense FP16 (`VAR_OMEGA = VAR_GAMMA = VAR_BETA = VAR_ALPHA = 73915`) and solved `16K MK-NIAH` (`0% → 100%`) and `32K CWE-top5` (`40% → 100%`) cleanly while running **`2.3×` faster decode** and **faster total wall-clock** (`278–292 s` vs `307–328 s`) than Dense FP16!

---

## 5. `mnemonic v6.1` + `mnemo-kv v2.1`: Runtime Turbo on Q4, Steady `4K` Context & `18/18` RULER

**Raw JSON:** [`benchmarks/v61_turbo_kv21.json`](benchmarks/v61_turbo_kv21.json)

> **Product Principle — Runtime Modes vs. Model Quantization:**  
> In `v6.1`, **Runtime Turbo** (`Cache-Aware Cold Tail-Skip` + early NVMe dispatch + `mnemo-kv v2.1 K8V4/Adaptive`) operates strictly on the **EXACT SAME Q4 GGUF file** (`Qwen4 V2a`, `MiniCPM5 C2`) — zero model re-quantization required. Switching base weights to `Q3_K` (`E6` / `C3`) remains a separate model-quant choice.

### 5.1 Runtime Turbo Mode on the Exact Same Q4 Model (`64–128` Context + `4,096`-Token KLD Audit)

| Model & Tier (Exact Same Q4 File) | Runtime Mode | Prose / Code `tg` | Peak WS | `hit+pf` | `decode_wait` | Avg `k` | UI Drops | `4K` Cold-SSD KLD Audit |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen4 V2a + 65k MTP` (`4250M`) | `Lossless top-8` | `7.9 / 8.0 tok/s` | `7.84 GiB` | `77.2–79.3%` | `32.1–35.2 ms` | `8.00` | **`0`** | `PPL 5.7444` *(base)* |
| `Qwen4 V2a + 65k MTP` (`4250M`) | `Balanced` (`p=0.88, min=4`) | `9.0 / 8.4 tok/s` | `7.84 GiB` | `79.8–82.5%` | `23.7–26.0 ms` | `6.93` | **`0`** | `ΔPPL +1.14%, KLD 0.0422` *(§2.1)* |
| **`Qwen4 V2a + 65k MTP` (`4250M`)** | **`Turbo-A` Cache-Aware** (`hot 0.90/5, cold 0.72/4`) | **`9.5 / 9.4 tok/s`** | **`7.84 GiB`** | **`84.0–85.1%`** | **`18.7–18.8 ms`** | `6.87–6.91` | **`0`** | **`PPL 5.7998 (+0.96%!), KLD 0.0962, Top1 84.85%`** |
| **`Qwen4 V2a + 65k MTP` (`4250M`)** | **`Turbo-B` Cache-Aware** (`hot 0.84/4, cold 0.62/3`) | **`9.8 / 10.0 tok/s`** | **`7.84 GiB`** | **`86.7–86.8%`** | **`15.7–15.8 ms`** | `6.45–6.46` | **`0`** | `PPL 5.9826 (+4.15%), KLD 0.1504, Top1 82.01%` |
| `MiniCPM5 C2` (`4600M`, `-t 4 -nr`) | `Lossless` / `Balanced` (`p=0.85`) | `11.3–11.6` / `16.7–17.0` | `5.50 GiB` | `92.9–94.9%` | `20.4–22.5` / `8.5 ms` | `16` / `11.9` | `1` / **`0`** | `Balanced: ΔPPL +1.18%, KLD 0.0718` |
| `MiniCPM5 C2` (`4600M`, `-t 4 -nr`) | **`Turbo-A`** / **`Turbo-B`** Cache-Aware | **`18.0 / 15.8`** / **`17.7 / 18.2`** | `5.50 GiB` | **`96.7–96.9%`** | **`5.2–6.3 ms`** | `12.5` / `11.1` | **`0`** / `1` | *See MiniCPM5 `cold_min_k >= 8` rule below* |
| `MiniCPM5 C2` (`3100M`, `-t 4 -nr`) | `Lossless` / `Balanced` (`p=0.85`) | `11.5–11.6` / `14.4–13.1` | `4.02 GiB` | `86.0–90.9%` | `19.0–21.5` / `14.3–15.5 ms` | `16` / `11.9` | **`0`** | — |
| `MiniCPM5 C2` (`3100M`, `-t 4 -nr`) | **`Turbo-A`** / **`Turbo-B`** Cache-Aware | **`15.3 / 14.6`** / **`14.8 / 15.9`** | `4.02 GiB` | **`94.4–95.1%`** | **`7.9–10.4 ms`** | `12.5` / `11.2` | **`0`** | *Full-RAM `p=0.82, min=8`: `ΔPPL +3.49%, KLD 0.1003`* |

> **Critical KLD Safety Finding (`MiniCPM5`):** On `Qwen4-35B`, `Turbo-A` achieves **`9.4–9.5 tok/s` on Q4** with only **`+0.96%` ΔPPL (`KLD 0.0962`)** even on a cold SSD cache, and `Turbo-B` hits **`10.0 tok/s` on Q4 inside `7.84 GiB` RAM**. On `MiniCPM5` (`k_train = 16`), setting `cold_min_k < 8` (`6` or `5`) caused cold-start KLD spikes (`+14.93%` at `avg_k=9.79`, `+28.80%` at `avg_k=8.41`), whereas keeping **`min_k >= 8`** (`p=0.82, min=8`, `avg_k=11.05`) holds clean **`ΔPPL +3.49%, KLD 0.1003, Top1 84.85%`**. Safe production `MiniCPM5` Turbo therefore enforces **`cold_min_k >= 8`**.

### 5.2 True Steady-State `4,000`-Token Context (`n_gen=128`, `0` UI Drops Across All 14 Runs)

| Model & Tier | Configuration (Stock KV vs `mnemo-kv v2.1 K8V4`) | Prefill (`pp`) | Decode (`tg`) | Peak WS | `hit+pf` / `decode_wait` | UI Drops |
|---|---|---:|---:|---:|---|---:|
| `MiniCPM5` (`3100M` SSD) | `Lossless` (`v6.0` LFU → **`v6.1` Prefill-LFU**) | `58.0 → 59.2 t/s` | `8.8 → 8.9 tok/s` | `4.65 GiB` | `85.6%` · `26.50 → 24.45 ms` | **`0`** |
| `MiniCPM5` (`3100M` SSD) | `Balanced` / `Turbo-A` (Stock FP16 KV) | `63.1 / 62.0 t/s` | **`10.1 / 10.1 tok/s`** | `4.65 GiB` | `93.0%` · **`13.17 ms`** | **`0`** |
| `MiniCPM5` (`4600M` SSD) | `Lossless` / `Turbo-A` (Stock FP16 KV) | `57.4 / 61.0 t/s` | `9.9 / 10.9 tok/s` | `6.13 GiB` | `95.6%` · `10.11 ms` | **`0`** |
| **`MiniCPM5` (`4600M` SSD)** | **`Turbo-A + mnemo-kv v2.1 K8V4`** | **`66.1 t/s`** | **`14.1 tok/s` (`+29.4%`!)** | **`5.62 GiB` (`-0.51 GiB`)** | `KV RAM hit 100.0%, io 0.0 ms` | **`0`** |
| `MiniCPM5` (Full-RAM) | `Lossless` / `Balanced` (Stock FP16 KV) | `62.6 / 68.3 t/s` | `11.9 / 13.0 tok/s` | `8.54 GiB` | — | **`0`** |
| **`MiniCPM5` (Full-RAM)** | **`Lossless + mnemo-kv v2.1 K8V4`** | **`75.6 t/s`** | **`16.9 tok/s` (`+42.0%`!)** | **`8.02 GiB` (`-0.52 GiB`)** | `KV RAM hit 100.0%, io 0.0 ms` | **`0`** |
| `Qwen4 V2a + 65k` (`4250M`) | `Lossless` (`v6.0` LFU → **`v6.1` Prefill-LFU**) | `42.7 → 44.4 t/s` | **`7.7 → 8.1 tok/s` (`+5.2%` free!)** | `8.96 GiB` | `76.9%` · `35.36 → 31.89 ms` | **`0`** |
| **`Qwen4 V2a + 65k` (`4250M`)** | `Balanced` / **`Turbo-A`** (`ub=2048`) | `45.6 / 40.6 t/s` | `8.5` / **`9.0 tok/s`** | `8.96 GiB` | `80.6%` · **`24.30 ms`** | **`0`** |

### 5.3 `mnemo-kv v2.1` Live `16K–32K` Speed & `18/18` (`100.0%`) Real End-to-End RULER

**Engine Upgrades (`mnemo-kv v2.1`, `15/15` C++ unit tests PASS):** GQA+Token-Tiled Multi-Query AVX2 Attention + 1-to-1 parallel `SpinThreadPool` + Parallel GQA-Tiled `QuestIndex` (`2.02×` faster 32K microbench: `1,197.7 → 592.5 µs`, `14.88×` vs `v2.0` Dense) · Asymmetric `K8V4` (`28 KiB` pages, `2.29×` smaller than FP16) · Score-Adaptive per-layer budget (`top_p=0.75`) · Speculative MTP (`n<=4`) cross-step prefetch & rollback.

| Model & Context | Configuration | Prefill (`pp`) | Decode (`tg`) | Peak WS | Real RULER (`18/18` = `100.0%` PASS) |
|---|---|---:|---:|---:|---|
| `MiniCPM5 16K` | **`mnemo-kv v2.1 K8V4`** (`4T`) | `68.0 t/s` | **`12.2 tok/s`** (`0` UI drops) | `7.88 GiB` | **`4/4` (`100%`)**: `S 13.0, MK 10.4, VT 12.1, CWE 11.7` |
| **`MiniCPM5 16K`** | **`mnemo-kv v2.1 K8V4 + Adaptive 0.75`** | `68.9–80.6 t/s` | **`11.5–16.1 tok/s` (`2.1×` vs Dense)** | `7.88 GiB` | **`4/4` (`100%`)**: `S 11.5,` **`MK 16.1, VT 15.9, CWE 13.3`** |
| `MiniCPM5 16K` | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | `57.3 t/s` | **`8.7 tok/s` (`1.53×` vs Stock Full-RAM)** | **`5.56 GiB`** | `hit 85.0%, 101.6/178.1 MiB rd/wr` |
| **`MiniCPM5 32K`** | **`mnemo-kv v2.1 K8V4`** (`+ Adaptive 0.75`) | `52.2–63.6 t/s` | **`9.5–11.9 tok/s` (`3.06×` vs Stock `3.1`)** | `7.96 GiB` | **`6/6` (`100%`)**: `MK 11.4/11.3, VT 10.1/11.4, CWE 11.9/10.3` |
| `MiniCPM5 32K` | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | `50.6 t/s` | **`7.5 tok/s` (`+23%` vs v2.0 `6.1`, `2.42×` vs Stock)** | **`5.63 GiB`** | `hit 81.9%, io 836 ms, 5 drops` |
| **`Qwen4-35B 16K`** | **`v2.1 Native QSA K8V4 + 65k MTP + Turbo-A`** | `39.7–43.7 t/s` | **`7.1–8.0 tok/s` (`+44%` vs Stock `5.0`)** | `8.19 GiB` | **`4/4` (`100%`)**: `S 7.1,` **`MK 8.0, VT 7.4, CWE 7.7`** (`0` drops on MTP) |
| **`Qwen4-35B 32K`** | **`v2.1 Native QSA K8V4 + 65k MTP + Turbo-A`** | `39.1 t/s` | **`7.7 tok/s` (`+28.3%` vs Stock `6.0`, `+40%` vs v2.0)** | `8.36 GiB` | `wall 629.8 s` (beats Stock `648.6 s`!), `hit 91.8%` |

---

## 6. `mnemonic v6.2.0` + `mnemo-kv v3.0.0`: 4× Lower KV Overhead (`14.1–17.8 tok/s` at 32K) & Zero-Lag Windows EcoQoS

**Raw JSONs:** [`benchmarks/v62_kv30_speed_ruler.json`](benchmarks/v62_kv30_speed_ruler.json) · [`benchmarks/v62_zerolag_165hz.json`](benchmarks/v62_zerolag_165hz.json)

### 6.1 `mnemo-kv v3.0.0` Engine Upgrades (`16/16` C++ Tests PASS, 0 Warnings)
- **Cooperative `ggml-MT` (`n_tasks = GGML_N_TASKS_MAX`):** Eliminates secondary `SpinThreadPool` OS threads completely (zero oversubscription, zero `ggml_barrier` spin-fighting).
- **Offset-Binary Unsigned `K` (`vpxor 0x80` + 7-bit `Q in [-64..+64]`):** Removes **100% of `_mm256_sign_epi8`** from both the 4-query K-scan and Q8 Quest scoring kernels, halving live K YMM registers (`8 → 4`) to eliminate x86-64 register spills while preserving `cos = 0.999986` (`Q8_0`) / `0.995706` (`K8V4`).
- **Peak-First Page-Tiled 2-Pass Block-Max Softmax + 8-Wide AVX2 Minimax `fast_exp` + Bitmask Sparse-V Skip:** Evaluates intra-batch & recent tokens first to lock `m[q]` before scanning middle pages, skipping 90%+ of V dequantization blocks.
- **`LServe`-Style Temporal Step Reuse (`LLAMA_MNEMO_KV_STEP_REUSE = 4`):** Reuses selected page indices across 4 decode tokens (always forcing fresh Quest on decode step `0` after prefill, after `truncate`, and on every closed page), cutting Quest compute and NVMe sync wait by `~3×–4×`.

### 6.2 Live Steady-State `4K / 16K / 32K` Speed (`n_gen=64`, Zero-Lag `-t 3` MiniCPM5 / `-t 4` Qwen4)

| Model & Context | Configuration (`mnemo-kv v3.0 K8V4`) | Prefill (`pp`) | Decode (`tg`) | Peak WS | `attn` / `io_wait` | `ram_hit` | vs Stock / `v2.1` |
|---|---|---:|---:|---:|---|---:|---|
| `MiniCPM5 4K` | `5.56 GiB` SSD (`4600M`) + Pure-RAM `K8V4` (`-t 3`) | `65.1 t/s` | **`14.70 tok/s`** | `5.56 GiB` | **`2.28` / `0.00 ms/t`** | `100.0%` | **`1.75×` vs Stock Q8** (`8.4`) |
| `MiniCPM5 4K` | Full-RAM + Pure-RAM `K8V4` (`-t 3`) | `71.2 t/s` | **`15.30–19.40 tok/s`** | `7.84 GiB` | **`2.55–3.39` / `0.00 ms/t`** | `100.0%` | **`1.8×–2.3×` vs Stock Q8** |
| **`MiniCPM5 16K`** | **`5.57 GiB` SSD (`4600M`) + `20/80` NVMe Turbo (`-t 3`)** | **`73.3 t/s`** | **`14.50 tok/s`** | **`5.57 GiB`** | **`6.27` / `1.68 ms/t`** | **`94.3%`** | **`+66.7%` vs v2.1 (`8.7`) · `2.54×` vs Stock FR** |
| **`MiniCPM5 16K`** | **Full-RAM + `20/80` NVMe Lossless / Turbo (`-t 3`)** | **`84.5 t/s`** | **`17.00 tok/s`** | `7.96–8.00 GiB` | **`7.33–7.55` / `1.74 ms/t`** | **`94.7%`** | **`+39.3%` vs v2.1 (`12.2`) · `2.98×` vs Stock** |
| **`MiniCPM5 32K`** | **`5.64 GiB` SSD (`4600M`) + `20/80` NVMe Turbo (`-t 3`)** | **`74.6 t/s`** | **`14.10 tok/s`** | **`5.64 GiB`** | **`10.50` / `2.30 ms/t`** | **`91.2%`** | **`+88.0%` vs v2.1 (`7.5`) · `4.55×` vs Stock FR!** |
| **`MiniCPM5 32K`** | **Full-RAM + `20/80` NVMe Lossless (`-t 3`)** | `78.5 t/s` | **`14.30 tok/s`** | `8.07 GiB` | `14.79` / `2.84 ms/t` | `93.0%` | **`+50.5%` vs v2.1 (`9.5`) · `4.61×` vs Stock** |
| **`MiniCPM5 32K`** | **Full-RAM + `20/80` NVMe Turbo (`-t 3`)** | **`83.9 t/s`** | **`17.80 tok/s`** | **`8.04 GiB`** | **`10.43` / `2.22 ms/t`** | **`91.1%`** | **`+49.6%` vs v2.1 (`11.9`) · `5.74×` vs Stock `3.1`!** |
| **`Qwen4-35B 16K`** | **`4250M` SSD + `65k` MTP + `v3.0 QSA` Turbo (`-t 4`)** | `42.9 t/s` | **`9.10 tok/s`** | `8.18 GiB` | **`4.68` / `4.60 ms/t`** | `88.3%` | **`+82.0%` vs Stock `5.0`** |
| **`Qwen4-35B 32K`** | **`4250M` SSD + `65k` MTP + `v3.0 QSA` Turbo (`-t 4`)** | **`42.0 t/s`** | **`7.50 tok/s`** | `8.37 GiB` | **`9.05` / `7.31 ms/t`** | **`91.0%`** | **`+25.0%` vs Stock `6.0`** (Zero-Lag `-t 4`) |

### 6.3 Real End-to-End `16K–32K` RULER Verification (`mnemo-kv v3.0`, `StepReuse=4` + `adapt=0.75`: **`12/12` = `100.0%` PASS**)

| Model & Context | KV Mode (`20/80` NVMe) | `S-NIAH-50` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **Mean RULER** | Decode (`tg`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`MiniCPM5 16K`** | **`v3.0 K8V4 + StepReuse=4 + adapt=0.75` (`-t 3`)** | **`1.00`** (`14.6`) | **`1.00`** (`16.1`) | **`1.00`** (**`17.3`**) | **`1.00`** (`12.8`) | **`100.0%` (`4/4`)** | **`12.8–17.3 tok/s`** (`91.6–96.0%` hit) |
| **`MiniCPM5 32K`** | **`v3.0 K8V4 + StepReuse=4 + adapt=0.75` (`-t 3`)** | **`1.00`** (`13.6`) | **`1.00`** (**`15.2`**) | **`1.00`** (`13.5`) | **`1.00`** (`8.6`) | **`100.0%` (`4/4`)** | **`8.6–15.2 tok/s`** (`90.0–92.9%` hit) |
| **`Qwen4-35B 16K`** | **`v3.0 Native QSA K8V4 + 65k MTP` (`-t 4`, `4250M`)** | **`1.00`** (`5.5`) | **`1.00`** (`6.7`) | **`1.00`** (`5.7`) | **`1.00`** (`5.8`) | **`100.0%` (`4/4`)** | **`5.5–6.7 tok/s`** (`84.6–94.4%` hit) |

### 6.4 Active-Desktop 165 Hz DWM + Excel 1 MB Memcpy + NVMe Lag Audit (`v6.1.1` vs `v6.2.0`)
Concurrent probe running `DwmFlush` (165 Hz = `6.06 ms` target) + 12 MB strided 1 MB memory copy + 64 KB random NVMe reads during live `llama-server` generation (`part3_zerolag_165hz.json`):

| Configuration | Active-Load `tg` | 165 Hz DWM `p50` / `p99` | Excel 1 MB Copy `p50` / `p99` | NVMe 64 KB `p99` | Windows Policy |
|---|---:|---:|---:|---:|---|
| *Idle Desktop Baseline (no LLM)* | — | `6.04` / `10.39 ms` | `0.07` / `0.15 ms` | — | — |
| `MiniCPM5` `v6.1.1` (`-t 4`, `BelowNormal`, `0xFFC0`) | `12.79 tok/s` | `8.07` / `19.99 ms` | `0.10` / `0.35 ms` | `0.89 ms` | `BelowNormal` |
| **`MiniCPM5` `v6.2.0` (`-t 3`, `IDLE + EcoQoS`, `0xFF00`)** | `12.58 tok/s` | **`7.29` / `17.83 ms`** | **`0.09` / `0.29 ms`** | **`0.53 ms` (`-40%`)** | `IDLE + EcoQoS + MEM_VERY_LOW + 60µs barrier` |
| `Qwen4` `clang -t 5` (`IDLE + EcoQoS`, `0xFF00` — SMT oversub) | `4.31 tok/s` | `11.99` / `26.11 ms` | `0.12` / `0.26 ms` | `22.71 ms` | 5T on 4 physical cores (NO-GO) |
| **`Qwen4` `v6.2.0` (`clang -t 4`, `IDLE + EcoQoS`, `0xFF00`)** | **`7.22 tok/s`** | **`7.54` / `29.13 ms`** | **`0.11` / `0.33 ms`** | **`1.10 ms` (`20×`↓)** | 1T/core + `KMP_BLOCKTIME=1` + `EcoQoS` |

---

## 7. `mnemonic v6.3.0` + `mnemo-kv v4.0.0`: Sub-Linear `64K–256K` KV (`16.0 tok/s` @ `128K`), `Flint v1.1` 40B, `LFM2.5` E5 & `Qwen4` Turbo-3%

**Raw JSONs:** [`benchmarks/v63_kv40_ultralong_ruler.json`](benchmarks/v63_kv40_ultralong_ruler.json) · [`benchmarks/v63_flint_orig_calibration.json`](benchmarks/v63_flint_orig_calibration.json) · [`benchmarks/v63_lfm25_e5_and_flint_ablation.json`](benchmarks/v63_lfm25_e5_and_flint_ablation.json) · [`benchmarks/v63_qwen4_turbo3.json`](benchmarks/v63_qwen4_turbo3.json)

### 7.1 `mnemo-kv v4.0.0` Live `32K / 64K / 128K / 256K` Speed & Real RULER (`0` UI Drops Across All Runs)
**Upgrades (`20/20` C++ Tests PASS, 0 Warnings):** 2-level Hierarchical Quest (`SUPER_PAGES=8` super-page bounding boxes) · Constant-budget cap (`max_budget_pages = 64` Turbo / `96` Balanced) + `min_budget_pages` retrieval floor · `HiSparse` `max_ram_pages = 256` constant RAM cap · `FreeKV` cosine-guarded `step_reuse_interval = 6` (`cos = 0.85`) · Native `attn_sinks` softmax (`mnemo_kv_step_batch_sinks_mt_fp32`) for `Flint v1.1` ISWA.

| Model & Context | Configuration (`mnemo-kv v4.0` `20/80` NVMe) | Prompt Toks | Prefill (`pp`) | Steady Decode (`tg`) | Peak WS | `kv_attn` / `kv_io` | `ram_hit` | UI Drops | Live RULER Breakdown |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `MiniCPM5 32K` | `v3.0` baseline (`4600M` SSD, `-t 3`) | `22,955` | `60.8 t/s` | `13.82 tok/s` | `6.04 GiB` | `4.53` / `0.46 ms/t` | `97.6%` | `0` | `S 1/1, MK 2/2, VT 1/1` *(CWE raw-prompt cont.)* |
| **`MiniCPM5 32K`** | **`v4.0` (`4600M` SSD, `-t 3`, `maxP=64`)** | `22,955` | **`68.8 t/s`** | **`14.71 tok/s`** | `6.04 GiB` | **`2.89` / `0.53 ms/t`** | `97.4%` | **`0`** | **`S 1/1, MK 2/2, VT 1/1`** *(100% parity w/ v3.0)* |
| **`MiniCPM5 64K`** | **`v4.0` (`4600M` SSD, `-t 3`, `maxP=64`)** | **`46,686`** | **`65.4 t/s`** | **`15.07 tok/s`** | **`6.12 GiB`** | **`3.40` / `0.71 ms/t`** | **`95.8%`** | **`0`** | **`S 1/1, MK 2/2, VT 1/1` (`100%`!)** |
| **`MiniCPM5 128K`** | **`v4.0` (`4600M` SSD, `-t 3`, `maxP=64`)** | **`94,070`** | **`68.4 t/s`** | **`16.00 tok/s`!** | **`6.23 GiB`** | **`2.78` / `0.96 ms/t`** | **`92.6%`** | **`0`** | **`S-NIAH 1/1, CWE-top5 5/5` (`100%`)** *(`MK/VT` need `maxP=96` Balanced)* |
| **`Flint v1.1 32K`** | **`v4.0` ISWA `14L+sinks` (`6500M` SSD, `-t 4`)** | **`22,562`** | **`63.9 t/s`** | **`8.79 tok/s`** | **`8.99 GiB`** | **`1.32` / `0.86 ms/t`** | **`96.0%`** | **`0`** | **`S 1/1, MK 2/2, VT 1/1` (`100%`!)** |
| **`Flint v1.1 256K`** | **`v4.0` `262,144` ctx smoke (`6500M` SSD, `-t 4`)** | `4,387` | `62.8 t/s` | **`9.63 tok/s`** | **`9.32 GiB`** | **`0.65` / `0.00 ms/t`** | `100.0%` | **`0`** | `KV RAM = 322 MiB` *(vs `7,168 MiB` FP16 = **`22.3×` smaller**!)* |
| **`Qwen4-35B 32K`** | **`v4.0` QSA + `65k` MTP + Turbo-3% (`4250M`, `-t 4`)** | **`26,053`** | **`55.8 t/s`** | **`8.92 tok/s` (`+48.7%`)** | **`9.24 GiB`** | **`1.71` / `1.81 ms/t`** | **`92.6%`** | **`0`** | **`S-NIAH 1/1, MK-NIAH 2/2` (`3/3 = 100%`)** |
| `LFM2.5 32K` | `v4.0` `10L` + `DSpark-Q4` (`6000M` SSD, `-t 4`) | `25,859` | **`104.2 t/s`** | `6.40 tok/s`* | `7.79 GiB` | **`0.22` / `0.22 ms/t`** | **`95.0%`** | **`0`** | *`DSpark` draft uses dense 26K KV (`LFM` KV itself is `0.22 ms/t`)* |

> **C++ Bare-Metal `64K / 128K / 256K` Scaling (`bench_mnemo_kv.exe --v40-only`, real DDR4-3200 + NVMe `20/80`):**  
> - `MiniCPM5 (28L, -t 3)`: `32K` `15.08 → 7.94 ms/t` (`1.90×`), `64K` `30.20 → 7.66 ms` (`3.94×`), `128K` `60.30 → 8.76 ms` RAM (`6.89×`) / `13.22 ms` NVMe (`io=0.37ms`), **`256K` `179.83 → 13.69 ms` RAM (`13.14×`) / `14.19 ms` NVMe (`io=0.30ms`)**.  
> - `Flint v1.1 (14L+sinks, -t 4)`: `128K` `50.09 → 8.00 ms` (`6.26×`) / `9.48 ms` NVMe, **`256K` `98.55 → 7.46 ms` (`13.21×`) / `11.96 ms` NVMe**.  
> - `LFM2.5 (10L)` & `Qwen4 (10L)`: **`< 5 ms/tok` at `128K`** (`4.61 ms` & `4.46 ms`), **`4.19–5.20 ms` at `256K`** (`12.8×–14.9×` vs v3.0).

### 7.2 `Flint v1.1 (40B-A2.5B)`, `LFM2.5-24B` Auto-E5 C2 & `Qwen4-35B` SSD Turbo-3% (`Q4` Exact Same File)

| Model & Optimization | RAM Tier | Mode | Prefill (`pp`) | Decode (`tg`) | Peak WS | `hit+pf` / `decode_wait` | UI Drops | Quality / Parity Audit |
|---|---|---|---:|---:|---:|---|---:|---|
| **`Flint v1.1`** (`AMAX_SKIP=0 → 1`) | Full-RAM | `Lossless` (`-t 4 -nr`) | `33.0 → 36.2 t/s` | `11.6 → 12.8 tok/s` | `22.05 GiB` | — | **`0`** | **`Mean KLD = 0.000000`, `Top-1 = 100.000%`, SHA `6811d673`** |
| **`Flint v1.1`** (`+ Naive1L k=4,m=2`) | Full-RAM | `Balanced` / `Turbo` | `47.9 / 50.6 t/s` | **`13.4` / `13.3 tok/s`** | `22.05 GiB` | — | **`0`** | Dense `Q8_0` preserved (`SupportsE5 = false`) |
| **`Flint v1.1`** (`6500M` SSD) | `8.5 GiB` | `Lossless` / `Bal` / **`Turbo`** | `14.4 / 14.9 / 17.1` | `8.6` / `8.9` / **`9.4 tok/s`** | **`8.50 GiB`** | **`89.4%` · `15.8 ms`** | **`0`** | Lossless SHA `6811d673` (100% bit-exact w/ Full-RAM) |
| **`Flint v1.1`** (`4500M` SSD) | `6.5 GiB` | `Lossless` / **`Turbo`** | `13.7 / 16.9 t/s` | `7.4` / **`8.6 tok/s`** | **`6.55 GiB`** | `86.6%` · `19.5 ms` | **`0`** | Lossless SHA `6811d673` |
| **`LFM2.5-24B`** (`Orig → Auto-E5 C2`) | Full-RAM | `Lossless + DSpark-Q4` | `45.5 → 60.8 t/s` | `16.3 →` **`18.2 tok/s` (`+11.7%`)** | **`13.15 GiB`** | `-891 MiB` on disk | **`0`** | **`PPL -0.49%` (`11.97 vs 12.03`), `KLD 0.0553`, `Top1 89.95%`** |
| **`LFM2.5-24B`** (`Orig → Auto-E5 C2`) | `6000M` SSD | `Lossless + DSpark-Q4` | `18.3 / 17.5 t/s` | `9.5 →` **`11.5 tok/s` (`+21.1%`!)** | **`6.97 GiB`** | `81.5%` · `30.3 → 23.8 ms` | **`0`** | `100%` lossless routing (`k_train = 4`) |
| **`Qwen4-35B V2a`** (`4250M` SSD, `Q4`) | `7.8 GiB` | `Lossless` → **`Turbo-3%`** | `14.4 → 18.5 t/s` | `7.9 →` **`10.0 tok/s` (`+26.6%`)** | **`7.84 GiB`** | **`85.5%` · `30.7 → 16.6 ms`** | **`0`** | **`ΔPPL +2.85%`, `KLD 0.1183`, `Top1 83.53%`** (`0.84/4`, cold `0.68/4`) |

---

## 8. `mnemonic v6.4.0` + `mnemo-kv v4.1.0`: Deep-Position KLD Audit, Multi-Sample Paired `32K`/`128K` RULER & `LFM2.5` `+77%` Long-Context Unlock

**Raw JSONs:** [`benchmarks/v64_deep_kld_16k.jsonl`](benchmarks/v64_deep_kld_16k.jsonl) · [`benchmarks/v64_deep_kld_16k_32k_summary.json`](benchmarks/v64_deep_kld_16k_32k_summary.json) · [`benchmarks/v64_multisample_ruler_32k.json`](benchmarks/v64_multisample_ruler_32k.json) · [`benchmarks/v64_multisample_ruler_128k.json`](benchmarks/v64_multisample_ruler_128k.json) · [`benchmarks/v64_multisample_ruler_crossmodel_32k.json`](benchmarks/v64_multisample_ruler_crossmodel_32k.json) · [`benchmarks/v64_alpha_ablation_32k.json`](benchmarks/v64_alpha_ablation_32k.json)

### 8.1 Engine Upgrades (`25/25` C++ Tests PASS, `40/40` xUnit Tests PASS, `0` Warnings)
- **Per-Head `min`-Cosine Guard (`LLAMA_MNEMO_KV_REUSE_MIN_COS`):** prevents 30 streaming heads from masking 1–2 pivoting retrieval heads during `FreeKV` step reuse (**Test 21**).
- **Per-Head Top-1/Top-2 Retrieval Anchor Protection + Per-Head Safe `adaptive_top_p`:** protects retrieval peaks in both Level-1 superblocks and Level-2 fine pages (**Tests 22, 24**).
- **Focused-Head Twilight Coverage Auto-Expansion (`LLAMA_MNEMO_KV_COV_TARGET`, `LLAMA_MNEMO_KV_EXPAND_MAX`) + Cache-Aware LRU Headroom (`≤ 7/8 ram_slots`):** expands budget only for starved focused heads without thrashing the NVMe LRU cache (**Test 23**).
- **Hybrid NVMe Recent-Page Safety Fix (`spill_temp`):** fixes `budget_pages > ram_slots` recent-page truncation (`16k/v41_agent_safe`: `KLD 9.19 → 0.1060`, **Test 25**).
- **Hierarchical Threshold `>= 1024` Pages (`>= 32K`)** + **Multi-Turn `attn_ms`/`io_wait` Telemetry Fix** + **`LFM2.5` Auto-Disable `DSpark` at `>= 32K` (`+77%` decode, `-400 MiB` RAM)** + **Zero-Sparsity Pure-RAM Dense `K8V4`** in `Lossless` mode (`≤ 32K`).

### 8.2 Teacher-Forced Deep-Position KLD Audit (`16K` & `32K`, `MiniCPM5`, `128` Real 1-Token Decode Steps vs Stock Dense FP16)

| Depth & Arm | Steady `tg` | Speedup | `KLD (all)` | `KLD (text)` | `KLD (retr)` | `Top-1 (all)` | `Top-1 (retr)` | `ΔPPL` | `avgP` / `ram_hit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16K` (`13.8K`) Stock Dense FP16 | `3.10–4.28` | `1.00×` | `0.0000` | `0.0000` | `0.0000` | `100.0%` | `100.0%` | `+0.00%` | — |
| **`16K` Dense `K8V4` (`0` sparsity)** | **`8.40`** | **`1.96×–2.71×`** | **`0.0474`** | `0.0691` | **`0.0258`** | **`95.3%`** | **`96.9%`** | `+3.92%` | `431` / `100%` |
| `16K` `v4.0` Turbo *(old)* | `14.57` | `3.40×` | `0.2081` | `0.2367` | `0.1795` | `85.2%` | `92.2%` | `+7.02%` | `48.6` / `91.0%` |
| `16K` `v4.1` Balanced | `12.87` | `3.01×` | `0.1330` | `0.1758` | **`0.0903`** *(2×↓)* | `89.1%` | `93.8%` | `+2.39%` | `75.4` / `83.1%` |
| **`16K` `v4.1` Agent-Safe** | **`11.70`** | **`2.73×`** | **`0.1060`** ***(-49%)*** | `0.1505` | **`0.0616`** ***(2.9×↓)*** | **`91.4%`** | **`95.3%`** | **`+2.02%`** | `88.5` / `81.2%` |
| `32K` (`26.0K`) Stock Dense FP16 | `2.32` | `1.00×` | `0.0000` | `0.0000` | `0.0000` | `100.0%` | `100.0%` | `+0.00%` | — |
| **`32K` Dense `K8V4` (`0` sparsity)** | **`5.84`** | **`2.52×`** | **`0.0548`** | `0.0789` | **`0.0306`** | **`93.8%`** | **`98.4%`** | `+1.73%` | `812` / `100%` |
| `32K` `v4.0` Turbo *(old)* | `14.41` | `6.21×` | `0.2469` | `0.2960` | `0.1978` | `85.2%` | `93.8%` | `+3.84%` | `57.8` / `93.6%` |
| `32K` `v4.1` Turbo | `9.95` | `4.29×` | **`0.1638`** *(-34%)* | `0.2072` | **`0.1205`** *(-39%)* | `89.8%` | `95.3%` | **`+0.58%`** | `148.7` / `85.5%` |
| **`32K` `v4.1` Agent-Safe** | **`8.18`** | **`3.53×`** | **`0.1191`** ***(-52%)*** | **`0.1637`** | **`0.0745`** ***(2.65×↓)*** | **`93.0%`** | `95.3%` | **`-0.90%`** | `173.6` / `78.4%` |

### 8.3 Multi-Sample Paired Chat-Templated RULER (`32K` 49-Q Paired, `128K` 25-Q, Cross-Model `32K`)

| Suite & Arm | `tg` (`tok/s`) | Peak WS | UI Drops | `S-NIAH` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **Overall Items** | **Exact Pass / Stats** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `MiniCPM5 32K` Stock Dense FP16 | `2.74` | `9.52 GiB` | `1` | `20/20` | `32/32` | `12/12` | `5/5` | **`69/69 (100.0%)`** | `100.0%` [100–100] |
| `MiniCPM5 32K` `v4.0` Turbo (`4600M`) | `14.29` | `6.05 GiB` | `0` | `13/20` | `25/32` | `0/12` | `0/5` | `38/69 (55.1%)` | `49.0%` [34.7–63.3] |
| **`MiniCPM5 32K` `v4.1` Turbo (`4600M`)** | **`11.78`** | `6.05 GiB` | **`0`** | `18/20` | `30/32` | `3/12` | `0/5` | **`51/69 (73.9%)`** | **`71.4%`** (McNemar `p = 0.0034`) |
| **`MiniCPM5 32K` `v4.1` Balanced (`4600M`)** | **`10.75`** | `6.05 GiB` | **`0`** | `19/20` | `30/32` | `3/12` | `0/5` | **`52/69 (75.4%)`** | **`73.5%`** (McNemar `p = 0.0018`) |
| **`MiniCPM5 32K` `v4.1` Agent-Safe (`4600M`)** | **`7.80`** | `6.05 GiB` | **`0`** | **`19/20`** | **`30/32`** | `4/12` *(6/12 @ `α=0.6`)* | **`5/5`** | **`58/69 (84.1%)`** | **`77.6%`** (McNemar **`p = 0.0005`**) |
| `MiniCPM5 128K` (`81.8K`) `v4.0` Turbo | `13.32` | `6.22 GiB` | `0` | `8/10` | `10/16` *(2/8 pairs)* | `1/6` | `0/5` | `19/37 (51.4%)` | `45.8%` retr pass |
| **`MiniCPM5 128K` (`81.8K`) `v4.1` Turbo** | **`11.75`** | `6.22 GiB` | `2` | `7/10` | `13/16` *(5/8 pairs)* | `1/6` | **`4/5`** | **`25/37 (67.6%)`** | `+16.2pp` vs `v4.0` |
| **`MiniCPM5 128K` (`81.8K`) `v4.1` Balanced** | **`10.13`** | `6.22 GiB` | `1` | **`9/10`** | **`14/16` (`6/8` = `3×`)** | **`2/6`** | `0/5` | **`25/37 (67.6%)`** | **`70.8%` retr pass** (`+25pp` vs `v4.0`) |
| **`Qwen4-35B 32K` (`4250M` + `65k` MTP QSA)** | **`8.03–11.0`** | `9.33 GiB` | **`0`** | **`8/8`** | **`12/12`** | **`4/4`** | **`5/5`** | **`29/29 (100.0%)`** | `ram_hit = 97.4%` |
| **`Flint v1.1 32K` (`6500M` ISWA+sinks)** | **`6.37–7.32`** | `9.02 GiB` | **`0`** | `6/8`* | **`12/12`** | **`4/4`** | `3/5` | **`25/29 (86.2%)`** | *2 S-NIAH hit `<think>` cap |
| **`LFM2.5-24B 32K` (`6000M`, NO `DSpark`)** | **`9.22` (+77%)** | **`6.91 GiB`** | **`0`** | `4/8`* | `5/12`* | `0/4`* | **`5/5`** | `14/29 (48.3%)`* | *Unclosed `<think>` hit 384-tok cap |

---

## 9. GPU Assist (mnemonic v6.7-v6.8.6)

**Raw JSON:** [`benchmarks/v686_gpu_assist_matrix.jsonl`](benchmarks/v686_gpu_assist_matrix.jsonl) · [`benchmarks/v686_gpu_assist_ceiling.jsonl`](benchmarks/v686_gpu_assist_ceiling.jsonl)

**Host:** as above plus an `RTX 4070 SUPER` (12 GB) through Vulkan. **Method:** `llama-server` started with exactly the
arguments and environment that `mnemonic v6.8.6` builds for each preset, with the engines from the release package;
`Balanced`, `mnemo-kv K8V4` at a 20% RAM / 80% NVMe tier; four natural-text prompts of 2.1K-2.8K tokens, 160 new tokens
each, no speculative decoding, no prompt cache; generation and prompt speed are the mean of runs 2-4. VRAM is the
process's dedicated GPU memory after the runs, next to the planner's estimate. The PC was otherwise idle (no other
inference engine, more than 40 GB of RAM free).

| Model | Context | Preset | Layout | VRAM est. / measured | Generation tok/s | Prompt tok/s |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B | 8K | off | CPU only | - | 23.7 | 141 |
| MiniCPM5-15B-A2.5B | 8K | GENERATE | all dense weights, KV cache in VRAM | 1400 / 1333 MiB | 38.7 | 1440 |
| MiniCPM5-15B-A2.5B | 8K | MAX | all dense weights, KV cache in VRAM | 1434 / 1653 MiB | 37.3 | 2532 |
| MiniCPM5-15B-A2.5B | 32K | off | CPU only | - | 23.6 | 140 |
| MiniCPM5-15B-A2.5B | 32K | GENERATE | all dense weights, KV cache in RAM | 1076 / 1054 MiB | 29.5 | 424 |
| MiniCPM5-15B-A2.5B | 32K | MAX | all dense weights, KV cache in VRAM | 1750 / 1728 MiB | 38.6 | 1913 |
| MiniCPM5-15B-A2.5B | 128K | off | CPU only | - | 23.3 | 142 |
| MiniCPM5-15B-A2.5B | 128K | GENERATE *(same plan as MAX)* | all dense weights, KV cache in RAM | 1076 / 1054 MiB | 29.2 | 428 |
| MiniCPM5-15B-A2.5B | 128K | MAX | all dense weights, KV cache in RAM | 1076 / 1054 MiB | 29.2 | 428 |
| Qwen4-35B-A3B | 8K | off | CPU only | - | 11.8 | 83 |
| Qwen4-35B-A3B | 8K | GENERATE | head + last 14 of 41 layers, KV cache in VRAM | 1381 / 1359 MiB | 13.6 | 597 |
| Qwen4-35B-A3B | 8K | MAX | head + last 26 of 41 layers, KV cache in VRAM | 1863 / 1875 MiB | 19.3 | 685 |
| Qwen4-35B-A3B | 32K | off | CPU only | - | 12.3 | 77 |
| Qwen4-35B-A3B | 32K | GENERATE | head + last 15 of 41 layers, KV cache in RAM | 1403 / 1310 MiB | 15.1 | 440 |
| Qwen4-35B-A3B | 32K | MAX | head + last 27 of 41 layers, KV cache in RAM | 1857 / 1743 MiB | 18.4 | 462 |
| Qwen4-35B-A3B | 128K | off | CPU only | - | 12.4 | 77 |
| Qwen4-35B-A3B | 128K | GENERATE | head + last 15 of 41 layers, KV cache in RAM | 1403 / 1412 MiB | 14.5 | 440 |
| Qwen4-35B-A3B | 128K | MAX | head + last 27 of 41 layers, KV cache in RAM | 1857 / 1845 MiB | 18.2 | 466 |

- Every run stayed under its preset's ceiling (`GENERATE` 1.5 GiB, `MAX` 2 GiB). The largest estimate miss is MiniCPM5
  `MAX` at 8K (`ub 2048`): 1653 MiB measured against 1434 estimated, still within the ceiling.
- At 32K MiniCPM5's `MAX` still fits the KV cache in VRAM and generates 38.6 tok/s; `GENERATE`, with the KV cache in RAM,
  29.5. The difference is attention: on the CPU with `mnemo-kv` versus on the GPU.
- Qwen4 with the KV cache in RAM at 128K, last 30 layers + head, before and after `kv_in_ram.patch`: 7.0 tok/s, 8.0 with
  the linear-attention states kept on the GPU, 17.2 with the QSA indexer run on the CPU next to its cache (CPU only: 11.4).
- What the 2 GB ceiling costs: Qwen4 at 128K with the dense weights of all 41 layers on the GPU and the KV cache in RAM (2407 MiB, over the ceiling) generates 24.9 tok/s, against 18.2 in `MAX` (1845 MiB, the last 27 layers).
- Qwen4 with its MTP draft (`-md`, speculative decoding, as the app runs it when the draft is installed). Before v6.8.7 the engine's default `-ngld auto` put the draft on the GPU: LITE 1748 MiB, MAX 3132 MiB at 8K; with `-ngld 0` alone the draft's context still kept a 187 MiB Vulkan compute buffer. v6.8.7 passes `-devd none -ngld 0`:

| Qwen4-35B-A3B + MTP draft | 8K | 128K |
| --- | ---: | ---: |
| GPU Assist off | 13.5 | 14.2 |
| LITE | **14.6** *(0.3 GB)* | **14.8** *(0.4 GB)* |
| GENERATE | **14.0** *(1.4 GB)* | **14.0** *(1.4 GB)* |
| MAX | **20.8** *(1.8 GB)* | **18.8** *(1.8 GB)* |

  With the draft `GENERATE` at 128K is no faster than the CPU path; `LITE` at 128K measured 413 MiB (also without the draft: the prompt's sparse-attention index is copied to the GPU), above its 384 MiB target.

- Output quality, `llama-perplexity --kl-divergence` on Wikipedia text (`wiki_demo.txt`), 4K context, the app's `MAX` layout at 128K against the CPU path (`-dev none`) with the same environment:

| Run | PPL GPU / CPU | Mean KLD | 99% KLD | Same top token |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5, `Balanced`, `mnemo-kv` | 15.67 / 16.33 | 0.093 | 0.656 | 84.6% |
| Qwen4, `Balanced`, `mnemo-kv` QSA | 5.99 / 6.07 | 0.199 | 1.859 | 83.1% |
| MiniCPM5, `Lossless`, stock attention | 14.76 / 14.86 | 0.013 | 0.082 | 93.5% |

## 10. GPU Assist v6.8.8: Qwen4's Own MTP, 2.5 GB MAX for Qwen4, Three-Tier KV

**Raw JSON:** [`benchmarks/v688_gpu_assist_matrix.jsonl`](benchmarks/v688_gpu_assist_matrix.jsonl) ·
[`benchmarks/v688_mtp.jsonl`](benchmarks/v688_mtp.jsonl) · [`benchmarks/v688_mtp_off.jsonl`](benchmarks/v688_mtp_off.jsonl) ·
[`benchmarks/v688_kv_tiers.jsonl`](benchmarks/v688_kv_tiers.jsonl) · [`benchmarks/v688_kld.jsonl`](benchmarks/v688_kld.jsonl)

**Host and method:** as in section 9. `llama-server` was started with the arguments and environment that
`mnemonic v6.8.8` builds, using the release engines, with one arm at a time on an otherwise idle PC. Qwen4 runs keep
its speculative decoding (`draft-mtp` against its own MTP block); MiniCPM5 runs have none. Generation and prompt speed
are the mean of runs 2-4. VRAM is the process's dedicated GPU memory after the runs (its peak), next to the planner's
estimate.

| Model | Context | Preset | Layout | VRAM est. / measured | Generation tok/s | Prompt tok/s |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B | 8K | GENERATE | all dense weights, KV cache (`q8_0`) in VRAM | 1295 / 1415 MiB | 39.5 | 1908 |
| MiniCPM5-15B-A2.5B | 8K | MAX | all dense weights, KV cache (`q8_0`) in VRAM | 1434 / 1653 MiB | 39.5 | 2515 |
| MiniCPM5-15B-A2.5B | 32K | GENERATE | all dense weights, KV of the last 14 of 28 layers in VRAM, the rest with `mnemo-kv` | 1398 / 1325 MiB | 34.1 | 637 |
| MiniCPM5-15B-A2.5B | 32K | MAX | all dense weights, KV cache (`q8_0`) in VRAM | 1750 / 1733 MiB | 39.7 | 1812 |
| MiniCPM5-15B-A2.5B | 128K | GENERATE | all dense weights, KV cache in RAM | 1076 / 1054 MiB | 29.8 | 434 |
| MiniCPM5-15B-A2.5B | 128K | MAX | all dense weights, KV of the last 7 of 28 layers in VRAM | 1828 / 1660 MiB | 32.1 | 515 |
| Qwen4-35B-A3B | 8K | off | CPU only, MTP | - | 13.4 | 81 |
| Qwen4-35B-A3B | 8K | LITE | prompt streaming (ub 256), MTP on the CPU | 338 / 335 MiB | 14.3 | 318 |
| Qwen4-35B-A3B | 8K | PROMPT | prompt streaming (ub 1024), MTP on the CPU | 515 / 419 MiB | 15.1 | 610 |
| Qwen4-35B-A3B | 8K | GENERATE | head + last 11 of 41 layers, KV cache in RAM, MTP | 1379 / 1314 MiB | 16.2 | 413 |
| Qwen4-35B-A3B | 8K | MAX | head + last 32 of 41 layers, KV cache in VRAM, MTP | 2328 / 2292 MiB | 27.7 | 711 |
| Qwen4-35B-A3B | 32K | GENERATE | head + last 11 layers, KV cache in RAM, MTP | 1379 / 1315 MiB | 16.5 | 406 |
| Qwen4-35B-A3B | 32K | MAX | head + last 36 layers, KV cache in RAM, MTP | 2325 / 2261 MiB | 24.7 | 462 |
| Qwen4-35B-A3B | 128K | off | CPU only, MTP | - | 14.7 | 74 |
| Qwen4-35B-A3B | 128K | LITE | prompt streaming (ub 256), MTP on the CPU | 338 / 335 MiB | 15.2 | 265 |
| Qwen4-35B-A3B | 128K | GENERATE | head + last 11 layers, KV cache in RAM, MTP | 1379 / 1316 MiB | 16.4 | 409 |
| Qwen4-35B-A3B | 128K | MAX | head + last 36 layers, KV cache in RAM, MTP | 2325 / 2262 MiB | 24.9 | 457 |

- Every run stayed under its preset's ceiling (`GENERATE` 1.5 GiB, `MAX` 2 GiB, Qwen4's `MAX` 2.5 GiB). MiniCPM5's
  `GENERATE` at 8K used to keep an `f16` KV cache. Measured again with this method, it peaks at 1573-1598 MiB with the
  v6.8.8 engine and 1653 with v6.8.7, over the ceiling; section 9 read 1333. The planner now counts the `f16` cache
  1.66x, and `GENERATE` there takes `q8_0`: 1415 MiB at 39.5 tok/s (`f16`: 40.3).
- **Qwen4's built-in MTP**, the same plans with and without it (the v6.8.7 app's layouts, v6.8.8 engines):

| Qwen4-35B-A3B | 8K without / with MTP | 128K without / with MTP |
| --- | ---: | ---: |
| CPU only | 11.8 / **13.4** | 12.4 / **14.7** |
| LITE | 11.7 / **14.2** *(334 / 335 MiB)* | 12.6 / **14.8** *(334 / 335 MiB)* |
| GENERATE, last 14 / 15 layers | 14.4 / **18.5** *(1356 / 1572 MiB)* | 15.2 / **17.8** *(1310 / 1467 MiB)* |
| MAX, last 26 / 27 layers | 19.4 / **24.4** *(1879 / 2047 MiB)* | 18.3 / **21.7** *(1743 / 1919 MiB)* |

  Prompts cost 4-15% with MTP: its context reads the prompt too (LITE at 8K: 380 → 322 tok/s; MAX: 694 → 668).
  The MTP context adds 157-216 MiB of VRAM where the head is on the GPU. That is why `GENERATE` (1.5 GiB) holds 11
  layers next to it instead of 14-15. The separate MTP draft (v6.8.7, on the CPU) gave `MAX` 20.8 / 18.8.
- How the built-in MTP got there (Qwen4 `GENERATE` at 128K, ub 64 MTP context, VRAM after a 1.4K-token prompt):
  `draft-mtp` against the model took +778 MiB at ub 512. The MTP context's compute buffer was 286 MiB at ub 64: its
  flash attention and its index pooling copied the whole KV cache view (K 128 + V 128 MiB, 4 x 63 MiB of index rows)
  to the GPU. With both kept next to the cache in RAM it is 9.5 MiB. The same pooling change lowers the model's own
  compute buffer from 306 to 205 MiB (`GENERATE` at 128K: 1412 → 1310 MiB without MTP). Dropping the rows without
  output before the MTP block's MoE gives the same drafts (acceptance 12/18 and 15/16, as with v6.8.7). It brings
  prompts back from -12% to -3% in `GENERATE` at 8K.
- **Three-tier KV**, MiniCPM5, all dense weights in VRAM, the KV cache of the last N layers in VRAM (`q8_0`), the rest
  with `mnemo-kv` (`-nkvo`, `LLAMA_KV_GPU_LAYERS=N`, `LLAMA_MNEMO_KV_SPLIT=1`):

| N of 28 layers | 32K tok/s | 32K VRAM | 32K prompt | 128K tok/s | 128K VRAM | 128K prompt |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 29.7 | 1054 MiB | 427 | 29.4 | 1054 MiB | 425 |
| 3 | | | | 31.1 | 1504 MiB | 460 |
| 9 | 32.6 | 1240 MiB | 552 | 32.1 | 1796 MiB | 549 |
| 12 | | | | 33.1 | 2000 MiB | 601 |
| 18 | 35.0 | 1300 MiB | 734 | | | |
| 27 | 36.9 | 1585 MiB | 930 | | | |

  A first form placed the KV cache with `-ngl N` (`-ot blk.=Vulkan0` for the weights). The first layers' small
  operations then moved to the CPU, which cost 20%: N 0 / 18 at 32K gave 23.3 / 31.6 tok/s. The prompt cache
  (`--cache-ram`: prompt A, B, then A again) reloads with 1 token evaluated in both forms. Its continuation
  differs from the first one after ~20 tokens, as it does with the v6.8.7 layout: the restored last token is computed
  in a batch of 1.
- Output quality, as in section 9 (`llama-perplexity --kl-divergence`, `wiki_demo.txt`, 4K context, the app's `MAX`
  layout at 128K against the CPU path):

| Run | PPL GPU / CPU | Mean KLD | 99% KLD | Same top token |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5, `MAX` with the KV of 7 layers in VRAM (`q8_0`) | 15.48 / 16.33 | 0.101 | 0.688 | 84.2% |
| Qwen4, `MAX` with 36 of 41 layers | 5.99 / 6.07 | 0.199 | 1.859 | 83.1% |

  Speculative decoding with MTP does not change the output: every drafted token is checked by the model itself.

## 11. v6.9.0: the README numbers on a filled context

**Raw runs:** [`benchmarks/v690_filled_context.jsonl`](benchmarks/v690_filled_context.jsonl)

Ryzen 7 5800XT, DDR4-3200, RTX 4070 SUPER (GPU Assist), weights on the Samsung 970 EVO Plus (expert reads are
`FILE_FLAG_NO_BUFFERING`: direct, no file cache), the `mnemo-kv` slab in `%TEMP%` on the TEAM TM8FPK001T. Idle PC, one
run at a time. Each run is `llama-server` with the v6.9 app's own plan (`Balanced`, threads, batches, GPU placement,
`mnemo-kv` 20% RAM, Qwen4's built-in MTP, `--cache-ram 4096`); removed: `--cache-disk*` and MiniCPM5's n-gram drafts.

- **Short:** the 4K plan, four different 2,048-token Wikipedia prompts, 160 new tokens each; generation = mean of runs 2-4.
- **32K / 128K:** the 32K / 128K plan. One prompt fills the context (ctx - 1024 tokens), then three chat turns append a
  question each (the server reuses the prefix: 15-19 new prompt tokens per turn); generation = mean of turns 2-4 at the
  full depth, prompt speed = the fill.
- MiniCPM5 `Q4_K` (E5), RAM target 6 GiB (SSD) or 20 GiB (Full RAM); Qwen4 `Q3_K` (E6), 9 or 40 GiB.
- Peak RAM = peak working set of `llama-server`; VRAM = dedicated GPU memory of the process at the end of the run;
  NVMe MiB/token = PhysicalDrive1 (weights) bytes read during the turns.
- Runs started 12:40-12:56 are not used: the desktop app hung and restarted then (Application Hang at 12:56:21), and the
  same arms repeated at 13:10 came out 5-20% faster.

| Run | Plan | Gen tok/s | Prompt tok/s | Prompt tokens | Peak RAM GiB | VRAM MiB | NVMe MiB/token | Turns (gen tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `M_ssd@short` | cpu | 20.80 | 141.2 | 2065 | 5.98 | 0 |  | 19.2 / 21.0 / 20.9 / 20.6 |
| `M_ssd@32` | cpu | 11.95 | 98.4 | 31758 | 5.89 | 0 | 26.9 | 11.2 / 10.9 / 12.4 / 12.5 |
| `M_ssd@128` | cpu | 11.06 | 97.7 | 130062 | 6.02 | 0 | 28.76 | 11.0 / 11.4 / 11.6 / 10.2 |
| `M_ram@short` | cpu | 23.45 | 140.8 | 2065 | 8.36 | 0 |  | 22.8 / 24.0 / 23.1 / 23.3 |
| `M_ram@32` | cpu | 12.77 | 101.4 | 31758 | 8.31 | 0 | 0.0 | 12.3 / 12.1 / 13.1 / 13.1 |
| `M_ram@128` | cpu | 11.80 | 105.9 | 130062 | 8.49 | 0 | 0.0 | 11.9 / 11.9 / 12.5 / 11.0 |
| `M_lite@short` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 23.11 | 335.5 | 2065 | 8.31 | 282 |  | 23.0 / 22.7 / 23.3 / 23.3 |
| `M_lite@32` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.21 | 168.7 | 31758 | 8.34 | 282 | 0.0 | 13.1 / 12.9 / 13.6 / 13.1 |
| `M_prompt@short` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 22.89 | 452.9 | 2065 | 8.40 | 432 |  | 23.0 / 22.2 / 23.3 / 23.1 |
| `M_prompt@32` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.11 | 190.8 | 31758 | 8.48 | 432 | 0.0 | 13.0 / 12.4 / 13.4 / 13.5 |
| `M_gen@short` | dense preset 2 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 41.10 | 2035.9 | 2065 | 7.84 | 1453 |  | 39.9 / 41.3 / 40.9 / 41.1 |
| `M_gen@32` | dense preset 2 ub 512 layers 0 kvOnGpu false kv q8_0 kvGpuLayers 14 | 15.57 | 357.1 | 31758 | 7.85 | 1644 | 0.0 | 18.6 / 15.3 / 15.7 / 15.8 |
| `M_max@short` | dense preset 3 ub 2048 layers 0 kvOnGpu true kv q8_0 kvGpuLayers 0 | 40.42 | 2696.7 | 2065 | 8.05 | 1490 |  | 39.9 / 40.8 / 40.5 / 40.0 |
| `M_max@32` | dense preset 3 ub 1024 layers 0 kvOnGpu true kv q8_0 kvGpuLayers 0 | 31.59 | 1891.8 | 31758 | 8.01 | 2023 | 0.0 | 37.2 / 33.4 / 31.6 / 29.8 |
| `M_max@128` | dense preset 3 ub 512 layers 0 kvOnGpu false kv q8_0 kvGpuLayers 7 | 13.10 | 235.6 | 130062 | 8.23 | 2075 | 0.0 | 13.4 / 12.2 / 13.6 / 13.5 |
| `Q_ssd@short` | cpu | 12.28 | 76.9 | 2066 | 10.90 | 0 |  | 13.3 / 12.7 / 11.4 / 12.8 |
| `Q_ssd@32` | cpu | 12.31 | 62.4 | 31759 | 11.39 | 0 | 18.26 | 11.7 / 12.1 / 12.4 / 12.4 |
| `Q_ssd@128` | cpu | 10.53 | 51.2 | 130063 | 15.23 | 0 | 14.06 | 10.6 / 10.4 / 10.9 / 10.2 |
| `Q_ram@short` | cpu | 13.66 | 81.9 | 2066 | 17.82 | 0 |  | 14.9 / 13.7 / 12.7 / 14.5 |
| `Q_ram@32` | cpu | 13.45 | 70.7 | 31759 | 18.36 | 0 | 0.0 | 13.4 / 13.6 / 13.2 / 13.6 |
| `Q_ram@128` | cpu | 10.54 | 53.4 | 130063 | 21.87 | 0 | 0.0 | 11.3 / 10.3 / 11.1 / 10.2 |
| `Q_lite@short` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 15.57 | 336.8 | 2066 | 17.47 | 335 |  | 14.4 / 15.9 / 15.3 / 15.5 |
| `Q_lite@32` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.53 | 186.5 | 31759 | 18.43 | 523 | 0.01 | 13.8 / 12.9 / 14.0 / 13.7 |
| `Q_prompt@short` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 14.86 | 604.0 | 2066 | 17.52 | 531 |  | 15.8 / 13.9 / 15.2 / 15.5 |
| `Q_prompt@32` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 13.74 | 245.2 | 31759 | 18.45 | 499 | 0.01 | 14.2 / 13.2 / 14.0 / 14.1 |
| `Q_gen@short` | dense preset 2 ub 512 layers 11 kvOnGpu false kv f16 kvGpuLayers 0 | 17.12 | 458.4 | 2066 | 16.61 | 1314 |  | 18.5 / 16.2 / 17.1 / 18.0 |
| `Q_gen@32` | dense preset 2 ub 512 layers 11 kvOnGpu false kv f16 kvGpuLayers 0 | 8.09 | 247.8 | 31759 | 17.62 | 1315 | 0.01 | 8.7 / 8.0 / 8.4 / 7.9 |
| `Q_max@short` | dense preset 3 ub 512 layers 34 kvOnGpu true kv f16 kvGpuLayers 0 | 29.80 | 790.8 | 2066 | 15.77 | 2183 |  | 30.3 / 29.9 / 30.1 / 29.4 |
| `Q_max@32` | dense preset 3 ub 512 layers 36 kvOnGpu false kv f16 kvGpuLayers 0 | 10.20 | 257.1 | 31759 | 16.75 | 2258 | 0.0 | 11.1 / 9.8 / 10.5 / 10.2 |
| `Q_max@128` | dense preset 3 ub 512 layers 36 kvOnGpu false kv f16 kvGpuLayers 0 | 4.03 | 95.7 | 130063 | 21.21 | 2276 | 0.0 | 3.6 / 3.8 / 4.2 / 4.1 |

What the runs show:

- Filled contexts are much slower than short prompts in a long context window, which the v6.8.x GPU Assist table
  measured (section 10). MiniCPM5 on the CPU: 23.4 -> 12.8 -> 11.8 tok/s. The
  `mnemo-kv` log at 128K: 16 ms attention + 19 ms waiting for NVMe pages per token (RAM hit 74%), about 40% of the
  token. Full RAM keeps the KV cache at 20% RAM too.
- Qwen4 has 10 attention layers: 32K costs nothing on the CPU (13.7 -> 13.4), 128K
  about 20%. With GPU Assist it is the other way round: `MAX` 29.8 -> 10.2 ->
  4.0 tok/s, `GENERATE` 17.1 -> 8.1, below the CPU alone. The
  `mnemo-kv` time per token is the same as on the CPU, so the loss is elsewhere in the GPU path (not yet located).
- Qwen4's working set grows by about 4 GiB from a short prompt to 128K in every mode: SSD 10.9
  -> 15.2 GiB with a 9 GiB target.
- VRAM above the preset's ceiling: MiniCPM5 `MAX` at 128K 2,075 MiB (ceiling 2,048); Qwen4 `LITE` at 32K 523 MiB
  (ceiling 384).

## 12. v7.0.0: long-context decode (32K / 128K) and mneme-1 Preview

**Raw runs:** [`benchmarks/v700_filled_context.jsonl`](benchmarks/v700_filled_context.jsonl)

Same hardware, corpus, and filled-context protocol as section 11 (`Ryzen 7 5800XT`, DDR4-3200, `RTX 4070 SUPER`,
Samsung 970 EVO Plus Direct I/O, idle PC, one `llama-server` at a time, zero profilers, `--cache-disk*` and MiniCPM5 /
mneme-1 n-gram drafts removed). Each run uses the `v7.0.0` app's exact `Balanced` plan: `mnemo-kv v5.1` (`RAM-first` KV
whenever the budget allows without starving the expert pool, 8-thread persistent decode pool, split-K attention, native
Vulkan GPU sparse attention `LLAMA_MNEMO_KV_GPU=1` for MiniCPM5 / `mneme-1` long-context `GENERATE`/`MAX`), and Qwen4
all-41-layer `MAX` (`-ngl 99 -nkvo`) with zero-copy CPU indexer.

Models tested: `MiniCPM5-15B-A2.5B` (`Q4_K` E5, 6 / 20 GiB RAM), `Qwen4-35B-A3B` (`Q3_K` E6, 9 / 40 GiB RAM, built-in
MTP), and `mneme-1 Preview (15B-A2.5B)` (`Q4_K` E5, 6 / 20 GiB RAM).

| Run | Plan | Gen tok/s | Prompt tok/s | Prompt tokens | Peak RAM GiB | VRAM MiB | NVMe MiB/token | Turns (gen tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `M_ssd@short` | cpu | 21.69 | 139.8 | 2065 | 5.98 | 0 | 60.89 | 20.0 / 21.2 / 21.8 / 22.1 |
| `M_ram@short` | cpu | 25.38 | 153.8 | 2065 | 8.36 | 0 | 0.00 | 24.7 / 25.4 / 25.1 / 25.6 |
| `M_lite@short` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 24.30 | 351.9 | 2065 | 8.38 | 282 | 0.00 | 25.4 / 24.4 / 23.2 / 25.4 |
| `M_prompt@short` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 25.65 | 474.2 | 2065 | 8.41 | 432 | 0.00 | 25.2 / 26.0 / 25.6 / 25.3 |
| `M_gen@short` | dense preset 2 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 39.81 | 1905.9 | 2065 | 7.84 | 1541 | 0.00 | 38.6 / 39.0 / 40.3 / 40.2 |
| `M_max@short` | dense preset 3 ub 2048 layers 0 kvOnGpu true kv q8_0 kvGpuLayers 0 | 39.38 | 2715.7 | 2065 | 8.05 | 1513 | 0.00 | 39.2 / 39.2 / 40.4 / 38.6 |
| `M_ssd@32` | cpu | 18.96 | 102.7 | 31758 | 5.88 | 0 | 34.01 | 17.9 / 17.9 / 18.9 / 20.1 |
| `M_ram@32` | cpu | 20.99 | 112.6 | 31758 | 8.66 | 0 | 0.00 | 20.9 / 20.9 / 20.8 / 21.2 |
| `M_lite@32` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 22.70 | 183.0 | 31758 | 8.69 | 282 | 0.00 | 22.7 / 22.5 / 22.7 / 22.9 |
| `M_prompt@32` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 22.47 | 186.7 | 31758 | 8.83 | 432 | 0.00 | 22.8 / 22.1 / 22.8 / 22.4 |
| `M_gen@32` | dense preset 2 ub 512 layers 0 kvOnGpu false kv k8v4 kvGpuSparse true | 29.10 | 154.4 | 31758 | 8.49 | 1263 | 0.00 | 31.8 / 29.6 / 28.8 / 29.0 |
| `M_max@32` | dense preset 3 ub 1024 layers 0 kvOnGpu true kv q8_0 kvGpuLayers 0 | 30.43 | 1886.3 | 31758 | 8.01 | 2023 | 0.00 | 36.5 / 32.3 / 29.9 / 29.1 |
| `M_max@128` | dense preset 3 ub 512 layers 0 kvOnGpu false kv k8v4 kvGpuSparse true | 29.15 | 140.6 | 130062 | 11.25 | 1303 | 0.00 | 30.6 / 30.1 / 28.9 / 28.5 |
| `M_gen@128` | dense preset 2 ub 512 layers 0 kvOnGpu false kv k8v4 kvGpuSparse true | 29.21 | 137.6 | 130062 | 11.25 | 1303 | 0.00 | 29.8 / 29.9 / 28.9 / 28.9 |
| `M_ram@128` | cpu | 21.68 | 109.3 | 130062 | 10.13 | 0 | 0.00 | 20.8 / 21.5 / 21.8 / 21.7 |
| `M_ssd@128` | cpu | 15.29 | 96.0 | 130062 | 6.00 | 0 | 85.85 | 16.1 / 15.7 / 15.3 / 14.8 |
| `Q_ssd@short` | cpu | 12.51 | 80.4 | 2066 | 10.90 | 0 | 49.41 | 12.8 / 12.9 / 11.5 / 13.1 |
| `Q_ram@short` | cpu | 14.03 | 82.0 | 2066 | 17.82 | 0 | 0.00 | 14.8 / 14.7 / 13.1 / 14.3 |
| `Q_lite@short` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 15.03 | 296.6 | 2066 | 17.46 | 335 | 0.00 | 15.8 / 15.0 / 15.0 / 15.1 |
| `Q_prompt@short` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 14.33 | 497.2 | 2066 | 17.47 | 499 | 0.00 | 15.5 / 15.3 / 13.8 / 13.8 |
| `Q_gen@short` | dense preset 2 ub 512 layers 11 kvOnGpu false kv f16 kvGpuLayers 0 | 17.05 | 467.9 | 2066 | 16.55 | 1314 | 0.00 | 18.6 / 16.5 / 17.7 / 16.9 |
| `Q_max@short` | dense preset 3 ub 512 layers 34 kvOnGpu true kv f16 kvGpuLayers 0 | 32.26 | 771.5 | 2066 | 15.71 | 2284 | 0.00 | 31.0 / 31.6 / 31.8 / 33.3 |
| `Q_ssd@32` | cpu | 14.01 | 63.0 | 31759 | 11.36 | 0 | 16.23 | 13.0 / 14.0 / 13.8 / 14.3 |
| `Q_ram@32` | cpu | 14.54 | 71.4 | 31759 | 18.58 | 0 | 0.00 | 14.8 / 14.7 / 14.7 / 14.2 |
| `Q_lite@32` | stream preset 0 ub 256 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 15.76 | 197.3 | 31759 | 18.60 | 335 | 0.00 | 16.1 / 15.6 / 15.8 / 15.9 |
| `Q_prompt@32` | stream preset 1 ub 1024 layers 0 kvOnGpu true kv f16 kvGpuLayers 0 | 15.37 | 260.5 | 31759 | 18.68 | 499 | 0.00 | 16.2 / 15.6 / 15.6 / 14.9 |
| `Q_gen@32` | dense preset 2 ub 512 layers 11 kvOnGpu false kv f16 kvGpuLayers 0 | 11.27 | 261.1 | 31759 | 17.66 | 1330 | 0.00 | 16.7 / 10.3 / 11.6 / 11.9 |
| `Q_max@32` | dense preset 3 ub 512 layers 0 kvOnGpu false kv f16 kvGpuLayers 0 | 27.80 | 279.2 | 31759 | 16.60 | 2512 | 0.00 | 31.6 / 27.8 / 27.9 / 27.7 |
| `Q_max@128` | dense preset 3 ub 512 layers 0 kvOnGpu false kv f16 kvGpuLayers 0 | 26.09 | 148.1 | 130063 | 21.35 | 2512 | 0.00 | 29.1 / 27.5 / 25.5 / 25.2 |
| `Q_gen@128` | dense preset 2 ub 512 layers 11 kvOnGpu false kv f16 kvGpuLayers 0 | 10.81 | 133.7 | 130063 | 22.46 | 1331 | 0.01 | 11.0 / 11.0 / 10.6 / 10.9 |
| `Q_ram@128` | cpu | 14.27 | 53.6 | 130063 | 23.27 | 0 | 0.00 | 14.8 / 13.8 / 14.7 / 14.3 |
| `Q_ssd@128` | cpu | 12.18 | 48.9 | 130063 | 15.13 | 0 | 25.47 | 12.2 / 12.0 / 12.5 / 12.0 |
| `N_ssd@short` | cpu | 20.46 | 136.1 | 2065 | 6.00 | 0 | 64.10 | 20.2 / 20.3 / 20.3 / 20.7 |
| `N_ram@short` | cpu | 23.56 | 156.5 | 2065 | 8.42 | 0 | 0.00 | 22.3 / 21.7 / 24.3 / 24.7 |
| `N_max@short` | dense preset 3 ub 2048 layers 0 kvOnGpu true kv q8_0 kvGpuLayers 0 | 38.28 | 2699.1 | 2065 | 8.05 | 1550 | 0.00 | 38.1 / 38.2 / 37.3 / 39.3 |
| `N_ssd@32` | cpu | 18.30 | 102.6 | 31758 | 5.90 | 0 | 34.49 | 18.3 / 18.8 / 18.5 / 17.6 |
| `N_ram@32` | cpu | 22.32 | 113.6 | 31758 | 8.72 | 0 | 0.00 | 22.2 / 22.2 / 22.4 / 22.4 |
| `N_gen@32` | dense preset 2 ub 512 layers 0 kvOnGpu false kv k8v4 kvGpuSparse true | 30.55 | 149.6 | 31758 | 8.49 | 1325 | 0.00 | 31.8 / 30.9 / 30.7 / 30.1 |
| `N_max@32` | dense preset 3 ub 1024 layers 0 kvOnGpu true kv q8_0/q4_0 kvGpuLayers 0 | 31.74 | 1818.1 | 31758 | 7.90 | 1684 | 0.00 | 36.8 / 33.8 / 31.6 / 29.9 |
| `N_max@128` | dense preset 3 ub 512 layers 0 kvOnGpu false kv k8v4 kvGpuSparse true | 28.72 | 141.0 | 130062 | 11.26 | 1365 | 0.00 | 29.5 / 29.1 / 28.6 / 28.5 |
| `N_ram@128` | cpu | 18.53 | 102.4 | 130062 | 10.19 | 0 | 0.00 | 17.9 / 18.7 / 18.6 / 18.3 |
| `N_ssd@128` | cpu | 14.71 | 90.5 | 130062 | 6.02 | 0 | 71.46 | 14.2 / 13.8 / 14.9 / 15.5 |

### Quality gate: Vulkan GPU sparse KV vs CPU `mnemo-kv` (MiniCPM5, 32K & 128K filled context)

Teacher-forced next-token KLD against stock dense FP16 KV (evaluated step-by-step on deep text continuation and distant
fact retrieval at 32K and 128K filled contexts):

| Arm (`Balanced` `K8V4`, `maxP=96`, `exp=144`) | Depth | Mean KLD | p95 KLD | Text KLD | Retrieval KLD | Top-1 Match | ΔPPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU `mnemo-kv v5.1` (`base32`) | 32K | 0.0673 | 0.2295 | 0.0686 | 0.0659 | 88.89% | +1.86% |
| **Vulkan GPU sparse KV (`base32_gpu`)** | **32K** | **0.0654** | **0.2245** | 0.0691 | **0.0614** | **89.49%** | +2.46% |
| CPU `mnemo-kv v5.1` (`base128`) | 128K | 0.1522 | 0.4179 | 0.1132 | 0.1939 | 90.30% | +14.04% |
| **Vulkan GPU sparse KV (`base128_gpu`)** | **128K** | 0.1812 | 0.5316 | **0.1083** | 0.2593 | 88.69% | +15.28% |

What the runs show:
- **MiniCPM5 & `mneme-1` at 32K/128K:** native Vulkan GPU sparse attention (`GENERATE`/`MAX`) reaches **28.7–30.6 tok/s**
  at **1.26–1.36 GiB VRAM** — `2.23×` faster than `v6.9.0` at 128K (`13.1 → 29.2`) with `772 MiB` less VRAM — and keeps
  32K KLD (`0.0654`) and 128K text KLD (`0.1083`) slightly better than the CPU path. Pure-CPU RAM-first KV + 8T decode
  pool lifts MiniCPM5 Full-RAM `128K` from `11.8 → 21.7 tok/s` (`1.84×`) and 6 GB SSD `32K / 128K` from `11.9 / 11.1`
  to `19.0 / 15.3 tok/s`.
- **Qwen4 at 32K/128K:** keeping QSA indexer operations zero-copy on the CPU and placing all 41 dense layers on GPU in
  `MAX` (`2,512 MiB ≤ 2,560 MiB`) raises `MAX` from **10.2 → 27.8 tok/s (`2.73×`)** at 32K and **4.0 → 26.1 tok/s
  (`6.47×`)** at 128K, while cutting 128K prompt fill from `22.7 → 14.6 min`.
- **VRAM ceilings:** all long-context presets stay strictly under their ceilings (`LITE ≤ 384`, `PROMPT ≤ 768`,
  `GENERATE ≤ 1,536`, `MAX ≤ 2,048`, Qwen4 `MAX ≤ 2,560 MiB`), including `mneme-1 MAX` at 32K (`1,684 MiB` with
  `q8_0/q4_0` KV). One short-context run (`M_gen@short`, `f16` KV at 4K `ub 1024`) measured `1,541 MiB` (`+5 MiB` /
  `0.3%` above `1,536 MiB`, unchanged plan from `v6.9.0` where it measured `1,453 MiB`).

---

## 13. v7.2.0: Nanbeige4.3-3B (`44L × 8KV`), Generalized `C4 v5.2` Vulkan GPU Sparse KV (`32K–128K`), `kq256 Q6_K`, `DFlash2` CMR & Quality Audit

*Measured on Ryzen 7 5800XT (8C/16T, DDR4-3200) + RTX 4070 SUPER (12 GB, Vulkan) + Samsung 970 EVO Plus (`-lm dio`).*

### 13.1 Throughput & VRAM matrix (`Nanbeige4.3-3B` 22×2 Looped + 5-layer `DFlash2`)

| Scenario (`Q4_K_M` unless noted) | Depth | Mode | `tok/s` | `pp` (tok/s) | VRAM (MiB) | Live WS (GiB) | Notes |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| GPU 4K (`token_embd=CPU`, `ngram-mod+DFlash2`) | 4K | Lossless | **140.82** | 709.1 | 3,671 | 3.16 | `acc 55.9%`, 0% loss |
| GPU 4K (`token_embd=CPU`, `ngram-mod+DFlash2`) | 4K | Balanced | **147.21** | 689.6 | 3,689 | 3.16 | `acc 60.5%` |
| GPU 4K (`token_embd=CPU`, `ngram-mod+DFlash2`) | 4K | Turbo | **156.48** | 698.9 | 3,671 | 3.16 | `acc 63.9%` |
| GPU 4K Code-Edit (`ngram-mod+DFlash2`) | 4K | Lossless | **202.90** | 2,557.6 | 3,710 | 3.16 | `acc 75.0%` |
| GPU 32K `C4 v5.2` + `CMR 4096` (`E5-Q4K`) | 24,023 | Lossless | **71.33** | 82.3 | 3,848 | 7.20 | `NOVA-4821-APEX` PASS (vs 23.2 v7.1.1) |
| GPU 32K `C4 v5.2` + `CMR 4096` (`E5-Q4K`) | 24,023 | Balanced | **84.33** | 110.9 | 3,836 | 7.21 | `NOVA-4821-APEX` PASS (`3.63×`) |
| GPU 32K `C4 v5.2` + `CMR 4096` (`E5-Q4K`) | 24,023 | Turbo | **98.04** | 126.3 | 3,836 | 7.21 | `NOVA-4821-APEX` PASS (`4.23×`) |
| GPU 32K `C4 v5.2` + `CMR 4096` (`Q4_K_M`) | 24,023 | Turbo | **88.80** | 117.5 | 4,067 | 5.71 | Official `Q4_K_M`, `NOVA-4821-APEX` PASS |
| GPU 128K `C4 v5.2` + `CMR 4096` (`E5-Q4K`) | 96,200 | Lossless | **65.87** | 57.3 | 4,156 | 20.31* | `ORION-7749-OMEGA` PASS (vs 21.6 v7.1.1) |
| GPU 128K `C4 v5.2` + `CMR 4096` (`E5-Q4K`) | 96,200 | Balanced | **73.82** | 78.6 | 4,112 | 20.33* | `ORION-7749-OMEGA` PASS (`3.42×`) |
| GPU 128K `C4 v5.2` + `CMR 4096` (`E5-Q4K`) | 96,200 | Turbo | **85.00** | 61.3 | 4,139 | 20.33* | `ORION-7749-OMEGA` PASS (`3.94×`) |
| 6 GB GPU 128K `Compact-96` (`slots=96`) | 96,200 | Turbo | **81.64** | 64.6 | **3,803** | 20.33* | **`3.71 GiB` VRAM**, `ORION-7749-OMEGA` PASS |
| 4 GB GPU 32K (`slots=128`, no `DFlash2`) | 24,023 | Turbo | **51.15** | 113.6 | **2,647** | 6.67 | **`2.58 GiB` VRAM**, `NOVA-4821-APEX` PASS |
| Half-Loop 4K (`11/22` layers + `DFlash2`) | 4K | Lossless / Turbo | **34.37 / 36.36** | 96.7 | **2,305** | 2.33 | **`2.25 GiB` VRAM** |
| Pure CPU 4K (`-t 5 -lm dio`, `kq256 Q6_K`) | 4K | Lossless / Bal / Turbo | **20.62 / 21.06 / 22.64** | 68–72 | **0** | 3.37 | `+66%…+83%` vs `v7.1.0` (`12.4 tok/s`) |
| Pure CPU 12K (`-t 5 -lm dio`, `kq256 Q6_K`) | 11,998 | Turbo | **20.59** | 55.6 | **0** | 4.58 | `VEGA-3109-PULSE` PASS |
| MoE Regression: `mneme-1` `32K` (`C4 v5.2 p32_2`) | 14,100 | Balanced | **31.46** | 188.0 | 1,216 | 6.51 | `HELIOS-9042-SIGMA` PASS (0 regression) |
| MoE Regression: `mneme-1` Pure CPU `4K` | 4K | Balanced | **27.58** | 117.7 | 0 | 6.35 | `-t 4 -nr noomp` (0 regression) |

<sub>\* `128K_Seed` live RAM peak after lazy `direct_ram_` allocation is `12.75 GiB` (down from `21.79 GiB` before); `20.3 GiB` occurs only during benchmark slot-restore (`--slot-save-path`) which transiently holds a second 9.0 GiB snapshot buffer.</sub>

### 13.2 Scientific quality, RULER & UI-jitter audit

- **Bit-exactness (`SHA-256`):**
  - `kq256 Q6_K` (`nt=2..8` AVX2): `OFF == ON` bit-exact `52cc77c3b4463310`.
  - `C4 v5.2` (`p48_8`, `90.76 tok/s`, `1.28 ms/step` 44L) == `CPU K8V4` (`57.26 tok/s`) == `Stock FA` (`95.74 tok/s`): bit-exact `d51c937c8e8f2db3` across 160 tokens / 5 page boundaries; `DFlash2 nt=8` (`130.01 tok/s`) == `nt=1`: bit-exact `641c9070fa003b8e`.
- **Executable Python unit tests on `Speculative Cascades` (8 algorithmic tasks, GPU 4K):**
  - `Lossless` (`GAP=0.0`): **`8/8 = 100% PASS`**, avg **`181.5 tok/s`** (`acc 76.7%`, up to `206.9 tok/s` on `topo_sort`).
  - `Balanced (0.50/0.15)` & `Turbo (0.90/0.10)`: **`7/8 = 87.5% PASS`**, avg `181.7–181.8 tok/s` (`calc_expr` assertion failed). In `v7.2.0` shipping defaults, `Lossless` keeps `GAP=0.0` strictly bit-exact, `Balanced` tightens to `0.35 / 0.20`, and `Turbo` uses `0.90 / 0.10`.
- **Multi-task `32K` RULER (`23.2K` depth, 8 tasks / 16 items, `Q4_K_M + C4 v5.2 + DFlash2 + CMR 4096`):**
  - `Lossless`: `S-NIAH 10/50/90%` **3/3**, `VT-4hop` **2/2** (`57.1–68.6 tok/s`), `CWE-top3` **3/3** (`77.9 tok/s`), `MK-NIAH-4` `3/4` & `3/4` → **`14/16 = 87.5%`** (6/8 exact tasks).
  - `Turbo`: `S-NIAH` **3/3**, `VT-4hop` **2/2** (`74.6–95.8 tok/s`), `CWE-top3` **3/3** (`94.1 tok/s`), `MK-NIAH-4` `3/4` & `2/4` → **`13/16 = 81.2%`** (6/8 exact tasks).
- **Real `128K` RULER (`82.3K` depth, 4 hard tasks / 7 items, `E5-Q4K + C4 v5.2 Balanced + DFlash2 + CMR 4096`):**
  - `S-NIAH-10%` **1/1**, `S-NIAH-50%` **1/1**, **`VT-4hop#1` 1/1 @ `69.72 tok/s`**, `MK-NIAH-4#1` `3/4 @ 58.16 tok/s` → **`6/7 = 85.7%`**.
- **Zero-Lag CPU affinity jitter (`Pure CPU -t 5`, Core 0 excluded `0xFFFC`):** **`UI p99 = 4.8 ms, max = 7.0 ms, drops (>16.6 ms) = 0 / 4,995 (0.00%)`**.
- **Quantization KLD / PPL (`2,048` tokens):** `Q4_K_M` = `6.4165`, `E5-Q4K` = `6.5338` (`+1.83%`, `Same top-1 = 89.37%`), `E6-Q3KM` = `6.7881` (`+5.79%`, `81.35%`).
- **Rejected NO-GOs:** Loop-1 Early-Exit (`PPL 5992.60`, `26.27%` top-1); `E6-Q3KM` on Nanbeige (slower than `Q4_K_M` on both Vulkan and `kq256 Q6_K` CPU); `TB=4` default on `p48_8` (`1.2–2.0 ms/step` slower than `TB=2`).
