# Updates

What changed in each version of `mnemonic`, newest first. Installers and checksums for every version are on the
[Releases](https://github.com/TheRofli/mnemonic/releases) page; the app updates itself from there (Settings → *Updates*).

## v9.8.2 - A launch during the tuning

*2027-01-02*

- **A launch while a model is being tuned gets the whole PC.** After a download the app tunes a model for some minutes. A launch in that time was planned
  for the memory the tuning's own engine had left: a small part of the card, and for a large model too little RAM. The tuning now ends first and its
  memory is back before the plan is made.
- **The tuning compares plans fairly for large models.** Its second and later plans were made while the engine of the one before still held its memory:
  Ornith 1.5 122B, with 38 GB of experts in RAM, ran its second plan at 8 tokens per second instead of 26. It also no longer starts the same plan
  twice under another name.
- The page no longer shows a slower forecast for a large model while it runs.
- **Forecasts of recurrent hybrids.** Nemotron 3.5 and LFM2.5 find fewer of their experts in the expert cache than the forecast assumed. Nemotron 3.5
  Lightning 30B-A3B at `UD-Q4_K_XL`: forecast 50 tokens per second (67 before), measured 51.
- **Two more models checked**, downloaded and tuned through the app on an RTX 4070 SUPER with 80 GB of RAM: Nemotron 3.5 Lightning 30B-A3B, and Ornith 1.5 122B
  at `UD-Q2_K_XL` (44.5 GB) at 29 tokens per second in a new chat. In the tuning it ran at 26.5, llama.cpp's own split at 13.1.

## v9.8.1 - Ready sooner, and each model with its own sliders

*2027-01-02*

- **Each model has its own VRAM slider in OVERLOAD.** The ceiling set for one model also held for the next one and for a model just downloaded: with a
  6 GB ceiling left from another model, Muse Glimmer 30B at `IQ3_XXS` ran at 5 tokens per second instead of 40. A model whose slider was never moved
  gets the whole card. A ceiling you have set now stays with the model that is selected.
- **Faster starts on NVIDIA cards.** The driver keeps compiled shaders in one cache for all programs and stores nothing more once that is full
  (1 GB); a model it has no room for compiled its shaders again at every start. The app notices that and gives such a model a folder of its
  own. Muse Glimmer 30B at `IQ3_XXS`, from the third start on: ready in 8 seconds instead of 43, the first reply in 4 instead of 19.
- **Qwen4 reads a new document about 60% faster.** It looks a part of every token up in an 11.5 GB table on the SSD. The app now reads that table into
  free RAM in the seconds after a start, as far as it fits with 4 GB to spare; Windows gives the memory to any program that asks for it. Documents
  of 6-7K tokens, read for the first time: 1,327, 1,883 and 1,952 tokens per second before, 2,801, 3,165 and 3,230 now.
- **A drafter gets room on the card only where that pays.** When a model fits but for a layer or two, the plan gave its DFlash drafter the place of 15
  more layers. Muse Glimmer 30B at `IQ3_XXS` with 10.7 GB free: 33 tokens per second without it, 5 to 7 with it.

## v9.8.0 - The speed before the download

*2027-01-02*

- **The Hub forecasts a model's speed before you download it.** The app reads the beginning of one file of the repository (5-25 MB), plans the
  model as if it were here and shows tokens per second of a new chat for every quant, in Safe and in OVERLOAD.
- **Best on this PC** names the quant to get: the most precise one that still answers at 30 tokens per second or more, else the fastest. Above
  4 bits only when the whole model stays in VRAM.
- The model's small draft model counts in the forecast and comes with the download.
- **A model the engine cannot run says why** before the download, and at the launch of a file you already have: an unknown architecture, a part
  of a model, experts packed for another program.
- **Inkling 2 runs from the expert cache** (engine 1.0.7): Inkling-2-Mini `UD-Q3_K_XL` 49 tokens per second instead of 11, llama.cpp's own
  split 33. Its experts are stored as NVFP4, which the cache did not take, and 12 of its 24 layers run three times. The output is the same as
  without the cache (KLD 0.000000).
- Repositories that keep one shared table next to their quants (ISTA-DASLab's Qwen4) download it with each quant. Small drafters and tables are
  no longer listed as models.
- Checked with the headers of 31 popular repositories, and on the PC with four new models. Forecast and measured speed of a new chat on an RTX 4070
  SUPER, tokens per second: Qwen3-Coder-30B 132 and 140, LFM2.5-24B 130 and 115, Gemma 4 E4B 230 and 202, Inkling-2-Mini 51 and 49.

## v9.7.0 - Tuned on this PC

*2027-01-02*

The planner's rules come from other PCs. Now the app checks them on yours.

- **Tune for this PC** (Bench). It starts the model with a few launch plans for about four minutes: with its draft model, with fewer or more
  drafted tokens and without one, with more or fewer CPU threads, and with llama.cpp's own split. Each plan reads 2,000 tokens and answers
  twice: one reply that shares nothing with the text, one that rewrites code. A plan replaces the app's own only when it is at least 3% faster
  on both and wins again in a second start. The weights, the KV cache and the answers stay the same.
- **A new model is tuned after its download**, when nothing else runs on the PC. Starting a model, or *Skip*, ends it at once. The switch is
  *Settings*, *Tune new models*.
- On the PC the rules were made on (RTX 4070 SUPER, Ryzen 7 5800XT) none of the seven models tried found a faster plan, so the rules hold there. The
  tuning is for the other PCs, and for models nobody has measured yet.
- **The result is kept** for this model, mode, context, graphics card and engine. Control shows *Tuned for this PC*; Bench shows what was tried
  and has *Forget*.
- **A model the app's plan cannot start** is tuned too: it gets llama.cpp's own split.
- A model is shown by its file's name when the name inside the file says nothing (`Hf Packed 6226`).

## v9.6.0 - Any model, planned by its shape

*2027-01-02*

The planner reads the shape of a model from its file - layers, experts, attention windows, its own draft block - instead of
knowing models by name. Six models it had never seen, RTX 4070 SUPER 12 GB, OVERLOAD, 16K context, tokens per second:

| Model | v9.5.5 | llama.cpp `-fit`, no drafts | v9.6.0 |
|---|---:|---:|---:|
| Gemma 4 12B `UD-Q4_K_XL` | 3.9 | 56.5 | **115.4** |
| Gemma 4 26B-A4B `UD-Q3_K_XL` | crashed | 59.8 | **129.1** |
| Qwen3.6-35B-A3B `UD-Q3_K_XL` | 91.1 | 55.8 | **128.5** |
| Nemotron 3.5 Bolt 74B-A9B `24GB` | crashed | 29.4 | **46.9** |
| Qwen3.8-27B `UD-Q3_K_XL` | 1.9 | 7.6 | **8.4** |
| Muse-Glimmer 1.5 30B `UD-Q4_K_XL` | 2.8 | 5.0 | **8.9** |

<sub>Median of 16 chat replies (8 for Qwen3.8); v9.5.5: a shorter test.</sub>

- **Models without experts run on the graphics card.** They ran on the CPU alone. A model that fits is all in VRAM; a bigger one
  puts as many layers there as fit, with its KV cache. In Safe the card reads their prompts.
- **Small draft models are used on their own.** Gemma 4's assistant (`mtp-gemma-4-...gguf`) and DFlash drafters
  (`dflash-...gguf`) beside a model are found and started with it, and the Hub downloads them with the model. Qwen3.6's built-in
  draft block is on. Drafts never change the answer: the model checks every token.
- **A draft ends where the drafter is unsure** when the CPU computes a part of the model, where every wrong guess costs time: Muse-Glimmer 1.5
  30B, half of it in VRAM, answers at 8.9 tokens per second with it and 5.7 without.
- **Qwen4 reads long prompts twice as fast**: 11K tokens at 3,013 instead of 1,368 tokens per second. Its draft block read the
  prompt in steps of 64 tokens, now 512.
- **Going back to an earlier long chat no longer ends in an error** with Qwen4 and other models that draft with their own block, in
  one session or after a restart of the app (`failed to process speculative batch`).
- **Two crashes are gone** (engine 1.0.6): Gemma 4 26B-A4B with the expert cache at the first token, and Nemotron 3.5 Bolt 74B after
  the first prompt. The cache gives Gemma 4 the same output as without it (KLD 0.000000).
- **If the engine does not start with the app's plan, it starts with llama.cpp's own split**, and the app remembers that for the
  model. A crash now leaves its address in the log.
- Long layer lists, experts that differ by layer, sliding attention windows and tied embeddings are counted as they are, so memory and
  speed forecasts hold for new models too.
- The Hub shows models with a draft block inside (`...-MTP-Q4_K_M.gguf`), which it took for side files, and no longer lists LoRAs as models.
- The RAM line no longer covers the VRAM slider when a model has no RAM to choose.

## v9.5.5 - Every model in your folder

*2026-12-23*

- **Control lists every GGUF in the models folder.** It showed the curated models, the Hub's downloads and files picked with
  "+ Local GGUF"; a model copied into the folder, or downloaded there by another program, stayed invisible. Now the app looks
  through the folder itself, at start and each time Control or the Hub opens. Split files count as one model, and
  vision projectors, MTP heads and half-finished downloads are left out.
- **A deleted model no longer leaves an empty page.** The other quant beside it is selected, or another model on this PC.
- Local models show their size, and a split file's name comes without "-00001-of-00002".

## v9.5.4 - The VRAM slider shows who holds the card

*2026-12-23*

- **OVERLOAD keeps the VRAM slider when other programs hold the card.** A game, a render or another model can take so much VRAM
  that a big model falls back to the CPU: NemoChonk 95B with 3.7 of 12 GB free was planned at 5 tok/s, the slider vanished, and
  the page only said "GPU not used". Now the whole card stays on the slider, the part that is taken is a red dashed line, and
  below it stands how much VRAM to free and the speed it brings.
- **RAM and VRAM together.** When a plan waits for both, the page says how much of each it takes.
- The GPU and RAM bars under the speed chart show what other programs hold: gray, or red when it costs speed.
- **The plan follows the card.** When a game or a render ends, the faster plan comes by itself within a few seconds.
- The VRAM slider's line shows the size of the expert cache again.

## v9.5.3 - The RAM slider shows what is missing

*2026-12-23*

- **OVERLOAD tells you when free RAM holds the speed back.** The expert cache keeps a model's experts in RAM the GPU reads
  directly. When other programs hold that RAM, the app quietly ran a slower plan: NemoChonk 95B with 44 GB free of 80 was
  planned at 18 tok/s instead of 37 at 128K. The RAM slider now goes on to what the cache needs, the missing part is a red dashed
  line, and below it stands how much to free and the speed it brings. The speed chart draws that speed as a red dashed line.
- **The plan follows the free RAM.** Close a program and the faster plan comes by itself; before, it took a click.
- NemoChonk's prompt forecast without the cache is right: 100 tok/s instead of 260.

## v9.5.2 - NemoChonk on 6 GB, and a forecast that matches

*2026-12-23*

- **NemoChonk 95B reads prompts about 6x faster under a 6 GB limit.** It now takes the expert cache there too. RTX 4070 SUPER,
  VRAM slider at 6 GB, 16K: a 6K-token prompt 97 -> **about 600** tok/s, for a slightly slower reply, 22.8 -> about 19 tok/s.
- **Qwen4 writes faster on 4.5-6 GB of VRAM.** With few experts in VRAM its own draft block costs more than it saves, so the
  planner leaves it off there and gives its memory to the experts. The same plan with and without it, `UD-Q4_K_XL`: 4.5 GB
  35.2 -> **39.9** tok/s, 5 GB 35.2 -> **44.8**, 6 GB 47.7 -> **55.5**. The answer is the same.
- The 4.5-6 GB numbers above were taken on a PC in use, so they are rough; they will be measured again on an idle one.
- **The speed forecast matches what you get.** It is fitted to the speeds measured with engine 1.0.5: gpt-oss-20b 83 -> 130
  tok/s in a new chat (measured 129.5), LFM2 200 -> 291 (325.6), Qwen3-30B 83 -> 107 (108.7), granite 50 -> 31 (30.9). The
  first number is now a new chat, the second a full context, and Bench compares its runs with the forecast at their own
  length. Prompt speeds are fitted too.

## v9.5.1 - The expert cache on 4-8 GB of VRAM

*2026-12-23*

- **Big models use the expert cache under smaller VRAM limits.** The planner asked for room for 5% of a model's experts
  and otherwise left them on the CPU. For NemoChonk 95B that was 2.3 GB, though the 900 MB its next token needs are
  enough. RTX 4070 SUPER with OVERLOAD's VRAM slider set lower, 16K, a chat with turns of 15 to 9,600 tokens, v9.5.0
  against v9.5.1:

  | Model | VRAM limit | Generation | 8-10K-token turn, prompt |
  |---|---|---|---|
  | NemoChonk-Nano-95B-A7B `UD-Q4_K_XL` | 7 GB | 22.8 -> **32.2** tok/s | 97 -> **933** tok/s |
  | NemoChonk-Nano-95B-A7B `UD-Q4_K_XL` | 6.5 GB | 22.8 -> **26.8** | 97 -> **924** |
  | Qwen4-35B-A3B `UD-Q3_K_XL` | 4 GB | 32.3 -> **38.8** | 1,596 -> **1,706** |
  | Qwen4-35B-A3B `UD-Q4_K_XL` | 5 GB | 35.7 -> **36.9** | 1,054 -> **1,922** |
  | Qwen4-35B-A3B `UD-Q4_K_XL` | 4.5 GB | 35.5 -> 35.6 | 1,059 -> **1,564** |

- The larger prompt batches of v9.5.0 now come with less VRAM too, from 2048 tokens up. The limit you set still holds.

## v9.5.0 - The expert cache runs on the GPU

*2026-12-23*

- **OVERLOAD is faster on every model, long prompts most of all.** RTX 4070 SUPER 12 GB, 80 GB DDR4-3200, 16K context,
  the app's own plan, exact output, tokens per second, v9.4.3 (with an editor and a browser open) against v9.5.0 (on an
  idle PC):

  | Model | Generation, before | now | 6K-token prompt, before | now |
  |---|---:|---:|---:|---:|
  | LFM2-8B-A1B `Q4_K_M` | 266.0 | **325.6** | 13,639 | **14,587** |
  | mneme-1 Preview `Q4_K` | 171.1 | **191.2** | 6,924 | **7,172** |
  | gpt-oss-20b `MXFP4` | 97.7 | **129.5** | 2,266 | **4,295** |
  | Qwen3-30B-A3B `UD-Q4_K_XL` | 78.5 | **108.7** | 1,855 | **4,464** |
  | GLM-4.7-Flash `UD-Q4_K_XL` | 58.4 | **72.3** | 1,347 | **2,210** |
  | granite-4.0-h-small `UD-Q4_K_XL` | 22.7 | **30.9** | 1,206 | **1,842** |
  | Qwen4-35B-A3B `Q3_K` | 93.2 | **131.9** | 1,346 | **2,859** |
  | Qwen4-35B-A3B `UD-Q3_K_XL` | 74.1 | **108.6** | 1,383 | **2,770** |
  | Qwen4-35B-A3B `UD-Q4_K_XL` | 64.9 | **95.1** | 1,213 | **2,494** |
  | NemoChonk-Nano-95B-A7B `UD-Q4_K_XL` | 24.4 | **42.5** | 569 | **1,568** |

- **The GPU runs the expert cache itself** (engine 1.0.5). It looks up which experts a token needs, copies the missing
  ones from RAM while it works on something else, and replaces the ones that went cold. Before, the CPU did the counting
  between tokens, and every token waited for its copies.
- **A long prompt copies only the experts it uses, and streams them.** Each group of experts arrives while the GPU
  multiplies with the group before it, and a prompt is read in batches of up to 8192 tokens instead of 2048.
- **The prompt's buffer is not idle while the model answers.** Up to 3 GB of it holds cached experts until the next prompt.
  That is what makes the large batches free: NemoChonk 95B reads prompts 1.4x faster than with 2048 and generates as fast.
- **More room for the graphics driver.** With VRAM nearly full, Qwen4 could read the second or third long document of a
  session at 750 tok/s instead of 1,900: Windows had moved the driver's own memory out of VRAM. The cache now leaves
  more of it free; Qwen4 gives up 3-4% of its generation speed for that.
- **NemoChonk 95B runs all of its expert layers on the GPU** (six of 28 were on the CPU).

## v9.4.5 - The speed follows the RAM and SSD sliders

*2026-12-21*

- **The speed on the Control tab now changes when you move OVERLOAD's RAM or SSD slider.** In v9.4.4 the chart of
  speed at each context was kept from the last plan unless the VRAM slider, the context or the model changed, so the
  RAM and SSD sliders seemed to do nothing.
- Less RAM than the planner's choice turns the expert cache off: the rest of the model is read from the SSD, as in
  Safe. So the speed drops at the first step down, not little by little (Qwen4-35B-A3B UD-Q4_K_XL, 16K: 52-62 tok/s
  with all of the model in RAM, 13-17 tok/s with 20 GB).

## v9.4.4 - RAM, SSD and VRAM sliders in OVERLOAD

*2026-12-21*

- **OVERLOAD has three sliders now: RAM, SSD and VRAM.** Before, OVERLOAD took as much RAM as was free when the plan was
  made, so the split changed from one start to the next. Now:
  - *RAM for the model* is how much of the model stays in RAM; the rest is read from the SSD while it runs.
  - *SSD for the model* is the same split from the other side: moving one moves the other.
  - *VRAM for the model* works as before.
  - The sliders start where the planner puts them. Once you move one, the app keeps your choice for that model;
    **Auto** gives the choice back to the planner.

  Less RAM than the planner's choice means the expert cache is off and the rest of the model is read from the SSD, as
  in Safe. Qwen4-35B-A3B UD-Q4_K_XL, 16K, RTX 4070 SUPER, 3 short replies: 52-62 tok/s with the planner's 32.9 GB of
  RAM, 13-17 tok/s with 20 GB.
- **Safe: the context and RAM controls sit on one line.**

## v9.4.3 - The expert cache on 4-6 GB of VRAM

*2026-12-21*

- **The expert cache now runs under small VRAM limits where whole layers were planned.** The planner counted the
  expert buffer of the streaming plans in the expert cache's VRAM estimate as well, next to the cache's own copy of a
  layer's experts for a prompt, and thought the cache needed 400-760 MB more than it does. RTX 4070 SUPER, 16K, 3 short
  turns, 2 rounds:
  - GLM-4.7-Flash under 6 GB: 33.3 tok/s instead of 25.4 (the layer hybrid before); an 8K-token prompt reads at 966
    tok/s instead of 729;
  - Qwen4-35B-A3B UD-Q4_K_XL under 4.5 GB: 33.8 tok/s instead of 26.2 (dense before); an 8K-token prompt reads at 863
    tok/s instead of 1481.

  Qwen4 e6 Q3 at 64K under 4.5 GB now fits the more precise KV cache (q8_0 instead of q8_0/q4_0) and runs at 46.6
  tok/s instead of 49.6.
- **Under 6 GB the Qwen4 UD quants read prompts in larger batches.** The room the estimate gives back goes to a 2048-token
  batch: an 8K-token prompt reads at 1515 tok/s instead of 856 (UD-Q3_K_XL) and at 1320 instead of 848 (UD-Q4_K_XL).
  Short replies run about as before (45.6 against 46.8 and 40.9 against 42.5 tok/s, 2 rounds of 3 turns). UD-Q3_K_XL
  under 4.5 GB takes the more precise f16 KV cache: prompts 617 -> 860 tok/s, replies 38.9 -> 36.5.
- 8 GB and larger limits, and runs without a limit, plan as before.

## v9.4.2 - All of a VRAM limit for the expert cache

*2026-12-21*

- **The expert cache fills a VRAM limit for every model.** Under a limit (the OVERLOAD slider, or the VRAM Windows
  gave the engine last time) the app still asked the engine for its planned cache plus 1 GB, and for some models that
  stayed below what fits under the limit. It now asks for every expert, as without a limit since v9.4.0, and the engine
  stops at the limit. RTX 4070 SUPER, 16K, 3 short turns, 2 rounds:
  - GLM-4.7-Flash under 8 GB: 43.2 tok/s instead of 39.6; after an 8K-token prompt 30.2 instead of 28.2;
  - gpt-oss-20b under 6 GB: 38.4 instead of 37.3; under 8 GB: 57.6 instead of 55.7.

  Qwen3-30B-A3B and Qwen4 already filled the limit and are unchanged. With 8K-token prompts the engine stayed 422-521
  MiB under the limit.

## v9.4.1 - No VRAM jumps on long prompts, more cache under a VRAM limit

*2026-12-21*

- **No more ~0.8 GB VRAM jumps on long prompts (NVIDIA).** The engine's Stream-K matrix shaders, which it uses only on
  NVIDIA cards, sometimes made the GPU's memory in use jump by ~800 MiB while it read a long prompt, with no allocation
  of its own. RTX 4070 SUPER, prompts of ~8K tokens: 10 of 49 runs with them (mneme-1, GLM-4.7-Flash, Qwen4 e6 Q3), 0
  of 51 without. They are off now. Prompt and generation speed are the same on the 10 models tested.
- **More of the expert cache under a VRAM limit.** v9.3.9 kept 1152 MiB of the limit free for that jump; now the engine
  keeps 768 MiB. RTX 4070 SUPER, 3 short turns, 2 rounds:
  - Qwen4 e6 Q3 at 64K under 4.5 GB: 49.9 tok/s instead of 46.0;
  - Qwen4 UD-Q4_K_XL at 16K under 6 GB: 43.0 instead of 40.8; under 8 GB: 48.2 instead of 46.7.

  With 8K-token prompts the engine stayed 341-367 MiB under the limit, also on a first run with no compiled shaders on
  disk.

## v9.4.0 - More of the expert cache in VRAM

*2026-12-21*

- **The expert cache takes all the VRAM that is safe to use.** The app asked the engine for its planned cache plus
  1 GB, and for some models that stayed well below what the engine would have taken (the free VRAM after its buffers,
  less 1.1 GB). It now asks for every expert and the engine stops at that line. RTX 4070 SUPER, 16K, 3 short turns:
  - GLM-4.7-Flash: 61.0 tok/s instead of 54.0 (cache 7.2 GB instead of 5.9); after an 8K-token prompt 37.2 instead of
    33.8;
  - gpt-oss-20b: 98.1 instead of 93.6; after an 8K-token prompt 68.6 instead of 55.4, and that prompt read at 2169
    tok/s instead of 1168;
  - Qwen3-30B-A3B-Instruct-2507: 83.0 instead of 78.4.

  Qwen4, granite-4.0-h-small and NemoChonk already filled the VRAM and are unchanged. The GPU's memory in use stayed at
  10.4-11.2 GB of 12 with 8K-token prompts.

## v9.3.9 - The VRAM limit holds on long prompts

*2026-12-21*

- **The expert cache now stays under a VRAM limit with long prompts too.** v9.3.8 left 512 MiB of the limit for what
  the engine adds after the cache. With a long prompt the GPU's memory in use sometimes grows by another ~830 MiB while
  the cache copies each layer's experts to the GPU, and Qwen4 e6 Q3 at 64K under a 4608 MiB limit reached 5220 MiB. The
  engine now keeps 1152 MiB for it: at most 4597 of 4608 MiB in 5 runs with prompts of 8K tokens. Part of v9.3.8's
  speed goes back, RTX 4070 SUPER, 3 short turns:
  - Qwen4 e6 Q3 at 64K under 4.5 GB: 44.9 tok/s (v9.3.7 43.4, v9.3.8 52.5);
  - Qwen4 UD-Q4_K_XL at 16K under 6 GB: 41.0 tok/s (38.3, 45.3); under 8 GB: 49.7 (47.7, 51.8).
- **CPU forecasts.** Analyze system's RAM reading is compared with the reference PC, measured again the way Analyze
  system has measured since v9.3.3: 41.0 GB/s instead of 42.0.

## v9.3.8 - Full speed under the VRAM slider

*2026-12-21*

- **A VRAM limit no longer leaves a gigabyte of it empty.** Under a limit (the OVERLOAD slider, or the VRAM Windows
  gave the engine last time) the expert cache was given its planned size less 448 MiB, and the plan already counted
  400-800 MiB more for everything else than the engine used: up to 1.3 GB of the limit stayed unused. The engine now
  gets the limit itself, measures what it holds before the cache and gives the cache the rest. RTX 4070 SUPER, Qwen4:
  - e6 Q3 at 64K under a 4.5 GB limit: 52.5 tok/s instead of 43.4 (the cache 1.2 GB instead of 0.5);
  - UD-Q4_K_XL at 16K under 6 GB: 45.3 tok/s instead of 38.3; under 8 GB: 51.8 instead of 47.7.

  The engine stays under the limit: at most 4524 of 4608 MiB, 6046 of 6144 and 7973 of 8192 with prompts of 8K
  tokens.
- Engine 1.0.4 ([engine/README.md](engine/README.md)).

## v9.3.7 - Faster replies after short messages

*2026-12-21*

- **Replies after a short message are faster on the expert cache.** After a short prompt the cache now keeps the
  experts the prompt used most rather than every expert it touched. 6 short chat turns, RTX 4070 SUPER, generation:
  gpt-oss-20b 82.5 tok/s instead of 78.3, GLM-4.7-Flash 50.0 instead of 49.0, Qwen4 UD-Q4_K_XL 68.6 instead of 67.7.
  The short prompts themselves read up to 5% slower.
- **granite-4.0-h-small reads short prompts 36% faster** (60-83 tokens: 46.5 tok/s instead of 34.1). For models whose
  short prompts touch most of their experts, the engine now copies them to the GPU in one pass.
- Engine 1.0.3 ([engine/README.md](engine/README.md)).

## v9.3.6 - Short prompts twice as fast

*2026-12-21*

- **A short message reaches its first token about twice as fast on the expert cache.** A prompt of 9 to 127 tokens
  read every expert it chose in system memory; it now runs in steps of 8 tokens that read the experts the cache holds
  in VRAM. 8 short chat turns, RTX 4070 SUPER: Qwen4 UD-Q4_K_XL reads them at 75 tok/s instead of 44, gpt-oss-20b at
  138 instead of 59, GLM-4.7-Flash at 71 instead of 35. Generation speed is unchanged. Longer prompts are read
  faster too when their last part is short (Qwen4, 2K-token prompts: 1229 tok/s instead of 1040).
- **Models load about 2.5 s faster from the second start on.** The engine keeps the GPU shaders it compiles in
  `%LOCALAPPDATA%\mnemonic\shader-cache` instead of compiling them again at every start (GLM-4.7-Flash: 10.3 s instead
  of 12.8 s). The first reply no longer stops for shaders it had not needed yet.
- Engine 1.0.2 ([engine/README.md](engine/README.md)).

## v9.3.5 - NemoChonk at 22 tok/s

*2026-12-21*

- **NemoChonk-Nano-95B-A7B runs on the expert cache: 22.5 tok/s instead of 1.5** (UD-Q4_K_XL, RTX 4070 SUPER, 80 GB
  RAM, 16K context; median of 3 short prompts). Prompts of 5K tokens read at 450-490 tok/s.
  - The model's 28 expert blocks sit among 40 (an attention block every fifth, three dense blocks first). The plans named
    "the last N blocks", which here held fewer expert blocks than planned, so the cache would have pinned more experts
    than Windows allows. The expert patterns now name the expert blocks themselves.
  - Its routing keeps to a smaller set of experts than Qwen4's, so the forecast of the cache was too low and the
    layer hybrid was picked. The forecast now uses this model's own measured curve.
  - The VRAM estimate counts its two expert tensors per block (latent up and down), not three.
- **Experts that do not fit Windows' shared GPU memory stay in ordinary RAM.** The engine put experts kept for the CPU
  into the GPU's pinned host buffer, and past about half the RAM they were read at a crawl: NemoChonk's layer hybrid ran
  at 1.5 tok/s, and at 19.2 with them in RAM. Smaller sets keep the host buffer, where the GPU reads their prompts
  (Qwen4 GENERATE: 6K-token prompts at 600-650 tok/s there, 234 from RAM).
- **When the engine stops after it started, the app says why**: the cause from the engine's log and where the log is
  saved.

## v9.3.4 - NemoChonk stays up

*2026-12-20*

- **NemoChonk-Nano-95B no longer relaunches into a crash.** After it loaded, the VRAM check saw "VRAM overflowed into
  shared memory" where there was no overflow, saved a smaller VRAM limit for a day and relaunched with a plan that the
  engine aborted on. The model's 56 MXFP4 expert tensors are ones the Vulkan backend cannot run, so the engine keeps
  them in host memory: 1.7 GB planned for VRAM sat in shared memory instead, which looked like a spill. The
  engine now names its model buffers in its log, and the check reads where the weights really went.
- **mnemo-kv only on the architectures it was tested on** (MiniCPM5 and mneme-1, Qwen4, Qwen3-Next, Nanbeige, LFM2,
  Llama and Qwen). On NemoChonk it aborted at its first step.
- **A VRAM limit learned by another version is measured again**, so the limit v9.3.3 saved for NemoChonk is dropped.

## v9.3.3 - NemoChonk loads, weak PCs measured right

*2026-12-20*

- **NemoChonk-Nano-95B and other models with most of their weights in the GPU's host memory load again.** In OVERLOAD
  the engine failed at about 14 s with "device lost". The app asked Windows to keep the RAM target in the engine's
  working set, and that reservation came out of the same physical memory as the 46.5 GB the GPU had pinned. A GPU plan
  no longer gets that hint: its weights are pinned already. CPU plans keep it.
- **A failed launch says why.** The message shows the engine's first error line instead of "exiting due to model
  loading error", and the engine's log is saved to `%LOCALAPPDATA%\mnemonic\logs\engine-last.log`.
- **Analyze system measures RAM right on busy PCs.** A 16 GB laptop with other programs open reported 330.6 GB/s, seven
  times what its dual-channel DDR4-2933 can deliver (46.9 GB/s), and the planner then promised it 30% too much speed.
  The reading threads now time themselves, the result is the median of three, readings above the memory's peak are
  ignored (in calibrations saved before too), and a busy CPU is noted.
- **Bench runs ask different questions.** All runs used one prompt, so the later ones repeated the first answer and
  the n-gram drafts copied it: 5.4 tok/s in the warm-up, 8.4 in the last run. Each run now asks something else, and
  the result is what a chat gets.
- **Smaller fixes.** The power plan's name is read in Unicode (a Russian Windows showed it in mojibake). A second drive
  letter for the same volume (subst) is listed once. Hovering over the RAM line in Control says how much more memory
  would hold all of a MoE model's experts.

## v9.3.2 - No freeze when the engine stops

*2026-12-19*

- **The PC no longer freezes when the engine stops or restarts.** In OVERLOAD the expert cache keeps the model's
  experts in RAM, locked for the GPU (Qwen4: 14 GB, which Task Manager counts as shared GPU memory). The app used to
  kill the engine, and Windows then released all of that memory at once: the whole PC stopped for about 15 s, and for
  minutes when the next engine was already loading (after moving the VRAM slider, changing the context or the model,
  or an update), because two engines held it together. Now the app asks the engine to exit, the engine frees its
  memory itself (in 2 s on an RTX 4070 SUPER with Qwen4 Q3, and no thread on the PC waited longer than 0.7 s), and
  the next engine starts only once Windows has the memory back. Meanwhile Control reads "Waiting for Windows to free
  the previous engine's memory".
- **The VRAM slider holds in OVERLOAD.** The expert cache was given 1 GB more than its plan, so with the slider at
  4.5 GB the engine took 5.1 GB once loaded and 5.9 GB after a long prompt. Under the slider it now takes its plan
  less a margin: 3.9 GB at most over a 5K-token prompt and 8 replies. Its VRAM bank is smaller than before, and so
  is the speed (Qwen4 Q3 at 64K, one run each: 33-41 tok/s against 51-65), so for the old speed set the slider to
  about 6 GB, which is what the engine used before.
- **No engine crash when you switch to another window.** GPU IdleBoost gives the GPU back while you work in another
  app; with Qwen4's MTP or a draft model the engine aborted on that switch. mnemonic (engine) 1.0.1 takes it, and the
  app now switches only where it frees VRAM: weights streamed to the GPU, without the expert cache, MTP or a draft
  model.
- **No app crash on update.** The app closed the engine twice while updating and crashed; it closes it once.
- mnemonic (engine) 1.0.1: `POST /mnemo/exit` and the GPU switch on a shared scheduler
  ([engine/README.md](engine/README.md)).

## v9.3.1 - Saved models in the Hub, a steadier Control

*2026-12-19*

- **The Hub has Saved and Search.** Saved lists the five mnemonic models, downloaded or not, and the Hugging Face
  models downloaded here; each quant is downloaded, resumed or removed there. Search sorts by downloads, trend, likes,
  last update or creation date.
- **How each quant runs on this PC.** Every quant shows Safe and OVERLOAD with a verdict (great, good, works, slow,
  won't run), and the Hub names the best quant and mode. For the mnemonic models the verdict is the planner's forecast
  in tokens per second, the one Control shows; for Hugging Face files it comes from their size and this PC's RAM, VRAM
  and free disk.
- **Control lists what is on disk.** The model ring shows the downloaded models only, at most two on each side of the
  selected one. The quant switch appears only when more than one quant of the model is downloaded, and a model whose
  chosen quant was deleted switches to the one it has.
- **Nothing moves when you switch between Safe and OVERLOAD.** The bottom panel keeps one height, and the launch,
  GPU and delete buttons keep their places. The OVERLOAD line no longer reads "Expert cache NaN GB" for a quant that
  is not downloaded.
- **The window.** It reopens at the size, place and state it had, after an update too. Maximized and full screen have
  square corners. Closing it hides it to the tray without a notification.
- **Rig is about this PC.** The passport, live graphs of CPU, RAM, VRAM and GPU load, where a token's time goes, the
  expert map, and each drive's free space and measured read speed, on one screen without scrolling. Which models fit
  is now in the Hub.
- **Settings** (formerly Config) has a card for mnemonic (engine): its version, its llama.cpp base, the build the
  selected model runs and the builds installed.
- **Bench** shows what it will test (model, mode, context, GPU, forecast), the result against the forecast with the
  range of its runs, and a chart of your last runs on this PC.
- Scrollbars match the app. The engine is the same as in v9.3.0, named mnemonic (engine) 1.0.0.

## v9.3.0 - mnemonic (engine) 1.0.0 and the Hub

*2026-12-19*

**A new engine: mnemonic (engine) 1.0.0.** The engine is now mnemonic's code on llama.cpp `752103e95` (2026-12-18), 372
upstream commits past the `401563f` (`b12499`, 2026-11-18) base of the v9 engines, with every part carried over: the
expert cache, SSD streaming, mnemo-kv, the models and kernels. Config shows its name and version. Same PC and plans,
v9.2.0's engine against the new one in alternating order, median of three runs, generation in tokens per second:

| Model | Context | v9.2.0 | 1.0.0 |
|---|---|---:|---:|
| Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | 16K, 12 prompts | 70.2 | **74.1** |
| Qwen4-35B-A3B `UD-Q3_K_XL` + MTP | 16K, 12 prompts | 82.6 | **90.4** |
| Qwen4-35B-A3B `UD-Q4_K_XL`, no MTP | 16K | 55.4 | **61.3** |
| Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | 128K, filled to 120K | **55.3** | 53.2 |
| Qwen4-35B-A3B `UD-Q3_K_XL` + MTP | 128K, filled to 120K | 71.8 | **81.3** |
| Qwen3.8-Flash-Next `UD-Q2_K_XL` + MTP | 16K | 25.5 | **28.1** |
| mneme-1 Preview `Q3_K_M` | 16K | 150.1 | **184.1** |
| mneme-1 Preview `Q4_K` | 32K, filled | 132.1 | **135.4** |
| Nanbeige4.3-3B + DFlash2 | 32K | 106.2 | **133.8** |
| Safe: Qwen4-35B-A3B `UD-Q4_K_XL` + MTP | 16K | 19.7 | **21.4** |
| Safe: Qwen4-35B-A3B `Q3_K` (e6) + MTP | 16K | 35.4 | **35.8** |

**Qwen4 with MTP drafts is faster.** Over 12 prompts `UD-Q4_K_XL` + MTP generates 5.6% faster and `UD-Q3_K_XL`
9.4%. The new engine rounds a little differently (KL divergence 0.025 against a CPU reference, v9.2.0's GPU path
0.026), so a greedy answer can take another turn, and MTP drafts some texts better than others: on a single prompt the
gain can be larger or smaller.

Three engine changes did most of it (the same tokens before and after each):

- **The expert cache no longer stops the GPU to swap.** It uploaded the new bank maps from ordinary memory, and every
  such upload waited for the GPU: about 10 ms each time it swapped experts, every 8 decode steps. From pinned memory the
  upload is queued ahead of the next step: Q4 67.1 -> 69.5 tok/s, Q3 86.0 -> 90.3.
- **MTP catches up inside the next draft.** The tokens the MTP head has not seen yet are decoded together with its next
  draft instead of in a step of their own: +2.8%.
- **Prompts run in their own order.** The new llama.cpp reorders every GPU graph so that more of it runs at once. For a
  prompt on Vulkan that took up to 800 MB more VRAM and, in most runs, made mneme-1 read a 32K prompt ten times slower
  past 20K tokens. Prompt graphs now keep their order; generation steps are still reordered.

**Long contexts.** The new llama.cpp has a sparse path for flash attention that, over a long context, took about 1.2 GB
more VRAM while the prompt was read, after the expert cache had filled VRAM: Qwen4 `UD-Q3_K_XL` + MTP at 128K fell to
39.5 tok/s. The engine uses the dense path, as v9.2.0 did. At 128K filled to 120K, `UD-Q3_K_XL` generates 13%
faster than with v9.2.0 and reads the prompt 10% faster; `UD-Q4_K_XL` generates 4% slower but reads the
prompt 12% faster, so a 120K prompt and its answer finish sooner unless the answer runs past 23,000 tokens.

**Exact only.** Fast is off in this version: every model runs Exact, bit-exact for its engine, and the mode switch on
Control is gone; the context row takes its place. A model saved in Fast opens in Exact.

**Hub: models from Hugging Face.** A new tab searches the GGUF models on Hugging Face (the most downloaded first) and
lists each repository's quants with their size and where they run on this PC: *Fits in VRAM*, *GPU + RAM*, *CPU, in RAM*,
*Experts from SSD* (a MoE larger than RAM), *Too large* or *Not enough disk*. *Download* fetches a quant into
`<models>\hf\<owner>\<repo>`, resumes after *Pause* or a lost connection, and checks each file's SHA-256 against
Hugging Face. A downloaded quant joins the Control slider like a curated model and gets a plan of its own; a vision
projector under 2 GB comes with it. *Remove* deletes the files. Repositories that need an account open on the website.

**Other changes**

- The engine compiles its Vulkan pipelines when it first needs them: a model's first load takes 2-4 s longer.
- `--version` and `/props` name the engine: `mnemonic-engine 1.0.0 (llama.cpp 752103e95)`. The whole engine is one
  patch against llama.cpp in [engine](engine/README.md).

More in [Benchmarks](docs/BENCHMARKS.md).

## v9.2.4 - The VRAM Slider Comes Back

*2026-12-18*

**The OVERLOAD VRAM slider no longer disappears.** At its left end it gives the model 1 GB, too little for
Qwen3.8-Flash-Next even to stream its weights, so GPU Assist turned off and the slider hid with it: the model stayed on
the CPU with no way to give the VRAM back. Now the slider stays while a ceiling is set and says *too little for this
model: it runs on the CPU, move right*.

**Reset cap clears the OVERLOAD ceiling too.** The Config button reset only the VRAM cap Windows had imposed.

The engine is v9.2.0's, unchanged.

## v9.2.3 - More VRAM Never Means a Slower Plan

*2026-12-18*

**In OVERLOAD, Exact keeps the precise KV cache and Fast takes a smaller one where it frees a layer.** OVERLOAD's MAX
used to take whichever plan put the most expert layers in VRAM, and the KV cache type came with it. So a few MiB more
VRAM could swap `q8_0/q4_0` for `q8_0` at the same layers, and the forecast fell: mneme-1 Preview `Q4_K` at 32K, VRAM
slider 8.8 to 9.0 GB, 123.7 to 115.4 t/s. Now:

- **Exact** runs the most precise KV cache that fits, `q8_0` (`f16` next to the expert cache up to 32K), never
  `q8_0/q4_0`. More VRAM goes to more expert layers or cached experts.
- **Fast** runs every expert exactly too and takes a smaller cache where the VRAM it frees holds one more expert layer or
  more cached experts, if that forecasts over 3% faster. Its button names the cache (*KV 8/4-bit*). Where the smaller
  cache frees nothing that pays, Fast is off, as before.

mneme-1 Preview `Q4_K`, 32K context filled to 30K, two runs each:

| VRAM ceiling | Mode | KV cache | Expert layers in VRAM | Generation | Prompt |
| --- | --- | --- | ---: | ---: | ---: |
| 8.75 GB | Exact | `q8_0` | 26 / 27 | 111.8, 116.8 | 3,900, 4,024 |
| 8.75 GB | Fast | `q8_0/q4_0` | 27 / 27 | **127.3, 132.8** | 1,920, 1,774 |
| none | Exact | `q8_0` | 27 / 27 | 128.9, 133.1 | 4,537, 4,672 |

**The forecast no longer charges a KV cache by its bytes.** With every layer in VRAM, `q8_0/q4_0` generated as fast as
`q8_0` (131.1 against 131.0 t/s) where the forecast said 123.7 against 115.4. The slider's drop above was this mistake:
both plans held all 27 layers. Plans in the layer hybrid and the expert cache now forecast the same for every cache
type, so `q8_0` and `f16` plans forecast higher than before, the more so the longer the context (mneme-1 `Q4_K` with
every layer in VRAM at 32K: 115.4 to 123.7 t/s, measured 131).

In Exact a tight VRAM budget can now be slower than in v9.2.2, which took `q8_0/q4_0` to fit one more layer: the first
row above, where v9.2.2 ran the second. Fast keeps that speed. KV quality against `f16` (MiniCPM5, 8K): KL divergence
0.003 for `q8_0`, 0.021 for `q8_0/q4_0`. More in [Benchmarks](docs/BENCHMARKS.md).

The engine is v9.2.0's, unchanged.

## v9.2.2 - Each Model Chats With Its Own Sampling

*2026-12-18*

**The chat uses the sampling that each model asks for.** Every model used to chat with the same sampling, temperature
0.60 and min-p 0.05, whatever its authors recommend. A GGUF can name its own in `general.sampling.*`, and the app now
reads it: mneme-1 Preview asks for temperature 1.0 and top-p 0.95; Qwen3.8 and Qwen4 for temperature 1.0, top-p 0.95
and top-k 20; Nanbeige4.3 for 0.6, 0.95 and 20. With a model's own sampling, min-p is 0 and the repeat penalty 1.0. A
model whose file names none keeps the app's values, including those you set in earlier versions.

**The sampling sliders are kept for each model.** Moving one changes the sampling of the model in the chat only. The
sampling pill says whether that is the model's own (*model*) or yours (*custom*), and the new *Model* button brings the
model's own back.

**A min-p of 0 stays 0.** The slider showed 0, but the message went out with 0.05.

**The loop guard stops long repeated blocks.** A mneme-1 reply repeated the same 372-character paragraph fourteen times
and ran on, because the guard looked only for repeats of up to 200 characters. It now also stops a block of up to 3,000
characters repeated four times in a row.

The engine is v9.2.0's, unchanged.

## v9.2.1 - Fast Means Fast Everywhere

*2026-12-18*

**A Turbo saved by an older version now opens as Fast.** Since v9.0 the app has two modes, Exact and Fast, but a model
whose profile still said Turbo kept running Turbo, a stronger expert tail-skip, under the Fast button. The button then
showed Fast's forecast and loss, the speed line and the chart showed Turbo's: mneme-1 Preview `Q3` at 32K read
"~1% loss · ~34.4 t/s" on the button and 37.6 t/s below it. Such a profile now runs Fast, so all three agree.

**Rig compares the models in Fast.** The cards of models other than the selected one were forecast in Turbo, a mode the
app no longer offers.

**The speed chart follows the model's GPU switch.** Turning *CPU Only* / *GEN* on the model card left the previous curve
on screen until the context, the RAM or the mode changed: the chart's cache ignored that switch.

The engine is v9.2.0's, unchanged.

## v9.2.0 - Long Contexts Closer to Dense, the Second Drive as an Accelerator

*2026-12-18*

**mnemo-kv 6.0: at 128K the sparse KV cache reads three times as many pages.** Balanced and Lossless used fixed page caps
(96 pages, up to 144 for a hard query, in Balanced): 9% of a 32K context but 2.3% of a 128K one. With mnemo-kv 6.0 the
caps grow with the context past 32K (Balanced) and 43K (Lossless), to 3/32 of its pages: 384, up to 576, at 128K
(433 pages per step on average instead of 142). mneme-1 Preview `Q4_K` at 128K, 512 tokens teacher-forced against the
same model with dense FP16 attention:

| Balanced at 128K | KL divergence | on retrieval spans | perplexity gap | top-1 agreement | decode step |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed caps (v9.1) | 0.147 | 0.190 | +9.6% | 90.9% | 122 ms |
| caps that grow with the context (v9.2) | **0.077** | 0.086 | +0.7% | 90.9% | 134 ms |

Other knobs moved the divergence the wrong way or barely: re-scoring the pages at every step 0.145, a 95% coverage
target 0.163, a 25% budget 0.158; fixed caps twice and three times as large 0.112 and 0.095. Turbo keeps its caps;
contexts up to 32K are unchanged, and so are their prompt caches.

**A model larger than the second NVMe's free space can still use it.** When a model streams its experts from the SSD
(its RAM pool keeps only part of them), a copy of the model on the second NVMe lets the engine read from both drives
(v8.1). That copy had to be the whole model. Now *Mirror model* in Config (2nd NVMe) copies only the next experts the
model's profile says it reads most, up to a budget (16 GB by default, set next to the button; 50 GB always stay free on
that drive):

- the copy has the model's file names and sizes, but only the copied ranges take space (NTFS sparse files);
- the engine lists the ranges the copy holds and reads an expert from it only if the copy holds all of it, from
  whichever drive has fewer reads in flight; everything else is read from the model's own drive;
- each range is copied in whole 64 KiB units, read back and compared with the model before the copy gets the model's
  name; a copy older than the model file is ignored, and so is a sparse file without holes;
- *Remove copy* deletes it. Rig's storage tile shows the copy's size and drive.

A model that fits the budget is still copied whole, as before. Measured: Qwen4-35B-A3B `UD-Q3_K_XL` on the CPU, the model
on D: (Samsung 970 EVO Plus), the copy on C: (TEAM TM8FPK001T), 4K context, ~2K-token turns, median of three runs (the
small pool: mean of two), generation tok/s and MiB read per token from D: / C:

| RAM pool, copy on C: | v9.1.1, one drive | v9.2.0, one drive | v9.2.0 with the copy | MiB per token, D: / C: |
| --- | ---: | ---: | ---: | ---: |
| 9,000 MiB, copy 7.1 GiB | 9.82 | 9.79 | 9.86 | 71.5 / 0 -> 42.3 / 29.3 |
| 3,000 MiB, copy 8.5 GiB | 7.69 | 7.68 | **8.04** | 274.2 / 0 -> 152.4 / 121.8 |

With the larger pool the CPU is the limit (the drive delivers 0.7 GB/s): the copy takes 41% of the reads and the
speed stays. With a 3,000 MiB pool, about what a 16 GB PC gives this model, the drive delivers 2.1 GB/s, and the copy,
which takes 44% of the reads, adds 4.7%.

**Other changes**

- Rig no longer lists small volumes such as a recovery partition with a drive letter (it showed as `E:\ 0/0 GB`).

**Measured and not shipped**

- Qwen3.8-Flash-Next: computing the experts that miss the VRAM banks on the CPU instead of gathering them over PCIe, as
  Strata does. Without MTP, 16K: the app's plan 20.3-20.5 tok/s; every expert in RAM, misses on the CPU 13.7 (6
  threads) / 17.6 (8 threads); every expert on the CPU without banks 14.1; banks for the nine CPU layers too 20.0-20.1.
  This CPU multiplies these experts (IQ2_S / IQ3_XXS / IQ4_NL / Q2_0) at about 12-15 GB/s, slower than the PCIe gather;
  it would pay only with the CPU and the GPU working on the same layer at once, which the graph scheduler does not do yet.
- Qwen4's MTP block with its experts on the CPU (as Qwen3.8's head since v9.1.1): `UD-Q4_K_XL` 74.1 / 73.4 -> 70.5 /
  71.8 tok/s, `UD-Q3_K_XL` 80.6 / 80.3 -> 77.5 / 76.7. They stay pinned.

Every run is in [Benchmarks](docs/BENCHMARKS.md).

## v9.1.1 - The Engine Sizes Its Own VRAM Banks

*2026-12-18*

**Qwen4-35B-A3B: +8%.** `UD-Q4_K_XL` with MTP at 16K: 68.5 -> **74.1 tok/s**; `UD-Q3_K_XL`: 75.4 -> **80.7**
(~2K-token turns, RTX 4070 SUPER, the app's own plans, v9.1.0 against v9.1.1 interleaved). The expert cache's VRAM banks
were sized by the planner from the VRAM free when the model starts, with a margin that had to cover every PC. Now the
engine sizes them itself, when it allocates them:

- it first reserves its compute buffers, then reads the device memory still free (Vulkan `VK_EXT_memory_budget`);
- the banks get that, less the copy of the largest expert tensor that a long prompt makes and 1,100 MiB of headroom for
  the MTP draft context and the driver;
- the planner asks for 1,024 MiB more than its own estimate, and the engine cuts the request to what fits.

On this PC Qwen4 gets 6,473 MiB of banks instead of 5,600, and a plan can no longer fall off the VRAM cliff (v9.1.0):
asked for 7,200 MiB, which spilled to 46 tok/s before, the engine takes 6,473 and runs at 73.5. Qwen3.8-Flash-Next was
already at the edge (3,215 MiB instead of 3,232, 25.4-25.9 tok/s as before). What the banks hold never changes an
answer: Qwen4 with the larger banks is token for token identical to v9.0.5 (10 prompts x 512 tokens).
`LLAMA_MEC_RESERVE_MIB` sets the headroom; a negative value turns the cut off.

**Qwen3.8-Flash-Next: 25.7 -> 26.4 tok/s.** Its MTP head's experts are now computed on the CPU, with the last nine
layers' experts: the draft reads them for one or two tokens a step, mostly as misses over PCIe. Pinning two more trunk
layers in the memory that frees instead was not faster (25.8-26.6), and every layer pinned does not fit Windows' limit
for GPU-visible memory (about half the RAM).

**Control**

- The model ring spaces its items by the widths of the names it shows: the front model by its full name, the others by a
  short one ("Qwen3.8-Flash-Next" without "(125B)"), and the front name is never cut. In a small window the ring is one
  column wide and a name that does not fit there shows its short form. A stress test of wheel turns, drags, tab and
  OVERLOAD switches and resizes at 1280 to 2560 px wide found labels under a neighbour's emblem 8-10 times per run and
  cut front names 8-21 times in v9.1.0, none now.
- The light field under the glass is drawn as on the README banner: low-resolution, ordered-dithered with a 4x4 Bayer
  matrix, scaled up with hard pixel edges, with a few pixel stars at the top. It stands still while a reply is
  generated, in the background and with reduced motion.
- The model descriptions say what each model is; its speed on this PC comes from the plan, as everywhere else (the old
  texts still promised "110-116 tok/s" and "150+ OVERLOAD").

**Measured and not shipped**

- A longer MTP draft that stops at an unsure token (`--spec-draft-p-min`): Qwen4 70.2 tok/s with 2 drafted tokens,
  62.2 with up to 3 (p 0.70), 56.6 with up to 4 (p 0.85); Qwen3.8 25.5-25.8 in all three. Two tokens stay.
- More decode threads for Qwen3.8's CPU layers: 4 / 6 / 8 threads 25.1-25.6 / 25.6-25.7 / 25.4-25.9 tok/s, within
  noise. Four stay.

Every run is in [Benchmarks](docs/BENCHMARKS.md).

## v9.1.0 - Qwen3.8-Flash-Next at 26 tok/s, Faster Qwen4, a Live Rig

*2026-12-18*

**Qwen3.8-Flash-Next (125B) runs on the expert cache, with its MTP head.** A third quant, `UD-Q2_K_XL` (79.6 GB, of
which 42.9 GB are experts), fits the experts of 39 of its 48 layers in the half of the RAM that Windows lets the GPU
read; the experts of the last nine layers are computed on the CPU. The download now brings Unsloth's shared MTP head
(`MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`, 1.9 GB): the engine appends it to the model as one more block, so it
drafts against the model itself, as Qwen4's built-in block does. Measured on 80 GB DDR4-3200 + RTX 4070 SUPER, 16K,
four ~2K-token turns, median of three runs (generation / prompt tok/s):

| Qwen3.8-Flash-Next | v9.0.4 | v9.1.0 |
| --- | ---: | ---: |
| `UD-Q3_K_XL`, SSD pool | 11.7 / 198 | |
| `UD-Q2_K_XL`, expert cache | | 20.8 / 580 |
| `UD-Q2_K_XL`, expert cache + MTP head | | **26.2 / 554** |

The quant switch reads UD-Q4 / UD-Q3 / UD-Q2. The Engram shard and the MTP head hold the same bytes in every quant, so
a second quant links them instead of downloading them again. Without the MTP head the model runs as before; the head
is used with the expert cache only (the SSD-pool plans of UD-Q3 and UD-Q4 run without it).

As with Qwen4's own MTP block, an answer with the MTP draft is the model's own but not token for token the one without a
draft: the model checks the drafted tokens three at a time, and a batch of three rounds differently from a single token.
Over 10 prompts x 256 tokens, 2 of Qwen3.8's answers and none of Qwen4's are identical to the run without MTP; they part
at near-ties, such as the order of two columns in a query. Exact keeps its meaning: what the cache holds never changes
an answer.

**Qwen4-35B-A3B: 65.4 -> 69.2 tok/s** (UD-Q4_K_XL, MTP, 16K, the same 5,600 MiB of banks), from two engine changes that
keep the output token for token identical to v9.0.5 (10 prompts x 512 tokens, with and without MTP):

- the gated delta net writes its recurrent state in place instead of through a copy;
- a missed expert is gathered over PCIe in 16-byte words.

**The VRAM cliff.** Bigger VRAM banks hold more experts, until the process needs more VRAM than is free: then the
driver moves buffers to shared memory and both speeds collapse. Qwen4 UD-Q4_K_XL with MTP: 68.8 tok/s with 5,600 MiB of
banks, 73.3 with 6,400, 57.8 with 6,800, 46.1 with 7,200 (prompts ~1,000 / 1,014 / 830 / 391). Qwen3.8 UD-Q2_K_XL with
MTP: 25.4 / 25.7 / 26.2 tok/s with 2,800 / 3,200 / 3,600 MiB, about 17.5 with 4,400. The planner sizes the banks from
the VRAM that is free when the model starts and keeps its margin: on this PC about 5,900 MiB for Qwen4 and 3,500 for
Qwen3.8. Every run is in [Benchmarks](docs/BENCHMARKS.md).

**Rig, live.** The Rig tab shows:

- CPU, RAM, VRAM and GPU load, sampled once a second while the tab is open, with the last minute and a half drawn;
- where a token's time goes with the expert cache: dense weights, experts in VRAM, experts over PCIe, experts on the
  CPU, the context and the small kernels, with the largest part named and what would shrink it;
- the expert map: the experts of every layer sorted by how often your chats picked them, and the share the VRAM banks
  hold.

The giant-model card describes Qwen3.8-Flash-Next with its own forecast, RAM and disk needs, in place of a DeepSeek model
the catalog never had.

**Other changes**

- The Models tab is gone: models are chosen, downloaded and switched between quants on Control.
- Switching OVERLOAD on or off no longer re-renders the whole chat, which made the switch slow in long chats.
- Control, the speed-at-context chart and Rig show the plan of the selected context, so their tok/s agree.
- The GGUF inspector knows the newer tensor types (Q2_0, Q1_0, NVFP4, F8_E4M3) and the KV size of models with one
  attention layer in four: Qwen3.8's UD-Q2_K_XL read as 64.4 GB of experts instead of 42.9.
- The expert cache's first fill without a profile spreads the banks over every layer (Qwen3.8 had 32 of 39 layers
  uncached), and a learned Qwen3.8 profile is bundled.
- MTP with the expert cache is forecast at its measured gain (x1.22 over no draft, was x1.09).

## v9.0.5 - Control Stage for Big Screens

*2026-12-17*

On a window of at least 1440 x 820 the Control tab no longer leaves the middle of the screen empty. It becomes a stage:

- **The model ring runs across the top**, a dial with a track and a marker under the front model. Drag it sideways,
  scroll it, or use the arrow keys.
- **The hero takes the left**: a larger emblem and title, with the play button and quant switch under them; the light
  field sits behind it.
- **Speed at each context** fills the right: this PC's forecast generation speed for the selected model at every context
  the selector offers (4K to 256K), with the same RAM, mode, OVERLOAD and GPU settings, and the prompt speed at the
  selected point. Click a point to switch to that context. Under it, where the model runs: VRAM and RAM used against what
  the PC has, and how much of the expert set is read from the SSD.
- **The control deck spans the full width** in two columns: mode and context on the left; RAM, or OVERLOAD's allocation
  and VRAM limit, on the right.

Smaller windows keep the v9.0 layout. The Models tab shows all five models in one row on big windows, and the Rig tab's
model cards are only as tall as their content. The sliding selection marks of the context and quant switches follow
their buttons when the layout changes without a window resize.

## v9.0.4 - Qwen3.8-Flash-Next 125B in the Catalog

*2026-12-17*

**Qwen3.8-Flash-Next (125B)** joins the curated models, for PCs with 64 GB of RAM or more: Qwen4's architecture at 125B
(48 layers of 512 experts, 10 per token) with a 27 GB Engram table. Two quants as Unsloth published them, four files each
(the fourth is the Engram table): `UD-Q3_K_XL` 89 GB and `UD-Q4_K_XL` 111 GB; no local requantization. Measured on 80 GB
DDR4-3200 + RTX 4070 SUPER, 16K, four ~2K-token turns, Exact (generation / prompt tok/s):

| Qwen3.8-Flash-Next | Safe | OVERLOAD |
| --- | ---: | ---: |
| `UD-Q3_K_XL` | 5.2 / 31 | **11.7 / 198** |
| `UD-Q4_K_XL` | | 8.8 / 34 |

Its experts (55-72 GB) do not fit in the pinned half of 80 GB, so OVERLOAD runs the dense part on the GPU and the experts
from RAM and the SSD pool; the Engram table stays mapped and is read only where a token needs it. A model folder that
already holds the files (flat or in `UD-Q3_K_XL` / `UD-Q4_K_XL` subfolders) is found without a download. Its quant switch
reads UD-Q4 / UD-Q3.

## v9.0.3 - Bench v2: Median of Three Runs, First-Token Time, Idle Check

*2026-12-17*

The benchmark ran one request and reported it. The first request after a load is often far slower than the next ones
(the expert cache, the SSD pool and the MTP draft settle on the prompt: Nanbeige4.3-3B on the RTX 4070 SUPER, 77.8 tok/s
on the first run, 363-388 on the next three), and one run says nothing about the spread. Bench now runs the request
once to warm up and three more times, and reports:

- **Generation**: the median of the three runs, their range and the warm-up run (`384.2 tok/s · 362.9-387.5, median of
  3 · 1st run 77.8`). The Models tab's "measured" speed is the median.
- **Prompt**: the median prompt speed and the time to the first token.
- **Idle check**: the CPU load just before the runs; above 25% the log says to close other programs.
- The saved JSON has every run (`runs`, `warmup_run`, `gen_tok_s_min` / `_max`, `ttft_ms`, `cpu_busy_pct_before`). The
  unthrottled diagnostic run stays a single run.

## v9.0.2 - OVERLOAD Keeps the Faster Plan on Small GPUs

*2026-12-17*

v9.0.0 and v9.0.1 chose the expert cache in OVERLOAD whenever not every expert layer fit in VRAM, also where it was the
slower plan: on a 4 GB laptop GPU (GTX 1650 Ti, 16 GB RAM) mneme-1 `Q3_K_M` got 1.1 GB of banks, forecast 19.3 tok/s,
instead of v8.1.3's layer hybrid (7 of 27 expert layers, 28.1). The planner now forecasts the plan with and without the
cache and keeps the faster one. On the RTX 4070 SUPER every v9.0.1 plan stays the same (Qwen4: the cache; mneme-1:
every expert layer in VRAM).

## v9.0.1 - Expert Cache Reads Prompts 1.3-1.5x Faster

*2026-12-17*

With the expert cache, a prompt batch of 128 tokens or more read the experts it needed straight from RAM inside the
matrix kernel, once per tile of tokens. It now copies each layer's experts to the GPU once per batch and multiplies
there with the same kernel, so the answer stays bit-exact (10 of 10 prompts token-identical to the plain run). The copy
takes about 0.35 GB of VRAM (`UD-Q4_K_XL`), which the planner now takes from the banks: generation is 0-4% lower, a
2K-token chat turn about 15% shorter. Smaller batches (short messages, MTP drafts) read RAM directly as before
(`LLAMA_MEC_PROMPT_COPY`, default 128 tokens; 0 turns the copy off).

Same PC and bench as v9.0.0 (OVERLOAD, Exact, first start), generation / prompt tok/s:

| Qwen4-35B-A3B | v9.0.0 | v9.0.1 |
| --- | ---: | ---: |
| `UD-Q4_K_XL`, 16K | 64.7 / 708 | **62.4 / 1,002** |
| `UD-Q4_K_XL`, 128K, at 120K | 51.8 / 515 | **50.2 / 691** |
| `UD-Q3_K_XL`, 16K | 72.2 / 843 | **72.3 / 1,187** |
| `UD-Q3_K_XL`, 128K, at 120K | 67.3 / 612 | **66.9 / 899** |
| `Q3` E6, 16K | 85.5 / 1,095 | **83.1 / 1,200** |

mneme-1 `Q3_K_M` 16K 157.1 tok/s, Nanbeige4.3-3B 32K 110.8 (no expert cache: unchanged).

## v9.0.0 - Expert Cache: Qwen4 OVERLOAD 1.9-2.4x Faster, Resizable App with Models, Rig Passport and Ctrl+K

*2026-12-17*

**OVERLOAD now keeps the hottest experts of every layer on the GPU.** Until v8.1.3 OVERLOAD could only hold whole layers
of experts in VRAM (18 of Qwen4's 41 for `UD-Q3_K_XL` on a 12 GB card, none for `UD-Q4_K_XL`) and ran the rest on the
CPU, with a CPU-GPU hand-off in every such layer. The new expert cache pins all routed experts in RAM where the GPU can
read them over PCIe, copies the experts a chat actually uses into VRAM banks (one bank per layer, swapped while it
generates), and reads the few that miss straight from RAM in the same GPU pass. Nothing runs on the CPU and nothing waits
for it. The answer is bit-exact: a hit and a miss go through the same GPU kernel, so the output does not depend on what
the cache holds (10 of 10 prompts token-identical to the plain run at prompt batches 512 and 2048).

Measured on the dev PC (Ryzen 7 5800XT, DDR4-3200 80 GB, RTX 4070 SUPER 12 GB with ~1.2 GB of it used by other apps),
the app's own OVERLOAD plans on the same files, v8.1.3 engine vs v9.0, four ~2K-token chat turns (mean of turns 2-4) or
the context filled to 120K first, 160 tokens per turn, Exact mode, first start (bundled cache profile):

| Qwen4-35B-A3B, OVERLOAD | v8.1.3 | v9.0 | prompt v8.1.3 / v9.0 |
| --- | ---: | ---: | ---: |
| `UD-Q4_K_XL` (36 GB), 16K | 27.4 *(dense: no expert layer fits)* | **64.7** | 1,183 / 708 |
| `UD-Q4_K_XL`, 128K, at 120K | 26.9 *(dense)* | **51.8** | 1,236 / 515 |
| `UD-Q3_K_XL` (31 GB), 16K | 30.8 *(hybrid 18/41)* | **72.2** | 308 / 843 |
| `UD-Q3_K_XL`, 128K, at 120K | - | **67.3** | - / 612 |
| `Q3` E6 (26 GB), 16K | 40.5 *(hybrid 17/41)* | **85.5** | - / 1,095 |

- **llama.cpp's own expert cache** (`--moe-cache-mib`, same build, same 6.2 GB of VRAM, Vulkan, `UD-Q4_K_XL` 16K, no
  MTP): 31.6 tok/s (29.6 with half of the misses on the CPU) vs 52.7 for ours.
- **How it is planned.** OVERLOAD picks the expert cache when the engine has it, not every expert layer fits in VRAM, and
  the experts fit in what Windows lets a process pin (about half the RAM) next to the rest of the model. The cache gets
  the VRAM left after the dense part, the KV cache (f16 up to 32K, q8_0 above: at 120K an f16 cache left too little for
  the banks, 27.1 vs 49.1 tok/s) and the gather buffer. Models that fit whole keep the plain hybrid (mneme-1).
- **Prompt batch.** Up to 32K the cache reads prompts in batches of 2048 tokens (every expert crosses PCIe once per
  batch): 746 vs 326 tok/s for ~340 MB less of banks (generation without MTP 51.8 vs 54.9 tok/s in 2K-token turns, 47.8
  vs 47.7 on ten short prompts). Above 32K the batch is 1024 (the attention buffers grow with batch x context): 543 vs
  336 tok/s at 120K for 39.8 vs 41.3 tok/s. Dense GPU plans still read prompts faster (v8.1.3 `UD-Q4_K_XL`: 1,183);
  copying the missing experts by DMA instead of reading them in the kernel is the next step.
- **What it costs.** All routed experts are pinned in RAM (`UD-Q4_K_XL`: 20.4 GB, 33 GB committed in all with the 10.7 GB
  per-layer embedding table). 16 GB PCs keep the v8.1.3 plans.
- **MTP drafts 2 tokens** with the expert cache (n 1 / 2 / 3: 56.0 / 57.6 / 56.9 tok/s); other plans keep 1.
- The cache starts from a bundled profile of the experts a Qwen4 chat keeps hot, learns this PC's chats and saves what it
  learned next to the model (`<model>.mec.prof`) for the next start.
- Engine variables: `LLAMA_MEC_MIB` (bank size), `LLAMA_MEC_PROF` / `LLAMA_MEC_PROF_OUT`, `LLAMA_MEC_WINDOW` (8),
  `LLAMA_MEC_SWAPS_LAYER` (8), `LLAMA_MEC_SWAPS` (128); experts go to the new Vulkan buffer type `Vulkan0_Sysmem`
  (`-ot exps=Vulkan0_Sysmem`). Also fixed in the Vulkan backend: `get_rows` on I32 rows longer than 512 values copied
  only the first half. The whole engine now ships as one patch against upstream `llama.cpp` (`engine/README.md`).

Other models, same PC, v8.1.3 vs v9.0 (same plans): mneme-1 `Q3_K_M` OVERLOAD 16K 149.6 / 152.8 tok/s; Nanbeige4.3-3B
32K 110.1 / 110.8.

**Planner fixes**

- Whole-model plans count the per-layer embedding tables (Qwen4 10.7 GB, Qwen3.8-Flash-Next 26.8 GB) that are read into
  RAM with the rest of the model: Qwen3.8-Flash-Next `UD-Q3_K_XL` (90 GB) in OVERLOAD on 80 GB planned 51.9 GB, paged and
  ran at 0.45 tok/s; it now streams from the SSD pool (11.7 tok/s at 16K, prompts 198 tok/s).
- A bundled hot-expert profile is used only for a model of its own shape (Qwen3.8-Flash-Next shares Qwen4's architecture
  name with 48 layers of 512 experts).
- A plan whose partial GPU preset was locked could re-plan itself without end (stack overflow while listing presets).

**The app**

- **Resizable window**: drag any edge, double-click the header (or the new button) to maximize, **F11** for full screen.
  On wide windows the tabs move to a side rail. **Ctrl+K** opens a command palette (tabs, start / stop, OVERLOAD, bench,
  Analyze system, any model).
- **Models tab**: every model as a card with its fit on this PC, Safe and OVERLOAD speed (forecast, and measured once
  Bench ran it), sizes per quant, filters (All / Fits this PC / Installed) and search. The disc on Control stays.
- **Rig = machine passport**: CPU, memory, GPU, drives and power with what **Analyze system** measured (RAM read
  bandwidth by thread count, single-core compute, unbuffered reads per drive, power plan) and advice. The result is saved
  (`rig.json`) and the planner forecasts the CPU path from the measured bandwidth instead of the DDR label. It runs once
  after setup and again from Rig or Settings.
- **Exact / Fast** replace Lossless / Balanced / Turbo: Exact is bit-exact, Fast is the Balanced tail-skip (<1%); a saved
  Turbo setting keeps working and shows as Fast.
- **OVERLOAD VRAM slider**: in OVERLOAD the RAM is automatic and a slider caps the VRAM the model may take (right end:
  everything the card can give).
- **Settings**: search, Simple / Advanced, "Analyze system again".
- **Chat**: Copy and Regenerate on answers; a finished answer well under the forecast says so, with the usual causes.

## v8.1.3 — Qwen4 OVERLOAD Uses the GPU Again up to 32K

*2026-12-16*

v8.1.2 sent Qwen4 OVERLOAD to the dense plan whenever fewer than half of its 41 expert layers fit in VRAM. With 9.5 GB of
VRAM free (12 GB card, desktop apps holding the rest) that left ~3 GB in use at 16K and 32K. Re-measured on the dev PC
(Ryzen 7 5800XT, RTX 4070 SUPER, Turbo; 17 of 41 expert layers in VRAM):

| Qwen4 Q3 OVERLOAD, tok/s | dense (v8.1.2) | hybrid 17/41 (v8.1.3) |
|---|---|---|
| 16K, 2-8K turns | 34.9 | **40.5** |
| 16K, 15K filled | 36.0 | **44.6** |
| 32K, 30K filled | 32.8 | **42.3** |

- Qwen4 OVERLOAD takes the hybrid again up to 32K when at least 35% of its expert layers fit in VRAM (forecast 44.4 → 42.6 at
  16K). Above 32K it keeps the dense plan: at 128K the hybrid fell to 7.8 tok/s at 120K, where dense holds 26.0.
- Note on mneme-1 Q3 vs MiniCPM5 Q3 at 128K (not a bug): mneme-1's Q3 is the imatrix-protected file (dense part Q6_K, down
  experts Q4_K, 7.2 GB); MiniCPM5's E6 Q3 is built locally with every expert in Q3_K (6.3 GB). Next to a 128K KV cache,
  8.3 GB of VRAM holds all 27 expert layers of MiniCPM5 and 23 of mneme-1 (100.8 → 57.1 tok/s; MiniCPM5 178.7 → 75.8 is a
  forecast). Up to 64K both fit whole, and with ~11 GB of VRAM free mneme-1 fits whole at 128K too (157.6 → 71.8).

## v8.1.2 — Honest Speeds: Benchmark on the Chat Engine, Forecasts Re-measured, Qwen4 OVERLOAD Fixed

*2026-12-16*

Every speed the app shows was checked against the planner's own plans on the dev PC (Ryzen 7 5800XT, DDR4-3200, RTX 4070
SUPER 12 GB; Turbo, 4 threads): four ~2K-token turns (2-8K depth), and one turn filled to 120K (128K plans) or 24-30K (32K
plans) before 160 tokens.

| tok/s, Turbo | v8.1.1 showed | measured, 2-8K → filled | v8.1.2 shows |
|---|---|---|---|
| mneme-1 Q3, GENERATE, 4K | 47.2 | 40.2 | 40.0 |
| mneme-1 Q3, GENERATE, 128K | 33.7 | 28.8 → 25.2 | 28.7 → 25.1 |
| mneme-1 Q3, OVERLOAD, 128K | 100.8 → 77.2 | 108.8 → 55.8 | 100.8 → 57.1 |
| mneme-1 Q3, CPU, 32K | 23.3 → 21.8 | 22.2 → 18.3 | 23.3 → 19.0 |
| Qwen4 Q3, GENERATE, 128K | 28.6 | 29.4 → 21.1 | 30.2 → 21.1 |
| Qwen4 Q3, OVERLOAD, 128K | 40.3 → 36.7 (hybrid) | hybrid 25.3 → **7.8**; now dense ~30 → 26.0 | 34.0 → 26.4 |
| Qwen4 Q3, OVERLOAD, 32K | — | dense 29.9 → 32.8 | 34.5 → 32.7 |
| Nanbeige 3B, GPU, 4K (Balanced) | 133 | 110.8-116 | 113.9 |
| Nanbeige 3B, GENERATE, 32K | 133 → 88.8 | 104.0 → 86.5 | 98.6 → 88.8 |
| Nanbeige 3B, OVERLOAD, 32K | 133 → 90.5 | 105.5 → 73.5 | 107.4 → 73.0 |
| Nanbeige 3B, CPU, 128K | 18.1 → 14.1 | 14.1 (2-8K) | 15.8 → 12.3 |

- **Run Benchmark measures the chat engine.** It used `llama-cli`, and the package ships CPU builds of it only: with GPU
  Assist on, the benchmark silently ran on the CPU (`-ngl 99` ignored); on a 4-core laptop it reported 5.6 tok/s for
  Nanbeige, whose chat runs on the GPU. It now starts `llama-server` with exactly the chat's arguments and reads the timings
  of one greedy chat completion (dev PC: Nanbeige GPU 110.8 tok/s, mneme-1 Q3 CPU 21.4). The diagnostics JSON adds the
  Vulkan devices, the GPU the plan uses with its dedicated and shared VRAM in use after loading, the free RAM at benchmark
  time (it was the value at app start), load time, prompt and draft token counts. The *process policy* field said
  `idle+ecoqos+affinity`; the engine runs below-normal priority with EcoQoS off, as the field now says.
- **The planned GPU is the GPU the engine uses.** `--list-devices` numbers only the adapters ggml keeps, while
  `GGML_VK_VISIBLE_DEVICES` counts every Vulkan adapter, so with a CPU renderer or a second driver for the same GPU ahead of
  it the engine could start on another adapter. The app now checks which value selects the GPU it picked.
- **Qwen4 OVERLOAD no longer picks a slow hybrid.** At 128K only 13 of its 41 expert layers fit next to the KV cache; that
  hybrid (exact routing, MTP verified against the experts left on the CPU) ran 25.3 tok/s at 2-8K and 7.8 at 120K. With
  under half of the layers in VRAM Qwen4 now gets the dense MAX: ~30 → 26.0 tok/s, prompts at 1,350 tok/s at 120K (GENERATE:
  29.4 → 21.1, prompts 141 tok/s). mneme-1 and MiniCPM5 keep the hybrid (20-27 of 27 layers: 88-158 tok/s).
- **Forecasts recalibrated** (the speed before launch, CFG presets, *Speed (0 → ctx)*):
  - Q3_K experts cost the CPU more than their size, the more the fewer bits (×1.30 at 3.66 bpw, ×1.42 at 3.44); Q4 unchanged.
  - A KV cache in VRAM costs ~2.5× its bandwidth estimate (OVERLOAD at 120K: mneme-1 55.8, Qwen4 26.0 tok/s).
  - GPU sparse-KV GENERATE and dense plans now show the short-context speed and the filled one (mneme-1 Q3 at 128K showed
    33.7 flat; it runs 28.8 → 25.2).
  - mnemo-kv's context cost on the CPU ~3× the old model (mneme-1 Q3 at 30K: 18.3 tok/s, the app said 21.8); Qwen4's,
    with the KV cache in RAM, ~4.5× (21.1 at 120K, the app said 28.6).
  - Nanbeige's DFlash2 anchors came from code-edit chats, where long drafts are accepted; prose and fresh code run lower
    (GPU at 4K 133 → 113.9 Balanced, CPU 18.1 → 14.8 Balanced). Its long-context OVERLOAD (full KV in VRAM) decodes slower
    than the C4 sparse plan at 24K (73.5 vs 86.5 tok/s) but reads prompts 16× faster (2,186 vs 136 tok/s).
- **Model cards show measured speeds** instead of old peaks: Nanbeige said *up to 203 tok/s* (a code-edit peak), Qwen4
  *10.0 tok/s Turbo Q4*, MiniCPM5 *20+ tok/s on SSD*.
- Known issue, under investigation: Qwen4 on the CPU alone measured 4.1 tok/s at 30K depth once (12-13 at 2-8K); the run
  could not be repeated on an idle PC yet. With GPU Assist it holds 21-33 tok/s there.

## v8.1.1 — Clean Answers (No Stray `</think>`, No Chinese Drift, `<s>` Kept in Code) & Second-SSD Mirror

*2026-12-16*

Quality measured on the dev PC with the app's chat sampling (T 0.6, top-p 0.95, min-p 0.05, Anti-Loop on) and 128K OVERLOAD
plans: 10 tasks with hidden tests (8 Python functions, a pygame skier game played with injected key presses, a Russian
explanation), several seeds per arm, every answer kept in `experiments/`.

| | v8.1.0 | v8.1.1 |
|---|---|---|
| mneme-1 Q4: answers with a stray `</think>` (cut lines, program restarted) | 4 of 16 | **0 of 22** |
| mneme-1 Q4: tasks passed, seed 1 | 6 / 10 | **8 / 10** |
| mneme-1 Q3: tasks passed | 9 / 10 (seed 1) | 9 / 10 (seed 1), 10 / 10 (seed 2), both skier games work |
| Nanbeige 3B Balanced: tasks passed, 2 seeds | 16 / 20 | 13 / 20 (logic slips on `duration` / `brackets`: within noise) |
| Nanbeige 3B Turbo: answers stuck in a verbatim reasoning loop | 2 of 18 (`duration`) | **0 of 20** |
| Regex groups named `s`, e.g. `(?P<s>\d+)` (mneme-1, Nanbeige) | written as `(?P\d+)`: crash | **kept** |
| Nanbeige from 16K context: next message after a reply longer than 4K tokens | fails (HTTP 500) until relaunch | **works** |
| Qwen4 Q3 OVERLOAD | — | 9 / 10, working skier |

- **Anti-Loop (DRY) now acts on the reasoning only.** It penalised any repeat of 6+ tokens, including the answer restating
  what the reasoning drafted and code that legitimately repeats (`(200, 250), (400, HEIGHT // 2)` on consecutive lines).
  Pushed off its own text, mneme-1 fell back to `</think>` mid-line and started the program again (`LRU (Least Recently Used) -`
  ×218 in one answer). The engine now stops DRY once `</think>` is generated (`LLAMA_DRY_REASONING_ONLY=0` restores it);
  thinking loops stay covered. Without DRY at all, reasoning looped verbatim (mneme-1 to 8192 tokens), so it stays on.
- **A second `</think>` can no longer appear in an answer**, and speculative Balanced/Turbo deferral (which reads raw logits) now
  refuses draft tokens that DRY, the `</think>` rule or a logit bias would have pushed down: a repeated draft accepted that way
  grew into Nanbeige's `duration` loops.
- **No Chinese drift.** New *Block CJK Drift* switch in the chat sampling drawer, on by default: unless your messages or the
  system prompt contain CJK text, the engine bans every token carrying CJK ideographs, kana, Hangul or fullwidth punctuation
  (`mnemonic_ban_cjk`), in the reasoning too (mneme-1 had written «Рим数的映射»).
- **`<s>` no longer vanishes from code.** These tokenizers turned the text `<s>` into a control token when the models were
  trained, so the models write that token for it; rendered as a control token it disappeared, and `parse_duration` with a
  group named `s` crashed in most of our runs. It is shown as text now (the models occasionally follow it with a stray `>`).
- **Nanbeige no longer stops answering after a long reply.** From 16K context its DFlash2 draft keeps a 4K-token window; after a
  reply longer than that, the next message reused the prompt cache and left the draft with a gap, and every later request in
  that chat failed (`decode() failed`, HTTP 500) until the model was relaunched. The draft cache now starts over instead.
- **Mirror a model to a second NVMe** (CFG → 2nd NVMe → *Mirror model*). When experts stream from SSD (model larger than RAM),
  half of the expert reads go to each drive, with 12 reads in flight (6 per drive, as with one). Qwen4 Q3 on a 16 GB laptop
  plan (80 MiB per token from SSD), 10 turns per arm: 8.5 → 9.6 tok/s mean, slowest turn 5.6 → 9.1, prompts 45 → 48 tok/s
  (mirror alone 9.4, 12 reads on one drive 8.9). Idle while the model fits in RAM.
- Speculative decoding was checked too: greedy output with n-gram drafts matches the output without them (byte-identical on
  the Russian task, the skier diverges only at a near-tie and both games work).
- Remaining failures are the models': `event.key` read on non-key events, a missing `global`, overlong Nanbeige reasoning on
  `spiral`. mneme-1 Q4 still sometimes reviews its program inside the answer and writes it again.

## v8.1.0 — OVERLOAD Really Uses the GPU (ReBAR Spill Fixed), Engine Gets the CPU It Needs, Rig Diagnostics

*2026-12-16*

Measured on the dev PC (Ryzen 7 5800XT, DDR4-3200, RTX 4070 SUPER 12 GB with Resizable BAR), 4K context, 2K-token prompts,
160 new tokens, greedy; decode without drafts unless noted. v8.0.8 CPU rows are the app's own launch (its process policy
included); its GPU rows were measured without that policy, so they flatter v8.0.8 a little.

| Model / mode | v8.0.8 | v8.1.0 |
|---|---|---|
| mneme-1 Q3 · OVERLOAD | 32.6 tok/s (5.4 GB VRAM, 2.4 GB spilled) | **151** (all 27 layers in VRAM, 7.9 GB) |
| mneme-1 Q4 · OVERLOAD | planned 23/27 layers (not measured) | **158** (194 with n-gram drafts), 8.5 GB |
| mneme-1 Q3 · GENERATE (16 GB Safe) | 32.6 | **40.2** |
| mneme-1 Q3 · CPU, whole model in RAM | 18.4 · prompt 115 | **21.6** · prompt 135 |
| Qwen4 Q3 · OVERLOAD (with MTP) | 39.2 | **48.0** |
| Qwen4 Q3 · CPU (with MTP) | 12.5 · prompt 61 | **14.2** · prompt 80 |
| Nanbeige4.3-3B · CPU (DFlash2) | 13.0 · prompt 50 | **14.8** · prompt 54–62 |
| 4-core laptop plan (i5-10400H, 16 GB), run on the dev PC · mneme-1 Q3 | 13.3 · prompt 62 (2 cores, 2 threads) | **21.8** · prompt 93 (4 threads) |

- **OVERLOAD finally keeps its weights in VRAM.** With Resizable BAR on, the Vulkan backend put every weight buffer in
  CPU-visible VRAM, and Windows moved a whole chunk of it to shared memory: mneme-1 Q3 planned 7.4 GB, the engine got
  5.4 GB dedicated + 2.4 GB shared and ran no faster than GENERATE with 1.8 GB. Plans of 3 GB and more now use plain
  device-local VRAM (`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM`): 7.3–8.5 GB dedicated, shared only for the pinned host weights.
  Small plans keep ReBAR (Qwen4 GENERATE is 14% faster with it). Without ReBAR nothing changes.
- **The whole model in VRAM when it fits.** OVERLOAD plans up to its live-free ceiling (free VRAM minus ~6% of the card) instead
  of 12.5% + another 8% margin that were sized for the spill: mneme-1 Q3 and Q4 now load entirely into 12 GB cards. The VRAM
  guard still relaunches smaller if Windows ever spills.
- **The engine gets the CPU it needs.** v8.0.8 ran it at IDLE priority, in EcoQoS and on the upper half of the cores only. Measured
  one at a time: the core mask cost −9% decode and −17% prompt speed, EcoQoS −3.5%, IDLE priority nothing. Now: below-normal
  priority (the desktop stays responsive), EcoQoS explicitly off, no core mask below 12 physical cores. The idle boost no longer
  toggles EcoQoS.
- **Threads by measurement.** Decode saturates DDR4 at about 4 Zen 3 cores (−t 2/3/4/6/8 → 18.6/20.6/22.4/22.1/22.2 tok/s), so
  5–8-core CPUs use 4 decode threads and CPUs with 4 cores or fewer use all of them (v8.0.8: 3 and 2). Batch threads are one per
  physical core for MoE models: speculative verification runs on them and lost ~30% on SMT siblings.
- **16 GB Safe keeps a model that fits whole in RAM.** If the model fits with max(1.25 GB, 8% of RAM) to spare, it runs entirely
  from RAM (mneme-1 Q3 on a 16 GB laptop: 7.5 GB, was 6.8 GB with 12% of its experts read from the SSD every token). OVERLOAD
  is never below Safe on RAM.
- **Forecasts recalibrated on spill-free runs.** GPU expert layers 0.75 of memory bandwidth (was 0.42) and 0.09 ms per layer (was
  0.14): mneme-1 OVERLOAD forecast 155/159 vs 151/158 measured. Qwen4's MTP gain is counted only when every expert layer is in
  VRAM. Nanbeige's DFlash2 forecasts use typical content (×0.85 GPU, ×0.8 CPU) instead of code-edit chats.
- **Rig diagnostics in Bench.** *Run Benchmark* now also measures the machine: memory modules and channels, read bandwidth by
  thread count with and without EcoQoS, single-core compute, unbuffered random reads of the model file on each drive at QD 1/4/8,
  power source and plan; then runs the model as the app plans it and again unthrottled on all physical cores. *Save JSON* exports
  all of it, so a slow PC can be diagnosed remotely.
- The model's own recommended sampling (`general.sampling.*`: temperature, top-k, top-p) is now read from GGUF.

## v8.0.8 — Code-Safe Chat Sampling (`rep=1.00`, Code-Safe DRY) & Opt-In Think Cap

*2026-12-16*

- **Code-Safe Sampling Defaults (Fixes CJK Bleed & Phantom Tool Tags on Long Code):**
  - Lowered default `Repeat Penalty` from `1.05` to **`1.00`** (with clean one-time migration for existing `settings.json` files still on the legacy `1.05` default) and removed `presence_penalty=0.10`, which penalized recurring Python/Russian tokens and pushed bilingual vocabularies (`MiniCPM5` / `mneme-1`) into CJK characters or hallucinated `<function>` tags.
  - Tuned `Anti-Loop Guard` (`DRY`) to code-safe thresholds: **`dry_allowed_length = 5`** (only penalizes **6+ consecutive repeated tokens** like verbatim line loops, never touching `pygame.draw.` or `self.x =`), **`dry_multiplier = 0.40`**, **`dry_penalty_last_n = 256`**, alongside the client-side degenerate-loop circuit breaker.
  - Updated `Code` / `Balanced` / `Creative` sampling presets to `rep = 1.00 / 1.00 / 1.02`.
- **Optional `Think Cap` Control (`Off` by Default):**
  - Added a per-request `Think Cap` selector (`Off` by default, or `1K / 2K / 4K / 8K` tokens via `llama-server` `reasoning_budget_tokens`) in `Chat → System` for capping runaway `<think>` traces when desired.

## v8.0.7 — True Auto-Hardware `OVERLOAD` (No RAM Slider, No 16 tok/s WDDM Relaunch Collapse), Unified Hybrid Physics & Clean Chat

*2026-12-15*

- **True Automatic Hardware Allocation in `OVERLOAD` (Removed Manual RAM Slider):**
  - `OVERLOAD` now ALWAYS auto-allocates all usable VRAM (leaving ~12.5% live free headroom) + all usable RAM (leaving ~12% / 2–4 GB for Windows & apps) with zero manual `RAM Allocation` slider.
  - Fixed the catastrophic WDDM relaunch collapse where a stale `2.8 GB` RAM slider value forced NVMe SSD streaming (`30%` cache) and killed ALL GPU hybrid expert layers (`19L → 0L`, dropping `mneme-1` from `~40–50 tok/s` down to `16.6 tok/s` on an 80 GB RAM PC!). Even under a 6.2 GB Windows WDDM VRAM limit, `OVERLOAD` now automatically allocates RAM for the remaining CPU layers and stays in fast `Hybrid` (`10–16/27L` VRAM + 100% remaining layers in RAM, zero SSD I/O).
  - Also fixed `PlanNanbeige` in `OVERLOAD` to respect live WDDM VRAM caps on relaunch.
- **Unified First-Principles Hybrid GPU Speed Formula (All MoE Models):**
  - Replaced the old hyperbolic extrapolation (`msDense * (1 - 0.90 * f)`) that shrank GPU dense/KV scan time and inflated high-layer previews (`105–167 tok/s`, fake `0.0` KV drop).
  - Every MoE model (`Qwen4`, `mneme-1`, `MiniCPM5`) now uses the exact same physical time model: CPU routed + handoff scale with `(1 - f)`, while GPU dense, GPU routed (`42%` Vulkan `MUL_MAT_ID` bandwidth), per-layer dispatch floor, and real `0 → 128K` GPU KV scan cost never vanish.
- **Cleaner Chat Viewport:**
  - Removed the empty-state `mnemonic Local Chat` welcome card from the Chat tab so the chat area opens clean and ready to type.

## v8.0.6 — Real Live Free VRAM Detection, Zero Bogus "Game Holding VRAM" Relaunches & Honest Spill Recovery

*2026-12-15*

- **Live System-Wide Free VRAM Probe (PDH + DXGI LUID):**
  - Vulkan's `VK_EXT_memory_budget` often reports nearly the entire card free (~11.2 GB on a 12 GB GPU) even while browsers, Electron apps, and overlays hold ~2.7 GB of dedicated VRAM (leaving ~9.1–9.3 GB actually free).
  - `GpuMemoryProbe` now queries Windows PDH `\GPU Adapter Memory(*)\Dedicated Usage` matched to the discrete GPU's DXGI LUID (within ~11 MiB of `nvidia-smi`, zero vendor SDK, NVIDIA/AMD/Intel) and subtracts our own running engine PID so `mnemonic` always sees true live free VRAM.
- **Prevented WDDM 4 GiB Vulkan Slab Evictions in `OVERLOAD`:**
  - `GpuPlanner.OverloadMaxVramMib` and `TryOverloadHybridMax` now respect real live free VRAM (with ~6% WDDM headroom) and account for `token_embd` when 100% of MoE layers move to VRAM, so launches like `mneme-1 Q3 · imx` at `128K` on a 12 GB GPU with ~9.3 GB free fit cleanly on the first try instead of overflowing by ~0.6 GB and causing Windows WDDM to evict a whole 4 GiB Vulkan slab to Shared RAM.
  - `RunPlanCalculator` also auto-expands stale `1.0 GB` fixed-VRAM OVERLOAD profiles when live free VRAM keeps a few MoE layers in RAM, keeping fast `hybrid` mode instead of collapsing to `dense` (0 GPU expert layers).
- **Fixed Misleading `"Another app/game is holding VRAM (~4.6 GB free)"` Toast & Recovery Cap:**
  - Only reports another app/game when a fullscreen 3D app is active or real live free VRAM is genuinely low (`<55%`), always displaying actual free VRAM instead of post-eviction residual `DedicatedMib`.
  - When a Vulkan slab eviction does happen with plenty of free VRAM, recovery steps down smoothly near live free VRAM instead of dropping all the way to `~4.6 GB`, and tracks session-only caps so the UI reflects the actual relaunched plan.

## v8.0.5 — Updated `mneme-1` Q3 (`Q3_K_M-imatrix-prot`) & Config Update Progress Bar Spacing

*2026-12-15*

- **Updated `mneme-1 Preview` 3-Bit Quant to Official `Q3_K_M-imatrix-prot.gguf` (`7.17 GiB`):**
  - Replaced the removed pre-imatrix `Q3_K_M.gguf` with [`mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf`](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF) (`Q8_0` output + `225× Q6_K` always-active tensors + `27× Q4_K` `ffn_down_exps` + `54× Q3_K` `ffn_gate/up_exps`, EN/RU/Python/JSON `imatrix` calibrated).
  - `ModelDownloader` downloads the pre-calibrated `imatrix-prot` file directly **without** running local `llama-quantize` over it (preserving full imatrix & `Q4_K` `ffn_down_exps` protection) and automatically cleans up any legacy broken `Q3_K_exps.gguf` / `Q3_K_M.gguf` file on disk once the new download finishes.
  - `RunPlanCalculator` keeps `minicpm5_moe` permanently on the fast `-nr noomp` narrow-expert path even with `Q6_K` protected dense tensors, and the quant pill shows **`Q3 · imx`** (`IMATRIX` tag).
- **Fixed `Config` Update Progress Bar Spacing:** added vertical margin (`2px 0 9px`) on `#cfg-update-prog` so the animated download bar never touches or crowds the `Check Updates` / `Install Update` / `Release Notes` / `Quit App` buttons below.

## v8.0.4 — Dead-Center Play Button & Aligned Top Nav, 2-Mode GPU Assist (`PROMPT` / `GENERATE`), Auto-Full `OVERLOAD` & `MiniCPM5` / `mneme-1` Speed Parity

*2026-12-15*

- **Locked Dead-Center Play/Pause Button & Right-Aligned Navigation Pill:**
  - Converted `.transport-dock` to a strict `1fr auto 1fr` CSS Grid (`grid-column: 1 / 2 / 3`): the Play/Pause button now stays mathematically pinned at `50.0%` center (`0.00px` drift) even as the delete trash icon, GPU pill, or quant switch appear/disappear.
  - Shifted the floating `Control · Chat · Bench · Rig · Config` nav pill right so its center aligns within `0.01px` directly over the right hero panel and Play/Pause button, with generous clearance from the minimize/close controls.
- **Streamlined 2-Preset GPU Assist (`PROMPT` & `GENERATE`):**
  - Replaced the 4 cramped GPU preset tiles (`LITE / PROMPT / GENERATE / MAX`) with 2 clean wide choices: **`PROMPT`** (lightweight prompt streaming) and **`GENERATE`** (full former `MAX` budget — `2.0 GB` on 15B MoEs, `2.5 GB` on Qwen4).
  - Fixed `Config` 2-column grid `minmax(0, 1fr)` width containment so long GPU forecast lines + `Reset cap` pill never trigger horizontal overflow.
- **Pure Automatic `OVERLOAD` & Zero Redundant Modes:**
  - `OVERLOAD` now automatically uses the entire discrete GPU (or full RAM on CPU-only PCs) with no confusing manual `Hybrid / CPU` toggle on Control; the active VRAM offload is shown directly in the hero kicker (`OVERLOAD · Hybrid 22L (~10.4 GB)`).
  - In Hybrid VRAM mode (where Vulkan GPU exact routing is both `0%` loss and faster than tail-skip), `Balanced` and `Turbo` now lock cleanly as **`Exact on GPU`** while keeping **`Lossless`** selected — eliminating identical redundant speed buttons.
- **Exact `MiniCPM5` ↔ `mneme-1` Architectural Speed Parity:**
  - Fixed `ModelCatalog.BuildPreviewGgufInfo` to use the exact GGML `Q3_K / Q4_K` block ratio (`110/144 = 0.7639`, producing exact `5,839,257,600 B` routed experts) and exact `MoeLayers = 27` / `RoutedBytes` / `ActiveBytesPerTok`, eliminating the artificial speed gap between uninstalled `MiniCPM5` preview and installed `mneme-1`.

## v8.0.3 — Fix Stale Gaming VRAM Cap, Nanbeige GPU/OVERLOAD Unlock, Qwen4 Q4 Preview MAX & Clear GPU Preset Badge

*2026-12-15*

- **Fixed Stale Gaming VRAM Cap Locking Nanbeige to CPU & Throttling OVERLOAD:**
  - Previously, launching a model while a game held most of GPU VRAM saved a low `GpuVramCapMib` (e.g. `3.3 GB` on a `12 GB` GPU) for 24 hours with no reset button — silently locking `Nanbeige4.3-3B` to Pure CPU (`17–20 tok/s` even with `GPU · DF2` selected), capping `OVERLOAD` to `3.3 GB`, and distorting `Rig` tab estimates.
  - `mnemonic` now **auto-heals** stale gaming caps (`<40%` VRAM cap when `>=75%` VRAM is free on startup), refuses to persist 24-hour caps when a fullscreen game is active, clears any prior cap when switching **`OVERLOAD`** ON, keeps `Rig` advisor uncapped, and counts host KV (`mnemo-kv` C4 HostStore) in `HostWeightsMib` to eliminate false spill triggers.
  - Added a 1-click **`Reset cap`** button in `Config → GPU Assist` whenever a VRAM limit is active.
- **Nanbeige4.3-3B True GPU + OVERLOAD Scaling:**
  - Under a tight `2.5–4 GB` VRAM cap, `Nanbeige` now gracefully runs its 22-layer GPU + C4 mode (`~2.6 GB`, `~51 tok/s`) instead of dropping to Pure CPU (`17–20 tok/s`).
  - In **`OVERLOAD`** mode on 8–12+ GB GPUs, `Nanbeige` unlocks **Full-VRAM FlashAttention KV** at `16K–64K` (`~90–122 tok/s`, zero CPU/RAM KV round-trip) and **512-slot C4 GPU Sparse KV** at `128K` (`~88 tok/s`).
- **Fixed `Qwen4-35B-A3B` `Q4 · E5` Preview Falling Back to `PROMPT (~638 MB)`:**
  - Restored missing real `OutputBytes` (`398 MiB`), `NLayer = 41`, `MoeLayers = 41`, and E5 `DenseBytes` (`2.30 GiB`) in `ModelCatalog.BuildPreviewGgufInfo` for `qwen4` (and `OutputBytes` for `minicpm5`) so `Q4 · E5` @ `128K` properly plans **`MAX · ~2.3 GB`** (`~23–24 tok/s` in `16GB Safe`) and **`Hybrid 13L`** in `OVERLOAD` instead of dropping to `PROMPT (~638 MB)`.
- **Clearer GPU & KV Readouts on Control:**
  - The Control GPU pill now displays the exact active preset + VRAM (`MAX · ~2.3 GB`, `GEN · ~1.4 GB`, `Hybrid 13L · 10.0G`, `PROMPT · ~638 MB`) with detailed tooltip.
  - Active VRAM KV (`16K–64K`) now displays as green **`VRAM 8-bit` / `VRAM 8/4-bit`** instead of red `"Stock Q8_0 KV"`, and Nanbeige's locked RAM bar displays its live GPU VRAM footprint (`~3.9 GB` Safe vs `~6.8 GB` OVERLOAD).

## v8.0.2 — Chat Sampling & DRY Anti-Loop Guard, Multi-Monitor DPI Fix, Q3 Turbo Guard & Amber Turbo Accent

*2026-12-15*

- **Chat Sampling Controls & Anti-Loop Protection (`Chat → System`):**
  - Added interactive **Temperature**, **Top-P**, **Min-P**, **Repeat Penalty**, and **Anti-Loop Guard (`DRY + Auto-Stop`)** controls with 1-click **`Code` / `Balanced` / `Creative`** presets, persisted in `settings.json`, plus a live clickable sampling badge in the chat footer.
  - Sends full sampling parameters (`temperature`, `top_p`, `min_p`, `repeat_penalty`, `repeat_last_n`, plus native llama.cpp `dry_multiplier=0.80` / `presence_penalty=0.10`) and includes a client-side repetition circuit breaker that stops verbatim loops (such as repeated lines) cleanly.
- **Fixed Mixed-DPI Multi-Monitor Drag Sizing:** `OnDpiChanged` now applies `e.DeviceDpiNew` synchronously via `SetWindowPos`, and `BeginWindowDrag()` re-syncs to the destination monitor's center (`MonitorFromWindow` / `Screen.FromControl`) on drop — dragging between 125% 1440p and 100% 1080p monitors never shrinks or corrupts window dimensions.
- **Q3_K Tight-SSD Turbo Safety Guard:** gentler cold expert pruning (`min_k = 10`, `cold_topp = 0.82`) for 16-expert `Q3_K` models in tight SSD streaming pools + capped `--spec-ngram-mod-n-max 16` to prevent runaway speculative bursts.
- **Distinct Amber-Gold `Turbo` Accent Color:** `Turbo` mode now highlights in a bold amber-orange gradient distinct from `Lossless` and `Balanced`.

## v8.0.1 — True High-DPI Window Scaling (125%/150%), Content Auto-Fit & Instant Taskbar Icon Refresh

*2026-12-15*

- **Fixed High-DPI (`125%` / `150%`) Window Sizing & Eliminated Scrollbars:** replaced stale pre-show WinForms `Form.DeviceDpi` (which returned `96` on `120 DPI` 1440p displays and compressed the WebView to `720×472` CSS px) with native `GetDpiForWindow` + `GetDpiForMonitor` + `OnDpiChanged` scaling across mixed-DPI multi-monitor setups.
- **Generous `980×630` Logical Canvas + Content Auto-Fit:** expanded default logical size to `980×630` CSS px, converted the Control transport dock to responsive flexbox (`overflow-x: hidden`), and added automatic `ensure_fit` content measurement so Control, Rig, and Config never clip or require horizontal/vertical scrolling.
- **Instant Taskbar & Desktop Icon Refresh:** sends explicit high-DPI `64×64` `ICON_BIG` + `32×32` `ICON_SMALL` via `WM_SETICON` (switching cleanly between Safe teal and OVERLOAD crimson crystal), and flushes Windows Explorer's Shell Icon Cache once per upgrade (`SHChangeNotify` + `ie4uinit.exe -show`) so Desktop and Taskbar icons update immediately without rebooting.

## v8.0.0 — Seamless Liquid Glass UI, Multi-SSD Rig Advisor & Mnemonic OVERLOAD

*2026-12-15*

- **Complete Desktop UI Overhaul (`900×590` Native Taskbar Window, `0%` idle CPU/GPU):**
  - **Seamless Liquid Glass × Google Material 3 Expressive design:** borderless floating pill navigation (`Control · Chat · Bench · Rig · Config`), subtle specular glass glint on mode switches, living ambient running aura, smooth M3 pointer ripples, split-track RAM slider, and two curated themes (**`Classic Mnemonic`** and **`Summer Vibe`**).
  - **Infinite Rotary Model Disc & Sculpted 3D Glass Icons:** continuous drag/wheel circular model selector with bespoke thick blown-glass icons (`Qwen4`, `mneme-1 Preview`, `MiniCPM5`, `Nanbeige4.3-3B`, and Safe teal / OVERLOAD crimson `mnemonic` emblems + refreshed `.exe` & tray icon).
  - **Scoped Per-Model Profiles:** automatically remembers your last selected model, quant, RAM budget, context window, quality mode, and GPU preference independently for `16GB Safe` and `OVERLOAD` modes.
  - **Compact Zero-Scroll `Config` Tab:** streamlined layout with OpenAI API port editing, GPU Assist presets, `mnemo-kv v5.2` tier selector, Dual-NVMe split drive picker, and OTA updater — all visible with zero vertical scrolling.
  - **Native Windows Taskbar Behavior:** clicking the taskbar icon minimizes and restores cleanly while preserving frameless rounded corners.
- **New `Rig` (System & Multi-SSD Compatibility Advisor) Tab:**
  - Automatically probes CPU cores, DDR speed, RAM, Vulkan GPU VRAM, and **every fixed local NVMe/SSD/HDD drive** with free space bars.
  - Displays a 2×2 compatibility matrix comparing live **`16GB Safe` vs `OVERLOAD`** speed forecasts for all 4 curated models, plus a **120B–240B Giant MoE (`DeepSeek-V4.1 / Qwen 120B`) Multi-NVMe** readiness card with 1-click secondary SSD assignment.
- **Mnemonic OVERLOAD Mode & Multi-NVMe Split GGUF Support:**
  - Click the top-left `mnemonic` glass emblem (or toggle in `Config`) to lift the `2 GB VRAM` and `16 GB RAM` safety ceilings on high-RAM / big-GPU rigs while keeping every mnemonic optimization active (`Direct I/O`, `mnemo-kv v5.2`, `C4` GPU sparse KV, `kq256`, `Tail-Skip`, `Zero-Lag + IdleBoost`).
  - Full 100% VRAM hybrid offload when a MoE fits in VRAM (`-ctk`/`-ctv` preserved without `-ot`), graceful uncapped-dense fallback in SSD streaming mode, and **Dual-NVMe split GGUF shard discovery** (`LLAMA_SPLIT_PATH_MAP`) ready for 120B–240B models.
- **Curated Catalog Cleanup:** removed `Flint v1.1` (legacy settings automatically migrate to `MiniCPM5`), keeping the 4 flagship verified models (`Qwen4`, `mneme-1 Preview`, `MiniCPM5`, `Nanbeige4.3-3B`).

## v7.2.0 — Generalized `C4 v5.2` Vulkan GPU Sparse KV (3–4.2× faster 32K–128K), `kq256 Q6_K`, `DFlash2` CMR & Speculative Cascades

*2026-12-15*

- **Generalized `C4 v5.2` Vulkan GPU Sparse Attention (`mnemo-kv v5.2`, `3.1×–4.2×` faster 32K–128K on `Nanbeige4.3-3B`):**
  - Expanded the native Vulkan sparse KV compute pipeline from a single MoE profile (`32Q/2KV`) to **5 compiled SPIR-V
    profiles** (`p32_2`, `p48_8`, `p32_4`, `p32_8`, `p64_8` — ready for upcoming 64Q/8KV models such as `Qwen 4 27B`),
    with native **multi-token speculative verification (`n = 1..8`)**, zero-wipe speculative rollback, and **per-layer
    `HostStore` descriptor slices** that eliminate Vulkan's 4 GiB `maxStorageBufferRange` limit up to `256K` context.
  - **`Nanbeige4.3-3B` filled `32K` (`24K` depth):** jumps from `20.4–23.2` → **`71.3 tok/s` (`Lossless`) / `84.3 tok/s`
    (`Balanced`) / `88.8–98.0 tok/s` (`Turbo`)** inside `3.75–3.97 GiB` VRAM (`3.07×–4.23×` speedup).
  - **`Nanbeige4.3-3B` filled `128K` (`96K` depth):** jumps from `21.6` → **`65.9 tok/s` (`Lossless`) / `73.8 tok/s`
    (`Balanced`) / `85.0 tok/s` (`Turbo`)** inside `4.04 GiB` VRAM (**`Compact-96`** on 6 GB GPUs: **`81.6 tok/s`** in
    `3.71 GiB` VRAM). Tight-RAM 16 GB PCs automatically fall back to `20/80` NVMe `mnemo-kv` without OOM.
  - **4 GB GPU tier (`slots=128`, all 22 layers, `token_embd=CPU`, no `DFlash2`):** **`51.2 tok/s`** at filled `24K` in
    `2.58 GiB` VRAM (`NOVA-4821-APEX` PASS).
  - **Lazy `direct_ram_` allocation in `mnemo-kv`:** cuts `128K` startup Working Set peak from `21.79 → 12.75 GiB`.
  - **MoE zero-regression verified:** `mneme-1 Preview` `32K` (`C4 v5.2 p32_2`) runs **`31.46 tok/s`** (`+1.19 GiB` VRAM)
    and Pure CPU `4K` runs **`27.58 tok/s`**.
- **Bounded `DFlash2` KV Compression (`LLAMA_DFLASH_MAX_KV=4096`, `sink=64`):** caps block-diffusion draft KV to a
  sliding+sink window at `>=16K`, saving **`~632 MiB` VRAM** at `128K` with zero acceptance loss while keeping `-ctkd
  q8_0 -ctvd q8_0`. Combined with `^token_embd\.weight=CPU` (`-399 MiB` VRAM, 0% speed loss) and lossless
  `ngram-mod,draft-dflash2` chaining (**`202.9 tok/s`** on code edits @ `4K`).
- **Bit-exact `kq256 Q6_K` AVX2 multi-token kernel (+66%…+83% Pure CPU):** extends fused `nt = 2..8` dot products from
  `Q4_K`/`Q3_K` to `Q6_K` (SHA-256 bit-exact `52cc77c3b4463310`), lifting `Nanbeige4.3-3B` Pure CPU (`0 VRAM`, `-t 5 -lm
  dio`, `0 / 4,995` UI drops `>16.6 ms`) from `12.4` → **`20.6 tok/s` (`Lossless`) / `21.1 tok/s` (`Balanced`) /
  `22.6 tok/s` (`Turbo`)** (`20.6 tok/s` @ `12K` Turbo).
- **Speculative Cascades (`Balanced` & `Turbo` unlocked for `Nanbeige4.3-3B`):** controlled deferral
  (`LLAMA_SPEC_CASCADE_GAP` / `LLAMA_SPEC_CASCADE_PMIN`, strictly `0.0` in `Lossless` — **`8/8` Python unit tests PASS**
  at `181.5 tok/s` avg). Verified on multi-task **`32K` RULER** (`14/16 = 87.5%` Lossless, `13/16 = 81.2%` Turbo, `2/2`
  `VT-4hop` and `3/3` `CWE-top3`) and real **`82K` RULER** (`6/7 = 85.7%`, including `VT-4hop` PASS at `69.7 tok/s`).

## v7.1.1 — fix Nanbeige4.3-3B launch button, GPU VRAM pill, and speed order

*2026-12-14*

- **Fixed `LAUNCH ENGINE` button stuck on `DOWNLOAD` & empty `GPU` pill on `Nanbeige4.3-3B`:** fixed a `ReferenceError`
  in `renderGpuBudget(p)` (`plan.arch` → `p.arch`) that aborted `renderAll()` before updating the `GPU DFLASH2 · ~4.3 GB`
  VRAM pill, `PROMPT (GPU)` readout, and the `LAUNCH ENGINE` button; also checked `g.enabled` directly so `Nanbeige4.3-3B`
  GPU mode displays its VRAM pill even when global MoE `GPU Assist` is off.
- **Fixed inverted `SPEED (0 → 128K)` display on `Nanbeige4.3-3B`:** restored `(BaseHostTps, NetHostTps)` tuple order in
  `RunPlanCalculator`, so `128K` correctly shows `77.9 → 21.0 tok/s` instead of `21.0 → 77.9`, shows `GPU (0 CTX)` in GPU
  mode, and labels the locked RAM counter clearly as `FIXED 4.61 / 79.9 GB`.

## v7.1.0 — Nanbeige4.3-3B (4B Looped) + DFlash2 speculative decoding + 10× faster DFlash2 long-context `mnemo-kv`

*2026-12-14*

- **New curated model — `Nanbeige4.3-3B (4B Looped)` + official `DFlash2` drafter (`3.1 GB`, Apache 2.0):**
  - 22-layer looped dense 3B agentic model (`num_loops = 2`, 44 logical attention layers, 512K native context) paired
    with its 5-layer block-diffusion `DFlash2` drafter (`490 MiB`, 100% lossless).
  - **Per-model `GPU / CPU` selector** right on the model card (locks `GPU` when no discrete `>=4 GB` Vulkan GPU is
    present, falling back cleanly to pure CPU):
    - **`GPU` mode (`>=6 GB` VRAM):** all 22 physical layers + `DFlash2` stay in VRAM — **`141.3 tok/s`** at `4K`
      (`3.6 GiB` VRAM, `Q8_0` KV) and **`36.3 / 20.4 / 21.6 tok/s`** at `12K / 32K / 128K` with `mnemo-kv` in RAM/NVMe
      inside **`3.6–4.3 GiB` VRAM** (where stock `Q8_0` KV needs `15.4 GiB` VRAM and OOMs even on 12 GB cards). On
      `4 GB` GPUs, runs all 22 layers in **`~2.4 GiB` VRAM** (`token_embd=CPU`, `52.9 / 31.3 tok/s`).
    - **`CPU` mode (`0 VRAM`):** pure CPU (`-t 5`) + `DFlash2 (n_max=5)` + `mnemo-kv` — **`12.4 tok/s`** (`+70%` over
      `7.3 tok/s` baseline, `4.8 GiB` RAM, zero SSD weight streaming).
  - **Locked `RAM ALLOCATION` slider UI:** for dense models with no SSD expert pool, the `RAM ALLOCATION` slider now
    displays the same striped locked indicator as locked `TURBO`, showing exact fixed RAM placement (`ALL 22 LAYERS IN
    GPU · KV IN RAM` or `DENSE 3B IN RAM · NO SSD`).
- **Engine + `mnemo-kv` v5.1.1 upgrade (5.6×–10.3× faster `DFlash2` at 12K–128K):**
  - **GPU KV placement for block-diffusion drafts (`common/speculative.cpp`):** when target runs with `-nkvo`
    (`mnemo-kv` in RAM/NVMe) and `DFlash2` runs on GPU (`-ngld 99`), the tiny 5-layer draft keeps its compact
    quantized KV cache on the GPU (`-ctkd q8_0 -ctvd q4_0`, `~260 MiB` at 32K) instead of inheriting `-nkvo` onto CPU.
  - **8-token speculative verify fast path in `mnemo-kv` (`kv_engine.cpp`):** expanded the multi-threaded decode pool,
    Quest step-reuse, and cross-step prefetch from `n_tokens <= 4` (MTP) to `n_tokens <= 8` (`DFlash2` `block_size=8`),
    selecting Quest pages from verified anchor token `q[0]`. Measured on `Nanbeige4.3-3B + DFlash2`: **`12K` `6.5 →
    36.3 tok/s` (`5.58×`)**, **`32K` `1.98 → 20.4 tok/s` (`10.3×`)**.
- **Looped GGUF inspection (`GgufInspector`):** now reads `{arch}.num_loops` to compute exact unrolled attention layers
  (`22 × 2 = 44`) and per-token active memory traffic.

## v7.0.3 — proper Markdown chat rendering, curated model names, honest GPU/128K RAM accounting & 3–5× faster GPU startup

*2026-12-14*

- **Proper Markdown rendering in CHAT:** chat messages now render Markdown headings (`#`–`####`), bullet and numbered
  lists, blockquotes, horizontal rules, GFM tables, `*italic*`, `~~strikethrough~~`, `**bold**`, inline code, links,
  and fenced code blocks using strictly safe DOM APIs (no raw `#` prefixes and no `innerHTML`).
- **Accurate model names for fine-tunes (`mneme-1 Preview`):** curated models now always display their catalog display
  name in `CHAT`, `BENCH`, and tray status instead of inheriting the base model's GGUF `general.name` (fixes
  `mneme-1 Preview` showing up as `MiniCPM5 15B A2.5B`).
- **Honest RAM slider accounting for GPU Assist & 128K context:** `RunPlanCalculator` now includes the Windows Working
  Set overhead of the Vulkan driver / SPIR-V shader cache / staging buffers (`~520 MiB`) and long-context `mnemo-kv`
  `QuestIndex` & server tables (`~64 MiB` per `32K` context), so the chosen RAM allocation closely matches real
  `llama-server.exe` RAM usage instead of overshooting by `~1 GB`.
- **3–5× faster engine launch in SSD + GPU Assist mode:** shortened the post-load Vulkan kernel warm-up prompt from
  `576–2,112` tokens to `48` tokens (SSD) / `128` tokens (Full-RAM) with `n_predict = 1`, eliminating `~30–45 s` of
  cold NVMe streaming during startup, and added a `WARMING GPU...` status label on the launch button.

## v7.0.2 — direct HuggingFace Q3 downloads for E6 optimization & accurate Q3 sizes

*2026-12-14*

- **Direct HuggingFace `Q3` download before `E6` optimization:** when downloading `Q3` with `Auto optimize (E5 / E6)`
  enabled (and no local `Q4` already installed), models that ship a native HF `Q3` now download their smaller `Q3` file
  directly instead of downloading `Q4_K_M`:
  - **`Qwen4-35B-A3B`:** downloads `UD-Q3_K_XL` (**`28.8 GB`** vs `32.8 GB` for `Q4`) and runs a single-pass `V2a + E6`
    optimization to `~26.1 GB` (`Q3_K` experts, `Q6_K`/`Q4_K`/`Q8_0` dense), removing the temporary raw files.
  - **`mneme-1 Preview`:** downloads `Q3_K_M` (**`6.8 GB`** vs `8.6 GB` for `Q4`, keeping BF16-quantized `gate`/`up`
    experts) and optimizes `ffn_down_exps` to `Q3_K` (`~6.3 GB`), removing the temporary raw file.
  - **`MiniCPM5` / `Flint v1.1`** (no native `Q3` on HF): buttons now show the resulting disk size (`→6.3G` / `→16.0G`)
    with tooltip noting that the temporary `Q4` base is removed automatically after building `E6 Q3_K`.
- **Per-quant partial download tracking:** paused `.part` progress is now scoped to the selected quantization (`Q4` vs
  `Q3`), so switching between `Q4` and `Q3` shows accurate sizes and resume state for each.

## v7.0.1 — clean Q4/Q3 management, stop & delete partial downloads, and updated model order

*2026-12-14*

- **Stop & delete incomplete downloads:** both active downloads (`PAUSE` + `DEL`) and paused downloads (`RESUME` + `DEL`)
  now have a 2-click `DEL` button that stops the transfer cleanly and deletes `.part` / temporary / orphaned split files
  right away, freeing disk space without leaving stuck partial downloads behind.
- **Per-quantization `DEL` (`Q4` vs `Q3`):** clicking `DEL` on an installed model now removes **only the currently
  selected quantization** (`Q4` or `Q3`), leaving the other quantization untouched (including hardlinked `split-2` on
  Qwen4). The model directory is deleted only when no installed or partial files remain.
- **Clean `Q3` downloads & `Auto optimize (E5 / E6)` warning:**
  - With `Auto optimize (E5 / E6)` enabled (default): downloading `Q4` builds `E5` and removes raw `Q4_K_M`; downloading
    `Q3` when `Q4` was not previously installed builds `E6 Q3_K` in a single pass and **automatically deletes the
    temporary `Q4` base** (so only `Q3` stays on disk). If `Q4` was already installed, `BUILD Q3` converts locally and
    keeps `Q4` intact.
  - With `Auto optimize` turned off in `CFG`: shows a warning banner that raw HuggingFace files are 10–25% slower and
    use more RAM for virtually identical quality; `mneme-1` (`Q3_K_M`, 6.8 GB) and `Qwen4` (`UD-Q3_K_XL`, 28.8 GB)
    download their raw HF `Q3` files directly.
- **Updated curated model order** in both the app and README: **Qwen4-35B-A3B → mneme-1 Preview → MiniCPM5-15B-A2.5B → Flint v1.1**.

## v7.0.0 — 2–6× faster filled 32K/128K decode, Vulkan GPU sparse attention, and mneme-1 Preview

*2026-12-14*

- **Filled long-context decode is 1.4–6.5× faster across CPU, SSD, and GPU Assist.**
  - **Native Vulkan GPU sparse attention (`mnemo-kv v5.1`, `LLAMA_MNEMO_KV_GPU=1`):** on MiniCPM5-architecture models
    (`MiniCPM5-15B-A2.5B` and `mneme-1 Preview`), `GENERATE` (32K/128K) and `MAX` (128K) now run Quest page selection
    and `K8V4` paged attention directly on the Vulkan GPU inside the same split as dense weights, backed by a bounded
    512-slot page cache + Q8 Quest index in VRAM (`~245 MiB`). MiniCPM5 `MAX` at a filled 128K context jumps from
    **13.1 → 29.2 tok/s (`2.23×`)** while cutting VRAM from **2,075 → 1,303 MiB** (`GENERATE` at 32K: **15.6 → 29.1 tok/s**,
    **1,644 → 1,263 MiB**).
  - **Qwen4 GPU Assist long-context fix (6.5× faster at 128K):** eliminated the per-token 63 MiB CPU↔GPU indexer copy
    and `ggml_sched` split stalls on Qwen4's 10 QSA attention layers, and updated Qwen4 `MAX` to place all 41 dense
    layers (`-ngl 99 -nkvo`) inside its 2.5 GB ceiling (`2,512 ≤ 2,560 MiB`). Qwen4 `MAX` jumps from **10.2 → 27.8 tok/s
    (`2.73×`)** at filled 32K and **4.0 → 26.1 tok/s (`6.47×`)** at filled 128K, while cutting 128K prompt fill time from
    **22.7 → 14.6 min**.
  - **Parallel CPU KV decode pool & RAM-first KV tiering (`mnemo-kv v5.1`):** `mnemo-kv` decode now fans out across a
    dedicated persistent pool (`LLAMA_MNEMO_KV_DECODE_THREADS`, 1 thread per physical core) with split-K parallel
    attention and keeps the full `K8V4` cache in RAM whenever the RAM budget allows without starving the expert pool
    (both Full-RAM and healthy 6 GB SSD plans). MiniCPM5 CPU decode jumps **12.8 → 21.0 tok/s** at 32K and
    **11.8 → 21.7 tok/s** at 128K; SSD (6 GB RAM) jumps **11.9 → 19.0 tok/s** at 32K and **11.1 → 15.3 tok/s** at 128K.
- **New curated model: [`mneme-1 Preview (15B-A2.5B)`](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF).**
  Added to the curated model catalog (four models total: MiniCPM5, mneme-1 Preview, Qwen4, Flint v1.1) with automatic
  E5 `Q4_K` optimization (`-536 MiB`), full `mnemo-kv v5.1` support, and native Vulkan GPU sparse attention: **20.5 / 18.3 / 14.7 tok/s**
  (SSD, 5.9–6.0 GB RAM), **23.6 / 22.3 / 18.5 tok/s** (Full RAM), and **38.3 / 31.7 / 28.7 tok/s** (`MAX`, 1.4–1.7 GB VRAM).
- **Measured on a filled context (`Balanced`, Ryzen 7 5800XT, DDR4-3200, RTX 4070 SUPER, idle PC):**

| | Short (`v6.9 → v7.0`) | 32K (`v6.9 → v7.0`) | 128K (`v6.9 → v7.0`) |
| --- | ---: | ---: | ---: |
| MiniCPM5, SSD (5.9–6.0 GB RAM) | 20.8 → **21.7** | 11.9 → **19.0** | 11.1 → **15.3** |
| MiniCPM5, Full RAM | 23.4 → **25.4** | 12.8 → **21.0** | 11.8 → **21.7** |
| MiniCPM5, GPU Assist `MAX` | 40.4 → **39.4** | 31.6 → **30.4** | 13.1 → **29.2** |
| mneme-1 Preview, SSD / Full RAM / `MAX` | **20.5 / 23.6 / 38.3** | **18.3 / 22.3 / 31.7** | **14.7 / 18.5 / 28.7** |
| Qwen4, SSD (10.9–15.1 GB RAM) | 12.3 → **12.5** | 12.3 → **14.0** | 10.5 → **12.2** |
| Qwen4, Full RAM | 13.7 → **14.0** | 13.4 → **14.5** | 10.5 → **14.3** |
| Qwen4, GPU Assist `MAX` | 29.8 → **32.3** | 10.2 → **27.8** | 4.0 → **26.1** |

- **Fixes:**
  - **Prompt-cache crash fix (`llama_kv_cache::state_clear`):** restoring an incompatible disk prompt cache snapshot
    (e.g. switching from three-tier KV split to GPU sparse KV) no longer triggers a `GGML_ASSERT` crash on `mnemo-kv`
    layers; the server cleanly discards the stale snapshot and recomputes.
  - **VRAM ceiling enforcement:** fixed Qwen4 `LITE` at 32K (`523 → 335 MiB ≤ 384`), MiniCPM5 `GENERATE` at 32K
    (`1,644 → 1,263 MiB ≤ 1,536`), MiniCPM5 `MAX` at 128K (`2,075 → 1,303 MiB ≤ 2,048`), and `mneme-1` `MAX` at 32K
    (`2,064 → 1,684 MiB ≤ 2,048` via `q8_0/q4_0` KV calibration).
- Every run and the 32K/128K CPU vs GPU KLD quality audit:
  [Benchmarks, section 12](docs/BENCHMARKS.md#12-v700-long-context-decode-32k--128k-and-mneme-1-preview).

## v6.9.0 - mneme-kv is now mnemo-kv; LFM2.5 leaves the list; README numbers on a filled context

*2026-12-11*

- **`mneme-kv` is renamed `mnemo-kv`, in the code too:** the library ([`TheRofli/mnemo-kv`](https://github.com/TheRofli/mnemo-kv),
  v5.0.0), the engine sources and patches (`engine/llama-mnemo-kv.*`, `engine/mnemo_kv/`, `mnemo_kv_state.patch`) and the
  variables (`LLAMA_MNEMO_KV*`). Nothing to do after updating: the KV settings saved under the old names are read, the
  prompt caches made before stay valid (same folders), and old KV slab files are still cleaned up.
- **LFM2.5-24B-A2B is no longer in the model list.** Three curated models remain: MiniCPM5, Qwen4 and Flint. Files
  already downloaded are not deleted, and the engine still runs the model if you open the file with `+ LOCAL GGUF`.
- **The README numbers were measured again**, with the app's own plans, on a context really filled to 32K and 128K
  (the GPU Assist table of v6.8.x used 2.4K-token prompts in 32K and 128K context windows). Generation, tok/s, `Balanced`:

| | Short | 32K | 128K |
| --- | ---: | ---: | ---: |
| MiniCPM5, SSD (5.9–6.0 GB RAM) | 20.8 | 11.9 | 11.1 |
| MiniCPM5, GPU Assist `MAX` | 40.4 | 31.6 | 13.1 |
| Qwen4, SSD (10.9–15.2 GB RAM) | 12.3 | 12.3 | 10.5 |
| Qwen4, GPU Assist `MAX` | 29.8 | 10.2 | 4.0 |

- CFG no longer says the KV cache uses a 2-level scan: the app runs the flat page scan.

## v6.8.9 — honest GPU Assist forecasts; Qwen4 downloads 2 GB less

*2026-12-11*

- **The CFG forecasts match the measured speeds.** The GPU Assist forecasts were 10-20% low with the faster v6.8.8 engine,
  so CFG showed MiniCPM5's `GENERATE` above `MAX` at 32K (32.9 vs 31.9 tok/s) while `MAX` measured 39.7 and `GENERATE`
  34.1. Recalibrated on the v6.8.8 measurements. The KV cache now counts at its stored size (`q8_0` is half of `f16`),
  and Qwen4 gains more per GPU layer the more layers are there. Forecast against measured, tok/s:

| | Forecast | Measured |
| --- | ---: | ---: |
| MiniCPM5 `GENERATE` / `MAX`, 8K | 39.6 / 39.6 | 39.5 / 39.5 |
| MiniCPM5 `GENERATE` / `MAX`, 32K | 32.9 / **38.4** | 34.1 / 39.7 |
| Qwen4 `GENERATE` / `MAX`, 8K | 16.3 / 27.0 | 16.2 / 27.7 |
| Qwen4 `GENERATE` / `MAX`, 128K | 15.6 / 24.1 | 16.4 / 24.9 |

- **Qwen4's download no longer includes the separate MTP draft (2.0 GB).** The model file carries its own MTP block,
  and since v6.8.8 the app drafts with that block, so the 2.0 GB `mtp-Qwen4-35B-A3B-Q8_0.gguf` was never used.
  Download: 32.8 GB instead of 34.6; disk after optimization: 32.2 GB. If you installed Qwen4 before, its model folder
  may still hold `mtp-Qwen4-35B-A3B-Q4_0.gguf` (1.1 GB) or the `Q8_0` file. Neither is used; you can delete them.

## v6.8.8 — Qwen4 drafts with its own MTP block; MAX for Qwen4 up to 2.5 GB; the KV cache in three tiers

*2026-12-11*

- **Qwen4 now uses the MTP block inside its own model file.** Speculative decoding no longer needs the separate 1.1 GB
  draft file: the model's own multi-token-prediction layer drafts one token per step. It shares the model's
  embeddings and output head, and in GPU Assist it runs on the GPU with the model's layers. Without GPU Assist,
  generation is about 14% faster than without MTP. With MAX it is about 25% faster.
- **Qwen4's MAX may take up to 2.5 GB of VRAM.** The model's dense part alone is 2.4 GB, and with 2 GB MAX had to leave
  14 of its 41 layers on the CPU. Now 32-36 layers fit next to the MTP context. Every other preset, and every other
  model, keeps its old ceiling (LITE 384 MB, PROMPT 768 MB, GENERATE 1.5 GB, MAX 2 GB).
- **Measured.** Qwen4-35B-A3B, tok/s and VRAM. Tests used RTX 4070 SUPER + Ryzen 7 5800XT, Balanced, 2.4K-token
  prompts, and llama-server started exactly as the app starts it:

| Qwen4-35B-A3B | 8K | 128K | v6.8.7 (8K / 128K) |
| --- | ---: | ---: | ---: |
| GPU Assist off | 13.4 | 14.7 | 11.8 / 12.4 |
| LITE | **14.3** *(0.3 GB)* | **15.2** *(0.3 GB)* | — |
| PROMPT | **15.1** *(0.4 GB)* | — | — |
| GENERATE | **16.2** *(1.3 GB)* | **16.4** *(1.3 GB)* | 13.6 / 14.5 |
| MAX | **27.7** *(2.2 GB)* | **24.9** *(2.2 GB)* | 19.3 / 18.2 |

- **The KV cache in three tiers (MiniCPM5 and other `mnemo-kv` models).** At long contexts GENERATE and MAX used to put
  the whole KV cache in RAM, even when VRAM was left over. Now the KV cache of the last layers stays in VRAM as far
  as the preset allows. `mnemo-kv` keeps serving the other layers from RAM and NVMe. MiniCPM5 at 32K, GENERATE:
  **34.1 tok/s** (29.5 before). It holds the KV cache of 14 of 28 layers in VRAM, at 1.3 GB, and prompts run 637
  tok/s instead of 434. At 128K, MAX: **32.1 tok/s** (29.2 before) with 7 layers, at 1.6 GB.
- **Fix: Qwen4's LITE took 413 MB at 128K, above its 384 MB ceiling.** Reading a long prompt sent the sparse-attention
  index to the GPU. It now stays on the CPU next to its cache: 335 MB at any context.
- **Fix: MiniCPM5 GENERATE at 8K peaked at about 1.6 GB, above its 1.5 GB ceiling.** It now keeps its KV cache as
  `q8_0`: 1.4 GB, at the same speed (39.5 tok/s).
- **The forecasts count speculative decoding where it runs.** The planner used one MTP factor for every layout. It
  now counts the measured gain of each layout, for the CPU path and for GPU Assist. A preset is offered only when it
  is faster than the CPU path with MTP as well. GENERATE fits Qwen4's MTP context next to 11 of its layers.
- The `GENERATE` / `MAX` tooltips say how many layers keep their KV cache in VRAM. Details:
  [How it works](docs/HOW_IT_WORKS.md#3-gpu-assist-optional-a-slice-of-vram), every run:
  [Benchmarks, section 10](docs/BENCHMARKS.md#10-gpu-assist-v688-qwen4s-own-mtp-25-gb-max-for-qwen4-three-tier-kv).

## v6.8.7 — GPU Assist keeps to its VRAM with Qwen4's MTP draft

*2026-12-11*

- **Fix: with Qwen4's MTP draft model installed, GPU Assist took more VRAM than its preset.** The engine put the draft
  model (1.1 GB) on the GPU by default, outside GPU Assist's budget: LITE took 1748 MB instead of at most 384,
  MAX 3132 MB instead of at most 2 GB. The draft now runs on the CPU from RAM, where the app already counted it,
  and GPU Assist stays under 2 GB again. Qwen4 with the draft (speculative decoding), tok/s and VRAM:

| Qwen4-35B-A3B + MTP draft | 8K | 128K |
| --- | ---: | ---: |
| GPU Assist off | 13.5 | 14.2 |
| LITE | **14.6** *(0.3 GB)* | **14.8** *(0.4 GB)* |
| GENERATE | **14.0** *(1.4 GB)* | **14.0** *(1.4 GB)* |
| MAX | **20.8** *(1.8 GB)* | **18.8** *(1.8 GB)* |

- With the draft, `GENERATE` at 128K is no faster than the CPU path (the planner's forecast does not count the draft yet);
  `MAX` is. Qwen4's `LITE` at 128K takes 413 MB, a little over its 384 MB target, with or without the draft:
  reading a long prompt copies its sparse-attention index to the GPU. Both are next on the list.
- **GPU Assist does not lower output quality.** llama-perplexity on Wikipedia text (4K context, the app's `MAX` layout at
  128K against the CPU path with the same settings): perplexity MiniCPM5 15.67 vs 16.33 on the CPU, Qwen4 5.99 vs 6.07. Token choices differ from the CPU path in about 1 of 6
  positions: the GPU computes the dense layers with other kernels, and `Balanced` routing and sparse attention amplify the
  small differences (`Lossless` without `mnemo-kv`: same top token 93.5%, KLD 0.013).
- **Docs:** GPU Assist is now described in the README, in [How it works](docs/HOW_IT_WORKS.md#3-gpu-assist-optional-a-slice-of-vram)
  and in [Benchmarks, section 9](docs/BENCHMARKS.md#9-gpu-assist-mnemonic-v67-v686): every preset of both models at
  8K / 32K / 128K, the planner's VRAM estimate against the measured VRAM, and what the 2 GB ceiling costs.

## v6.8.6 — Qwen4 GENERATE and MAX at long contexts

*2026-12-11*

- **Qwen4 GENERATE and MAX now work at long contexts.** From 16K on they leave the KV cache and attention in RAM, where
  `mnemo-kv` keeps serving them, and put the output head and the dense part of the last layers on the GPU: 15 of 41
  layers in GENERATE (1.4 GB) and 27 in MAX (1.8 GB), at any context up to 128K. Measured at a 128K context with
  llama-server started exactly as the app now starts it (Balanced, 20% RAM / 80% NVMe tier, 2.4K-token prompts, 160
  new tokens, RTX 4070 SUPER + Ryzen 7 5800XT):

| Qwen4-35B-A3B, 128K context | VRAM | Generation | Prompt |
| --- | ---: | ---: | ---: |
| GPU Assist off | — | 11.6 | 72 |
| GENERATE, last 15 of 41 layers | 1.4 GB | **14.7** | 444 |
| MAX, last 27 of 41 layers | 1.8 GB | **18.0** | 466 |

- **Engine fix behind it** (new `engine/kv_in_ram.patch`). With the KV cache in RAM two things slowed Qwen4's GPU layers
  down, so that this layout was slower than the CPU alone (7.0 tok/s):
  - Qwen4's sparse attention keeps an indexer cache next to the KV cache. Every GPU layer made the engine copy the whole
    cache (63 MiB per layer at 128K) to the GPU twice per token. Its operations now run on the CPU, next to the cache;
    only a small query crosses over.
  - The states of its linear-attention layers followed the KV cache into RAM, so each such layer on the GPU handed off
    to the CPU and back on every token. They now stay in VRAM with their layer (a few MiB in total).
- **Correction to v6.8.5.** Its notes said that Qwen4 with the KV cache in VRAM generated only 3.1 tok/s at 32K. That
  run was wrong: other programs held most of the RAM at the time. On an otherwise idle PC the same layout gives 14.7 tok/s
  at 32K, against 11.4 on the CPU. Up to 8K, where Qwen4's CPU path runs without `mnemo-kv`, the KV cache stays in VRAM,
  which is faster there: MAX 17.0 tok/s and 650 tok/s prompt (14.3 and 440 with the KV cache in RAM).
- Measured across 8K, 32K and 128K for both models and every preset: [Benchmarks, section 9](docs/BENCHMARKS.md#9-gpu-assist-mnemonic-v67-v686).
- Past 128K the app leaves room for buffers that still grow with the context, so the presets take fewer layers. No
  GPU Assist preset ever takes more than 2 GB of VRAM. MiniCPM5 is unchanged.

## v6.8.5 — GENERATE and MAX at long contexts, honest preset buttons

*2026-12-10*

- **MiniCPM5 GENERATE and MAX now work at long contexts.** Both kept the KV cache in VRAM, so from about 24K (GENERATE)
  and 64K (MAX) it no longer fit in 2 GB and the presets locked. At such contexts they now put only the dense weights on
  the GPU (attention, router, shared expert, output head: about 1.05 GB at any context) and leave the KV cache and
  attention in RAM, where `mnemo-kv` keeps serving them, NVMe tier included. Measured at a 128K context (20% RAM / 80%
  NVMe tier, 2.4K-token prompts, 160 new tokens):

| MiniCPM5-15B-A2.5B, 128K context | VRAM | Generation | Prompt |
| --- | ---: | ---: | ---: |
| GPU Assist off | — | 18.3 | 128 |
| GENERATE / MAX, KV cache in RAM | 1.0 GB | **23.5** | 411 |

- **Locked buttons no longer show sizes over 2 GB.** A locked GENERATE or MAX showed what a plan that does not fit would
  need ("~4.1 GB · NEEDS ~4.5 GB"), which read as if GPU Assist wanted 4 GB. It never takes more than 2 GB. The button
  now shows the preset's own ceiling (≤1.5 GB, ≤2.0 GB) and the longest context at which it would be offered, for
  example *CONTEXT ≤8K*.
- **Qwen4 GENERATE and MAX are offered up to an 8K context only.** At 8K they give 13.6 and 17.1 tok/s (v6.8.4). With a
  32K context the same layout generated 3.1 tok/s, far below the CPU; the cause is not found yet, so v6.8.4's offer at
  16K–32K is withdrawn. Keeping Qwen4's KV cache in RAM does not help it at 128K either: 30 of its 41 layers are linear
  attention, whose states then also stay in RAM (7.2 vs 9.9 tok/s on the CPU).
- The engine is the same as in v6.8.3.

## v6.8.4 — GENERATE and MAX for Qwen4

*2026-12-10*

- **Qwen4-35B-A3B gets GENERATE and MAX.** Its dense part (attention, linear attention, hyper-connections and a 398 MiB
  output head) takes 2.4 GB of VRAM, more than the 2 GB cap, so both presets were locked. They now put the output head
  and the dense part of the last layers on the GPU, as many layers as fit: at 8K context, 14 of 41 in GENERATE and 26 in
  MAX. The first layers run on the CPU as before. Each layer moved to the GPU takes about 1.3 ms off every token.
- Measured on an RTX 4070 SUPER + Ryzen 7 5800XT, 8K context, Balanced, 2.4K-token prompts of natural text, 160 new
  tokens, llama-server started with the arguments the app now gives it (tok/s):

| Qwen4-35B-A3B preset | VRAM | Generation | Prompt |
| --- | ---: | ---: | ---: |
| LITE (generation on the CPU) | 0.3 GB | 10.7 | 355 |
| GENERATE, last 14 of 41 layers | 1.3 GB | **13.6** | 628 |
| MAX, last 26 of 41 layers | 1.8 GB | **17.1** | 698 |

- The app only offers such a preset when its forecast is at least 10% faster than generating on the CPU. At long
  contexts the KV cache leaves room for fewer layers and `mnemo-kv` makes the CPU path faster, so from about 32K on
  Qwen4's GENERATE (and from about 64K its MAX) shows *CPU AS FAST* instead. The preset tooltip shows how many layers
  are on the GPU.
- MiniCPM5 is unchanged: its whole dense part fits GENERATE (1.1 GB, 36 tok/s). Moving only some of its layers does not
  pay: the CPU layers would lose `mnemo-kv` attention, and with stock attention they are slower (MiniCPM5 on the CPU
  alone: 14.7 vs 22.3 tok/s).
- The engine is the same as in v6.8.3.

## v6.8.3 — faster generation with GPU Assist

*2026-12-10*

- **GENERATE generates about 40% faster** (MAX uses the same path). In these presets the GPU runs attention, router and
  shared expert of every layer and the CPU runs the routed experts. On every layer the CPU read three small results back
  from the GPU (which experts, their weights, the hidden state), each in its own synchronous round trip of 60–90 µs. It
  now reads them in one go. The output is the same, token for token and probability for probability.
- **Qwen4 in LITE and PROMPT generates about 14% faster.** A small per-head norm of Qwen4's linear-attention layers was
  sent to the GPU while generating, because its 32 heads counted as a batch of 32, so every token went to the GPU and
  back 30 times. Weights in RAM are now streamed to the GPU only for prompt batches of 32 tokens or more; generation
  stays on the CPU. Answers are as close to a CPU-only run as before (KL divergence 0.016 both ways).
- Measured on an RTX 4070 SUPER + Ryzen 7 5800XT, Balanced, 2.2–2.8K-token prompts of natural text, 160 new tokens,
  llama-server started as the app starts it (generation tok/s):

| Model, preset | VRAM | v6.8.2 | v6.8.3 |
| --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B, GENERATE | 1.1 GB | 26.2 | **36.4** |
| Qwen4-35B-A3B, dense part on the GPU | 2.4 GB | 23.5 | **32.6** |
| Qwen4-35B-A3B, LITE | 0.3 GB | 9.1 | **10.4** |

- Qwen4's dense part still needs more than the 2 GB cap, so its GENERATE and MAX presets stay locked; the row above
  shows what they will give once it fits. Prompt reading speed and VRAM are unchanged. Engine patch:
  `engine/decode_sync.patch`.

## v6.8.2 — better answers at long contexts

*2026-12-10*

- `mnemo-kv` now scores every KV page when it picks what to attend to. Before, from 32K on, it first scored groups of 8
  pages and only looked inside the best groups, and that dropped pages that mattered. MiniCPM5 at 128K with the app's
  Balanced setup, 495 tokens of held-out text and of recalling facts placed in the context, against an uncompressed
  KV cache:

| MiniCPM5, 125K-token context | v6.8.1 | v6.8.2 |
| --- | ---: | ---: |
| KL divergence from the uncompressed cache | 0.378 | **0.119** |
| same top token, all / recall part | 82.0 / 82.4% | **89.1 / 95.8%** |
| perplexity vs uncompressed | +45% | **+8%** |
| generation / prompt speed (tok/s) | 11.2 / 162 | 10.8 / 164 |

- Contexts below 32K are unchanged. Prompt states saved by earlier versions for `mnemo-kv` contexts are not reused
  (the KV settings are part of their key), so the first long prompt after the update is read again once.

## v6.8 — GPU Assist presets: generation on the GPU, never more than 2 GB of VRAM

*v6.8.0, v6.8.1 · 2026-12-09*

- **Four presets instead of a VRAM slider** (CFG → *GPU Assist*), sized for the selected model and context. GPU Assist
  never takes more than 2 GB of VRAM on any card (v6.8.1), so it fits office laptops and 4 GB GPUs next to everything
  else: LITE ≤ 0.4 GB and PROMPT ≤ 0.75 GB read the prompt through the GPU; GENERATE ≤ 1.5 GB also keeps attention,
  router, shared expert and the KV cache in VRAM; MAX ≤ 2 GB does the same for longer contexts. Routed experts stay in RAM.
- **Compressed KV cache in VRAM.** GENERATE keeps a 16-bit KV cache when it fits and switches to 8 bits when it does not;
  MAX uses 8 bits, or 8-bit K and 4-bit V. Speed is unchanged, and the 8-bit cache is lossless on MiniCPM5 (KLD 0.003,
  same top token 96.8%, perplexity unchanged; 8/4-bit: KLD 0.021, +1.3% perplexity).
- Measured on an RTX 4070 SUPER + Ryzen 7 5800XT, Balanced, 1.7K-token prompt, llama-server started exactly as the app
  starts it (prompt / generation tok/s, VRAM the engine used):

| MiniCPM5-15B-A2.5B | Context | Prompt / generation | VRAM |
| --- | --- | ---: | ---: |
| CPU only | 4K | ~124 / ~18 | – |
| PROMPT | 4K | ~450 / ~18 | 0.3 GB |
| GENERATE (16-bit KV) | 4K | ~2050 / **~27.5** | 1.2 GB |
| MAX (8-bit KV) | 4K | ~2800 / **~27** | 1.3 GB |
| GENERATE (8-bit KV) | 16K | ~1290 / **~26** | 1.2 GB |
| MAX (8-bit KV) | 32K | ~2010 / **~26.7** | 1.6 GB |

- Longer contexts (MiniCPM5 at 128K needs ~2.9 GB even with an 8/4-bit cache) and Qwen4 (~2.3 GB for its dense weights)
  stay on LITE / PROMPT: the next `mnemo-kv` step moves its sparse attention to the GPU so that only the page index, the
  recent window and hot pages need VRAM. Qwen4 PROMPT: ~1000 / ~8.7 tok/s in 0.4 GB (CPU ~78 / ~9.4).
- **VRAM overflow check.** Windows can give the engine less VRAM than Vulkan reports free and silently move the rest to
  shared memory, which slows generation down. After each GENERATE / MAX start the app reads the engine's dedicated and
  shared GPU memory; on overflow it remembers what the engine really got (for a day) and relaunches once with a plan that
  fits.
- SSD mode: experts served from the NVMe pool are not streamed, so the prompt estimate there is ~×1.15.
- No scrolling: CTRL fits with the engine running (live stats sit in the telemetry line) and CFG fits in one screen.

## v6.7 — GPU Assist (optional, off by default)

*v6.7.0, v6.7.1 · 2026-12-09*

- **v6.7.1: faster prompts with `mnemo-kv`.** `mnemo-kv` v4.3 reads the prompt in tiles of 32 keys (attention stays
  exact). MiniCPM5 Balanced, 2K-token prompt: CPU 95 → 109 tok/s; GPU streaming 197 → 366 tok/s (ub 1024, ~420 MB).
  In the app (1.7K-token prompt, ub 512, ~330 MB): 280 → 470 tok/s with the GPU, 121 → 156 tok/s on the CPU. With
  `mnemo-kv` the app now streams with ub up to 1024 when the VRAM budget allows.
- **Any Vulkan GPU.** CFG → *GPU Assist*. No CUDA, no SDK: the GPU driver is enough. Integrated GPUs stay locked.
- **Prompts read through the GPU.** The model's weights are streamed through the budget batch by batch. The LM head now
  stays on the CPU and the reserve is sized for 80 output rows, so streaming needs far less VRAM (MiniCPM5 ub 512:
  613 → 318 MB; Qwen4: 1097 → 367 MB). Measured on an RTX 4070 SUPER, 2K-token prompt: MiniCPM5 112 → 1050 tok/s at
  ub 1024 (~420 MB), Qwen4 78 → 348 tok/s at ub 512 (~370 MB); with `mnemo-kv` active the gain is smaller (×3.4 in
  v6.7.1, 109 → 366 tok/s), because its attention stays on the CPU.
- **Dense mode when the budget allows:** attention, router, shared expert and the KV cache on the GPU, routed experts on the
  CPU. MiniCPM5, 16K context, 3 GB budget (~1.8 GB used, ub 2048): prompt 2090–3150 tok/s, generation 23 tok/s; at depth
  8K / 16K generation 28.3 / 26.1 tok/s vs 16.9 / 13.7 on `mnemo-kv` Balanced (CPU).
- **GPU IdleBoost:** while a fullscreen game runs or you work in another app, the engine frees its VRAM budget (MiniCPM5
  streaming: 318 → 111 MB) and reads prompts on the CPU; after 4 s idle, or while you chat in mnemonic, it uses the GPU again.
- **Less RAM on the CPU path too:** the same output cap shrinks the compute buffer (MiniCPM5 276 → 137 MiB, Qwen4 516 → 111 MiB).
- Weak GPUs (GTX 1050 Ti / 1650, 2–4 GB) are not measured yet: the app's speed estimate scales the RTX 4070 SUPER numbers
  by GPU class.

## v6.6 — agents resume in seconds

*v6.6.0, v6.6.1 · 2026-12-09*

- **Agents resume instantly:** the engine keeps prompt states in RAM and writes long ones to NVMe (`--cache-disk`), so a
  harness's 7–16K-token system prompt is restored bit-exactly in ~0.1–0.3 s, also after a restart. Measured on a Ryzen 7
  5800XT: Codex CLI new session 105 s → **2.9 s**; MCP lookups on a 9.8K-token file 158 s → **~6 s**.
- **2× faster code edits:** draft-free n-gram speculation (`ngram-mod`) — agent-style file rewrites 2.28× (Full-RAM) /
  2.08× (SSD), identical output; ordinary answers unchanged.
- **Faster prompt processing:** batch threads use every hardware thread the engine may run on (`+23–26%` on the
  `mnemo-kv` path at 8K depth); `ub 512` for `mnemo-kv`.
- **IdleBoost** (CFG toggle, on by default since v6.6.1): zero-lag mode keeps the desktop smooth while you work; after 4 s
  without input the engine gets all cores and full clocks (`+24%` prompt, `+5–11%` generation), and gives them back on
  your first keystroke.
- **Lossless = K8V8 KV** (`≈FP16` quality); the prompt cache is keyed by mode, so Turbo states never enter Lossless.
- MCP worker for Claude Code / Codex / OpenCode (`gateway/mnemo_mcp.py`) — see [`gateway/HARNESSES.md`](gateway/HARNESSES.md).
- `mnemo-kv` v4.2: persistent KV state and Walsh-Hadamard rotation.

## v6.5 — hot-expert profiles and multi-token kernels

*v6.5.0 – v6.5.4 · 2026-12-08*

- **Hot-expert `.prof` pre-pinning:** the hottest experts are loaded from NVMe at startup (bundled profiles, plus a
  per-model profile learned after 128 tokens). MiniCPM5 in 4.6 GiB, first turn, Lossless: 15.2 → 16.2 tok/s, SSD wait
  14.8 → 7.2 ms per token, output bit-exact; 18.0 tok/s in Turbo.
- **`kq256` AVX2 kernels:** each 256-weight `Q4_K` / `Q3_K` block is unpacked once for 2–8 tokens, in dense and expert
  matmuls (bit-exact): +4.4% to +16.5% (Qwen4 Full-RAM with MTP 11.2 → 11.7 tok/s).
- **Walsh-Hadamard `K8V4` rotation** in `mnemo-kv`, on by default for non-QSA models: 16K deep-position KLD −7.5%
  (−11.7% on prose and code).
- **`Q3_K` option:** a `Q4 / Q3` switch on every model card and 1-click `BUILD Q3` from an installed `Q4` file (only the
  routed experts are converted, nothing is downloaded). Qwen4 `Q3_K`: 10.1 tok/s Lossless in 8.1 GiB.
- v6.5.2: hot experts are no longer pushed to the page file on busy 16 GB PCs (normal memory priority plus a soft
  working-set floor).
- v6.5.3: the updater keeps working when GitHub's API rate-limits shared VPN addresses.
- v6.5.4: Turbo locks when the RAM budget is below the model's hot-expert floor, instead of showing misleading speeds.

## v6.4 — `mnemo-kv` v4.1

*2026-12-08*

- `mnemo-kv` v4.1: per-head cosine guard for selection reuse, per-head anchor protection, coverage-driven budget
  expansion, and a fix for the hybrid NVMe recent-page case.
- Lossless with RAM KV up to 32K uses dense `K8V4` with no sparsity: 8.4 tok/s at 16K and 5.8 tok/s at 32K, 2.52× stock
  FP16, KLD 0.047–0.055.
- LFM2.5-24B turns its draft model off at ≥ 32K: 32K decode 5.2 → 9.2 tok/s, 400 MiB less RAM.
- MiniCPM5 32K RULER (49 paired queries): 38/69 with v4.0 → 51/69 Turbo, 52/69 Balanced, 58/69 Agent-Safe.

## v6.3 — 64K–256K context and Flint v1.1

*2026-12-07*

- `mnemo-kv` v4.0: two-level page index, a constant page budget and a constant RAM cap of 256 pages per layer. MiniCPM5
  in 6.2 GiB: 14.7 tok/s at 32K, 15.1 at 64K, 16.0 at 128K.
- New curated model: Flint v1.1 (40B-A2.5B, 256K native, attention sinks): 8.8 tok/s at 32K in 8.5–9.3 GiB, 0.32 GiB of KV
  at 256K.
- LFM2.5-24B automatic E5 compression: −891 MiB, SSD decode 9.5 → 11.5 tok/s.
- Qwen4 Turbo on the same `Q4` file: 10.0 tok/s in 7.8 GiB, 8.9 tok/s at 32K.

## v6.2 — faster long context, smoother desktop

*2026-12-07*

- `mnemo-kv` v3.0: runs on the engine's own threads, faster AVX2 kernels, selection reuse across 4 steps. MiniCPM5 32K
  in 5.6 GiB: 14.1 tok/s; 4K → 16K → 32K: 14.7 → 14.5 → 14.1 tok/s.
- Zero-lag desktop: idle priority, Windows EcoQoS and the upper half of the cores for the engine, so the lower cores stay
  free for the desktop, browser and IDE.
- Context window picker moved onto CTRL, with an honest 0 → max-context speed range.

## v6.1 — Turbo mode and `mnemo-kv` v2.1

*v6.1.0, v6.1.1 · 2026-12-07*

- **Turbo** on the same `Q4` file: Lossless, Balanced and Turbo switch live. Qwen4 9.5–10.0 tok/s in 7.8 GiB, MiniCPM5
  18.2 tok/s in 5.5 GiB.
- `mnemo-kv` v2.1 (`K8V4`, GQA-tiled AVX2): 4K decode +42%, 32K decode up to 3.06× faster, 18/18 RULER at 16K–32K.
- Prefill ring (QD 6) and prefill-LFU: up to 18.9× less prefill I/O stall.
- v6.1.1: the engine runs below normal priority with cores left free for Windows, smooth window dragging while
  generating, a live thinking-trace toggle, and a fix for Qwen4 at ≥ 16K with `mnemo-kv`.

## v5.5 – v5.7 — the desktop app

*2026-12-06*

- v5.5: portable app with `mnemo-kv` up to 256K context (MiniCPM5 at 256K: 7.07 GiB of RAM vs 12.45 GiB stock FP16),
  CFG tab and the built-in updater with SHA-256 checks.
- v5.6: 1-click installer, first-run hardware scan, `mnemo-kv` switched on automatically from 16K context.
- v5.7: the window stays on the taskbar, speed forecast before downloading a model, redesigned first-run screen.
