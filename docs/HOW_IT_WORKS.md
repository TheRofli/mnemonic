# How mnemonic works

A mixture-of-experts model runs only a few of its experts for each token. mnemonic keeps what every token needs where it
is fastest to reach, keeps the experts a chat uses most close by, and reads the rest straight from the unmodified GGUF
file on NVMe. Two plans:

| | Safe, any PC | OVERLOAD with the expert cache, a GPU of 8 GB or more |
|---|---|---|
| **GPU** | optional GPU Assist: dense weights and prompts, up to 2 GB (2.5 GB for Qwen4) | dense weights, KV cache and a bank of the hottest experts for every layer |
| **RAM** | dense weights, KV pages ([mnemo-kv](https://github.com/TheRofli/mnemo-kv)) and a fixed pool of hot experts | every routed expert, pinned so the GPU can read it over PCIe |
| **NVMe** | the other experts, read with direct I/O when a token needs them | not read while it generates |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/mnemonic-where-it-lives-dark.svg">
  <img src="../assets/diagrams/mnemonic-where-it-lives-light.svg" alt="Where mnemonic keeps the model in the Safe plan: optional GPU Assist; dense weights, expert pool, KV cache and CPU threads in RAM; the GGUF file, cold KV pages and the prompt cache on NVMe" width="100%">
</picture>

For every token, each layer attends over its KV cache (from 16K, the mnemo-kv pages that matter most), the router picks
experts, and they are computed from the pool; a miss reads that one expert from NVMe.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/mnemonic-one-token-dark.svg">
  <img src="../assets/diagrams/mnemonic-one-token-light.svg" alt="One layer of one token: hidden state, attention with mnemo-kv, router, mode; then the expert pool in RAM, CPU compute, weighted sum and the next layer; misses are read from the GGUF file on NVMe" width="100%">
</picture>

## The expert cache (OVERLOAD, v9)

Until v8.1.3 OVERLOAD could hold only whole layers of experts in VRAM (18 of Qwen4's 41 for `UD-Q3_K_XL` on a 12 GB card,
none for `UD-Q4_K_XL`) and ran the others on the CPU, with a CPU-GPU hand-off in each such layer. The expert cache pins
every routed expert in RAM where the GPU can read it over PCIe, copies the experts a chat uses into one VRAM bank per
layer (swapped while it generates), and reads the few that miss straight from RAM in the same GPU pass. Nothing runs on
the CPU and nothing waits for it.

- **Exact.** A hit and a miss go through the same GPU kernel, so the answer does not depend on what the cache holds (10
  of 10 prompts token-identical to the plain run).
- **On the GPU (v9.5).** One small shader per layer looks the selected experts up, gives each missed one the slot of the
  coldest cached expert and counts the uses. The copies run beside the matmuls, which leave PCIe idle.
- **Prompts.** A batch of 128 tokens or more takes the cached experts from their banks and streams the others it
  selected through a small ring in VRAM: each group is copied while the GPU multiplies with the group before. A larger
  batch copies less per token, so up to 32K of context a prompt is read in batches of up to 8192 tokens.
- **One buffer, two uses (v9.5).** Such a batch needs a compute buffer of 1.5-3 GB that generation does not touch. While
  the model answers, the banks of the last layers live there; the next long prompt overwrites them, and they are filled
  again (15-110 ms) before the first token.
- **Planning.** The cache gets the VRAM left after the dense part, the KV cache (`f16` up to 32K, `q8_0` above) and the
  gather buffer. The planner forecasts the plan with and without the cache and keeps the faster one, so small GPUs keep
  the layer hybrid.
- **Learning.** It starts from a bundled profile of the experts a chat keeps hot and saves what it learns on this PC next
  to the model (`<model>.mec.prof`).
- **Cost.** All routed experts stay pinned (Qwen4 `UD-Q4_K_XL`: 20.4 GB) and Windows lets a process pin about half the
  RAM, so 16 GB PCs keep the Safe plans.

- **Any MoE model (v9.6).** The planner reads the experts, their size in every layer, the attention windows and the draft block from the
  file, so a model needs no rules of its own. If the engine does not start with that plan, the app starts it with llama.cpp's own split.

Engine variables: `LLAMA_MEC_MIB`, `LLAMA_MEC_PROF` / `LLAMA_MEC_PROF_OUT`, `LLAMA_MEC_WINDOW` (8),
`LLAMA_MEC_SWAPS_LAYER` (8), `LLAMA_MEC_SWAPS` (128), `LLAMA_MEC_PROMPT_COPY` (128); the ones of engine 1.0.5 are in
[its notes](../engine/README.md). Measurements: [Benchmarks](BENCHMARKS.md), [Updates](../UPDATES.md).

## Models without experts (v9.6)

Every weight of such a model is needed for every token, so there is nothing to cache: speed is where the layers are.

- **It fits:** all layers, the KV cache and the head are in VRAM.
- **It does not:** the card takes the head and as many of the last layers as fit, with their KV cache; the CPU computes the first ones. What
  a layer costs in VRAM and in time on each side comes from the file and from the measured speed of this PC's RAM.
- **In Safe** the card keeps nothing but a small buffer: it reads the prompt, the layers' weights streaming through it, and the CPU answers.

## Draft models

A small model guesses the next few tokens and the big one checks them in one pass, so the answer stays the same and comes faster. The app uses,
by itself: the draft block inside the file (Qwen4, Qwen3.6), Gemma 4's assistant (`mtp-gemma-4-...gguf`) and a DFlash drafter (`dflash-...gguf`)
when they lie next to the model, which is where the Hub puts them. How many tokens are drafted depends on where the model runs.

## After the start

- **Lookup tables (v9.8.1).** Qwen4 and a few others look a part of every token up in a large table (10.7 GiB) that stays on the SSD. The engine reads
  only the rows it needs. In the seconds after a start the app reads the table once from start to end, so Windows holds it in its file cache and a new
  document no longer waits for the drive. It takes free memory only, leaves 4 GB of it, and Windows hands it to any program that asks.
  `MNEMONIC_TABLE_WARMUP=0` turns it off.
- **Shaders.** The first start of a new model or engine version compiles its Vulkan shaders, later ones read them: the engine's from
  `%LOCALAPPDATA%\mnemonic\shader-cache`, what the NVIDIA driver makes of them from the driver's own cache. Where that one is full (1 GB, shared by
  every OpenGL and Vulkan program) and a model compiled all the same, the driver gets the folder `driver` there for this model (v9.8.1).

## Forecast and tuning

- **Before a download (v9.8).** The Hub reads the beginning of one file of the repository (its header, 5-25 MB) and runs the same planner on it
  as on a model on disk. The other quants have the same shape, so their weights are taken in proportion to their files. Each quant gets a
  speed for Safe and for OVERLOAD, and one is marked as the best for this PC: the most precise that still answers at 30 tokens per second,
  above 4 bits only when the whole model stays in VRAM; where none is that fast, the fastest.
- **After it (v9.7).** The app runs the planner's plan, the same with other draft lengths and, where the CPU computes, other thread counts, and
  llama.cpp's own split on two short texts. Another plan replaces the planner's only when it is at least 3% faster on both, and again in a second start. It takes one to
  four minutes, can be stopped, and runs again from Bench; what it finds is kept for the model, the context and the VRAM limit.

## Modes

All modes run on the same file. Since v9.3.0 the app runs every model in Exact and has no switch; Balanced and Turbo
stay in the engine.

| Mode | In the app | Quality | Best for |
|---|---|---|---|
| **Lossless** | Exact | every expert the model picks, bit-exact | code, multi-step reasoning |
| **Balanced** | Fast, off since v9.3.0 | the weakest experts of a token skipped, under 1% perplexity | daily chat, long documents |
| **Turbo** | engine only | rarely used experts skipped too, under 3% perplexity | the most speed from little RAM |

In OVERLOAD's MAX (expert layers or the expert cache on the GPU) Exact keeps the most precise KV cache that fits:
`f16` next to the expert cache up to 32K, else `q8_0`, and `q8_0` keys with `q4_0` values only where nothing more precise
fits under a VRAM limit. The cache type alone does not change generation speed: mneme-1 `Q4_K` with every layer in
VRAM, 30K of 32K filled, 131.0 tok/s with `q8_0` and 131.1 with `q8_0/q4_0`. KL divergence against `f16` on MiniCPM5 at
8K: 0.003 for `q8_0`, 0.021 for `q8_0/q4_0`.

Exact is about the experts. The KV cache is another matter: from 16K of context the Safe plans keep it in
[mnemo-kv](https://github.com/TheRofli/mnemo-kv), which stores it as `q8_0` pages of 32 tokens and attends over the pages
that cover most of each head's attention. Qwen4 selects blocks of 4 tokens itself; there mnemo-kv takes that selection,
rounds it to whole pages and caps their number. A long context in Safe is therefore close to the model's own attention
but not identical (mnemo-kv's README gives its KL divergence against full attention on MiniCPM5). OVERLOAD keeps the KV
cache in VRAM and runs each model's attention as the model defines it. mnemo-kv runs its attention on the CPU, so
OVERLOAD does not use it, except for Nanbeige at long contexts, which runs mnemo-kv's GPU path.

---

# Details by version

## 1. Why Standard `mmap` Fails on Windows 16 GB PCs

When a `20–45 GB` GGUF model spills out of RAM, stock `llama.cpp` and `mmap`-based wrappers (`Swap-MoE`) rely on Windows virtual memory page faults (`CreateFileMapping` / `PrefetchVirtualMemory`). Under real 16 GB memory pressure (`89–94%` memory load):
- Windows OS page eviction fights user-space prefetching, driving **`110K–215K` hard page faults/s**, **`8–9 GiB` Standby RAM bloat**, and **`200–338 ms` UI freezes**.
- Worse, opening `CreateFileMapping` (`mmap`) on a file simultaneously read with `FILE_FLAG_NO_BUFFERING` forces `ntfs.sys` to serialize `QD=6` NVMe reads down to `QD=1` (`-2.4×` throughput).

## 2. The Safe plan: experts from NVMe with direct I/O (since v6.1)

1. **Zero-`mmap` Win32 IOCP Direct I/O (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`):**
   - 4 dedicated I/O worker threads stream cold routed experts straight from unmodified GGUF files (`3slice_QD6 == 1blob_QD2`, zero GGUF repacking) at up to **`2.36 GB/s`** with **`0` OS page-cache pollution**.
   - **Prefill Ring (`QD=6`, `N_PREFILL_RING=12`) + `ub=2048`:** Cuts 4K prefill SSD reads by **`2.8×–3.8×`** and reduces prefill I/O stall by up to **`18.9×`** (`0.0 ms` on `MiniCPM5`).
2. **Fixed Pre-Touched Per-Layer LFU Pool + Prefill-LFU Warmup:**
   - Allocates a strictly bounded `VirtualAlloc` pool (`4–8 GiB` total Working Set) so Windows Standby RAM stays tiny (`8×–16×` smaller than `mmap`).
   - Bounded Prefill-LFU seeding (`[0.5..2.0]` + `0.65×` decay per ubatch) keeps prompt-tail experts hot and lets decode tokens promote quickly (`+5.2%` free lossless 4K decode on `Qwen4`).
3. **Runtime modes on the same `Q4` file (`Lossless` / `Balanced` / `Turbo`; since v9.3.0 the app runs only Lossless, as Exact):**
   - **Lossless:** All `k_train` experts computed, **100% SHA-256 bit-exact** (`100+` verified runs across `MiniCPM5`, `Qwen4`, `LFM2.5`, `Qwen3.6`, `Qwen3-Next-80B`).
   - **Balanced (`Dynamic Tail-Skip` + `k2 = k_train` renormalization):** Drops only low-probability router tail experts per token while preserving the exact `k_train` probability denominator (`arXiv:2609.04575`) — **`-45.4%` lower KLD** than static top-k and **`75×` lower KLD** than `Swap-MoE --expert-fixation`.
   - **Turbo (`Cache-Aware Cold Tail-Skip` on the exact same `Q4` file):** Queries the live RAM-resident expert mask (`ggml_moe_ssd_query_hot_mask`) to keep cheap RAM-cached experts while pruning cold NVMe tail misses (`Qwen4` `9.4–9.5 tok/s` with only **`+0.96%` ΔPPL**, up to `10.0 tok/s` on `Turbo-B`; `MiniCPM5` enforces `cold_min_k >= 8` for clean KLD).
4. **Zero-Lag 50% CPU Thread Locking:**
   - Dual-channel DDR4-3200 (`~40 GB/s`) saturates at **4–5 threads** (`-t 4` `noomp --prio -1 --poll 50` on narrow experts; `-t 5` `clang-omp KMP_BLOCKTIME=1` on wide-dense/speculative models), leaving 30–50% of CPU cores free → **`0` Windows UI frame drops `> 16.6 ms`**.
5. **[`mnemo-kv`](https://github.com/TheRofli/mnemo-kv) for the KV cache from 16K** (mnemo-kv 6.0 since v9.2; the numbers below are of v2.1, when it came in):
   - `GQA+Token-Tiled AVX2` + `K8V4` (`28 KiB` pages, `2.29×` smaller than FP16) + `Quest alpha=0.25 + (b+1)` co-fetch + Score-Adaptive pruning + Native QSA & MTP `n<=4` → **`18/18` (`100.0%`) real `16K–32K` RULER** and up to **`3.06×` faster 32K decode**.

---

## 3. GPU Assist (Optional, a Slice of VRAM)

`mnemonic` runs on the CPU alone. With a discrete Vulkan GPU (any vendor), Settings offers four presets. Each has a
ceiling well below the card's size, so the desktop, 3D work or a game keep the rest of the card:

| Preset | Ceiling | What the GPU does |
| --- | ---: | --- |
| `LITE` | `384 MiB` | Reads prompts: batches of 128-256 tokens stream each layer's expert weights through the GPU. Generation stays on the CPU. |
| `PROMPT` | `768 MiB` | The same with batches of 1024-2048 tokens: faster prompts. |
| `GENERATE` | `1.5 GiB` | Holds the dense part of the model (attention, router, shared expert, output head). Routed experts stay in RAM / on NVMe and run on the CPU. |
| `MAX` | `2 GiB` (Qwen4: `2.5 GiB`) | The same with more room: bigger prompt batches, more layers, more of the KV cache. |

Qwen4's `MAX` alone may take 2.5 GiB. Its dense part is 2.4 GiB, so with 2 GiB it left 14 of its 41 layers on the CPU.

`GENERATE` and `MAX` take the first of these layouts that fits in 92% of the preset's ceiling:

1. **All dense weights and the KV cache in VRAM** (`f16`, else `q8_0`), attention on the GPU. `mnemo-kv` is a CPU
   kernel, so it is off here. Short contexts, small dense parts (MiniCPM5: up to 8K in `GENERATE`, 32K in `MAX`).
2. **All dense weights in VRAM, the KV cache in three tiers.** The KV cache of the last layers stays in VRAM as
   `q8_0`, with attention on the GPU. `mnemo-kv` keeps serving the other layers' KV cache from RAM and NVMe. Every
   layer still computes on the GPU; only the KV placement differs (engine: `-nkvo`, `LLAMA_KV_GPU_LAYERS=N`,
   `LLAMA_MNEMO_KV_SPLIT=1`). The preset's leftover room decides N. MiniCPM5: 14 of 28 layers at 32K in
   `GENERATE` (34.1 instead of 29.5 tok/s), 7 at 128K in `MAX` (32.1 instead of 29.2). When no room is left, all of the
   KV cache stays in RAM and VRAM no longer depends on the context (MiniCPM5: `~1.05 GiB` at any context).
3. **The output head and the dense part of the last layers**, as many as fit, for models whose dense part does not fit
   (Qwen4: `2.4 GiB`). Their KV cache goes to VRAM if two conditions hold: the CPU path runs without `mnemo-kv`, and
   this still keeps at least 80% of the layers. Otherwise it stays in RAM with `mnemo-kv`. Qwen4: in `GENERATE` the
   last 11 of 41 layers next to its MTP context; in `MAX` the last 32 with the KV cache in VRAM up to 8K, the last 36
   with the KV cache in RAM from 16K on.
4. **Nothing fits:** the preset is locked, shows its own ceiling and, if a shorter context would fit, that context
   (`CONTEXT ≤8K`).

**Speculative decoding with the model's own MTP block (Qwen4).** Qwen4's GGUF carries a multi-token-prediction layer
(`blk.40`, `nextn_predict_layers = 1`). `mnemonic` runs `draft-mtp` against the model itself (no `-md`). The drafter
shares the model's embeddings and output head and runs where the model's layers run. A separate draft model (1.1-2.0 GB)
is no longer downloaded or loaded. The MTP context takes 0.2 GB of VRAM where the output head is on the GPU (`GENERATE` / `MAX`), and
none in `LITE` / `PROMPT`. Three engine changes keep it that small:

- its ops stay where their weights are (`LLAMA_MTP_OP_OFFLOAD=0`): with op offload its own scheduler reserved a second
  set of expert staging buffers;
- its attention runs next to a KV cache kept in RAM; the flash-attention path used to copy the whole cache view to the
  GPU (286 → 9.5 MiB of compute buffer at 128K);
- it drops the rows that produce no output before its MoE, as the model does in its last layer, so a prompt does not
  run the MTP block's experts for every token.

If a preset has no room for the MTP context next to enough layers, it runs without it.

A layout is offered only when its forecast beats generating on the CPU by at least 10%. The CPU path is counted with
MTP too where the model has it (CPU path ×1.13, GPU Assist ×1.27 at 8K to ×1.18 at 128K, measured). Otherwise the
preset reads `CPU AS FAST`. Each preset shows its forecast, and its tooltip says which layers and how much of the KV
cache are on the GPU.

The engine changes behind it are in [`engine/`](../engine/README.md):

- `gpu_mode.patch`: the output head is never streamed, `LLAMA_N_OUTPUTS_MAX` cuts the worst-case output buffers, and
  streaming can be switched off between batches.
- `decode_sync.patch`: one CPU↔GPU wait per split instead of one per input; single-token batches stay where their
  weights are.
- `kv_in_ram.patch`: with the KV cache in RAM, Qwen4's linear-attention states stay on the GPU with their layer, and its
  QSA indexer runs on the CPU next to its cache (`7.0 → 17.2 tok/s` at 128K).
- `kv_split_mtp.patch`: the three-tier KV cache, attention next to a KV cache in RAM on the flash-attention path, Qwen4's
  index pooling next to its cache (`LITE` at 128K: 413 → 335 MiB), and the MTP context above.

Measurements: [Benchmarks, section 10](BENCHMARKS.md#10-gpu-assist-v688-qwen4s-own-mtp-25-gb-max-for-qwen4-three-tier-kv)
and [section 9](BENCHMARKS.md#9-gpu-assist-mnemonic-v67-v686).

---

## 4. What Did NOT Work (Falsified Approaches)

We deliberately avoid complexity that failed controlled tests:
- **Neural MoE Prefetchers / Evictors:** Trained MLP prefetchers (`67.8–68.7%`) lost to zero-cost `Naive1L` (`76.5%` ID / `77.4%` OOD), and a FlashMoE-style MLP evictor added `~0.0 ms` over `LFU-decay`.
- **Dense Ultra-Low-Bit Models vs. Sparse MoE:** Dense ternary `27B` (`7.17 GiB/tok` active) ran at `3.3–3.9 tok/s` on DDR4-3200 — **`3.1×–4.5×` slower** than `MiniCPM5` in `4.0 GiB` RAM.
- **Online `Q4_K_8x8` Repacking on IOCP Misses:** Added `+24.6 ms/tok` under `LLVM 23.1.7 clang-cl` where native `Q4_K` already hits `98.4%` of `8x8` speed.
- **External 1B Dense Drafter on `top-16` Ultra-Sparse MoE:** Slowed `MiniCPM5` (`20.3 → 14.5 tok/s`) due to unique-expert explosion across batched draft verification.
- **Output Head in the Streaming Presets:** `+6%` generation for `489 MiB` at `ub 256` and `+2%` for `399 MiB` more at `ub 1024` (MiniCPM5): not worth a light preset's room.
- **Pinned Host Buffer for the Logits:** no measurable gain with the head on the GPU (Qwen4 `17.65` vs `17.12 tok/s`, within noise).
