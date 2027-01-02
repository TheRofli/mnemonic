<p align="center">
  <img src="assets/mnemonic-banner.png" alt="mnemonic, local MoE inference: a 57B MoE at 95.1 tok/s on Vulkan (12 GB GPU, NVIDIA, AMD, Intel or CPU-only, exact GGUF)" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="assets/icons/download.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>Download</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="#benchmarks"><img src="assets/icons/chart.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>Benchmarks</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="docs/HOW_IT_WORKS.md"><img src="assets/icons/layers.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>How it works</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="docs/MODELS.md"><img src="assets/icons/grid.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>Models</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="UPDATES.md"><img src="assets/icons/list.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>Updates</b></a>
</p>

<br>

**mnemonic** runs big mixture-of-experts models on a regular Windows PC. One Vulkan build works on any GPU — NVIDIA,
AMD Radeon or Intel Arc — and it still runs with no GPU at all from 16 GB of RAM and an NVMe drive. It keeps the
experts a chat uses most in VRAM or RAM, reads the rest straight from any GGUF on Hugging Face, and gives the same
exact output as the plain model. Free, local and open source.

## How it compares

<p align="center">
  <img src="assets/charts/qwen4-engines.svg" alt="Qwen4-35B-A3B UD-Q4_K_XL on one RTX 4070 SUPER. Generation: mnemonic on Vulkan 95.1 tok/s, llama.cpp on Vulkan 35.8, llama.cpp on CUDA 85.5, Strata with its Compact pack 61.3. A 6K-token prompt: 2,494, 688, 1,833 and 2,450 tok/s" width="100%" />
</p>
<p align="center">
  <img src="assets/charts/nemochonk-engines.svg" alt="NemoChonk-Nano-95B-A7B Preview on the same PC. Generation: UD-Q4_K_XL with mnemonic on Vulkan 42.5 tok/s, llama.cpp on Vulkan 15.4, llama.cpp on CUDA 37.2; UD-Q2_K_XL with mnemonic 60.2, Strata with its Compact pack of the same size 50.1. A 6K-token prompt: 1,568, 135, 1,054, 1,793 and 2,609 tok/s" width="100%" />
</p>

One PC, two models, one test for every engine: 8 chat replies and a 6K-token document. Each engine sets itself up.

- On Vulkan - one build for NVIDIA, AMD and Intel - mnemonic is **2.7x faster** than llama.cpp on Qwen4 (95.1 vs 35.8 tok/s) and
  **2.8x faster** on the 95B NemoChonk (42.5 vs 15.4).
- It is also ahead of llama.cpp's own CUDA build on both: Qwen4 95.1 vs 85.5 tok/s and 2,494 vs 1,833 on the prompt, NemoChonk
  42.5 vs 37.2 and 1,568 vs 1,054.
- Strata runs its own Compact packs, which keep fewer bits than a 4-bit GGUF. On Qwen4 mnemonic generates **1.6x as fast** all the
  same (95.1 vs 61.3), at the same prompt speed. On NemoChonk its pack has 3.2 bits a weight, as many as `UD-Q2_K_XL`: with that
  file mnemonic generates **1.2x as fast** (60.2 vs 50.1), and Strata reads prompts faster (2,609 vs 1,793). `UD-Q4_K_XL` keeps 4.5
  bits and runs at 42.5.

| | mnemonic | [Strata](https://github.com/Niko1221/Strata) | [Basalt](https://github.com/jesdga95/basalt) | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
|---|---|---|---|---|
| GPUs | any Vulkan GPU, one build (NVIDIA, AMD, Intel) | NVIDIA, AMD, Intel Arc, Apple; a build per backend | NVIDIA Blackwell only | all; a build per backend |
| No GPU | yes, from 16 GB of RAM | not in its docs | no | yes |
| Models | any GGUF from Hugging Face | its listed families, mostly as its own packs | its listed models, as its own `.basalt` packs | any GGUF |
| Bigger than RAM | experts read from NVMe, direct I/O | a mapped mode through the OS file cache | not in its docs | mmap through the OS file cache |
| Fits itself to the PC | a planner per model and PC | setup picks a pack and options | a config file | `--fit`, `--moe-cache-fit` |
| A cache hit and a miss give the same result | yes | not always: by default the CPU takes a share of the work, which its docs say can change an answer slightly | not in its docs | yes, with no CPU share (the default) |
| App | desktop app | desktop app | server with a web UI | server with a web UI |

<sub>Measured on 21 and 23 December 2026 (NemoChonk `UD-Q2_K_XL`: 2 January 2027), mnemonic on Vulkan (RTX 4070 SUPER 12 GB); the other
projects as their own READMEs and docs describe them in December 2026. Every run and setting: [Benchmarks](docs/BENCHMARKS.md#how-it-compares).</sub>

## Benchmarks

**A gaming PC (Vulkan).** RTX 4070 SUPER 12 GB, Ryzen 7 5800XT, 80 GB DDR4-3200; same Vulkan build for NVIDIA, AMD and
Intel. OVERLOAD as the app plans it, exact output, 16K context, tokens per second.

| Model | File | Generation | Prompt |
|---|---|---:|---:|
| LFM2-8B-A1B | `Q4_K_M` 5.0 GB | **325.6** | 14,587 |
| mneme-1 Preview (15B-A2.5B) | `Q4_K` 8.6 GB | **191.2** | 7,172 |
| gpt-oss-20b | `MXFP4` 12.1 GB | **129.5** | 4,295 |
| Qwen3-30B-A3B-Instruct-2507 | `UD-Q4_K_XL` 17.7 GB | **108.7** | 4,464 |
| Qwen3-Coder-30B-A3B | `UD-Q3_K_XL` 13.8 GB | **140.4** | 4,846 |
| LFM2.5-24B-A2B | `UD-Q4_K_XL` 14.9 GB | **114.5** | 4,612 |
| GLM-4.7-Flash | `UD-Q4_K_XL` 17.5 GB | **72.3** | 2,210 |
| Gemma 4 E4B | `UD-Q4_K_XL` 5.1 GB | **202.1** | 8,855 |
| Gemma 4 12B | `UD-Q4_K_XL` 7.4 GB | **115.4** | 2,543 |
| Gemma 4 26B-A4B | `UD-Q3_K_XL` 12.9 GB | **129.1** | 3,860 |
| Qwen3.6-35B-A3B | `UD-Q3_K_XL` 17.2 GB | **128.5** | 3,637 |
| granite-4.0-h-small | `UD-Q4_K_XL` 18.8 GB | **30.9** | 1,842 |
| Qwen4-35B-A3B (57B) | `Q3_K` 28.0 GB | **131.9** | 2,859 |
|  | `UD-Q3_K_XL` 30.9 GB | **108.6** | 2,770 |
|  | `UD-Q4_K_XL` 36.2 GB | **95.1** | 2,494 |
|  | `UD-Q4_K_XL`, 128K filled to 123K | **75.8** | 1,331 |
| Inkling-2-Mini | `UD-Q3_K_XL` 13.6 GB | **49.1** | 1,092 |
| Nemotron 3.5 Bolt 74B-A9B | `24GB` 22.0 GB | **46.9** | 1,412 |
| NemoChonk-Nano-95B-A7B Preview | `UD-Q2_K_XL` 38.3 GB | **60.2** | 1,793 |
|  | `UD-Q4_K_XL` 53.4 GB | **42.5** | 1,568 |

<sub>v9.5.0; Gemma 4 12B and 26B, Qwen3.6, Nemotron and NemoChonk `UD-Q2_K_XL` v9.6.0; Gemma 4 E4B, Qwen3-Coder, LFM2.5 and Inkling v9.8.0. *Generation*: median of 16 chat replies of 256 tokens (8 different prompts, two rounds; three for
NemoChonk `UD-Q2_K_XL` and the Qwen4 files). *Prompt*: a 6K-token document read from scratch, median of 4 (6). The 128K row: one 123K-token prompt and 256
tokens, median of 2. Every run: [Benchmarks](docs/BENCHMARKS.md).</sub>

**16 GB of RAM, no GPU.** The same PC with the model streamed from a Samsung 970 EVO Plus (direct I/O, no file cache)
and only the RAM its plan takes; *short* is a 2K-token prompt at 4K context, the other columns a context filled with
text; sizes in GiB. Measured with v7.0–v7.2 in Fast mode, which is off since v9.3.0; Exact numbers for this table are
being measured.

| Model | RAM used | Short | 32K | 128K |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B (57B), `Q3_K` 26 GiB | 10.9–15.1 GiB | 12.5 | 14.0 | 12.2 |
| MiniCPM5-15B-A2.5B, `Q4_K` 8.0 GiB | 5.9–6.0 GiB | 21.7 | 19.0 | 15.3 |
| mneme-1 Preview, `Q4_K` 8.0 GiB | 5.9–6.0 GiB | 20.5 | 18.3 | 14.7 |

## How it works

| | Safe, any PC | OVERLOAD with the expert cache, a GPU of 8 GB or more |
|---|---|---|
| **GPU** | optional: dense weights and prompts, up to 2.5 GB | dense weights, KV cache and the hottest experts of every layer |
| **RAM** | dense weights and a fixed pool of hot experts | every expert, pinned, so the GPU reads a miss over PCIe |
| **NVMe** | the other experts, read when a token needs them | not read while it generates |

**Exact** runs every expert the model picks, and a cache hit and a miss run the same kernel, so the answer does not
depend on what the expert cache holds. Every model runs in Exact; Fast, which skipped each token's weakest experts (under
1% perplexity), is off since v9.3.0. From 16K of context the Safe plans keep the KV cache in
[mnemo-kv](https://github.com/TheRofli/mnemo-kv): a capped set of KV pages per layer in RAM, the rest on NVMe, and
attention over the pages that matter most, so a long context there is close to the model's own attention but not
identical. In OVERLOAD the KV cache stays in VRAM and attention runs as the model defines it; Qwen4 and NemoChonk, for
example, choose which parts of the context to read themselves.

**Models without experts** run in VRAM, or as many of their layers as fit. A small draft model next to the file is found and used; the model
checks every token it drafts, so the answer stays the same. More in [How it works](docs/HOW_IT_WORKS.md).

## Use it

One installer: curated models to download from the **Hub** and any GGUF model from Hugging Face through its search,
with a forecast of each quant's speed on this PC before you download it, a chat, a benchmark that reports the median of
three runs and keeps your last runs, a machine passport with live graphs that measures your RAM and drives, a planner
that fits each model to this PC, and a tuning that tries a few launch plans here and keeps the fastest. **Ctrl+K** reaches everything.

An OpenAI-compatible API runs on **`http://127.0.0.1:11435/v1`** for Continue, Cline, Roo Code, OpenCode, Open WebUI and
Cursor.

## Download

| File | Size | |
|---|---:|---|
| [`mnemonic-setup-v9.8.1.exe`](https://github.com/TheRofli/mnemonic/releases/latest) | 146 MB | Installer for Windows 10 and 11, x64 |
| [`mnemonic-win64-v9.8.1.zip`](https://github.com/TheRofli/mnemonic/releases/latest) | 98 MB | Portable, nothing to install |

[SHA-256 checksums](https://github.com/TheRofli/mnemonic/releases/latest) · [Build from source](engine/README.md) · [mnemo-kv](https://github.com/TheRofli/mnemo-kv), its long-context KV cache

<br>

<sub>Gleb Mezin · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md) · [Contribute](CONTRIBUTING.md) · [mneme-1 on Hugging Face](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF)</sub>
