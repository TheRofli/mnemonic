<p align="center">
  <img src="assets/mnemonic-banner.png" alt="mnemonic, local MoE inference: a 57B MoE at 62 tok/s on a 12 GB GPU" width="100%" />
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

**mnemonic** runs mixture-of-experts models that are bigger than your RAM on an ordinary Windows PC. It keeps the
experts a chat actually uses in VRAM or RAM, reads the rest straight from the model file on your NVMe drive, and gives
the same answer as the plain model. Any Vulkan GPU helps; none is required. Free, local and open source.

| Download | Size | |
|---|---:|---|
| [`mnemonic-setup-v9.4.3.exe`](https://github.com/TheRofli/mnemonic/releases/latest) | 143 MB | Installer for Windows 10 and 11, x64 |
| [`mnemonic-win64-v9.4.3.zip`](https://github.com/TheRofli/mnemonic/releases/latest) | 95 MB | Portable, nothing to install |

[SHA-256 checksums](https://github.com/TheRofli/mnemonic/releases/latest) · [Build from source](engine/README.md) · [mnemo-kv](https://github.com/TheRofli/mnemo-kv), its long-context KV cache

## Benchmarks

**A gaming PC.** RTX 4070 SUPER 12 GB, Ryzen 7 5800XT, 80 GB DDR4-3200. OVERLOAD as the app plans it, exact output,
16K context, tokens per second.

| Model | File | Generation | Prompt |
|---|---|---:|---:|
| LFM2-8B-A1B | `Q4_K_M` 5.0 GB | **266** | 13,639 |
| mneme-1 Preview (15B-A2.5B) | `Q4_K` 8.6 GB | **171.1** | 6,924 |
| gpt-oss-20b | `MXFP4` 12.1 GB | **97.7** | 2,266 |
| Qwen3-30B-A3B-Instruct-2507 | `UD-Q4_K_XL` 17.7 GB | **78.5** | 1,855 |
| GLM-4.7-Flash | `UD-Q4_K_XL` 17.5 GB | **58.4** | 1,347 |
| granite-4.0-h-small | `UD-Q4_K_XL` 18.8 GB | **22.7** | 1,206 |
| Qwen4-35B-A3B (57B) | `Q3_K` 28.0 GB | **93.2** | 1,346 |
|  | `UD-Q3_K_XL` 30.9 GB | **74.1** | 1,383 |
|  | `UD-Q4_K_XL` 36.2 GB | **64.9** | 1,213 |
|  | `UD-Q4_K_XL`, 128K filled to 123K | **49.2** | 846 |
| NemoChonk-Nano-95B-A7B Preview | `UD-Q4_K_XL` 53.4 GB | **24.4** | 569 |

<sub>v9.4.3. *Generation*: median of 16 chat replies of 256 tokens (8 different prompts, two rounds; three for the Qwen4
UD files). *Prompt*: a 6K-token document read from scratch, median of 4. The 128K row: one 123K-token prompt and 256
tokens, median of 3, on the same engine and plan with v9.4.2. Every run: [Benchmarks](docs/BENCHMARKS.md).</sub>

**16 GB of RAM, no GPU.** The same PC with the model streamed from a Samsung 970 EVO Plus (direct I/O, no file cache)
and only the RAM its plan takes; *short* is a 2K-token prompt at 4K context, the other columns a context filled with
text; sizes in GiB. Measured with v7.0–v7.2 in Fast mode, which is off since v9.3.0; Exact numbers for this table are
being measured.

| Model | RAM used | Short | 32K | 128K |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B (57B), `Q3_K` 26 GiB | 10.9–15.1 GiB | 12.5 | 14.0 | 12.2 |
| MiniCPM5-15B-A2.5B, `Q4_K` 8.0 GiB | 5.9–6.0 GiB | 21.7 | 19.0 | 15.3 |
| mneme-1 Preview, `Q4_K` 8.0 GiB | 5.9–6.0 GiB | 20.5 | 18.3 | 14.7 |

## How it compares

<p align="center">
  <img src="assets/charts/qwen4-engines.svg" alt="Qwen4-35B-A3B on one RTX 4070 SUPER. Generation: mnemonic 74.1 (UD-Q3_K_XL) and 64.9 tok/s (UD-Q4_K_XL), llama.cpp CUDA 95.3 and 81.7, llama.cpp Vulkan 35.8, Strata with its Compact pack 61.3. A 6K-token prompt: mnemonic 1,383 and 1,213 tok/s, llama.cpp CUDA 1,850 and 1,493, llama.cpp Vulkan 688, Strata 2,450" width="100%" />
</p>

The same PC, the same model and the same client for every engine: 8 chat replies of 256 tokens and a 6K-token
document, timed over each engine's OpenAI API. Each engine runs as it sets itself up: mnemonic v9.4.3 with its app's
plan, llama.cpp b13559 with `--moe-cache-fit` and MTP drafts of 2, Strata 0.2.36 with the pack and settings its app
installed for this card, without its image encoder.

- **On Vulkan** mnemonic generates 1.8 times as fast as llama.cpp and reads prompts 1.8 times as fast. Vulkan is the
  one backend that runs on NVIDIA, AMD and Intel cards alike, and mnemonic ships one build for all of them.
- **Strata** reads prompts about twice as fast. mnemonic generates 6% faster from a larger file (24.7 GB of weights
  against Strata's 15.3 GB pack) and 21% faster from UD-Q3_K_XL.
- **llama.cpp's CUDA build** with its own expert cache is faster on this NVIDIA card: by 26% on UD-Q4_K_XL and 29% on
  UD-Q3_K_XL.

| | mnemonic | [Strata](https://github.com/Niko1221/Strata) | [Basalt](https://github.com/jesdga95/basalt) | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
|---|---|---|---|---|
| GPUs | any Vulkan GPU, one build | NVIDIA, AMD, Intel Arc, Apple; a build per backend | NVIDIA Blackwell only | all; a build per backend |
| No GPU | yes, from 16 GB of RAM | not in its docs | no | yes |
| Models | any GGUF from Hugging Face | its listed families, mostly as its own packs | its listed models, as its own `.basalt` packs | any GGUF |
| Bigger than RAM | experts read from NVMe, direct I/O | a mapped mode through the OS file cache | not in its docs | mmap through the OS file cache |
| Fits itself to the PC | a planner per model and PC | setup picks a pack and options | a config file | `--fit`, `--moe-cache-fit` |
| A cache hit and a miss give the same result | yes | not always: by default the CPU takes a share of the work, which its docs say can change an answer slightly | not in its docs | yes, with no CPU share (the default) |
| App | Windows installer: chat, model hub, benchmark | desktop app | server with a web UI | server with a web UI |

<sub>Measured on 21 December 2026; the other projects as their own READMEs and docs describe them in December 2026.
Every run and setting: [Benchmarks](docs/BENCHMARKS.md#how-it-compares).</sub>

## How it works

| | Safe, any PC | OVERLOAD with the expert cache, a GPU of 8 GB or more |
|---|---|---|
| **GPU** | optional: dense weights and prompts, up to 2.5 GB | dense weights, KV cache and the hottest experts of every layer |
| **RAM** | dense weights and a fixed pool of hot experts | every expert, pinned, so the GPU reads a miss over PCIe |
| **NVMe** | the other experts, read when a token needs them | not read while it generates |

**Exact** is bit-exact: a cache hit and a miss run the same kernel, so the answer does not depend on what the cache
holds. Since v9.3.0 every model runs in Exact; Fast, which skipped each token's weakest experts (under 1% perplexity), is off
in this version. From 16K of context the Safe plans keep the KV cache in
[mnemo-kv](https://github.com/TheRofli/mnemo-kv): a capped set of KV pages per layer in RAM and the rest on NVMe. In
OVERLOAD the KV cache stays in VRAM. More in [How it works](docs/HOW_IT_WORKS.md).

## Use it

One installer: curated models to download from the **Hub** and any GGUF model from Hugging Face through its search,
with how each quant runs here in Safe and in OVERLOAD, a chat, a benchmark that reports the median of three runs and
keeps your last runs, a machine passport with live graphs that measures your RAM and drives, and a planner that fits
each model to this PC. **Ctrl+K** reaches everything.

An OpenAI-compatible API runs on **`http://127.0.0.1:11435/v1`** for Continue, Cline, Roo Code, OpenCode, Open WebUI and
Cursor.

<br>

<sub>Gleb Mezin · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md) · [Contribute](CONTRIBUTING.md) · [mneme-1 on Hugging Face](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF)</sub>
