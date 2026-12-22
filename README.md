<p align="center">
  <img src="assets/mnemonic-banner.png" alt="mnemonic, local MoE inference: a 57B MoE at 64.9 tok/s on Vulkan (12 GB GPU, NVIDIA, AMD, Intel or CPU-only, exact GGUF)" width="100%" />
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
  <img src="assets/charts/qwen4-engines.svg" alt="Qwen4-35B-A3B UD-Q4_K_XL on one RTX 4070 SUPER. Generation: mnemonic on Vulkan 64.9 tok/s, llama.cpp on Vulkan 35.8, llama.cpp on CUDA 81.7, Strata with its Compact pack 61.3. A 6K-token prompt: 1,213, 688, 1,493 and 2,450 tok/s" width="100%" />
</p>

One PC, one 57B model, one test for every engine: 8 chat replies and a 6K-token document. Each engine sets itself up.

- On Vulkan — one build for NVIDIA, AMD and Intel — mnemonic is **1.8× faster** than llama.cpp (64.9 vs 35.8 tok/s).
- Generation is **6% faster than Strata** on CUDA (64.9 vs 61.3 tok/s) using plain GGUF files; Strata reads prompts
  twice as fast.
- llama.cpp's CUDA build is 26% faster on NVIDIA, but runs on NVIDIA only.

| | mnemonic | [Strata](https://github.com/Niko1221/Strata) | [Basalt](https://github.com/jesdga95/basalt) | [llama.cpp](https://github.com/ggml-org/llama.cpp) |
|---|---|---|---|---|
| GPUs | any Vulkan GPU, one build (NVIDIA, AMD, Intel) | NVIDIA, AMD, Intel Arc, Apple; a build per backend | NVIDIA Blackwell only | all; a build per backend |
| No GPU | yes, from 16 GB of RAM | not in its docs | no | yes |
| Models | any GGUF from Hugging Face | its listed families, mostly as its own packs | its listed models, as its own `.basalt` packs | any GGUF |
| Bigger than RAM | experts read from NVMe, direct I/O | a mapped mode through the OS file cache | not in its docs | mmap through the OS file cache |
| Fits itself to the PC | a planner per model and PC | setup picks a pack and options | a config file | `--fit`, `--moe-cache-fit` |
| A cache hit and a miss give the same result | yes | not always: by default the CPU takes a share of the work, which its docs say can change an answer slightly | not in its docs | yes, with no CPU share (the default) |
| App | desktop app | desktop app | server with a web UI | server with a web UI |

<sub>Measured on 21 December 2026 on Vulkan (RTX 4070 SUPER 12 GB); the other projects as their own READMEs and docs
describe them in December 2026. Every run and setting: [Benchmarks](docs/BENCHMARKS.md#how-it-compares).</sub>

## Benchmarks

**A gaming PC (Vulkan).** RTX 4070 SUPER 12 GB, Ryzen 7 5800XT, 80 GB DDR4-3200; same Vulkan build for NVIDIA, AMD and
Intel. OVERLOAD as the app plans it, exact output, 16K context, tokens per second.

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
example, choose which parts of the context to read themselves. More in [How it works](docs/HOW_IT_WORKS.md).

## Use it

One installer: curated models to download from the **Hub** and any GGUF model from Hugging Face through its search,
with how each quant runs here in Safe and in OVERLOAD, a chat, a benchmark that reports the median of three runs and
keeps your last runs, a machine passport with live graphs that measures your RAM and drives, and a planner that fits
each model to this PC. **Ctrl+K** reaches everything.

An OpenAI-compatible API runs on **`http://127.0.0.1:11435/v1`** for Continue, Cline, Roo Code, OpenCode, Open WebUI and
Cursor.

## Download

| File | Size | |
|---|---:|---|
| [`mnemonic-setup-v9.4.5.exe`](https://github.com/TheRofli/mnemonic/releases/latest) | 143 MB | Installer for Windows 10 and 11, x64 |
| [`mnemonic-win64-v9.4.5.zip`](https://github.com/TheRofli/mnemonic/releases/latest) | 95 MB | Portable, nothing to install |

[SHA-256 checksums](https://github.com/TheRofli/mnemonic/releases/latest) · [Build from source](engine/README.md) · [mnemo-kv](https://github.com/TheRofli/mnemo-kv), its long-context KV cache

<br>

<sub>Gleb Mezin · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md) · [Contribute](CONTRIBUTING.md) · [mneme-1 on Hugging Face](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF)</sub>
