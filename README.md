<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic v6.5 — Pure-CPU MoE Inference from NVMe SSD Without a GPU" width="100%" />
</p>

<h3 align="center">Run big MoE AI models on a regular 16 GB RAM Windows PC — without a GPU.</h3>
<p align="center">Pure CPU + NVMe SSD · No graphics card required · 4K–256K context · Zero UI freezes.</p>

<p align="center">
  <a href="#how-it-works">How it works</a> · <a href="#modes">Modes</a> · <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> · <a href="#benchmarks">Benchmarks</a> · <a href="UPDATES.md">Updates</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/DOWNLOAD-v6.8.7-2EE6C5?style=for-the-badge&labelColor=111015" alt="Download v6.8.7" /></a>
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(PURE%20CPU)-FFB800?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, 100% local, and no GPU required** (optional GPU Assist uses a small slice of any Vulkan GPU). Streams cold MoE experts straight from NVMe SSD via Windows Direct I/O (bypassing OS `mmap` freezes), pre-pins hot experts from `.prof` profiles on Turn 1, fuses multi-token `Q4_K`/`Q3_K` AVX2 dot products (`kq256`, bit-exact), keeps Windows smooth with `EcoQoS`, and scales to `4K–256K` context via [`mneme-kv`](https://github.com/TheRofli/mneme-kv) with Walsh-Hadamard `K8V4` (`-7.5%..-11.7%` KLD).

## How it works

A MoE model uses only a few of its experts for each token. `mnemonic` keeps what every token needs in RAM, keeps the
experts it uses most in a fixed RAM pool, and reads the rest straight from the unmodified GGUF file on NVMe (with enough RAM, Full-RAM
mode keeps the whole model in RAM). GPU Assist is optional and never takes more than 2 GB of VRAM (2.5 GB for Qwen4's `MAX`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mnemonic-where-it-lives-dark.svg">
  <img src="assets/diagrams/mnemonic-where-it-lives-light.svg" alt="Where mnemonic keeps the model: optional GPU Assist up to 2 GB; dense weights, expert pool, KV cache and CPU threads in RAM; the GGUF file, cold KV pages and the prompt cache on NVMe" width="100%">
</picture>

For every token, each layer attends over the KV pages that matter, the router picks experts, the mode decides which of
them run, and the CPU computes them from the RAM pool; a miss reads that one expert from NVMe.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mnemonic-one-token-dark.svg">
  <img src="assets/diagrams/mnemonic-one-token-light.svg" alt="One layer of one token: hidden state, attention with mneme-kv, router, mode; then the expert pool in RAM, CPU compute, weighted sum and the next layer; misses are read from the GGUF file on NVMe" width="100%">
</picture>

What changed in each version: [Updates](UPDATES.md). More detail: [How it works](docs/HOW_IT_WORKS.md).

## Modes

All three modes run on the **exact same `Q4` model file** — switch anytime without re-downloading. Every speed below is shown as **`Lossless / Balanced / Turbo`**.

| Mode | Quality | Speed | Best for |
| --- | --- | --- | --- |
| **Lossless** | `0%` weight loss *(exact routing + Zero-Sparsity KV in RAM `≤32K`)* | Baseline | Coding, multi-hop analysis |
| **Balanced** | `~1%` PPL loss *(Dynamic Tail-Skip + `mneme-kv v4.1` Balanced)* | Fast | Daily chat & long documents |
| **Turbo** | `≤3%` PPL loss *(Cache-Aware Cold Tail-Skip + `mneme-kv v4.1` Turbo)* | Fastest | Max speed on 16 GB RAM PCs |

## GPU Assist

Optional. With a discrete Vulkan GPU (any vendor), `mnemonic` borrows a slice of VRAM: one of four presets in CFG, never
more than 2 GB (2.5 GB for Qwen4's `MAX`). Experts always stay in RAM and on NVMe. The rest of the card stays free for
the desktop, 3D work or a game.

| Preset | VRAM | What the GPU does |
| --- | ---: | --- |
| **LITE** | ≤ 0.4 GB | Reads prompts faster; generation stays on the CPU |
| **PROMPT** | ≤ 0.75 GB | Reads prompts several times faster |
| **GENERATE** | ≤ 1.5 GB | Holds the dense weights (all of them, or those of the last layers): faster generation |
| **MAX** | ≤ 2 GB *(Qwen4: 2.5 GB)* | The same with more room: more layers, bigger prompt batches, more of the KV cache |

At long contexts the KV cache stays with `mneme-kv` in RAM and on NVMe. Only the last layers keep theirs in VRAM, as far
as the preset allows, so VRAM does not grow with the context. Qwen4 drafts tokens with the MTP block inside its own
model file (speculative decoding, no extra download), on the CPU or on the GPU with its layers. Generation in tok/s and
VRAM taken, measured on an RTX 4070 SUPER + Ryzen 7 5800XT, DDR4-3200, Balanced, `mneme-kv` 20% RAM / 80% NVMe,
2.4K-token prompts:

| Model | Context | CPU only | GENERATE | MAX |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B | 8K | 23.7 | **39.5** *(1.4 GB)* | **39.5** *(1.6 GB)* |
| MiniCPM5-15B-A2.5B | 32K | 23.6 | **34.1** *(1.3 GB)* | **39.7** *(1.7 GB)* |
| MiniCPM5-15B-A2.5B | 128K | 23.3 | **29.8** *(1.0 GB)* | **32.1** *(1.6 GB)* |
| Qwen4-35B-A3B | 8K | 13.4 | **16.2** *(1.3 GB)* | **27.7** *(2.2 GB)* |
| Qwen4-35B-A3B | 32K | — | **16.5** *(1.3 GB)* | **24.7** *(2.2 GB)* |
| Qwen4-35B-A3B | 128K | 14.7 | **16.4** *(1.3 GB)* | **24.9** *(2.2 GB)* |

<sub>How the layers and the KV cache are placed: [How it works](docs/HOW_IT_WORKS.md#3-gpu-assist-optional-a-slice-of-vram).
Prompt speeds, LITE / PROMPT and every run: [Benchmarks](docs/BENCHMARKS.md#10-gpu-assist-v688-qwen4s-own-mtp-25-gb-max-for-qwen4-three-tier-kv).</sub>

## Models

<details open>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU `-t 3`, `0` UI drops · `Lossless / Balanced / Turbo`)**

| Engine & RAM | Short | 4K | 32K | 128K |
| --- | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` | 8.4 tok/s | 8.4 tok/s | 2.7 tok/s | <0.8 tok/s |
| **`mnemonic` · 5.6–6.2 GiB** *(SSD, `.prof`)* | 16.2 / 17.0 / **18.2 tok/s** | **14.7 tok/s** | 7.8 / 10.8 / **11.8 tok/s** | — / 10.1 / **11.8 tok/s** |
| **`mnemonic` · 8.0 GiB** *(Full-RAM)* | 20.1 / 22.2 / **25.7 tok/s** | 15.3 / — / **19.4 tok/s** | 14.3 / — / **17.8 tok/s** | — |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short | 4K | 32K | 128K |
| --- | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` | ~12 tok/s | ~15 tok/s | ~5 tok/s | ~1.4 tok/s |
| **`mnemonic` · 5.6–6.2 GiB** *(SSD)* | ~21 / ~30 / **~33 tok/s** | ~26 tok/s | ~14 / ~19 / **~21 tok/s** | — / ~18 / **~21 tok/s** |
| **`mnemonic` · 8.0 GiB** *(Full-RAM)* | ~35 / ~39 / **~45 tok/s** | ~27 / — / **~34 tok/s** | ~25 / — / **~31 tok/s** | — |

<sub>`128K` stays nearly as fast as `32K` (`11.75` vs `11.78 tok/s`) because `mneme-kv v4.1` caps active KV attention to a constant O(1) page budget instead of scanning all tokens linearly. [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)</sub>

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU `-t 4`, `0` UI drops · `Lossless / Balanced / Turbo`)**

| Engine & RAM | Short | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` *(8.5 GiB)* | 4.6 tok/s | — | 5.0 tok/s | 6.0 tok/s |
| **`mnemonic` · 7.8–9.3 GiB** *(SSD, Q4 / **Q3_K**)* | 8.1 / 9.0 / **10.0** *(**10.1** Q3 Lossless)* | 8.1 / 8.5 / **9.0 tok/s** | **9.1 tok/s** | **8.0–8.4 tok/s** *(100% RULER)* |
| **`mnemonic` · 24.5 GiB** *(Full-RAM)* | 12.5 / 13.1 / **13.3 tok/s** | — | — | — |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` *(8.5 GiB)* | ~7 tok/s | — | ~8 tok/s | ~10 tok/s |
| **`mnemonic` · 7.8–9.3 GiB** *(SSD)* | ~14 / ~16 / **~18 tok/s** | ~14 / ~15 / **~16 tok/s** | ~16 tok/s | **~15–18 tok/s** |
| **`mnemonic` · 24.5 GiB** *(Full-RAM)* | ~22 / ~23 / **~24 tok/s** | — | — | — |

<sub>[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)</sub>

</details>

<details>
<summary><img src="assets/models/recursivesi.png" width="22" alt="" align="middle"> &nbsp;<b>Flint v1.1 (40B-A2.5B · 256K Native)</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU `-t 4`, `0` UI drops · `Lossless / Balanced / Turbo`)**

| Engine & RAM | Short | 32K | 256K KV RAM |
| --- | ---: | ---: | ---: |
| Stock `llama.cpp` *(Full-RAM, 22 GiB)* | 11.6 tok/s | ~5 tok/s | 7.17 GiB |
| **`mnemonic` · 8.5–9.3 GiB** *(SSD)* | 8.6 / 8.9 / **9.4 tok/s** | **8.8 tok/s** | **0.32 GiB** *(22× smaller)* |
| **`mnemonic` · 22.1 GiB** *(Full-RAM)* | 12.8 / **13.4** / 13.3 tok/s | — | — |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short | 32K |
| --- | ---: | ---: |
| **`mnemonic` · 8.5–9.3 GiB** *(SSD)* | ~15 / ~16 / **~17 tok/s** | ~15 tok/s |
| **`mnemonic` · 22.1 GiB** *(Full-RAM)* | ~22 / **~24 tok/s** | ~21 tok/s |

<sub>[ggml-org/Flint-v1.1-GGUF](https://huggingface.co/ggml-org/Flint-v1.1-GGUF) · Apache 2.0</sub>

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="assets/models/liquid-light.svg"><img src="assets/models/liquid-dark.svg" width="22" alt="" align="middle"></picture> &nbsp;<b>LFM2.5-24B-A2B</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU, `100%` Lossless, `0` UI drops)**

| Engine & RAM | Short | 32K |
| --- | ---: | ---: |
| Stock `llama.cpp` *(16 GB RAM PC)* | 3.8 tok/s | — |
| **`mnemonic` · 6.9 GiB** *(SSD)* | **11.5–11.9 tok/s** | **9.2 tok/s** |
| **`mnemonic` · 13.1 GiB** *(Full-RAM)* | **18.2–21.6 tok/s** | — |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short | 32K |
| --- | ---: | ---: |
| Stock `llama.cpp` *(16 GB RAM PC)* | ~6 tok/s | — |
| **`mnemonic` · 6.9 GiB** *(SSD)* | **~21 tok/s** | **~16 tok/s** |
| **`mnemonic` · 13.1 GiB** *(Full-RAM)* | **~32–38 tok/s** | — |

<sub>[LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF)</sub>

</details>

More models (`80B`, hybrid GPU): [Models Guide](docs/MODELS.md).

## Install

### Desktop App

**[Download mnemonic v6.8.7 for Windows →](https://github.com/TheRofli/mnemonic/releases/latest)**

1-click installer — no GPU, no Python, no Visual Studio. Ships with 4 curated MoE models, `4K–256K` context picker, `Lossless / Balanced / Turbo` switch, built-in chat, and Windows `EcoQoS` zero-lag mode.

<sub>Files: `mnemonic-setup-v6.8.7.exe` · `mnemonic-win64-v6.8.7.zip` · `SHA256SUMS.txt`</sub>

### Terminal CLI

<details>
<summary><b>CLI commands</b></summary>

```powershell
.\mnemo.cmd inspect model.gguf --ram 5.5G
.\mnemo.cmd run     model.gguf --ram 5.5G --mode turbo
.\mnemo.cmd serve   model.gguf --ram 8G   --mode turbo --port 11435
.\mnemo.cmd bench   model.gguf --ram 5.5G --out bench.json
```

</details>

[Build from source](engine/README.md) · [How it works](docs/HOW_IT_WORKS.md)

## Benchmarks

<p align="center">
  <img src="assets/benchmark-comparison.svg" alt="mnemonic vs Stock llama.cpp and Swap-MoE Benchmarks" width="100%" />
</p>

[Full benchmarks, KLD audits, McNemar stats & raw JSON logs →](docs/BENCHMARKS.md)

## Tools

OpenAI-compatible API on **`http://127.0.0.1:11435/v1`** — works with **Continue · Cline · Roo Code · OpenCode · Open WebUI · Cursor**.

## Docs

[Updates](UPDATES.md) · [Benchmarks](docs/BENCHMARKS.md) · [Models](docs/MODELS.md) · [How It Works](docs/HOW_IT_WORKS.md) · [Engine Source](engine/README.md) · [`mneme-kv`](https://github.com/TheRofli/mneme-kv) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md)
