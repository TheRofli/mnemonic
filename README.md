<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic v6.1 — Pure-CPU MoE Inference from NVMe SSD" width="100%" />
</p>

<h3 align="center">Run big MoE AI models on a regular 16 GB Windows PC.</h3>
<p align="center">Pure CPU + NVMe SSD · No GPU needed · Zero UI freezes.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> · <a href="#benchmarks">Benchmarks</a> · <a href="#tools">Tools</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/DOWNLOAD-v6.1.1-2EE6C5?style=for-the-badge&labelColor=111015" alt="Download v6.1.1" /></a>
  <img src="https://img.shields.io/badge/16K--32K%20RULER-100%25%20(18%2F18)-FFB800?style=for-the-badge&labelColor=111015" alt="100% RULER" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, and 100% local.** Bypasses the Windows `mmap` wall with Direct I/O IOCP, Cache-Aware Q4 Turbo, and integrated [`mneme-kv v2.1`](https://github.com/TheRofli/mneme-kv) (`4K–256K` context).

## Models

`Lossless`, `Balanced`, and `Turbo` run on the same `Q4` model file. Long-context (`4K–32K`) uses integrated `mneme-kv v2.1`.

<details>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b></summary>

<br>

**DDR4-3200 (Measured)**

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` *(mmap)* | 8.4 *(SSD, 338ms freeze)* · 20.1 *(RAM)* | 11.9 tok/s | 5.7 tok/s | 3.1 tok/s |
| **`mnemonic` · 5.5 GiB** *(SSD)* | 11.6 / 17.0 / **18.2 tok/s** | **14.1 tok/s** | **8.7 tok/s** | **7.5 tok/s** |
| **`mnemonic` · 8.0 GiB** *(Full-RAM)* | 20.1 / 22.2 / **25.7 tok/s** | **16.9 tok/s** | **12.2–16.1 tok/s** | **9.5–11.9 tok/s** |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` *(mmap)* | ~11–13 *(SSD)* · ~35 *(RAM)* | ~21 tok/s | ~10 tok/s | ~5.5 tok/s |
| **`mnemonic` · 5.5 GiB** *(SSD)* | ~21 / ~30 / **~32–36 tok/s** | ~24–26 tok/s | ~15–16 tok/s | ~12–14 tok/s |
| **`mnemonic` · 8.0 GiB** *(Full-RAM)* | ~35 / ~39 / **~45–46 tok/s** | ~29–31 tok/s | ~21–28 tok/s | ~16–20 tok/s |

[openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b></summary>

<br>

**DDR4-3200 (Measured)**

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| `Swap-MoE` *(8.5 GiB lim.)* | 2.7–4.4 tok/s *(161K faults/s)* | — | — | — |
| Stock `llama.cpp` *(mmap, 8.5 GiB)* | 4.6 tok/s *(8.7G Standby)* | — | 5.0 tok/s | 6.0 tok/s |
| **`mnemonic` · 7.8 GiB** *(Q4)* | 8.0 / 9.0 / **9.5–10.0 tok/s** | **9.0 tok/s** | **7.1–8.0 tok/s** | **7.7 tok/s** |
| **`mnemonic` · 7.8 GiB** *(Q3_K)* | 9.8–10.4 / **10.5–11.0 tok/s** | — | — | — |
| **`mnemonic` · 24.5 GiB** *(Full-RAM)* | 12.5 / **13.1–13.3 tok/s** | — | — | — |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| `Swap-MoE` *(8.5 GiB lim.)* | ~4–6 tok/s | — | — | — |
| Stock `llama.cpp` *(mmap, 8.5 GiB)* | ~6–7 tok/s | — | ~8–9 tok/s | ~9–10 tok/s |
| **`mnemonic` · 7.8 GiB** *(Q4)* | ~14 / ~16 / **~17–19 tok/s** | ~15–16 tok/s | ~12–14 tok/s | ~13–14 tok/s |
| **`mnemonic` · 7.8 GiB** *(Q3_K)* | ~17–18 / **~19–21 tok/s** | — | — | — |
| **`mnemonic` · 24.5 GiB** *(Full-RAM)* | ~22 / **~23–25 tok/s** | — | — | — |

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="assets/models/liquid-light.svg"><img src="assets/models/liquid-dark.svg" width="22" alt="" align="middle"></picture> &nbsp;<b>LFM2.5-24B-A2B</b></summary>

<br>

**DDR4-3200 (Measured · 100% Lossless)**

| Engine & RAM | Speed |
| --- | ---: |
| Stock `llama.cpp` *(mmap, 16 GB PC)* | 3.8 tok/s *(25.3s TTFT)* |
| **`mnemonic` · 6.9 GiB** *(SSD)* | **11.9 tok/s** *(3.2× TTFT)* |
| **`mnemonic` · 8.9 GiB** *(SSD)* | **14.7 tok/s** |
| **`mnemonic` · 14.0 GiB** *(Full-RAM)* | **21.6 tok/s** |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Speed |
| --- | ---: |
| Stock `llama.cpp` *(mmap, 16 GB PC)* | ~5–6 tok/s |
| **`mnemonic` · 6.9 GiB** *(SSD)* | ~19–22 tok/s |
| **`mnemonic` · 8.9 GiB** *(SSD)* | ~24–27 tok/s |
| **`mnemonic` · 14.0 GiB** *(Full-RAM)* | ~37–40 tok/s |

[LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF)

</details>

More models (`80B`, hybrid GPU): [Models Guide](docs/MODELS.md).

## Install

### Desktop App

**[Download mnemonic v6.1.1 for Windows →](https://github.com/TheRofli/mnemonic/releases/latest)**

1-click installer, zero Python, zero GPU. Includes first-run hardware scan, RAM slider, `Lossless / Balanced / Turbo` toggle, built-in chat, 1-click benchmark, and auto `mneme-kv v2.1`.

<sub>Files: `mnemonic-setup-v6.1.1.exe` · `mnemonic-win64-v6.1.1.zip` · `SHA256SUMS.txt`</sub>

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
  <img src="assets/benchmark-comparison.svg" alt="mnemonic v6.1 vs Stock llama.cpp and Swap-MoE Benchmarks" width="100%" />
</p>

[Full benchmarks & raw JSON logs →](docs/BENCHMARKS.md)

## Tools

OpenAI-compatible API on **`http://127.0.0.1:11435/v1`** — works with **Continue · Cline · Roo Code · OpenCode · Open WebUI · Cursor**.

## Docs

[Benchmarks](docs/BENCHMARKS.md) · [Models](docs/MODELS.md) · [How It Works](docs/HOW_IT_WORKS.md) · [Engine Source](engine/README.md) · [`mneme-kv`](https://github.com/TheRofli/mneme-kv) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md)
