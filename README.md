<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic v6.3 — Pure-CPU MoE Inference from NVMe SSD" width="100%" />
</p>

<h3 align="center">Run big MoE AI models on a regular 16 GB Windows PC.</h3>
<p align="center">Pure CPU + NVMe SSD · No GPU needed · 4K–256K constant-time KV · Zero UI freezes.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> · <a href="#benchmarks">Benchmarks</a> · <a href="#tools">Tools</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/DOWNLOAD-v6.3.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Download v6.3.0" /></a>
  <img src="https://img.shields.io/badge/128K%20KV-16.0%20tok%2Fs%20in%206.2G-FFB800?style=for-the-badge&labelColor=111015" alt="16.0 tok/s at 128K" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, and 100% local.** Bypasses the Windows `mmap` wall with Direct I/O IOCP, Cache-Aware Q4 Turbo (`≤3%` ΔPPL), Windows 11 Zero-Lag `EcoQoS` (cores `0–3` reserved for DWM/Chrome/Excel), and integrated [`mneme-kv v4.0`](https://github.com/TheRofli/mneme-kv) (`4K–256K` sub-linear KV cache with 2-level Hierarchical Quest).

## Models

`Lossless`, `Balanced`, and `Turbo` run on the same `Q4` model file. Long-context (`4K–256K`) uses integrated `mneme-kv v4.0` (`K8V4` + 2-level Hierarchical Quest + `HiSparse` 256-page RAM cap + `FreeKV` cosine `StepReuse=6`).

<details>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b></summary>

<br>

**DDR4-3200 (Measured · Zero-Lag `-t 3` EcoQoS, 5 of 8 physical cores free)**

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 4K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` *(mmap)* | 8.4 *(SSD, 338ms freeze)* · 20.1 *(RAM)* | 8.4 *(Q8)* · 11.9 *(F16)* | 3.1 tok/s | ~1.5 tok/s* | OOM / <0.8* |
| **`mnemonic v6.3` · 5.6–6.2 GiB** *(SSD)* | 11.6 / 17.0 / **18.2 tok/s** | **14.7 tok/s** | **14.7 tok/s** *(4.7×)* | **15.1 tok/s** *(3/3 NIAH/VT)* | **16.0 tok/s** *(2.78ms KV!)* |
| **`mnemonic v6.3` · 8.0 GiB** *(Full-RAM)* | 20.1 / 22.2 / **25.7 tok/s** | **15.3–19.4 tok/s** | **14.3–17.8 tok/s** *(5.7×)* | **~19–22 tok/s** | **~18–21 tok/s** |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 4K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` *(mmap)* | ~11–13 *(SSD)* · ~35 *(RAM)* | ~15–21 tok/s | ~5.5 tok/s | ~2.7 tok/s | ~1.4 tok/s |
| **`mnemonic v6.3` · 5.6–6.2 GiB** *(SSD)* | ~21 / ~30 / **~32–36 tok/s** | ~25–27 tok/s | ~24–27 tok/s | ~25–28 tok/s | **~26–29 tok/s** |
| **`mnemonic v6.3` · 8.0 GiB** *(Full-RAM)* | ~35 / ~39 / **~45–46 tok/s** | ~29–34 tok/s | ~25–31 tok/s | ~32–36 tok/s | **~30–35 tok/s** |

<sub>*128K live RULER (`MAX_PAGES=64` Turbo): `S-NIAH 1/1` + `CWE-top5 5/5` (100%); `64K` `S-NIAH/MK-NIAH/VT-4hop` 100%; `Balanced` uses `MAX_PAGES=96` for extra multi-hop headroom. Stock 64K/128K extrapolated from linear dense 32K=3.1 tok/s.</sub>  
[openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)

</details>

<details>
<summary><img src="assets/models/recursivesi.png" width="22" alt="" align="middle"> &nbsp;<b>Flint v1.1 (40B-A2.5B · 256K Native)</b></summary>

<br>

**DDR4-3200 (Measured · Zero-Lag `-t 4 -nr` + `AMAX_SKIP` + `Naive1L` + `ISWA attn_sinks`, `0` UI drops)**

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 32K *(100% NIAH/VT)* | 256K Ctx *(RAM)* |
| --- | ---: | ---: | ---: |
| Stock `llama.cpp` *(no `AMAX_SKIP`, Full-RAM)* | 11.6 tok/s *(22.1 GiB RAM)* | ~5–6 tok/s | `7.17 GiB` FP16 KV |
| **`mnemonic v6.3` · 6.5 GiB** *(SSD)* | 7.4 / — / **8.6 tok/s** | — | — |
| **`mnemonic v6.3` · 8.5–9.3 GiB** *(SSD)* | 8.6 / 8.9 / **9.4 tok/s** | **8.8 tok/s** *(1.32ms KV)* | **9.6 tok/s** *(0.32G KV!)* |
| **`mnemonic v6.3` · 22.1 GiB** *(Full-RAM)* | 12.8 / **13.4** / 13.3 tok/s | — | — |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short *(Lossless / Balanced / Turbo)* | 32K | 256K Ctx |
| --- | ---: | ---: | ---: |
| **`mnemonic v6.3` · 8.5–9.3 GiB** *(SSD)* | ~14 / ~15 / **~16–17 tok/s** | ~15 tok/s | ~16 tok/s |
| **`mnemonic v6.3` · 22.1 GiB** *(Full-RAM)* | ~22 / **~24 tok/s** | ~21 tok/s | ~20 tok/s |

[ggml-org/Flint-v1.1-GGUF](https://huggingface.co/ggml-org/Flint-v1.1-GGUF) · Apache 2.0

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b></summary>

<br>

**DDR4-3200 (Measured · Zero-Lag `-t 4` EcoQoS + `FR-Spec 65k` MTP + `v4.0 Native QSA`)**

| Engine & RAM | Short *(Lossless / Balanced / Turbo-3%)* | 4K | 16K | 32K *(100% NIAH)* |
| --- | ---: | ---: | ---: | ---: |
| `Swap-MoE` *(8.5 GiB lim.)* | 2.7–4.4 tok/s *(161K faults/s)* | — | — | — |
| Stock `llama.cpp` *(mmap, 8.5 GiB)* | 4.6 tok/s *(8.7G Standby)* | — | 5.0 tok/s | 6.0 tok/s |
| **`mnemonic v6.3` · 7.8–9.2 GiB** *(Q4)* | 7.9 / 9.0 / **10.0 tok/s** *(+2.85% PPL)* | **9.0 tok/s** | **9.1 tok/s** *(+82%)* | **8.9 tok/s** *(+49%, 1.71ms KV)* |
| **`mnemonic v6.3` · 7.8 GiB** *(Q3_K)* | 9.8–10.4 / **10.5–11.0 tok/s** | — | — | — |
| **`mnemonic v6.3` · 24.5 GiB** *(Full-RAM)* | 12.5 / **13.1–13.3 tok/s** | — | — | — |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Short *(Lossless / Balanced / Turbo-3%)* | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| `Swap-MoE` *(8.5 GiB lim.)* | ~4–6 tok/s | — | — | — |
| Stock `llama.cpp` *(mmap, 8.5 GiB)* | ~6–7 tok/s | — | ~8–9 tok/s | ~9–10 tok/s |
| **`mnemonic v6.3` · 7.8–9.2 GiB** *(Q4)* | ~14 / ~16 / **~18–19 tok/s** | ~15–16 tok/s | ~15–16 tok/s | **~15–16 tok/s** |
| **`mnemonic v6.3` · 24.5 GiB** *(Full-RAM)* | ~22 / **~23–25 tok/s** | — | — | — |

[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="assets/models/liquid-light.svg"><img src="assets/models/liquid-dark.svg" width="22" alt="" align="middle"></picture> &nbsp;<b>LFM2.5-24B-A2B</b></summary>

<br>

**DDR4-3200 (Measured · Auto-E5 C2 `-891 MiB`, `PPL -0.49%` + `DSpark-Q4`, `0` UI drops)**

| Engine & RAM | Speed *(Zero-Lag `-t 4` / `-t 5`)* |
| --- | ---: |
| Stock `llama.cpp` *(mmap, 16 GB PC)* | 3.8 tok/s *(25.3s TTFT)* |
| **`mnemonic v6.3` · 6.9 GiB** *(SSD, E5 C2)* | **11.5–11.9 tok/s** *(+21% vs orig · 3.2× TTFT)* |
| **`mnemonic v6.3` · 8.9 GiB** *(SSD)* | **14.7 tok/s** |
| **`mnemonic v6.3` · 13.1 GiB** *(Full-RAM, E5 C2)* | **18.2–21.6 tok/s** *(+11.7% vs orig)* |

**DDR5-5600+ *(Estimated — not yet tested)***

| Engine & RAM | Speed |
| --- | ---: |
| Stock `llama.cpp` *(mmap, 16 GB PC)* | ~5–6 tok/s |
| **`mnemonic v6.3` · 6.9 GiB** *(SSD)* | ~20–22 tok/s |
| **`mnemonic v6.3` · 8.9 GiB** *(SSD)* | ~24–27 tok/s |
| **`mnemonic v6.3` · 13.1 GiB** *(Full-RAM)* | ~32–40 tok/s |

[LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF)

</details>

More models (`80B`, hybrid GPU): [Models Guide](docs/MODELS.md).

## Install

### Desktop App

**[Download mnemonic v6.3.0 for Windows →](https://github.com/TheRofli/mnemonic/releases/latest)**

1-click installer, zero Python, zero GPU. Ships with **4 curated MoE models** (including **Flint v1.1 40B-A2.5B**), first-run hardware scan, direct `CTRL` Context Window (`4K–256K`) + recalibrated `0 → max` KV speed forecast, `Lossless / Balanced / Turbo` Q4 toggle, Windows 11 `EcoQoS` zero-lag policy, built-in chat, and auto `mneme-kv v4.0`.

<sub>Files: `mnemonic-setup-v6.3.0.exe` · `mnemonic-win64-v6.3.0.zip` · `SHA256SUMS.txt`</sub>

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
