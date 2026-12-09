<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic v6.5 — Pure-CPU MoE Inference from NVMe SSD Without a GPU" width="100%" />
</p>

<h3 align="center">Run big MoE AI models on a regular 16 GB RAM Windows PC — without a GPU.</h3>
<p align="center">Pure CPU + NVMe SSD · No graphics card required · 4K–256K context · Zero UI freezes.</p>

<p align="center">
  <a href="#modes">Modes</a> · <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> · <a href="#benchmarks">Benchmarks</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/DOWNLOAD-v6.7.1-2EE6C5?style=for-the-badge&labelColor=111015" alt="Download v6.7.1" /></a>
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(PURE%20CPU)-FFB800?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, 100% local, and no GPU required** (optional GPU Assist uses a small slice of any Vulkan GPU). Streams cold MoE experts straight from NVMe SSD via Windows Direct I/O (bypassing OS `mmap` freezes), pre-pins hot experts from `.prof` profiles on Turn 1, fuses multi-token `Q4_K`/`Q3_K` AVX2 dot products (`kq256`, bit-exact), keeps Windows smooth with `EcoQoS`, and scales to `4K–256K` context via [`mneme-kv`](https://github.com/TheRofli/mneme-kv) with Walsh-Hadamard `K8V4` (`-7.5%..-11.7%` KLD).

## New in v6.7 — GPU Assist (optional, off by default)

- **v6.7.1: faster prompts with `mneme-kv`.** `mneme-kv` v4.3 reads the prompt in tiles of 32 keys (attention stays
  exact). MiniCPM5 Balanced, 2K-token prompt: CPU 95 → 109 tok/s; GPU streaming 197 → 366 tok/s (ub 1024, ~420 MB).
  In the app (1.7K-token prompt, ub 512, ~330 MB): 280 → 470 tok/s with the GPU, 121 → 156 tok/s on the CPU. With
  `mneme-kv` the app now streams with ub up to 1024 when the VRAM budget allows.
- **Any Vulkan GPU, a VRAM budget you choose.** CFG → *GPU Assist*; the slider under RAM ALLOCATION sets how much VRAM it
  may use (from ~300 MB). No CUDA, no SDK: the GPU driver is enough. Integrated GPUs stay locked.
- **Prompts read through the GPU.** The model's weights are streamed through the budget batch by batch. The LM head now
  stays on the CPU and the reserve is sized for 80 output rows, so streaming needs far less VRAM (MiniCPM5 ub 512:
  613 → 318 MB; Qwen4: 1097 → 367 MB). Measured on an RTX 4070 SUPER, 2K-token prompt: MiniCPM5 112 → 1050 tok/s at
  ub 1024 (~420 MB), Qwen4 78 → 348 tok/s at ub 512 (~370 MB); with `mneme-kv` active the gain is smaller (×3.4 in
  v6.7.1, 109 → 366 tok/s), because its attention stays on the CPU.
- **Dense mode when the budget allows:** attention, router, shared expert and the KV cache on the GPU, routed experts on the
  CPU. MiniCPM5, 16K context, 3 GB budget (~1.8 GB used, ub 2048): prompt 2090–3150 tok/s, generation 23 tok/s; at depth
  8K / 16K generation 28.3 / 26.1 tok/s vs 16.9 / 13.7 on `mneme-kv` Balanced (CPU).
- **GPU IdleBoost:** while a fullscreen game runs or you work in another app, the engine frees its VRAM budget (MiniCPM5
  streaming: 318 → 111 MB) and reads prompts on the CPU; after 4 s idle, or while you chat in mnemonic, it uses the GPU again.
- **Less RAM on the CPU path too:** the same output cap shrinks the compute buffer (MiniCPM5 276 → 137 MiB, Qwen4 516 → 111 MiB).
- Weak GPUs (GTX 1050 Ti / 1650, 2–4 GB) are not measured yet: the app's speed estimate scales the RTX 4070 SUPER numbers
  by GPU class.

## New in v6.6

- **Agents resume instantly:** the engine keeps prompt states in RAM and writes long ones to NVMe (`--cache-disk`), so a
  harness's 7–16K-token system prompt is restored bit-exactly in ~0.1–0.3 s, also after a restart. Measured on a Ryzen 7
  5800XT: Codex CLI new session 105 s → **2.9 s**; MCP lookups on a 9.8K-token file 158 s → **~6 s**.
- **2× faster code edits:** draft-free n-gram speculation (`ngram-mod`) — agent-style file rewrites 2.28× (Full-RAM) /
  2.08× (SSD), identical output; ordinary answers unchanged.
- **Faster prompt processing:** batch threads use every hardware thread the engine may run on (`+23–26%` on the
  `mneme-kv` path at 8K depth); `ub 512` for `mneme-kv`.
- **IdleBoost** (CFG toggle, on by default): zero-lag mode keeps the desktop smooth while you work; after 4 s without
  input the engine gets all cores and full clocks (`+24%` prompt, `+5–11%` generation), and gives them back on your first keystroke.
- **Lossless = K8V8 KV** (`≈FP16` quality); the prompt cache is keyed by mode, so Turbo states never enter Lossless.
- MCP worker for Claude Code / Codex / OpenCode (`gateway/mnemo_mcp.py`) — see [`gateway/HARNESSES.md`](gateway/HARNESSES.md).

## Modes

All three modes run on the **exact same `Q4` model file** — switch anytime without re-downloading. Every speed below is shown as **`Lossless / Balanced / Turbo`**.

| Mode | Quality | Speed | Best for |
| --- | --- | --- | --- |
| **Lossless** | `0%` weight loss *(exact routing + Zero-Sparsity KV in RAM `≤32K`)* | Baseline | Coding, multi-hop analysis |
| **Balanced** | `~1%` PPL loss *(Dynamic Tail-Skip + `mneme-kv v4.1` Balanced)* | Fast | Daily chat & long documents |
| **Turbo** | `≤3%` PPL loss *(Cache-Aware Cold Tail-Skip + `mneme-kv v4.1` Turbo)* | Fastest | Max speed on 16 GB RAM PCs |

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

**[Download mnemonic v6.7.1 for Windows →](https://github.com/TheRofli/mnemonic/releases/latest)**

1-click installer — no GPU, no Python, no Visual Studio. Ships with 4 curated MoE models, `4K–256K` context picker, `Lossless / Balanced / Turbo` switch, built-in chat, and Windows `EcoQoS` zero-lag mode.

<sub>Files: `mnemonic-setup-v6.7.1.exe` · `mnemonic-win64-v6.7.1.zip` · `SHA256SUMS.txt`</sub>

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

[Benchmarks](docs/BENCHMARKS.md) · [Models](docs/MODELS.md) · [How It Works](docs/HOW_IT_WORKS.md) · [Engine Source](engine/README.md) · [`mneme-kv`](https://github.com/TheRofli/mneme-kv) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md)
