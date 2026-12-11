<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic — MoE inference from NVMe SSD on a regular Windows PC" width="100%" />
</p>

<h3 align="center">Run big MoE AI models on a regular 16 GB RAM Windows PC — without a GPU.</h3>
<p align="center">Pure CPU + NVMe SSD · No graphics card required · 4K–256K context · Zero UI freezes.</p>

<p align="center">
  <a href="#how-it-works">How it works</a> · <a href="#models">Models</a> · <a href="#modes">Modes</a> · <a href="#gpu-assist">GPU Assist</a> · <a href="#install"><b>Install</b></a> · <a href="UPDATES.md">Updates</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/DOWNLOAD-v6.9.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Download v6.9.0" /></a>
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(PURE%20CPU)-FFB800?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, 100% local, and no GPU required** (optional GPU Assist uses a small slice of any Vulkan GPU). Streams cold MoE experts straight from NVMe SSD via Windows Direct I/O (bypassing OS `mmap` freezes), pre-pins hot experts from `.prof` profiles on Turn 1, fuses multi-token `Q4_K`/`Q3_K` AVX2 dot products (`kq256`, bit-exact), keeps Windows smooth with `EcoQoS`, and scales to `4K–256K` context via [`mnemo-kv`](https://github.com/TheRofli/mnemo-kv).

## How it works

A MoE model uses only a few of its experts for each token. `mnemonic` keeps what every token needs in RAM, keeps the
experts it uses most in a fixed RAM pool, and reads the rest straight from the unmodified GGUF file on NVMe (with enough
RAM, Full-RAM mode keeps the whole model in RAM). GPU Assist is optional and never takes more than 2 GB of VRAM (2.5 GB
for Qwen4's `MAX`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mnemonic-where-it-lives-dark.svg">
  <img src="assets/diagrams/mnemonic-where-it-lives-light.svg" alt="Where mnemonic keeps the model: optional GPU Assist; dense weights, expert pool, KV cache and CPU threads in RAM; the GGUF file, cold KV pages and the prompt cache on NVMe" width="100%">
</picture>

For every token, each layer attends over the KV pages that matter, the router picks experts, the mode decides which of
them run, and the CPU computes them from the RAM pool; a miss reads that one expert from NVMe.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mnemonic-one-token-dark.svg">
  <img src="assets/diagrams/mnemonic-one-token-light.svg" alt="One layer of one token: hidden state, attention with mnemo-kv, router, mode; then the expert pool in RAM, CPU compute, weighted sum and the next layer; misses are read from the GGUF file on NVMe" width="100%">
</picture>

## Models

Generation speed, tok/s, `Balanced` mode. **Short**: a 2K-token prompt at the default 4K context. **32K** and **128K**:
the context filled with text, then three more chat turns at that depth.

<details open>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b> &nbsp;·&nbsp; <code>Q4_K</code> 8.0 GB</summary>

<br>

| DDR4-3200 | Memory | Short | 32K | 128K |
| --- | --- | ---: | ---: | ---: |
| SSD | {{M_ssd|ws_range}} GB RAM | {{M_ssd@short|gen}} | {{M_ssd@32|gen}} | {{M_ssd@128|gen}} |
| Full RAM | {{M_ram|ws_range}} GB RAM | {{M_ram@short|gen}} | {{M_ram@32|gen}} | {{M_ram@128|gen}} |
| Full RAM + GPU Assist `MAX` | + {{M_max|vram_range}} GB VRAM | **{{M_max@short|gen}}** | **{{M_max@32|gen}}** | **{{M_max@128|gen}}** |

<sub>[openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)</sub>

</details>

<details open>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b> &nbsp;·&nbsp; <code>Q3_K</code> 26 GB</summary>

<br>

| DDR4-3200 | Memory | Short | 32K | 128K |
| --- | --- | ---: | ---: | ---: |
| SSD | {{Q_ssd|ws_range}} GB RAM | {{Q_ssd@short|gen}} | {{Q_ssd@32|gen}} | {{Q_ssd@128|gen}} |
| Full RAM | {{Q_ram|ws_range}} GB RAM | {{Q_ram@short|gen}} | {{Q_ram@32|gen}} | {{Q_ram@128|gen}} |
| Full RAM + GPU Assist `MAX` | + {{Q_max|vram_range}} GB VRAM | **{{Q_max@short|gen}}** | {{Q_max@32|gen}} | {{Q_max@128|gen}} |

<sub>Drafts with the MTP block inside its own model file. Known issue: with a filled 32K or 128K context, GPU Assist is
slower than the CPU alone, and RAM grows by about 4 GB from a short prompt to 128K.
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)</sub>

</details>

<details>
<summary><img src="assets/models/recursivesi.png" width="22" alt="" align="middle"> &nbsp;<b>Flint v1.1 (40B-A2.5B)</b> &nbsp;·&nbsp; <code>Q4_K</code> 23 GB</summary>

<br>

In the app's list, 256K native context. Not measured for this release.
<sub>[ggml-org/Flint-v1.1-GGUF](https://huggingface.co/ggml-org/Flint-v1.1-GGUF) · Apache 2.0</sub>

</details>

**Reading the prompt** (prefill), tok/s:

| | MiniCPM5, 2K | MiniCPM5, 32K | Qwen4, 2K | Qwen4, 32K |
| --- | ---: | ---: | ---: | ---: |
| SSD | {{M_ssd@short|pp}} | {{M_ssd@32|pp}} | {{Q_ssd@short|pp}} | {{Q_ssd@32|pp}} |
| Full RAM | {{M_ram@short|pp}} | {{M_ram@32|pp}} | {{Q_ram@short|pp}} | {{Q_ram@32|pp}} |
| GPU Assist `LITE` | {{M_lite@short|pp}} | {{M_lite@32|pp}} | {{Q_lite@short|pp}} | {{Q_lite@32|pp}} |
| GPU Assist `PROMPT` | {{M_prompt@short|pp}} | {{M_prompt@32|pp}} | {{Q_prompt@short|pp}} | {{Q_prompt@32|pp}} |
| GPU Assist `GENERATE` | {{M_gen@short|pp}} | {{M_gen@32|pp}} | {{Q_gen@short|pp}} | {{Q_gen@32|pp}} |
| GPU Assist `MAX` | **{{M_max@short|pp}}** | **{{M_max@32|pp}}** | **{{Q_max@short|pp}}** | **{{Q_max@32|pp}}** |

<sub>A whole 128K prompt: MiniCPM5 {{M_ram@128|fill_min}} min in RAM, {{M_max@128|fill_min}} min with `MAX`; Qwen4
{{Q_ram@128|fill_min}} min, {{Q_max@128|fill_min}} min. Measured on a Ryzen 7 5800XT, DDR4-3200, Samsung 970 EVO Plus
(direct I/O, no file cache), RTX 4070 SUPER. MiniCPM5 without n-gram drafts, which only help when the answer repeats
the prompt. Every run: [Benchmarks](docs/BENCHMARKS.md).</sub>

## Modes

All three modes run on the same model file; switch any time. The numbers above are `Balanced`.

| Mode | Quality | Best for |
| --- | --- | --- |
| **Lossless** | every expert the model picks, exact | Coding, multi-hop analysis |
| **Balanced** | ~1% perplexity: the weakest experts of a token are skipped | Daily chat, long documents |
| **Turbo** | ≤3% perplexity: rarely used experts are skipped too | Most speed from little RAM |

## GPU Assist

Optional. With a discrete Vulkan GPU (any vendor), `mnemonic` borrows a slice of VRAM. Experts always stay in RAM and on
NVMe; the rest of the card stays free for the desktop, 3D work or a game.

| Preset | VRAM | What the GPU does |
| --- | ---: | --- |
| **LITE** | ≤ 0.4 GB | Reads prompts; generation stays on the CPU |
| **PROMPT** | ≤ 0.75 GB | Reads prompts with bigger batches |
| **GENERATE** | ≤ 1.5 GB | Holds the dense weights (all, or of the last layers): faster generation |
| **MAX** | ≤ 2 GB *(Qwen4: 2.5 GB)* | The same with more layers, bigger batches and part of the KV cache |

<sub>How layers and the KV cache are placed: [How it works](docs/HOW_IT_WORKS.md#3-gpu-assist-optional-a-slice-of-vram).</sub>

## Install

**[Download mnemonic v6.9.0 for Windows →](https://github.com/TheRofli/mnemonic/releases/latest)**

1-click installer: no GPU, no Python, no Visual Studio. Three curated MoE models, 4K–256K context, the three modes,
built-in chat and an OpenAI-compatible API.

<sub>Files: `mnemonic-setup-v6.9.0.exe` · `mnemonic-win64-v6.9.0.zip` · `SHA256SUMS.txt`</sub>

<details>
<summary><b>CLI</b></summary>

```powershell
.\mnemo.cmd inspect model.gguf --ram 5.5G
.\mnemo.cmd run     model.gguf --ram 5.5G --mode turbo
.\mnemo.cmd serve   model.gguf --ram 8G   --mode turbo --port 11435
.\mnemo.cmd bench   model.gguf --ram 5.5G --out bench.json
```

</details>

[Build from source](engine/README.md)

## Tools

OpenAI-compatible API on **`http://127.0.0.1:11435/v1`**: Continue · Cline · Roo Code · OpenCode · Open WebUI · Cursor.

## Docs

[Updates](UPDATES.md) · [Models](docs/MODELS.md) · [How It Works](docs/HOW_IT_WORKS.md) · [Benchmarks](docs/BENCHMARKS.md) · [Engine Source](engine/README.md) · [`mnemo-kv`](https://github.com/TheRofli/mnemo-kv) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md)
