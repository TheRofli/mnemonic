<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic — MoE inference from NVMe SSD on a regular Windows PC" width="100%" />
</p>

<h3 align="center">Run big MoE AI models on a regular 16 GB RAM Windows PC — without a GPU.</h3>
<p align="center">Pure CPU + NVMe SSD · No graphics card required · 4K–256K context · Zero UI freezes.</p>

<p align="center">
  <a href="#how-it-works">How it works</a> · <a href="#models">Models</a> · <a href="#modes">Modes</a> · <a href="#gpu-assist">GPU Assist</a> · <a href="#install"><b>Install</b></a> · <a href="UPDATES.md">Updates</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/DOWNLOAD-v9.0.4-2EE6C5?style=for-the-badge&labelColor=111015" alt="Download v9.0.4" /></a>
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(PURE%20CPU)-FFB800?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, 100% local, and no GPU required** (optional GPU Assist uses a small slice of any Vulkan GPU). Streams cold MoE experts straight from NVMe SSD via Windows Direct I/O (bypassing OS `mmap` freezes), pre-pins hot experts from `.prof` profiles on Turn 1, fuses multi-token `Q4_K`/`Q3_K`/`Q6_K` AVX2 dot products (`kq256`, bit-exact), keeps Windows smooth with `EcoQoS`, and scales to `4K–256K` context via [`mnemo-kv`](https://github.com/TheRofli/mnemo-kv) (CPU + generalized Vulkan GPU sparse attention).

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
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b> &nbsp;·&nbsp; <code>Q3_K</code> 26 GB</summary>

<br>

| DDR4-3200 | Memory | Short | 32K | 128K |
| --- | --- | ---: | ---: | ---: |
| SSD | 10.9–15.1 GB RAM | 12.5 | 14.0 | 12.2 |
| Full RAM | 17.8–23.3 GB RAM | 14.0 | 14.5 | 14.3 |
| Full RAM + GPU Assist `MAX` | + 2.3–2.5 GB VRAM | **32.3** | **27.8** | **26.1** |

<sub>Drafts with the MTP block inside its own model file. [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)</sub>

</details>

<details open>
<summary><img src="assets/models/mneme1.png" width="22" alt="" align="middle"> &nbsp;<b>mneme-1 Preview (15B-A2.5B)</b> &nbsp;·&nbsp; <code>Q4_K</code> 8.0 GB</summary>

<br>

| DDR4-3200 | Memory | Short | 32K | 128K |
| --- | --- | ---: | ---: | ---: |
| SSD | 5.9–6.0 GB RAM | 20.5 | 18.3 | 14.7 |
| Full RAM | 8.4–10.2 GB RAM | 23.6 | 22.3 | 18.5 |
| Full RAM + GPU Assist `MAX` | + 1.4–1.7 GB VRAM | **38.3** | **31.7** | **28.7** |

<sub>[TheRofli/mneme-1-15B-A2.5B-preview-GGUF](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF)</sub>

</details>

<details open>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b> &nbsp;·&nbsp; <code>Q4_K</code> 8.0 GB</summary>

<br>

| DDR4-3200 | Memory | Short | 32K | 128K |
| --- | --- | ---: | ---: | ---: |
| SSD | 5.9–6.0 GB RAM | 21.7 | 19.0 | 15.3 |
| Full RAM | 8.4–10.1 GB RAM | 25.4 | 21.0 | 21.7 |
| Full RAM + GPU Assist `MAX` | + 1.3–2.0 GB VRAM | **39.4** | **30.4** | **29.2** |

<sub>[openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)</sub>

</details>

<details open>
<summary><b>Nanbeige4.3-3B (4B Looped)</b> &nbsp;·&nbsp; <code>Q4_K_M</code> + <code>DFlash2</code> 3.1 GB</summary>

<br>

| Mode (22×2 looped + `DFlash2`, `Lossless / Balanced / Turbo`) | Memory | Short (4K) | 32K (24K filled) | 128K (96K filled) |
| --- | --- | ---: | ---: | ---: |
| Pure CPU (`-t 5`, `kq256 Q6_K` + `DFlash2 n=5`) | 3.4–4.6 GB RAM · 0 VRAM | **20.6 / 21.1 / 22.6** | 20.6 *(12K Turbo)* | — |
| 4 GB GPU (22 layers, no `DFlash2`, `C4 v5.2`) | 6.7 GB RAM + **2.6 GB VRAM** | 52.9 | **51.2** | — |
| GPU + `DFlash2` + `C4 v5.2` GPU Sparse KV + `CMR 4096` | 3.2–12.8 GB RAM + **3.6–4.0 GB VRAM** | **140.8 / 147.2 / 156.5** *(202.9 code-edit)* | **71.3 / 84.3 / 88.8–98.0** | **65.9 / 73.8 / 85.0** *(81.6 in 3.7 GB)* |

<sub>Official QAD+RL-QAT [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) + [DFlash2](https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF) · Apache 2.0. Stock 128K `Q8_0` KV needs 15.4 GB VRAM (OOM); tight-RAM 16 GB PCs automatically fall back to 20/80 NVMe `mnemo-kv` (~21 tok/s, zero OOM). The `DFlash2` rows were measured in code-edit chats, where long drafts are accepted; prose and freshly written code run lower (v8.1.1 engines: 112–116 tok/s Balanced on the GPU at 4K, 95–101 Turbo at 2–8K on the 128K plan, ~15 on the CPU).</sub>

</details>

<details>
<summary><b>Qwen3.8-Flash-Next (125B)</b> &nbsp;·&nbsp; <code>UD-Q3_K_XL</code> 89 GB / <code>UD-Q4_K_XL</code> 111 GB (with the 27 GB Engram table)</summary>

<br>

For 64 GB+ PCs: Qwen4's architecture at 125B (48 layers of 512 experts). Measured on 80 GB DDR4-3200 + RTX 4070 SUPER,
16K, four ~2K-token turns, Exact:

| Plan | Generation | Prompt |
| --- | ---: | ---: |
| `UD-Q3_K_XL`, Safe (SSD pool) | 5.2 | 31 |
| `UD-Q3_K_XL`, OVERLOAD (dense part on the GPU, experts in RAM) | **11.7** | 198 |
| `UD-Q4_K_XL`, OVERLOAD (experts partly from the SSD) | 8.8 | 34 |

<sub>[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF). Its experts (55-72 GB) do not
fit in the pinned half of 80 GB, so OVERLOAD has no expert cache for it.</sub>

</details>

**Reading the prompt** (prefill), tok/s:

| | MiniCPM5, 2K | MiniCPM5, 32K | Qwen4, 2K | Qwen4, 32K |
| --- | ---: | ---: | ---: | ---: |
| SSD | 140 | 103 | 80 | 63 |
| Full RAM | 154 | 113 | 82 | 71 |
| GPU Assist `LITE` | 352 | 183 | 297 | 197 |
| GPU Assist `PROMPT` | 474 | 187 | 497 | 261 |
| GPU Assist `GENERATE` | 1,906 | 154 | 468 | 261 |
| GPU Assist `MAX` | **2,716** | **1,886** | **772** | **279** |

<sub>A whole 128K prompt: MiniCPM5 19.8 min in RAM, 15.4 min with `MAX`; Qwen4
40.4 min, 14.6 min. Measured on a Ryzen 7 5800XT, DDR4-3200, Samsung 970 EVO Plus
(direct I/O, no file cache), RTX 4070 SUPER. MiniCPM5 and mneme-1 without n-gram drafts, which only help when the answer
repeats the prompt. Every run: [Benchmarks](docs/BENCHMARKS.md).</sub>

## Modes

All three modes run on the same model file; switch any time. The numbers above are `Balanced`. The app (v9.0) offers
**Exact** (`Lossless`) and **Fast** (`Balanced`); `Turbo` stays in the CLI.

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

### OVERLOAD expert cache (v9.0)

With a discrete GPU of 8 GB or more and enough RAM, **OVERLOAD** keeps the hottest experts of *every* layer in VRAM and
reads the rest from pinned RAM over PCIe inside the same GPU pass: no layer runs on the CPU and nothing waits for it.
The output is bit-exact (a hit and a miss run the same GPU kernel). The cache learns your chats and remembers them
between starts.

| Qwen4-35B-A3B, RTX 4070 SUPER 12 GB, exact, tok/s | 16K, 2-8K turns | 128K, at 120K |
| --- | ---: | ---: |
| `UD-Q4_K_XL` (36 GB) | **62.4** | **50.2** |
| `UD-Q3_K_XL` (31 GB) | **72.3** | **66.9** |
| `UD-Q4_K_XL`, v8.1.3 OVERLOAD (dense: no expert layer fits) | 27.4 | 26.9 |
| `UD-Q3_K_XL`, v8.1.3 OVERLOAD (18 of 41 expert layers in VRAM) | 30.8 | - |
| `UD-Q4_K_XL`, llama.cpp `--moe-cache-mib` (same VRAM, no MTP; ours without MTP: 52.7) | 31.6 | - |

<sub>Ryzen 7 5800XT, DDR4-3200 80 GB, ~1.2 GB of the card used by other apps; built-in MTP drafting 2 tokens; prompts
691-1,187 tok/s (v8.1.3's dense plan on `UD-Q4_K_XL`: 1,183). It pins every routed expert in RAM (`UD-Q4_K_XL`: 20.4
GB), so 16 GB PCs keep the v8 plans. Every run: [Updates](UPDATES.md).</sub>

## Install

**[Download mnemonic v9.0.4 for Windows →](https://github.com/TheRofli/mnemonic/releases/latest)**

1-click installer: no GPU required, no Python, no Visual Studio. Seamless Liquid Glass desktop UI (`Classic Mnemonic` & `Summer Vibe` themes, rotary model disc, **Multi-SSD Rig Advisor**, and **Mnemonic OVERLOAD** mode for uncapped RAM/VRAM rigs), five curated models (`Qwen4`, `mneme-1`, `MiniCPM5`, `Nanbeige4.3-3B + DFlash2`, `Qwen3.8-Flash-Next 125B`), 4K–256K context, built-in chat, and an OpenAI-compatible API.

<sub>Files: `mnemonic-setup-v9.0.4.exe` · `mnemonic-win64-v9.0.4.zip` · `SHA256SUMS.txt`</sub>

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
