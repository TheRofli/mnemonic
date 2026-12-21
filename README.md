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
| [`mnemonic-setup-v9.4.1.exe`](https://github.com/TheRofli/mnemonic/releases/latest) | 143 MB | Installer for Windows 10 and 11, x64 |
| [`mnemonic-win64-v9.4.1.zip`](https://github.com/TheRofli/mnemonic/releases/latest) | 95 MB | Portable, nothing to install |

[SHA-256 checksums](https://github.com/TheRofli/mnemonic/releases/latest) · [Build from source](engine/README.md) · [mnemo-kv](https://github.com/TheRofli/mnemo-kv), its long-context KV cache

## Benchmarks

<p align="center">
  <img src="assets/charts/qwen4-expert-cache.svg" alt="Qwen4-35B-A3B on a 12 GB GPU: the expert cache generates 1.9 to 2.3 times faster than whole expert layers on the GPU, 27.4 to 62.4 tok/s for UD-Q4_K_XL at 16K; at the same 6.2 GB of VRAM without MTP, 52.7 tok/s against 31.6 for llama.cpp's own expert cache" width="100%" />
</p>

**A gaming PC.** RTX 4070 SUPER 12 GB, Ryzen 7 5800XT, 80 GB DDR4-3200. OVERLOAD, exact output, tokens per second.

| Model | File | Context | Generation | Prompt |
|---|---|---|---:|---:|
| Qwen4-35B-A3B (57B) | `UD-Q4_K_XL` 35.2 GB | 16K | **74.1** | 1,049 |
|  |  | 128K, filled to 120K | **53.2** | 863 |
|  | `UD-Q3_K_XL` 30.9 GB | 16K | **90.4** | 1,246 |
|  |  | 128K, filled to 120K | **81.3** | 982 |
| Qwen3.8-Flash-Next (125B) | `UD-Q2_K_XL` 79.6 GB + MTP head | 16K | **28.1** | 532 |
| mneme-1 Preview (15B-A2.5B) | `Q3_K_M` 7.7 GB | 16K | **184.1** | 7,034 |
| Nanbeige4.3-3B + DFlash2 | `Q4_K_M` 3.3 GB | 32K | **133.8** | 4,942 |

**16 GB of RAM, no GPU.** The same PC with the model streamed from a Samsung 970 EVO Plus (direct I/O, no file cache)
and only the RAM its plan takes. Fast mode (not offered since v9.3.0), tokens per second; *short* is a 2K-token prompt at
4K context, the other columns a context filled with text.

| Model | RAM used | Short | 32K | 128K |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B (57B), `Q3_K` 26 GB | 10.9–15.1 GB | 12.5 | 14.0 | 12.2 |
| MiniCPM5-15B-A2.5B, `Q4_K` 8.0 GB | 5.9–6.0 GB | 21.7 | 19.0 | 15.3 |
| mneme-1 Preview, `Q4_K` 8.0 GB | 5.9–6.0 GB | 20.5 | 18.3 | 14.7 |

<sub>Measured with v9.3.0 (the gaming PC; Qwen4 at 16K over 12 prompts) and v7.0–v7.2 (16 GB). Every run, prompt speeds and GPU Assist: [Benchmarks](docs/BENCHMARKS.md).</sub>

## How it works

| | Safe, any PC | OVERLOAD with the expert cache, a GPU of 8 GB or more |
|---|---|---|
| **GPU** | optional: dense weights and prompts, up to 2.5 GB | dense weights, KV cache and the hottest experts of every layer |
| **RAM** | dense weights and a fixed pool of hot experts | every expert, pinned, so the GPU reads a miss over PCIe |
| **NVMe** | the other experts, read when a token needs them | not read while it generates |

**Exact** is bit-exact: a cache hit and a miss run the same kernel, so the answer does not depend on what the cache
holds. Since v9.3.0 every model runs in Exact; Fast, which skipped each token's weakest experts (under 1% perplexity), is off
in this version. Long contexts go through
[mnemo-kv](https://github.com/TheRofli/mnemo-kv), which keeps a capped set of KV pages per layer in RAM and the rest on
NVMe. More in [How it works](docs/HOW_IT_WORKS.md).

## Use it

One installer: five curated models to download from the **Hub**, any GGUF model from Hugging Face through its search,
with how each quant runs here in Safe and in OVERLOAD, a chat, a benchmark that reports the median of three runs and
keeps your last runs, a machine passport with live graphs that measures your RAM and drives, and a planner that fits
each model to this PC. **Ctrl+K** reaches everything.

An OpenAI-compatible API runs on **`http://127.0.0.1:11435/v1`** for Continue, Cline, Roo Code, OpenCode, Open WebUI and
Cursor.

<details>
<summary><b>CLI</b></summary>

```powershell
.\mnemo.cmd inspect model.gguf --ram 5.5G
.\mnemo.cmd run     model.gguf --ram 5.5G --mode turbo
.\mnemo.cmd serve   model.gguf --ram 8G   --mode turbo --port 11435
.\mnemo.cmd bench   model.gguf --ram 5.5G --out bench.json
```

</details>

<br>

<sub>Gleb Mezin · [MIT License](LICENSE) · [Notices](THIRD_PARTY_NOTICES.md) · [Contribute](CONTRIBUTING.md) · [mneme-1 on Hugging Face](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF)</sub>
