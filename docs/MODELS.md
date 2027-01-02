# Models

The app's Hub has five curated models. Any other GGUF works through **+ Local GGUF**, the Hub's Hugging Face search or
`mnemo.cmd`; the search shows each quant's speed on this PC, as the planner forecasts it, before you download it.
Sizes are the app's downloads. Speeds were measured on one PC (Ryzen 7 5800XT, DDR4-3200, Samsung 970 EVO Plus, RTX 4070
SUPER 12 GB); every run is in [Benchmarks](BENCHMARKS.md).

| Model | Download | 16 GB of RAM, no GPU | OVERLOAD, 12 GB GPU |
|---|---|---:|---:|
| <img src="../assets/models/qwen.svg" width="16" alt="" align="absmiddle"> **Qwen4-35B-A3B** (57B) | 35.2 GB, `Q3` 30.9 GB | 12.5 | **95.1** |
| <img src="../assets/models/mneme1.png" width="16" alt="" align="absmiddle"> **mneme-1 Preview** (15B-A2.5B) | 9.2 GB, `Q3` 7.7 GB | 20.5 | **191.2** |
| <img src="../assets/models/openbmb.png" width="16" alt="" align="absmiddle"> **MiniCPM5-15B-A2.5B** | 9.1 GB | 21.7 | |
| **Nanbeige4.3-3B** (4B looped) + DFlash2 | 3.3 GB | 20.6 | **110.8** |
| <img src="../assets/models/qwen.svg" width="16" alt="" align="absmiddle"> **Qwen3.8-Flash-Next** (125B) | 113.2 GB, `Q3` 91.4 GB, `Q2` 81.5 GB | | **26.2** |

<sub>Generation, tokens per second. 16 GB: v7.0 in Fast mode, which is off since v9.3.0 (Exact numbers are being
measured), a 2K-token prompt at 4K context, the model streamed from NVMe (Nanbeige: pure CPU, Lossless). OVERLOAD:
Exact, 16K. Qwen4 `UD-Q4_K_XL` and mneme-1 `Q4_K` with v9.5.0, chat replies of 256 tokens as in the
[README](../README.md#benchmarks); Nanbeige at 32K with v9.0.1; Qwen3.8 `Q2` with its MTP head with v9.1.0. Qwen3.8
needs 64 GB of RAM or more; the downloads include its 1.9 GB MTP head.</sub>

Every model runs in Exact since v9.3.0. `Q3` builds are smaller files of the same model.

## Qwen4-35B-A3B (57B)

- 40 layers (30 DeltaNet + 10 attention) and a built-in MTP block, 256 experts with 8 active per token, plus a 20B
  per-layer embedding (Engram) table that stays mapped and is read only where a token needs it.
- Drafts with its own MTP block: no separate draft model.
- **OVERLOAD** (v9.5.0): 95.1 tok/s at 16K and 75.8 at 128K filled to 123K (`UD-Q4_K_XL`), 108.6 at 16K
  (`UD-Q3_K_XL`); prompts of about 6K tokens at 2,494 and 2,770 tok/s. The expert cache holds the hottest experts of
  every layer in VRAM.
- **16 GB** (v7.0, `Q3_K` 26 GB, SSD, 10.9-15.1 GB RAM): 12.5 / 14.0 / 12.2 tok/s at short / 32K / 128K. In RAM with
  GPU Assist `MAX`: 32.3 / 27.8 / 26.1.
- Source: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

## mneme-1 Preview (15B-A2.5B)

- A MiniCPM5 fine-tune for code, tool calls and structured answers. 28 layers, 160 narrow experts with 16 active.
- **OVERLOAD**: 191.2 tok/s at 16K (`Q4_K`, v9.5.0), every expert layer in VRAM; 157.1 with `Q3_K_M` (v9.0.1).
- **16 GB** (v7.0, SSD, 5.9-6.0 GB RAM): 20.5 / 18.3 / 14.7 tok/s at short / 32K / 128K.
- Source: [TheRofli/mneme-1-15B-A2.5B-preview-GGUF](https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF)

## MiniCPM5-15B-A2.5B

- 28 layers, 160 narrow experts with 16 active.
- **16 GB** (v7.0, SSD, 5.9-6.0 GB RAM): 21.7 / 19.0 / 15.3 tok/s at short / 32K / 128K; in RAM with GPU Assist `MAX`
  39.4 / 30.4 / 29.2.
- Source: [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)

## Nanbeige4.3-3B (4B looped) + DFlash2

- 22 dense layers run twice (44 attention layers), paired with a 5-layer block-diffusion draft model (DFlash2).
- **OVERLOAD**: 110.8 tok/s at 32K (v9.0.1).
- **GPU** (v7.2, 3.6-4.0 GB VRAM, Lossless / Balanced / Turbo, code-edit chats): 140.8 / 147.2 / 156.5 at 4K, 71.3 /
  84.3 / 88.8-98.0 at 32K, 65.9 / 73.8 / 85.0 at 128K. A 4 GB GPU without the draft: 52.9 at 4K.
- **Pure CPU** (3.4-4.6 GB RAM): 20.6 / 21.1 / 22.6 at 4K.
- Source: [Nanbeige/Nanbeige4.3-3B-GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF),
  [aj9o9/Nanbeige4.3-3B-Dflash2-GGUF](https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF)

## Qwen3.8-Flash-Next (125B)

- Qwen4's architecture at 125B: 48 layers of 512 experts with 10 active, plus a 27 GB Engram table. For PCs with 64 GB of
  RAM or more.
- Three files as Unsloth published them: `UD-Q2_K_XL` 79.6 GB, `UD-Q3_K_XL` 89.5 GB and `UD-Q4_K_XL` 111.3 GB, plus the
  shared MTP head (`MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf`, 1.9 GB), which the engine appends to the model.
- `Q2` runs on the expert cache: the experts of 39 layers are pinned in RAM with the hottest in VRAM, those of the last 9
  layers are computed on the CPU. At 16K (generation / prompt): 26.2 / 554 with the MTP head, 20.8 / 580 without
  (v9.1.0, 3.6 GB of banks).
- `Q3` and `Q4` do not fit in pinned RAM: OVERLOAD runs the dense part on the GPU and the experts from RAM and the SSD
  pool, `Q3` 11.7 / 198, `Q4` 8.8 / 34; Safe `Q3` 5.2 / 31 (v9.0.4).
- Source: [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)

## Also tested

- **Qwen3-Next-80B-A3B** `Q4_K_M` (45 GB): 5.6-5.9 tok/s on the CPU in 6.5 GB of RAM; 9.1-10.9 with 1.8 GB of VRAM,
  bit-exact.
- **Flint v1.1 (40B-A2.5B)** `Q4_K_M` (23 GB): 8.6-9.4 tok/s in 8.5 GB of RAM, 8.79 at 32K; its 256K KV cache takes
  0.32 GB with mnemo-kv against 7.17 GB in FP16.
