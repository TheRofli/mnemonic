Qwen4 drafts with its own MTP block, its MAX may take 2.5 GB, and the KV cache splits into three tiers.

- **Qwen4 now uses the MTP block inside its own model file.** Speculative decoding no longer needs the separate 1.1 GB
  draft file: the model's own multi-token-prediction layer drafts one token per step. It shares the model's
  embeddings and output head, and in GPU Assist it runs on the GPU with the model's layers. Without GPU Assist,
  generation is about 14% faster than without MTP. With MAX it is about 25% faster.
- **Qwen4's MAX may take up to 2.5 GB of VRAM.** The model's dense part alone is 2.4 GB, and with 2 GB MAX had to leave
  14 of its 41 layers on the CPU. Now 32-36 layers fit next to the MTP context. Every other preset, and every other
  model, keeps its old ceiling (LITE 384 MB, PROMPT 768 MB, GENERATE 1.5 GB, MAX 2 GB).
- **Measured.** Qwen4-35B-A3B, tok/s and VRAM. Tests used RTX 4070 SUPER + Ryzen 7 5800XT, Balanced, 2.4K-token
  prompts, and llama-server started exactly as the app starts it:

| Qwen4-35B-A3B | 8K | 128K | v6.8.7 (8K / 128K) |
| --- | ---: | ---: | ---: |
| GPU Assist off | 13.4 | 14.7 | 11.8 / 12.4 |
| LITE | **14.3** *(0.3 GB)* | **15.2** *(0.3 GB)* | — |
| PROMPT | **15.1** *(0.4 GB)* | — | — |
| GENERATE | **16.2** *(1.3 GB)* | **16.4** *(1.3 GB)* | 13.6 / 14.5 |
| MAX | **27.7** *(2.2 GB)* | **24.9** *(2.2 GB)* | 19.3 / 18.2 |

- **The KV cache in three tiers (MiniCPM5 and other `mneme-kv` models).** At long contexts GENERATE and MAX used to put
  the whole KV cache in RAM, even when VRAM was left over. Now the KV cache of the last layers stays in VRAM as far
  as the preset allows. `mneme-kv` keeps serving the other layers from RAM and NVMe. MiniCPM5 at 32K, GENERATE:
  **34.1 tok/s** (29.5 before). It holds the KV cache of 14 of 28 layers in VRAM, at 1.3 GB, and prompts run 637
  tok/s instead of 434. At 128K, MAX: **32.1 tok/s** (29.2 before) with 7 layers, at 1.6 GB.
- **Fix: Qwen4's LITE took 413 MB at 128K, above its 384 MB ceiling.** Reading a long prompt sent the sparse-attention
  index to the GPU. It now stays on the CPU next to its cache: 335 MB at any context.
- **Fix: MiniCPM5 GENERATE at 8K peaked at about 1.6 GB, above its 1.5 GB ceiling.** It now keeps its KV cache as
  `q8_0`: 1.4 GB, at the same speed (39.5 tok/s).
- **The forecasts count speculative decoding where it runs.** The planner used one MTP factor for every layout. It
  now counts the measured gain of each layout, for the CPU path and for GPU Assist. A preset is offered only when it
  is faster than the CPU path with MTP as well. GENERATE fits Qwen4's MTP context next to 11 of its layers.
- The `GENERATE` / `MAX` tooltips say how many layers keep their KV cache in VRAM. Details:
  [How it works](https://github.com/TheRofli/mnemonic/blob/main/docs/HOW_IT_WORKS.md#3-gpu-assist-optional-a-slice-of-vram), every run:
  [Benchmarks, section 10](https://github.com/TheRofli/mnemonic/blob/main/docs/BENCHMARKS.md#10-gpu-assist-v688-qwen4s-own-mtp-25-gb-max-for-qwen4-three-tier-kv).

Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).

Files: mnemonic-setup-v6.8.8.exe (installer), mnemonic-win64-v6.8.8.zip (portable), SHA256SUMS.txt.
