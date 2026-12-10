Qwen4 GENERATE and MAX at long contexts.

- **Qwen4 GENERATE and MAX now work at long contexts.** From 16K on they leave the KV cache and attention in RAM, where `mneme-kv` keeps serving them, and put the output head and the dense part of the last layers on the GPU: 15 of 41 layers in GENERATE (1.4 GB) and 27 in MAX (1.8 GB).
- **Engine fix behind it** (new `engine/kv_in_ram.patch`). With the KV cache in RAM, every GPU layer of Qwen4 made the engine copy its sparse-attention index (63 MiB per layer at 128K) to the GPU twice per token, and its linear-attention states sat in RAM. The index now stays with its operations on the CPU and the states stay on the GPU: 7.0 → 17.2 tok/s with 30 layers on the GPU at 128K.
- **Correction to v6.8.5:** the 3.1 tok/s at 32K that withdrew Qwen4's GENERATE/MAX above 8K was measured while other programs held most of the RAM. On an idle PC the same layout gives 14.7 tok/s at 32K, against 11.4 on the CPU.

Qwen4-35B-A3B at a 128K context, llama-server started exactly as the app starts it (RTX 4070 SUPER + Ryzen 7 5800XT, Balanced, 20% RAM / 80% NVMe tier, 2.4K-token prompts, 160 new tokens, tok/s):

| Preset | VRAM | Generation | Prompt |
| --- | ---: | ---: | ---: |
| GPU Assist off | — | 11.6 | 72 |
| GENERATE, last 15 of 41 layers | 1.4 GB | **14.7** | 444 |
| MAX, last 27 of 41 layers | 1.8 GB | **18.0** | 466 |

No GPU Assist preset takes more than 2 GB of VRAM. MiniCPM5 is unchanged. Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).

Files: `mnemonic-setup-v6.8.6.exe` (installer), `mnemonic-win64-v6.8.6.zip` (portable), `SHA256SUMS.txt`.
