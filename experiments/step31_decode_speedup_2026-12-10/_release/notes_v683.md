Faster generation with GPU Assist.

- **GENERATE generates about 40% faster** (MAX uses the same path). The CPU part of every layer read three small results back from the GPU in three separate synchronous round trips; it now reads them in one go. Output is identical, token for token.
- **Qwen4 in LITE and PROMPT generates about 14% faster.** While generating, a small per-head norm of its linear-attention layers was sent to the GPU, so every token went to the GPU and back 30 times. Now RAM weights are streamed to the GPU only for prompt batches of 32+ tokens.

Measured on an RTX 4070 SUPER + Ryzen 7 5800XT, Balanced, 2.2–2.8K-token prompts, 160 new tokens, llama-server started as the app starts it (generation tok/s):

| Model, preset | VRAM | v6.8.2 | v6.8.3 |
| --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B, GENERATE | 1.1 GB | 26.2 | **36.4** |
| Qwen4-35B-A3B, dense part on the GPU | 2.4 GB | 23.5 | **32.6** |
| Qwen4-35B-A3B, LITE | 0.3 GB | 9.1 | **10.4** |

Qwen4's dense part still needs more than the 2 GB cap, so its GENERATE and MAX presets stay locked. Prompt speed and VRAM are unchanged. Engine patch: `engine/decode_sync.patch`. Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).

Files: `mnemonic-setup-v6.8.3.exe` (installer), `mnemonic-win64-v6.8.3.zip` (portable), `SHA256SUMS.txt`.
