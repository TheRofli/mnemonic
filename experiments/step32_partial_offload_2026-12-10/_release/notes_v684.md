GENERATE and MAX for Qwen4.

- **Qwen4-35B-A3B gets GENERATE and MAX.** Its dense part needs 2.4 GB of VRAM, more than the 2 GB cap, so both presets were locked. They now put the output head and the dense part of the last layers on the GPU, as many as fit (at 8K context: 14 of 41 layers in GENERATE, 26 in MAX); the first layers run on the CPU as before.
- The app offers such a preset only when its forecast is at least 10% faster than generating on the CPU; otherwise it shows *CPU AS FAST* (Qwen4 at long contexts). MiniCPM5 is unchanged: its whole dense part already fits GENERATE.

Measured on an RTX 4070 SUPER + Ryzen 7 5800XT, 8K context, Balanced, 2.4K-token prompts, 160 new tokens, llama-server started with the app's arguments (tok/s):

| Qwen4-35B-A3B preset | VRAM | Generation | Prompt |
| --- | ---: | ---: | ---: |
| LITE (generation on the CPU) | 0.3 GB | 10.7 | 355 |
| GENERATE, last 14 of 41 layers | 1.3 GB | **13.6** | 628 |
| MAX, last 26 of 41 layers | 1.8 GB | **17.1** | 698 |

The engine is the same as in v6.8.3. Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).

Files: `mnemonic-setup-v6.8.4.exe` (installer), `mnemonic-win64-v6.8.4.zip` (portable), `SHA256SUMS.txt`.
