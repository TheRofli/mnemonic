GENERATE and MAX at long contexts, honest preset buttons.

- **MiniCPM5 GENERATE and MAX now work at long contexts.** They kept the KV cache in VRAM, so at long contexts it no longer fit in 2 GB and the presets locked. Now only the dense weights go to the GPU (about 1.05 GB at any context) and the KV cache and attention stay in RAM, where `mneme-kv` keeps serving them.
- **Locked buttons no longer show sizes over 2 GB.** A locked preset used to show what a plan that does not fit would need ("~4.1 GB · NEEDS ~4.5 GB"). GPU Assist never takes more than 2 GB; the button now shows the preset's ceiling and the context that unlocks it, e.g. *CONTEXT ≤8K*.
- **Qwen4 GENERATE and MAX: up to an 8K context only** (13.6 / 17.1 tok/s at 8K). At longer contexts the same layout ran far slower than the CPU; that is being investigated.

MiniCPM5-15B-A2.5B at a 128K context (RTX 4070 SUPER + Ryzen 7 5800XT, 20% RAM / 80% NVMe tier, 2.4K-token prompts, 160 new tokens, tok/s):

| Preset | VRAM | Generation | Prompt |
| --- | ---: | ---: | ---: |
| GPU Assist off | — | 18.3 | 128 |
| GENERATE / MAX, KV cache in RAM | 1.0 GB | **23.5** | 411 |

The engine is the same as in v6.8.3. Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).

Files: `mnemonic-setup-v6.8.5.exe` (installer), `mnemonic-win64-v6.8.5.zip` (portable), `SHA256SUMS.txt`.
