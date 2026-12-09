## mnemonic v6.7.1 - faster prompts with mneme-kv

`mneme-kv` v4.3 reads the prompt in tiles of 32 keys instead of one key at a time. Attention stays exact.

Measured on MiniCPM5-15B-A2.5B, Balanced, Ryzen 7 5800XT + RTX 4070 SUPER:

| Prompt reading | v6.7.0 | v6.7.1 |
| --- | ---: | ---: |
| CPU only, 2K-token prompt | 95 tok/s | 109 tok/s |
| GPU Assist streaming, 2K-token prompt (best ubatch) | 197 tok/s | 366 tok/s |
| In the app, 1.7K-token prompt, ub 512, ~330 MB VRAM | ~280 tok/s | ~470 tok/s |

- With `mneme-kv` active, GPU Assist now streams with ubatch up to 1024 when the VRAM budget allows (~420 MB).
- Generation speed and memory use are unchanged.
- Update from the app (CFG → APP UPDATES → CHECK UPDATES) or with the installer below.
