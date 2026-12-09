## mnemonic v6.8.1 - GPU Assist within 2 GB of VRAM

GPU Assist now never takes more than **2 GB of VRAM**, on any card: it is meant for office laptops and 4 GB GPUs next to everything else you run.

- **LITE** (up to 0.4 GB) and **PROMPT** (up to 0.75 GB) read the prompt through the GPU.
- **GENERATE** (up to 1.5 GB) keeps attention, router, shared expert and the KV cache in VRAM: generation gets faster too.
- **MAX** (up to 2 GB) does the same for longer contexts.
- Routed experts stay in RAM (v6.8.0 could put them in VRAM and take 5+ GB).

**Compressed KV cache.** GENERATE keeps a 16-bit KV cache when it fits, otherwise 8 bits; MAX uses 8 bits or 8-bit K + 4-bit V. Same speed; the 8-bit cache is lossless on MiniCPM5 (KLD 0.003, perplexity unchanged).

MiniCPM5-15B-A2.5B, RTX 4070 SUPER + Ryzen 7 5800XT, Balanced, 1.7K-token prompt (prompt / generation tok/s):

| Preset | Context | Prompt / generation | VRAM |
| --- | --- | ---: | ---: |
| CPU only | 4K | ~124 / ~18 | - |
| PROMPT | 4K | ~450 / ~18 | 0.3 GB |
| GENERATE | 4K | ~2050 / **~27.5** | 1.2 GB |
| GENERATE | 16K | ~1290 / **~26** | 1.2 GB |
| MAX | 32K | ~2010 / **~26.7** | 1.6 GB |

At 128K, and for Qwen4 (its dense weights alone need ~2.3 GB), GENERATE and MAX are locked and the buttons show what they would need; LITE / PROMPT still read prompts through the GPU. The next mneme-kv step moves its sparse attention to the GPU so that long contexts fit in this budget too.

Update from the app (CFG -> UPDATES -> CHECK UPDATES) or with the installer below.
