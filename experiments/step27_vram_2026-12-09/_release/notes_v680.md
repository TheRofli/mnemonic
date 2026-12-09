## mnemonic v6.8.0 - the GPU now speeds up generation too

GPU Assist (CFG) has four presets instead of a VRAM slider. Each is sized for the selected model and context and is a real step up:

- **LITE / PROMPT** - the prompt is read through the GPU (0.2-0.6 GB of VRAM).
- **GENERATE** - attention, router, shared expert and the KV cache stay in VRAM: generation gets faster as well.
- **MAX** - adds the routed experts of as many of the last layers as fit in VRAM.

Measured on an RTX 4070 SUPER + Ryzen 7 5800XT, 4K context, Balanced, 1.7K-token prompt (prompt / generation tok/s):

| Preset | MiniCPM5-15B-A2.5B | VRAM | Qwen4-35B-A3B | VRAM |
| --- | ---: | ---: | ---: | ---: |
| CPU only | ~124 / ~18 | - | ~78 / ~9.4 | - |
| LITE | ~360 / ~18 | 0.2 GB | ~460 / ~8.7 | 0.2 GB |
| PROMPT | ~450 / ~18 | 0.3 GB | ~1190 / ~8.4 | 0.6 GB |
| GENERATE | ~2900 / **~25.5** | 1.4 GB | ~1640 / **~21.6** | 2.6 GB |
| MAX | ~3700 / **~40** | 5.2 GB | ~1890 / **~27** | 5.0 GB |

**VRAM overflow check.** Windows can give the engine much less VRAM than Vulkan reports free and silently move the rest to shared memory, which makes generation slower. After a GENERATE / MAX start the app checks the engine's dedicated and shared GPU memory; on overflow it remembers what the engine really got (for a day) and relaunches once with a plan that fits.

Also:
- MAX needs the rest of the model in RAM (locked in SSD mode) and uses exact expert routing in every mode.
- SSD mode: the prompt estimate is now honest (experts from the NVMe pool are not streamed, ~x1.15).
- The CTRL and CFG tabs fit without scrolling; the CTRL tab shows the GPU preset and its prompt speed.
- At long contexts GENERATE / MAX need room for the KV cache in VRAM (e.g. Qwen4 at 128K: ~5.6 GB); the preset buttons show what each needs.

Update from the app (CFG -> UPDATES -> CHECK UPDATES) or with the installer below.
