GPU Assist keeps to its VRAM with Qwen4's MTP draft.

- **Fix: with Qwen4's MTP draft model installed, GPU Assist took more VRAM than its preset.** The engine put the draft
  model (1.1 GB) on the GPU by default, outside GPU Assist's budget: LITE took 1748 MB instead of at most 384,
  MAX 3132 MB instead of at most 2 GB. The draft now runs on the CPU from RAM, where the app already counted it,
  and GPU Assist stays under 2 GB again. Qwen4 with the draft (speculative decoding), tok/s and VRAM:

| Qwen4-35B-A3B + MTP draft | 8K | 128K |
| --- | ---: | ---: |
| GPU Assist off | 13.5 | 14.2 |
| LITE | **14.6** *(0.3 GB)* | **14.8** *(0.4 GB)* |
| GENERATE | **14.0** *(1.4 GB)* | **14.0** *(1.4 GB)* |
| MAX | **20.8** *(1.8 GB)* | **18.8** *(1.8 GB)* |

- With the draft, `GENERATE` at 128K is no faster than the CPU path (the planner's forecast does not count the draft yet);
  `MAX` is. Qwen4's `LITE` at 128K takes 413 MB, a little over its 384 MB target, with or without the draft:
  reading a long prompt copies its sparse-attention index to the GPU. Both are next on the list.
- **GPU Assist does not lower output quality.** llama-perplexity on Wikipedia text (4K context, the app's `MAX` layout at
  128K against the CPU path with the same settings): perplexity MiniCPM5 15.67 vs 16.33 on the CPU, Qwen4 5.99 vs 6.07. Token choices differ from the CPU path in about 1 of 6
  positions: the GPU computes the dense layers with other kernels, and `Balanced` routing and sparse attention amplify the
  small differences (`Lossless` without `mneme-kv`: same top token 93.5%, KLD 0.013).
- **Docs:** GPU Assist is now described in the README, in [How it works](docs/HOW_IT_WORKS.md#3-gpu-assist-optional-never-more-than-2-gb-of-vram)
  and in [Benchmarks, section 9](docs/BENCHMARKS.md#9-gpu-assist-mnemonic-v67-v686): every preset of both models at
  8K / 32K / 128K, the planner's VRAM estimate against the measured VRAM, and what the 2 GB ceiling costs.

Full history: [UPDATES.md](https://github.com/TheRofli/mnemonic/blob/main/UPDATES.md).

Files: mnemonic-setup-v6.8.7.exe (installer), mnemonic-win64-v6.8.7.zip (portable), SHA256SUMS.txt.
