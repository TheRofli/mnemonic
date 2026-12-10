
---

## 9. GPU Assist (mnemonic v6.7-v6.8.6)

**Raw JSON:** [`benchmarks/v686_gpu_assist_matrix.jsonl`](benchmarks/v686_gpu_assist_matrix.jsonl) · [`benchmarks/v686_gpu_assist_ceiling.jsonl`](benchmarks/v686_gpu_assist_ceiling.jsonl)

**Host:** as above plus an `RTX 4070 SUPER` (12 GB) through Vulkan. **Method:** `llama-server` started with exactly the
arguments and environment that `mnemonic v6.8.6` builds for each preset, with the engines from the release package;
`Balanced`, `mneme-kv K8V4` at a 20% RAM / 80% NVMe tier; four natural-text prompts of 2.1K-2.8K tokens, 160 new tokens
each, no speculative decoding, no prompt cache; generation and prompt speed are the mean of runs 2-4. VRAM is the
process's dedicated GPU memory after the runs, next to the planner's estimate. The PC was otherwise idle (no other
inference engine, more than 40 GB of RAM free).

<!-- BENCH_TABLE -->

- Every run stayed under its preset's ceiling (`GENERATE` 1.5 GiB, `MAX` 2 GiB). The largest estimate miss is MiniCPM5
  `MAX` at 8K (`ub 2048`): 1653 MiB measured against 1434 estimated, still within the ceiling.
- At 32K MiniCPM5's `MAX` still fits the KV cache in VRAM and generates 38.6 tok/s; `GENERATE`, with the KV cache in RAM,
  29.5. The difference is attention: on the CPU with `mneme-kv` versus on the GPU.
- Qwen4 with the KV cache in RAM at 128K, last 30 layers + head, before and after `kv_in_ram.patch`: 7.0 tok/s, 8.0 with
  the linear-attention states kept on the GPU, 17.2 with the QSA indexer run on the CPU next to its cache (CPU only: 11.4).
<!-- CEILING -->
