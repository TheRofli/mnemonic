# M1 — paged decode attention over K8V4 pages on Vulkan (2026-12-10)

Question (design doc *mneme-kv: three-tier KV cache*, milestone M1): can a Vulkan kernel attend over mneme-kv's
K8V4 pages, in mneme-kv's own page layout, fast enough that attention for one token stays ≤ 1 ms on an RTX 4070 SUPER?

## Setup

- `bench_paged_attn.cpp` (standalone, Vulkan 1.2, no ggml): MiniCPM5 shape — 28 layers, 32 query heads, 2 KV heads,
  head_dim 128, 32-token pages, one 13,312-byte chunk per page holding both KV heads (K plane of `BlockQ8KV`, then V
  plane of `BlockQ4KV`, exactly as `kv_engine.cpp` writes them; quantizers ported from `avx2_kernels.cpp`).
- Store: 4,096 page slots (54.5 MB) in VRAM with random K/V; per layer a random list of P slots (last page has 17
  valid tokens); random queries. One token = 28 layers, each a split-softmax attention pass plus a merge pass, with a
  barrier after each.
- Correctness: every output of every layer against an FP64 CPU reference that dequantizes the same page bytes.
- Timing: GPU timestamps around the 28 layers, 200 repetitions after 10 warm-ups, median and p90. GPU idle otherwise
  (`bench_clean.txt`; the earlier drafts ran next to the KLD jobs and are kept only as logs).
- Kernels: `paged_attn.comp` (v1, byte loads), `paged_attn2.comp` (v2, single pass, last workgroup merges: slower,
  dropped), `paged_attn3.comp` (v3, K rows read as 34 words per thread, the workgroup's V rows copied to shared memory
  first so the P·V loop never waits on global memory), `paged_reduce.comp` (merge pass for v1 and v3).

## Results (RTX 4070 SUPER, `bench_clean.txt`)

Max abs error vs FP64 ≤ 7.0e-7 (relative ≤ 1.9e-6) for every kernel, page count and workgroup size.

| pages per KV head | v1, best | v3, best (pages per workgroup) | v3 per layer | v3 effective read |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 628 µs | **259 µs** (2) | 9.2 µs | 69 GB/s |
| 96 | 976 µs | **354 µs** (4) | 12.6 µs | 101 GB/s |
| 144 | 1,415 µs | **575 µs** (4) | 20.5 µs | 93 GB/s |
| 192 | 1,639 µs | **623 µs** (4) | 22.3 µs | 115 GB/s |

Token time = 28 layers of attention for one decode step; p90 within 1% of the median in the clean run.

- **M1 passes:** 144 pages (Balanced's expansion cap) take 0.58 ms per token for all 28 layers, 192 pages 0.62 ms.
- For comparison, mneme-kv on the CPU spent 10.9 ms per token on attention in the 128K recheck (app plan, 6 threads,
  `kld_b_mkv_cpu.log`), plus ~21 ms of NVMe wait with 77% RAM hits — the GPU kernel is ~19× faster on the attention
  itself, before any transfer cost.
- Effective read is 70–115 GB/s, far from the card's memory bandwidth: at this size the time is per-layer latency
  (two dispatches and barriers, ~9 µs per layer at 48 pages), not bandwidth. Fusing the merge into the next op of the
  layer is the obvious next saving in the engine; v2 showed that merging inside one workgroup is not the way.

## Not covered

- Page selection (scoring the index) on the GPU, residency, PCIe copies (M2), integration into ggml / llama.cpp (M3).
- Other GPUs: only the RTX 4070 SUPER was measured; weak and integrated GPUs are M5.
- Real K/V: random data; the kernel's arithmetic does not depend on the values, and correctness is checked per value.

## Files

`paged_attn.comp`, `paged_attn2.comp`, `paged_attn3.comp`, `paged_reduce.comp`, `bench_paged_attn.cpp`, `build.bat`,
`bench_clean.txt` (the result), `bench_draft*_during_kld.txt` (drafts, GPU shared with other jobs).
