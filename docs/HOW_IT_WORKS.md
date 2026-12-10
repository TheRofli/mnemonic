# How `mnemonic` Works

`mnemonic` is engineered for one underserved hardware target: **running 15B–80B+ Mixture-of-Experts models on a regular 16 GB Windows PC using CPU + NVMe SSD, with zero UI freezes while your browser and IDE stay open.** A GPU is optional: GPU Assist uses at most 2 GB of any Vulkan GPU ([section 3](#3-gpu-assist-optional-never-more-than-2-gb-of-vram)).

---

## 1. Why Standard `mmap` Fails on Windows 16 GB PCs

When a `20–45 GB` GGUF model spills out of RAM, stock `llama.cpp` and `mmap`-based wrappers (`Swap-MoE`) rely on Windows virtual memory page faults (`CreateFileMapping` / `PrefetchVirtualMemory`). Under real 16 GB memory pressure (`89–94%` memory load):
- Windows OS page eviction fights user-space prefetching, driving **`110K–215K` hard page faults/s**, **`8–9 GiB` Standby RAM bloat**, and **`200–338 ms` UI freezes**.
- Worse, opening `CreateFileMapping` (`mmap`) on a file simultaneously read with `FILE_FLAG_NO_BUFFERING` forces `ntfs.sys` to serialize `QD=6` NVMe reads down to `QD=1` (`-2.4×` throughput).

## 2. The `mnemonic v6.1` Direct I/O Architecture

1. **Zero-`mmap` Win32 IOCP Direct I/O (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`):**
   - 4 dedicated I/O worker threads stream cold routed experts straight from unmodified GGUF files (`3slice_QD6 == 1blob_QD2`, zero GGUF repacking) at up to **`2.36 GB/s`** with **`0` OS page-cache pollution**.
   - **Prefill Ring (`QD=6`, `N_PREFILL_RING=12`) + `ub=2048`:** Cuts 4K prefill SSD reads by **`2.8×–3.8×`** and reduces prefill I/O stall by up to **`18.9×`** (`0.0 ms` on `MiniCPM5`).
2. **Fixed Pre-Touched Per-Layer LFU Pool + Prefill-LFU Warmup:**
   - Allocates a strictly bounded `VirtualAlloc` pool (`4–8 GiB` total Working Set) so Windows Standby RAM stays tiny (`8×–16×` smaller than `mmap`).
   - Bounded Prefill-LFU seeding (`[0.5..2.0]` + `0.65×` decay per ubatch) keeps prompt-tail experts hot and lets decode tokens promote quickly (`+5.2%` free lossless 4K decode on `Qwen4`).
3. **Runtime Modes on the Exact Same `Q4` Model (`Lossless` / `Balanced` / `Turbo`):**
   - **Lossless:** All `k_train` experts computed, **100% SHA-256 bit-exact** (`100+` verified runs across `MiniCPM5`, `Qwen4`, `LFM2.5`, `Qwen3.6`, `Qwen3-Next-80B`).
   - **Balanced (`Dynamic Tail-Skip` + `k2 = k_train` renormalization):** Drops only low-probability router tail experts per token while preserving the exact `k_train` probability denominator (`arXiv:2609.04575`) — **`-45.4%` lower KLD** than static top-k and **`75×` lower KLD** than `Swap-MoE --expert-fixation`.
   - **Turbo (`Cache-Aware Cold Tail-Skip` on the exact same `Q4` file):** Queries the live RAM-resident expert mask (`ggml_moe_ssd_query_hot_mask`) to keep cheap RAM-cached experts while pruning cold NVMe tail misses (`Qwen4` `9.4–9.5 tok/s` with only **`+0.96%` ΔPPL**, up to `10.0 tok/s` on `Turbo-B`; `MiniCPM5` enforces `cold_min_k >= 8` for clean KLD).
4. **Zero-Lag 50% CPU Thread Locking:**
   - Dual-channel DDR4-3200 (`~40 GB/s`) saturates at **4–5 threads** (`-t 4` `noomp --prio -1 --poll 50` on narrow experts; `-t 5` `clang-omp KMP_BLOCKTIME=1` on wide-dense/speculative models), leaving 30–50% of CPU cores free → **`0` Windows UI frame drops `> 16.6 ms`**.
5. **Integrated [`mneme-kv v2.1`](https://github.com/TheRofli/mneme-kv) (`4K–256K` Sparse KV-Cache):**
   - `GQA+Token-Tiled AVX2` + `K8V4` (`28 KiB` pages, `2.29×` smaller than FP16) + `Quest alpha=0.25 + (b+1)` co-fetch + Score-Adaptive pruning + Native QSA & MTP `n<=4` → **`18/18` (`100.0%`) real `16K–32K` RULER** and up to **`3.06×` faster 32K decode**.

---

## 3. GPU Assist (Optional, Never More Than 2 GB of VRAM)

`mnemonic` runs on the CPU alone. With a discrete Vulkan GPU (any vendor) the CFG screen offers four presets. Each has
a ceiling well below the card's size, so the desktop, 3D work or a game keep the rest of the card:

| Preset | Ceiling | What the GPU does |
| --- | ---: | --- |
| `LITE` | `384 MiB` | Reads prompts: batches of 128–256 tokens stream each layer's expert weights through the GPU. Generation stays on the CPU. |
| `PROMPT` | `768 MiB` | The same with batches of 1024–2048 tokens: faster prompts. |
| `GENERATE` | `1.5 GiB` | Holds the dense part of the model (attention, router, shared expert, output head). Routed experts stay in RAM / on NVMe and run on the CPU. |
| `MAX` | `2 GiB` | The same with more room: bigger prompt batches, more layers, or the KV cache as well. |

`GENERATE` and `MAX` take the first of these layouts that fits in 92% of the preset's ceiling:

1. **All dense weights and the KV cache in VRAM** (`f16`, else `q8_0`), attention on the GPU. `mneme-kv` is a CPU
   kernel, so it is off here. Short contexts, small dense parts (MiniCPM5: up to 16K in `GENERATE`, 32K in `MAX`).
2. **All dense weights in VRAM, KV cache and attention in RAM** (`-nkvo`), where `mneme-kv` keeps serving them, NVMe
   tier included. VRAM no longer depends on the context (MiniCPM5: `~1.05 GiB` at any context).
3. **The output head and the dense part of the last layers**, as many as fit, for models whose dense part does not fit
   (Qwen4: `2.4 GiB`). Their KV cache goes to VRAM where the CPU path runs without `mneme-kv` and that still keeps at least
   80% of the layers; otherwise it stays in RAM with `mneme-kv`. Qwen4: the last 26 of 41 layers with the KV cache in
   VRAM up to 8K, the last 27 with the KV cache in RAM from 16K on.
4. **Nothing fits:** the preset is locked, shows its own ceiling and, if a shorter context would fit, that context
   (`CONTEXT ≤8K`).

A layout is offered only when its forecast is at least 10% faster than generating on the CPU; otherwise the preset reads
`CPU AS FAST`. Each preset shows its forecast, and its tooltip says which layers are on the GPU.

The engine changes behind it are in [`engine/`](../engine/README.md): `gpu_mode.patch` (the output head is never
streamed, `LLAMA_N_OUTPUTS_MAX` cuts the worst-case output buffers, streaming can be switched off between batches),
`decode_sync.patch` (one CPU↔GPU wait per split instead of one per input; single-token batches stay where their weights
are) and `kv_in_ram.patch` (with the KV cache in RAM, Qwen4's linear-attention states stay on the GPU with their layer and
its QSA indexer runs on the CPU next to its cache: `7.0 → 17.2 tok/s` at 128K). Measurements:
[Benchmarks, section 9](BENCHMARKS.md#9-gpu-assist-mnemonic-v67-v686).

---

## 4. What Did NOT Work (Falsified Approaches)

We deliberately avoid complexity that failed controlled tests:
- **Neural MoE Prefetchers / Evictors:** Trained MLP prefetchers (`67.8–68.7%`) lost to zero-cost `Naive1L` (`76.5%` ID / `77.4%` OOD), and a FlashMoE-style MLP evictor added `~0.0 ms` over `LFU-decay`.
- **Dense Ultra-Low-Bit Models vs. Sparse MoE:** Dense ternary `27B` (`7.17 GiB/tok` active) ran at `3.3–3.9 tok/s` on DDR4-3200 — **`3.1×–4.5×` slower** than `MiniCPM5` in `4.0 GiB` RAM.
- **Online `Q4_K_8x8` Repacking on IOCP Misses:** Added `+24.6 ms/tok` under `LLVM 23.1.7 clang-cl` where native `Q4_K` already hits `98.4%` of `8x8` speed.
- **External 1B Dense Drafter on `top-16` Ultra-Sparse MoE:** Slowed `MiniCPM5` (`20.3 → 14.5 tok/s`) due to unique-expert explosion across batched draft verification.
- **Output Head in the Streaming Presets:** `+6%` generation for `489 MiB` at `ub 256` and `+2%` for `399 MiB` more at `ub 1024` (MiniCPM5): not worth a light preset's room.
- **Pinned Host Buffer for the Logits:** no measurable gain with the head on the GPU (Qwen4 `17.65` vs `17.12 tok/s`, within noise).
