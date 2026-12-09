# `mnemonic` C++ Engine (`ggml-moe-ssd v6.1` + `mneme-kv v2.1`)

Source files and patch implementing Win32 Direct I/O IOCP MoE expert streaming, Cache-Aware Runtime Turbo Tail-Skip, Prefill-LFU warmup, `MiniCPM5-15B-A2.5B` (`minicpm5_moe`), and integrated `mneme-kv v2.1` (`GQA+Token-Tiled AVX2`, `K8V4`, Score-Adaptive pruning, Native QSA + MTP) atop `llama.cpp` (`b12499`).

## Layout

- `ggml-moe-ssd.h` / `ggml-moe-ssd.cpp` — 4-thread Win32 IOCP `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` Direct I/O streaming engine, fixed pre-touched per-layer LFU pool, `QD=6` ring prefill, Prefill-LFU warmup, and hot-mask query for Cache-Aware Turbo.
- `minicpm5-moe.cpp` — `MiniCPM5-15B-A2.5B` architecture implementation (`ARGSORT -> ffn_shexp` overlap).
- `llama-mneme-kv.h` / `llama-mneme-kv.cpp` & `mneme_kv/` — Integrated [`mneme-kv v2.1`](https://github.com/TheRofli/mneme-kv) sparse KV engine (`K8V4`, `Q8_0`, Native QSA, speculative MTP `n<=4`).
- `kq256_avx2.patch` — bit-exact fused multi-token `Q4_K` / `Q3_K` AVX2 dot products (`kq256`) and their dispatch in `ggml-cpu`.
- `prefill_only_tail_skip.patch` — `LLAMA_MOE_TAIL_PREFILL_ONLY=1`: expert tail-skip on prefill batches only (opt-in, off by default).
- `prompt_cache_disk.patch` — `--cache-disk` NVMe tier of the llama-server prompt cache (persistent, LCP lookup across restarts).
- `mneme_kv_state.patch` — persistent mneme-kv state for llama-server slot save/restore (prefix snapshots); apply after the main patch.
- `slot_pin_cache_fix.patch` — llama-server consults the prompt cache for an empty slot pinned with `id_slot`; apply after `prompt_cache_disk.patch`.

Apply order: `moe_ssd_llama_b12499.patch`, `kq256_avx2.patch`, `mneme_kv_state.patch`, `prompt_cache_disk.patch`, `slot_pin_cache_fix.patch`, `prefill_only_tail_skip.patch`.
- `moe_ssd_llama_b12499.patch` — Unified patch against upstream `llama.cpp` commit `b12499` (Dynamic Tail-Skip, Cache-Aware Cold Tail-Skip, `k2 = k_train` renormalization, `FR-Spec 65k d2t`, split-GGUF `mmap` isolation, `op_offload` guard).

## Build from Source (Windows x64, LLVM `clang-cl` + Ninja)

**Prerequisites:** Visual Studio 2022 Build Tools (Windows SDK), LLVM `clang-cl` + `lld-link` (tested with `23.1.7`), `cmake >= 3.24`, `ninja`.

1. Clone `llama.cpp` at commit `b12499` into `third_party/llama.cpp`.
2. Inside `third_party/llama.cpp`, `git apply` the patches in the order listed above (`moe_ssd_llama_b12499.patch` first).
3. Copy engine files into `third_party/llama.cpp`:
   - `engine/ggml-moe-ssd.h` → `ggml/include/` and `ggml/src/ggml-cpu/`
   - `engine/ggml-moe-ssd.cpp` → `ggml/src/ggml-cpu/`
   - `engine/minicpm5-moe.cpp` → `src/models/`
   - `engine/llama-mneme-kv.{h,cpp}` & `engine/mneme_kv/` → `src/`
4. Compile both optimal profiles:
   - **`build-mnemo-noomp`** (`-DGGML_OPENMP=OFF`) — fastest on narrow-expert models (`MiniCPM5-15B-A2.5B`, use `-nr --prio -1 --poll 50 -t 4`).
   - **`build-mnemo-clang`** (`-DGGML_OPENMP=ON`, run with `KMP_BLOCKTIME=1 -t 5`) — fastest on speculative / wide-dense models (`Qwen4-35B-A3B`, `LFM2.5-24B-A2B`).
