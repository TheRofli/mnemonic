# `mnemonic` C++ Engine (`ggml-moe-ssd v6.1` + `mnemo-kv v2.1`)

Source files and patch implementing Win32 Direct I/O IOCP MoE expert streaming, Cache-Aware Runtime Turbo Tail-Skip, Prefill-LFU warmup, `MiniCPM5-15B-A2.5B` (`minicpm5_moe`), and integrated `mnemo-kv v2.1` (`GQA+Token-Tiled AVX2`, `K8V4`, Score-Adaptive pruning, Native QSA + MTP) atop `llama.cpp` (`b12499`).

## Layout

- `ggml-moe-ssd.h` / `ggml-moe-ssd.cpp` — 4-thread Win32 IOCP `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` Direct I/O streaming engine, fixed pre-touched per-layer LFU pool, `QD=6` ring prefill, Prefill-LFU warmup, and hot-mask query for Cache-Aware Turbo.
- `minicpm5-moe.cpp` — `MiniCPM5-15B-A2.5B` architecture implementation (`ARGSORT -> ffn_shexp` overlap).
- `llama-mnemo-kv.h` / `llama-mnemo-kv.cpp`, `llama-mnemo-kv-vk.h` / `llama-mnemo-kv-vk.cpp`, `mnemo_kv/`, & `mnemo_kv_vk/` — Integrated [`mnemo-kv v5.1`](https://github.com/TheRofli/mnemo-kv) sparse KV engine (`K8V4`, `Q8_0`, Native QSA, speculative MTP `n<=4`, parallel decode pool + split-K AVX2 + Vulkan GPU sparse attention `LLAMA_MNEMO_KV_GPU=1`).
- `kq256_avx2.patch` — bit-exact fused multi-token `Q4_K` / `Q3_K` AVX2 dot products (`kq256`) and their dispatch in `ggml-cpu`.
- `prefill_only_tail_skip.patch` — `LLAMA_MOE_TAIL_PREFILL_ONLY=1`: expert tail-skip on prefill batches only (opt-in, off by default).
- `prompt_cache_disk.patch` — `--cache-disk` NVMe tier of the llama-server prompt cache (persistent, LCP lookup across restarts).
- `mnemo_kv_state.patch` — persistent mnemo-kv state for llama-server slot save/restore (prefix snapshots); apply after the main patch.
- `slot_pin_cache_fix.patch` — llama-server consults the prompt cache for an empty slot pinned with `id_slot`; apply after `prompt_cache_disk.patch`.
- `gpu_mode.patch` — GPU Assist (Vulkan): the LM head is never op-offloaded and `LLAMA_N_OUTPUTS_MAX` caps the worst-case outputs per batch, which cuts the GPU compute buffer of prompt weight streaming (MiniCPM5 ub 512: 613 -> 318 MiB peak; Qwen4: 1097 -> 367 MiB) and the CPU compute buffer (MiniCPM5 276 -> 137 MiB, Qwen4 516 -> 111 MiB); `llama_set_op_offload()` + `POST /mnemo/gpu {"enabled": bool}` switch weight streaming between batches and free the GPU buffers and the Vulkan scratch buffers (GPU IdleBoost); expert tail-skip keeps exact routing for batches of 32+ tokens while they can be streamed to the GPU.
- `decode_sync.patch` — fewer CPU<->GPU waits while generating: a split that runs on the CPU reads all its inputs computed on the GPU with async reads and one synchronize (before: one synchronous round trip per input, 3 per layer in MoE decode with the experts on the CPU; `GGML_SCHED_BATCH_READS=0` restores it), and op offload applies only to ubatches of 32+ tokens (`ggml_backend_sched_set_op_offload()`; `LLAMA_OP_OFFLOAD_MIN_TOKENS=0` restores the old behaviour, which sent Qwen4's per-head gated norm to the GPU on every generated token). Dense-on-GPU generation: MiniCPM5 26.2 -> 36.4 tok/s, Qwen4 23.5 -> 32.6; Qwen4 with `-ngl 0`: 9.1 -> 10.4.
- `kv_in_ram.patch` - GPU Assist with the KV cache in RAM (`-nkvo`): `LLAMA_RS_OFFLOAD=1` keeps the recurrent / linear-attention states of GPU layers in VRAM, next to their layer (stock llama.cpp sends them to RAM with the KV cache, so every linear-attention layer on the GPU handed off to the CPU and back for its state update), and Qwen4's QSA indexer cache ops run on the CPU next to their cache (before, the scheduler copied the whole indexer cache view, 63 MiB per layer at 128K, to the GPU twice per layer and token). Qwen4 at 128K with the head and the last 30 blocks on the GPU (1.95 GB): 7.0 -> 17.2 tok/s (11.4 on the CPU alone), prompts 79 -> 455 tok/s.
- `kv_split_mtp.patch` - GPU Assist v6.8.8: three-tier KV (`LLAMA_KV_GPU_LAYERS=N` with `-nkvo` keeps the KV cache of the last N layers in VRAM, `LLAMA_MNEMO_KV_SPLIT=1` lets `mnemo-kv` serve the other layers while some KV caches are on the GPU; its state save / load covers both); with the KV cache in RAM the flash-attention path runs attention next to it (it copied the whole cache view to the GPU), and Qwen4's index pooling stays next to its cache too (`LITE` at 128K: 413 -> 335 MiB, `GENERATE`: 1412 -> 1310 MiB); `LLAMA_MTP_OP_OFFLOAD=0` keeps an MTP context against the target model from reserving its own expert staging buffers, and Qwen4's MTP graph drops the rows without output before its MoE (same drafts). Qwen4's built-in MTP: 286 -> 9.5 MiB of compute buffer at 128K; `MAX` 19.4 -> 24.4 tok/s at 8K.

- `longctx_decode.patch` - long-context decode (v7.0.0): `GGML_SCHED_PROF=N` split profiler; O(n) CPU `top_k` with AVX2 threshold pre-filter; row-indexed zero-copy `ggml_lightning_indexer_rows` with 64-key F16C tiles and 2-token fusion; O(1) bitmap fast path in `set_input_kpool`; Qwen4 MTP QSA row-indexed attention (`LLAMA_QSA_ROWS`) and single-handoff GPU→CPU layer order; Vulkan `GGML_OP_CUSTOM` hook (`ggml_backend_vk_set_custom_op_handler`) for native single-split GPU sparse attention (`LLAMA_MNEMO_KV_GPU=1`); `llama_kv_cache::state_clear` guard for `mnemo-kv` dummy tensors on incompatible snapshot recovery.
Apply order: `moe_ssd_llama_b12499.patch`, `kq256_avx2.patch`, `mnemo_kv_state.patch`, `prompt_cache_disk.patch`, `slot_pin_cache_fix.patch`, `prefill_only_tail_skip.patch`, `gpu_mode.patch`, `decode_sync.patch`, `kv_in_ram.patch`, `kv_split_mtp.patch`, `longctx_decode.patch`.
- `moe_ssd_llama_b12499.patch` — Unified patch against upstream `llama.cpp` commit `b12499` (Dynamic Tail-Skip, Cache-Aware Cold Tail-Skip, `k2 = k_train` renormalization, `FR-Spec 65k d2t`, split-GGUF `mmap` isolation, `op_offload` guard).

## Build from Source (Windows x64, LLVM `clang-cl` + Ninja)

**Prerequisites:** Visual Studio 2022 Build Tools (Windows SDK), LLVM `clang-cl` + `lld-link` (tested with `23.1.7`), `cmake >= 3.24`, `ninja`.

1. Clone `llama.cpp` at commit `b12499` into `third_party/llama.cpp`.
2. Inside `third_party/llama.cpp`, `git apply` the patches in the order listed above (`moe_ssd_llama_b12499.patch` first).
3. Copy engine files into `third_party/llama.cpp`:
   - `engine/ggml-moe-ssd.h` → `ggml/include/` and `ggml/src/ggml-cpu/`
   - `engine/ggml-moe-ssd.cpp` → `ggml/src/ggml-cpu/`
   - `engine/minicpm5-moe.cpp` → `src/models/`
   - `engine/llama-mnemo-kv.{h,cpp}`, `engine/llama-mnemo-kv-vk.{h,cpp}`, `engine/mnemo_kv/`, & `engine/mnemo_kv_vk/` → `src/`
4. Compile both optimal profiles:
   - **`build-mnemo-noomp`** (`-DGGML_OPENMP=OFF`) — fastest on narrow-expert models (`MiniCPM5-15B-A2.5B`, use `-nr --prio -1 --poll 50 -t 4`).
   - **`build-mnemo-clang`** (`-DGGML_OPENMP=ON`, run with `KMP_BLOCKTIME=1 -t 5`) — fastest on speculative / wide-dense models (`Qwen4-35B-A3B`).
5. GPU Assist builds (optional): the same two profiles with `-DGGML_VULKAN=ON` (Vulkan SDK on the build machine; at run time only the GPU driver's `vulkan-1.dll` is needed), shipped as `llama-server-{noomp,clang}-vulkan.exe`. Prompt weight streaming: `-ngl 0 -ub <128..2048>` with `LLAMA_N_OUTPUTS_MAX=80`; dense layers + KV on the GPU: `-ngl 99 -ot exps=CPU -fa on`.
