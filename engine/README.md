# mnemonic (engine)

The inference engine of `mnemonic`: `llama.cpp` with the MoE expert streaming, the expert cache, `mnemo-kv` and the
models and kernels below. `llama-server --version` and the server's `/props` (`engine`) name the build.

## 1.0.7 (app v9.8.0): NVFP4 experts and looped models in the expert cache

- `llama.cpp-752103e95-mnemonic-engine-1.0.7.patch` - the whole engine as one `git diff --binary` against upstream
  `llama.cpp` `752103e95`, every source file included; it replaces the 1.0.6 patch. Apply it alone: the patches and
  files further down are the v9 engine on `401563f` (`b12499`).
- `--version`: `mnemonic-engine 1.0.7 (llama.cpp 752103e95)`.
- **Experts stored as NVFP4** (Inkling 2). Vulkan multiplies this type only together with a scale, so its layers stayed out of the
  cache and every token read their experts over PCIe. The cache now multiplies with a scale of 1 and applies each selected
  expert's own scale to the result. Inkling-2-Mini `UD-Q3_K_XL`, RTX 4070 SUPER: 11.0 -> 48.1 tok/s, llama.cpp's own split 32.9.
- **A looped core.** Inkling 2 runs 12 of its 24 layers three times. The passes of a layer share its banks and its use counts
  instead of a bank for every pass.
- **The precision a weight asks for reaches the product** when a scale follows it. Against the same engine without the cache the
  KL divergence is 0.000000 over 4,096 tokens (largest 0.000054); without this it was 0.0098.
- **The scale of the down projection goes into the routing weights**, so the product, the weighting and the sum stay one shader:
  Inkling-2-Mini 48.1 -> 49.4 tok/s, Gemma 4 26B-A4B stays within the noise (122.6, then 130.4 and 124.1).

## 1.0.6 (app v9.6.0): more models in the expert cache

- Based on upstream `llama.cpp` `752103e95`; part of the 1.0.7 patch above.
- **Experts with a scale of their own** (Gemma 4 26B-A4B keeps one factor per expert): the cached and the copied experts are
  multiplied by it in the order the cache holds them. Before, the cache crashed at the first token. Against the same engine
  without the cache the KL divergence is 0.000000 over 4,096 tokens (largest 0.000068), the perplexity is the same.
- **A tensor scaled at its input stays out of the cache**, and its layer runs as upstream runs it.
- **The prompt rebalance counts the experts that fit.** With layers of different size (Nemotron 3.5 Bolt 74B) it read past the
  end of its list after the first prompt.
- **Saved prompts and a model's own draft block.** The last rows of a turn wait for the next draft (one decode less a step). They
  now go into the draft context before a slot's state is saved, and rows of another conversation never reach a restored one.
  Before, going back to an earlier long chat, or asking it again after a restart, could end in `failed to process speculative
  batch`. States saved by 1.0.5 load too: the draft block starts over from the new tokens.
- A crash writes its address, module and call stack to the log.

## 1.0.5 (app v9.5.0): the expert cache runs on the GPU

- Based on upstream `llama.cpp` `752103e95`; part of the 1.0.7 patch above.
- **The device runs the cache** (`LLAMA_MEC_GPU=0`: the host, as before). One small shader per layer looks the selected
  experts up, gives every missed one the slot of the coldest cached expert and updates the use counts; the missed
  experts are then copied straight into their slots. Before, the host counted the experts between steps and swapped a
  few of them, and every step gathered its misses into a buffer of their own.
- **One pass over the banks** (`LLAMA_MEC_ONE_PASS=0`: the hits and the misses apart). After the copies every selected
  expert has a slot, so a layer is one product and Vulkan can fuse it: gate and up in one kernel, down with the
  weighted sum of the experts.
- **The copies run beside the matmuls** (`GGML_VK_MEC_SPREAD=0`: in one pass). A copy over PCIe leaves the GPU's memory
  bandwidth and shader cores free. It is cut into parts, each beside a large matmul and as long as that matmul takes; what
  is left runs before the experts are read. Few workgroups at a time (`GGML_VK_MEC_SPREAD_WG`, 16): with 64 or 128 the
  waiting shaders held the matmul back and nothing was gained. NemoChonk picks its experts from the state before a
  layer's attention, so its copies run beside the attention and the shared expert (`LLAMA_MEC_EARLY=0`: off):
  34.7 -> 40.1 tok/s.
- **A prompt copies only the experts it picked** (`LLAMA_MEC_PROMPT_GATHER=0`: all of the layer), and takes the cached
  ones from VRAM. A 9K-token prompt: Qwen4 UD-Q4_K_XL 1,330 -> 1,870 tok/s, NemoChonk 440 -> 755.
- **The prompt's other experts stream through a ring** (`LLAMA_MEC_STREAM=0`: gathered into a tensor first). Three slots of
  48 MiB (`LLAMA_MEC_STREAM_MIB`) in VRAM: each group of experts is copied, with no barrier, beside the matmul of the group
  before, also across the weights of a layer. Four workgroups of 1024 do the copy; more of them slow the matmul. The same
  text; a prompt is 5-10% faster.
- **Banks in the prompt's compute buffer** (`LLAMA_MEC_BORROW=0`: off). A decode step uses 5-13 MiB of the compute buffer
  that a large ubatch needs (762 MiB at `-ub 2048`, 3,042 at 8192 for NemoChonk). The banks of the last layers whose size
  fits live at its end. An ubatch that needs the space streams those layers from system memory and overwrites them; the next
  decode step fills them again. `-ub 8192` so costs no banks: NemoChonk's prompts 1,020 -> 1,450 tok/s at the same 42 tok/s
  of generation. The buffer has to be one allocation: above 1 GiB set `GGML_VK_SUBALLOCATION_BLOCK_SIZE=4293918720`, as the
  app does. `LLAMA_MEC_BORROW_CHECK=1` compares every slot with its expert after a fill.
- **Room for the driver.** With an MTP head and long prompts the NVIDIA driver takes up to 700 MiB more for the flash attention
  shader some time after the start; when it does not fit, that shader runs 6-30 times slower from system memory. The app
  sets `LLAMA_MEC_RESERVE_MIB` to 1950 for `-ub 8192` with an MTP head and 1380 without (the default stays 1100).
- **Experts past Windows' shared GPU memory stay pinned.** The driver gives write-combined memory up to half of the RAM;
  past it the engine takes cached host memory. NemoChonk UD-Q4_K_XL (44.6 GiB of experts, 80 GB of RAM) keeps all 28
  expert layers in reach of the GPU: 34.6 tok/s against 29.8 with six of them on the CPU.
- **Memory priority** (`VK_EXT_memory_priority`, `GGML_VK_DISABLE_MEMORY_PRIORITY`: off). With VRAM nearly full Windows
  moved a part of the model out at random: NemoChonk decoded at 23 instead of 30 tok/s in most starts, and Qwen4 fell to
  38 after a long document now and then. With a priority on the engine's buffers it is the same in every start.
- **Captured command buffers** from upstream (#34011), one per batch width, and one built graph per width
  (`LLAMA_GRAPH_SLOTS`, 4): with MTP the width changes at every step, and the graph was built again each time. A
  prompt's graphs are not captured (`GGML_VK_GRAPH_REPLAY_MAX_ROWS`, 64).
- Small inputs go into the command buffer instead of a blocking write each; the sampler is copied only when a draft is
  rejected; a product with a matrix of up to 4 x 4 (NemoChonk mixes three residual streams) has its own shader: 40.1 ->
  42.0 tok/s, a 7K-token prompt 755 -> 942 tok/s.
- Coopmat2 matmuls no longer use the 128 x 256 `f16` tile (`GGML_VK_F16_LARGE_TILE=1`): it made the driver take 867 MB of
  VRAM for registers at the first prompt.

**Quality.** The cache, the copies and the order of the work are exact: with the kernel fusion off the KL divergence
against 1.0.4 is 0.000000 (Qwen4 UD-Q4_K_XL, 2,044 positions, decoded three tokens at a time; the same for NemoChonk's early
routing and copies). The fused kernels round differently, as any other batch size does. Against an `f32` reference:

| Qwen4 UD-Q4_K_XL | KLD | Perplexity ratio |
|---|---:|---:|
| 1.0.4 | 0.0218 | 1.0007 |
| 1.0.4 with its own fusion off | 0.0211 | 1.0118 |
| 1.0.5 | 0.0223 | 1.0037 |

NemoChonk against its `f32` reference: 0.0007-0.0009 for every order and engine build tried. Qwen4's prompt path: 0.0160 with 1.0.4,
0.0159 with 1.0.5. The ring and the borrowed banks give the same
log-probabilities as banks of the same size without them. A layer with too few slots for one pass runs its hits and misses
apart with the unfused kernels, which round differently (0.01-0.04 on a token's log-probability on NemoChonk, as far from
`f32` as the fused ones).

## 1.0.4 (app v9.3.8)

- `--version`: `mnemonic-engine 1.0.4 (llama.cpp 752103e95)`.
- `LLAMA_MEC_CAP_MIB`: a ceiling on all the VRAM the engine holds. The engine notes the free memory of every GPU when
  the model starts to load; the expert cache's banks then take at most the ceiling less what the engine holds before
  them (that free memory less the free memory at that point) less `LLAMA_MEC_CAP_RESERVE_MIB` (default 512) and the
  prompt copy of the largest expert tensor. After the banks the engine took another 490-520 MiB (its compute buffers
  reserved again with the banks in the graph, the MTP draft context, the first prompt). RTX 4070 SUPER, Qwen4, 3 short
  turns, 2 interleaved rounds, against the app's former ask (the plan's banks less 448 MiB):
  - e6 Q3, 64K, ceiling 4608 MiB: banks 480 -> 1236 MiB, 43.4 -> 52.5 tok/s, VRAM peak 3776 -> 4524 MiB;
  - UD-Q4_K_XL, 16K, ceiling 6144 MiB: 38.3 -> 45.3 tok/s, VRAM peak 5007 -> 6046 MiB;
  - UD-Q4_K_XL, 16K, ceiling 8192 MiB: banks 3232 -> 4212 MiB, 47.7 -> 51.8 tok/s, VRAM peak 6995 -> 7973 MiB.

  The peaks are the whole GPU's use less the idle desktop's, with prompts of 8K tokens.

## 1.0.3 (app v9.3.7)

- `--version`: `mnemonic-engine 1.0.3 (llama.cpp 752103e95)`.
- A split prompt logs its selected experts per token, as a prompt read in system memory does, and the prompt
  rebalance counts them per token. Counted per ubatch, many experts tied at the top and twice as many were swapped in.
  6 short chat turns (64 tokens each), packaged 1.0.2 and 1.0.3 interleaved, 3 rounds each, generation tok/s:
  gpt-oss-20b 78.3 -> 82.5, GLM-4.7-Flash 49.0 -> 50.0, Qwen4 UD-Q4_K_XL + MTP 67.7 -> 68.6 (NemoChonk 23.8 -> 24.1,
  one round). Their prompts are 0-5% slower (gpt-oss 167 -> 158 tok/s, Qwen4 85.9 -> 81.6, GLM 75.5 -> 75.4): the
  banks keep less of the previous prompt.
- Below `LLAMA_MEC_PROMPT_COPY`, a batch copies its layers instead of splitting when its split ubatches would gather
  more experts than the copy reads (the distinct experts of an ubatch under uniform routing, times the miss share of the
  recent decode windows, against all experts of a layer). granite-4.0-h-small (72 experts, 10 used) copies from about
  25 tokens: prompts of 60-83 tokens 34.1 -> 46.5 tok/s. The other models keep splitting, as measured faster for them
  (copy from 16 tokens vs split: Qwen4 49 vs 82 tok/s, GLM 61 vs 75, gpt-oss 112 vs 157, NemoChonk 27 vs 39).

## 1.0.2 (app v9.3.6)

- `--version`: `mnemonic-engine 1.0.2 (llama.cpp 752103e95)`.
- Short prompts on the expert cache (`LLAMA_MEC_SPLIT=N`, off by default; the app sets 8). A prompt of 9 to 127
  tokens read every expert it selected in system memory over PCIe, and ran at 40-45 tok/s on Qwen4. Now it runs in
  ubatches of N tokens, which take the decode path: cached experts are read in the VRAM banks, only the missed ones are
  gathered. `LLAMA_MEC_SPLIT_MAX` bounds it (default `LLAMA_MEC_PROMPT_COPY`, 128); longer prompts keep the layer copy.
  The experts such a prompt used are counted per ubatch, and the first decode step after it moves the most used into
  the banks, as after a prompt read in system memory. 8 short chat turns (25-120 tokens), 160 tokens each, mean tok/s:

  | Model | Prompt | Generation |
  |---|---|---|
  | Qwen4 UD-Q4_K_XL + MTP | 43.7 -> 75.3 | 65.3 -> 66.1 |
  | gpt-oss-20b MXFP4 | 58.6 -> 138.1 | 87.3 -> 85.6 |
  | GLM-4.7-Flash UD-Q4_K_XL | 34.9 -> 61.9 | 49.8 -> 49.7 |
  | NemoChonk-Nano-95B-A7B UD-Q4_K_XL | 30.1 -> 34.8 | 23.3 -> 24.7 |

  The output changes as with any smaller ubatch: Qwen4's KLD against the same run at `-ub 512` is 0.019 over 8 x 512
  tokens, as for a model fully on the GPU with no expert cache at `-ub 8` (0.018).
- A long prompt ends in such a short batch too (what is left past each 2048 tokens), and it is split the same way.
  Qwen4 UD-Q4_K_XL + MTP, 12 turns of 2K tokens: prompt 1040 -> 1229 tok/s, generation 73.2 tok/s (73.1-74.1 before).
- With `LLAMA_MEC_SPLIT` the warmup also runs batches of 1 to 8 tokens. A split prompt ends in a batch of any width,
  and the first prompt of each new width built its Vulkan pipelines: a 35-token prompt took 0.78 s instead of 0.52 s,
  and 3-4 s with a newly installed engine. GLM-4.7-Flash, 8 short chat turns: prompt 62 -> 71 tok/s, none below 64.
- `GGML_VK_SHADER_CACHE=<folder>` keeps the SPIR-V that the engine compiles at run time, one file per shader, keyed by the
  preprocessed source and the compile settings (the app sets `%LOCALAPPDATA%\mnemonic\shader-cache`). Every start
  compiled its pipelines again: GLM-4.7-Flash, 58 pipelines in 1.6-1.7 s, nearly all of it in Shaderc, the same on the
  second start. From the cache they take 0.1 s, and the model loads in 10.3 s instead of 12.8 s.

## 1.0.1 (app v9.3.2)

- `--version`: `mnemonic-engine 1.0.1 (llama.cpp 752103e95)`.
- `POST /mnemo/exit` answers `{"exiting":true}` and shuts the server down as Ctrl+C does: the engine frees its model,
  its contexts, VRAM and the host memory pinned for the GPU itself. The app stops the engine this way. Killed instead,
  an engine holding Qwen4's experts pinned for the GPU (14 GB, OVERLOAD) left Windows to release that memory at once,
  and the whole PC stopped for 14.5 s (a high-priority thread did not run for 14471 ms); with the orderly exit the
  engine was gone in 1.8-2.0 s and that thread never waited longer than 0.7 s.
- `POST /mnemo/gpu` (GPU IdleBoost) on a context whose scheduler is shared with an MTP or draft context aborted the
  engine (`GGML_ASSERT` in `sched_new`). With a shared scheduler it now switches op offload on that scheduler and
  keeps its buffers: 50 switches 1-4 s apart over 15 replies, no crash.

## 1.0.0 (app v9.3.0): rebased onto `llama.cpp` `752103e95`

- The engine became one patch against upstream `llama.cpp` `752103e95` (now the 1.0.7 patch above).
- `--version`: `mnemonic-engine 1.0.0 (llama.cpp 752103e95)`.
- Deferred MTP catch-up (`LLAMA_MTP_DEFER`, default on, `0` restores the old order): the rows of a verify batch that
  the MTP head still has to see are kept on the host and decoded inside the next draft step instead of a step of their
  own. Same tokens.
- The expert cache uploads its slot and miss maps and its use clock from pinned memory (`LLAMA_MEC_PIN`, default on,
  `0` restores pageable uploads). From pageable memory every upload ended in a full device sync, one per layer whose
  bank changed. Same tokens.
- Vulkan flash attention's sparse path is off (`GGML_VK_FA_SPARSE=1` turns it on). Over a 128K context it needed about
  1.2 GB more VRAM while the prompt was read, after the expert cache had filled VRAM, and Qwen4 `UD-Q3_K_XL` + MTP fell
  to 39.5 tok/s. With the dense path the expert cache keeps its 1100 MiB headroom and its planned banks, and at 16K
  and 32K the two paths are within noise.
- Vulkan keeps the node order of prompt-sized graphs (attention or matrix products of 64 rows or more); upstream
  reorders every graph. Reordered, mneme-1 Q4's prompt graph at 32K took ~800 MB more VRAM from the driver and, in most
  runs, read the prompt ~10 times slower past 20K tokens. Generation steps are still reordered.
  `GGML_VK_GRAPH_OPTIMIZE_MAX_ROWS=N` sets the limit (0: reorder every graph).
- Profiles, all off by default: `LLAMA_STEP_PROF=1` splits a server generation step (draft, decode, speculative
  bookkeeping, sampling); `LLAMA_DECODE_PROF=N` splits `llama_decode` of each context every N calls (preparation,
  expert-cache tick, graph build or reuse, inputs, submit, output, sync); the expert cache's stats line gives its host
  time per decode step.
- Vulkan pipelines are compiled when first used, so a model's first load takes 2-4 s longer than with the v9 engine.

### Build (Windows x64, LLVM `clang-cl` + Ninja, Vulkan SDK for the GPU builds)

```powershell
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 752103e95
git apply --whitespace=nowarn ..\engine\llama.cpp-752103e95-mnemonic-engine-1.0.7.patch
cmake -S . -B build-clang-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang-cl.exe -DCMAKE_CXX_COMPILER=clang-cl.exe -DCMAKE_LINKER=lld-link.exe `
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON `
  -DGGML_LLAMAFILE=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
  -DLLAMA_BUILD_MTMD=OFF -DGGML_OPENMP=ON -DGGML_VULKAN=ON
cmake --build build-clang-vulkan --target llama-server
```

The app ships four profiles: `-DGGML_OPENMP=ON -DGGML_VULKAN=ON` (`llama-server-clang-vulkan.exe`),
`-DGGML_OPENMP=OFF -DGGML_VULKAN=ON` (`llama-server-noomp-vulkan.exe`), `-DGGML_OPENMP=ON` (`llama-server-clang.exe`)
and `-DGGML_OPENMP=OFF` (`llama-server-noomp.exe`).

## v9: the engine on `llama.cpp` `401563f` (`b12499`)

This section and the build steps at the end describe the engine before 1.0.0. The current engine is the 1.0.7
patch above; it carries mnemo-kv 6.0 (v9.2).

Source files and patches implementing Win32 Direct I/O IOCP MoE expert streaming, Cache-Aware Runtime Turbo Tail-Skip, Prefill-LFU warmup, `MiniCPM5-15B-A2.5B` (`minicpm5_moe`), `Nanbeige4.3-3B` + `DFlash2` CMR + Speculative Cascades, `kq256` (`Q4_K`/`Q3_K`/`Q6_K`), and integrated `mnemo-kv v5.2` (generalized Vulkan GPU Sparse Attention across 5 head-group profiles, multi-token `n=1..8` speculative verification, per-layer `HostStore` slices up to 256K, `K8V4`, Score-Adaptive pruning, Native QSA + MTP) atop `llama.cpp` (`b12499`).

## Layout

- `ggml-moe-ssd.h` / `ggml-moe-ssd.cpp` — 4-thread Win32 IOCP `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` Direct I/O streaming engine, fixed pre-touched per-layer LFU pool, `QD=6` ring prefill, Prefill-LFU warmup, and hot-mask query for Cache-Aware Turbo. v8.1: dual-drive reads from a byte-identical copy of the model on a second NVMe (`LLAMA_MOE_SSD_MIRROR_DIR`, `LLAMA_MOE_SSD_MIRROR_FRAC`, default 0.5, spread by a hash of layer/expert/slice) and an expert-routing trace for cache studies (`LLAMA_MOE_TRACE=file`).
- `minicpm5-moe.cpp` — `MiniCPM5-15B-A2.5B` architecture implementation (`ARGSORT -> ffn_shexp` overlap).
- `llama-mnemo-kv.h` / `llama-mnemo-kv.cpp`, `llama-mnemo-kv-vk.h` / `llama-mnemo-kv-vk.cpp`, `mnemo_kv/`, & `mnemo_kv_vk/` — Integrated [`mnemo-kv v5.2`](https://github.com/TheRofli/mnemo-kv) sparse KV engine (`K8V4`, `Q8_0`, Native QSA, speculative MTP `n<=4` & DFlash2 `n<=8`, parallel decode pool + split-K AVX2 + generalized Vulkan GPU sparse attention `LLAMA_MNEMO_KV_GPU=1` with 5 compiled SPIR-V profiles `p32_2`/`p48_8`/`p32_4`/`p32_8`/`p64_8`, zero-wipe speculative rollback, and per-layer `HostStore` descriptor slices supporting `128K–256K` past Vulkan's 4 GiB SSBO cap).
- `kq256_avx2.patch` — bit-exact fused multi-token `Q4_K` / `Q3_K` / `Q6_K` AVX2 dot products (`kq256`, `nt = 2..8`) and their dispatch in `ggml-cpu`.
- `dflash2_gpu_kv.patch` — keeps `DFlash`/`DFlash2` draft KV cache on GPU when `-ngld > 0` (`LLAMA_DRAFT_KV_OFFLOAD`, default on) and adds bounded sliding+sink (`sink=64`) draft KV compression (`LLAMA_DFLASH_MAX_KV`, e.g. `4096` cuts 128K DFlash2 VRAM by `~632 MiB` with zero acceptance loss).
- `spec_cascades.patch` — Speculative Cascades (`LLAMA_SPEC_CASCADE_GAP`, `LLAMA_SPEC_CASCADE_PMIN`, default `0.0` = 100% bit-exact lossless) for Balanced/Turbo speculative deferral on dense/looped models (`Nanbeige4.3-3B`).
- `quality_v811.patch` - chat quality (v8.1.1, apply after `spec_cascades.patch`): DRY acts on the reasoning only and stops once `</think>` is generated (`LLAMA_DRY_REASONING_ONLY=0` restores it), a second `</think>` is banned in the answer, speculative cascade deferral refuses draft tokens that DRY, that rule or a logit bias would push down, request field `mnemonic_ban_cjk` bans every token carrying CJK ideographs / kana / Hangul / fullwidth forms (cached per vocab, reported as a flag), and the legacy control token `<s>` is rendered as text (models write it for the literal `<s>`, e.g. regex group names). Also: the bounded DFlash/DFlash2 draft KV (`LLAMA_DFLASH_MAX_KV`) starts over when the server keeps only a prompt prefix after a reply longer than its window (it used to be left with its 64-token sink and a gap, and every later request on the slot failed with `inconsistent sequence positions`).
- `prefill_only_tail_skip.patch` — `LLAMA_MOE_TAIL_PREFILL_ONLY=1`: expert tail-skip on prefill batches only (opt-in, off by default).
- `prompt_cache_disk.patch` — `--cache-disk` NVMe tier of the llama-server prompt cache (persistent, LCP lookup across restarts).
- `mnemo_kv_state.patch` — persistent mnemo-kv state for llama-server slot save/restore (prefix snapshots); apply after the main patch.
- `slot_pin_cache_fix.patch` — llama-server consults the prompt cache for an empty slot pinned with `id_slot`; apply after `prompt_cache_disk.patch`.
- `gpu_mode.patch` — GPU Assist (Vulkan): the LM head is never op-offloaded and `LLAMA_N_OUTPUTS_MAX` caps the worst-case outputs per batch, which cuts the GPU compute buffer of prompt weight streaming (MiniCPM5 ub 512: 613 -> 318 MiB peak; Qwen4: 1097 -> 367 MiB) and the CPU compute buffer (MiniCPM5 276 -> 137 MiB, Qwen4 516 -> 111 MiB); `llama_set_op_offload()` + `POST /mnemo/gpu {"enabled": bool}` switch weight streaming between batches and free the GPU buffers and the Vulkan scratch buffers (GPU IdleBoost); expert tail-skip keeps exact routing for batches of 32+ tokens while they can be streamed to the GPU.
- `decode_sync.patch` — fewer CPU<->GPU waits while generating: a split that runs on the CPU reads all its inputs computed on the GPU with async reads and one synchronize (before: one synchronous round trip per input, 3 per layer in MoE decode with the experts on the CPU; `GGML_SCHED_BATCH_READS=0` restores it), and op offload applies only to ubatches of 32+ tokens (`ggml_backend_sched_set_op_offload()`; `LLAMA_OP_OFFLOAD_MIN_TOKENS=0` restores the old behaviour, which sent Qwen4's per-head gated norm to the GPU on every generated token). Dense-on-GPU generation: MiniCPM5 26.2 -> 36.4 tok/s, Qwen4 23.5 -> 32.6; Qwen4 with `-ngl 0`: 9.1 -> 10.4.
- `kv_in_ram.patch` - GPU Assist with the KV cache in RAM (`-nkvo`): `LLAMA_RS_OFFLOAD=1` keeps the recurrent / linear-attention states of GPU layers in VRAM, next to their layer (stock llama.cpp sends them to RAM with the KV cache, so every linear-attention layer on the GPU handed off to the CPU and back for its state update), and Qwen4's QSA indexer cache ops run on the CPU next to their cache (before, the scheduler copied the whole indexer cache view, 63 MiB per layer at 128K, to the GPU twice per layer and token). Qwen4 at 128K with the head and the last 30 blocks on the GPU (1.95 GB): 7.0 -> 17.2 tok/s (11.4 on the CPU alone), prompts 79 -> 455 tok/s.
- `kv_split_mtp.patch` - GPU Assist v6.8.8: three-tier KV (`LLAMA_KV_GPU_LAYERS=N` with `-nkvo` keeps the KV cache of the last N layers in VRAM, `LLAMA_MNEMO_KV_SPLIT=1` lets `mnemo-kv` serve the other layers while some KV caches are on the GPU; its state save / load covers both); with the KV cache in RAM the flash-attention path runs attention next to it (it copied the whole cache view to the GPU), and Qwen4's index pooling stays next to its cache too (`LITE` at 128K: 413 -> 335 MiB, `GENERATE`: 1412 -> 1310 MiB); `LLAMA_MTP_OP_OFFLOAD=0` keeps an MTP context against the target model from reserving its own expert staging buffers, and Qwen4's MTP graph drops the rows without output before its MoE (same drafts). Qwen4's built-in MTP: 286 -> 9.5 MiB of compute buffer at 128K; `MAX` 19.4 -> 24.4 tok/s at 8K.

- `longctx_decode.patch` - long-context decode (v7.0.0): `GGML_SCHED_PROF=N` split profiler; O(n) CPU `top_k` with AVX2 threshold pre-filter; row-indexed zero-copy `ggml_lightning_indexer_rows` with 64-key F16C tiles and 2-token fusion; O(1) bitmap fast path in `set_input_kpool`; Qwen4 MTP QSA row-indexed attention (`LLAMA_QSA_ROWS`) and single-handoff GPU→CPU layer order; Vulkan `GGML_OP_CUSTOM` hook (`ggml_backend_vk_set_custom_op_handler`) for native single-split GPU sparse attention (`LLAMA_MNEMO_KV_GPU=1`); `llama_kv_cache::state_clear` guard for `mnemo-kv` dummy tensors on incompatible snapshot recovery.
Apply order: `moe_ssd_llama_b12499.patch`, `kq256_avx2.patch`, `mnemo_kv_state.patch`, `prompt_cache_disk.patch`, `slot_pin_cache_fix.patch`, `prefill_only_tail_skip.patch`, `gpu_mode.patch`, `decode_sync.patch`, `kv_in_ram.patch`, `kv_split_mtp.patch`, `longctx_decode.patch`, `dflash2_gpu_kv.patch`, `spec_cascades.patch`, `quality_v811.patch`.
- `moe_ssd_llama_b12499.patch` — Unified patch against upstream `llama.cpp` commit `b12499` (Dynamic Tail-Skip, Cache-Aware Cold Tail-Skip, `k2 = k_train` renormalization, `FR-Spec 65k d2t`, split-GGUF `mmap` isolation, `op_offload` guard).

## v9.0: the whole engine as one patch, and the expert cache

- `llama.cpp-401563f-mnemonic-v9.0.patch` - the complete engine state as one `git diff --binary` against upstream
  `llama.cpp` `401563f` (tag `b12499`): every patch above plus v9.0. Apply it alone instead of the list above, then copy
  the source files (step 3 below, plus `llama-mec.{h,cpp}` into `src/` and `mec-test/` into `tools/`).
- `llama-mec.h` / `llama-mec.cpp` - mnemo expert cache (Vulkan, OVERLOAD): routed experts in the pinned host buffer type
  `Vulkan0_Sysmem` (`-ot exps=Vulkan0_Sysmem`), the hottest experts of every layer in per-layer VRAM banks, looked up on
  the GPU; misses are gathered from pinned RAM in the same `mul_mat_id`, so the output is bit-exact whatever the banks
  hold. Banks are swapped while generating (window 8 tokens, 8 swaps per layer, 128 per window) and rebalanced after each
  prompt; the learned profile is written to `LLAMA_MEC_PROF_OUT`. Variables: `LLAMA_MEC_MIB`, `LLAMA_MEC_PROF`,
  `LLAMA_MEC_PROF_OUT`, `LLAMA_MEC_WINDOW`, `LLAMA_MEC_DECAY`, `LLAMA_MEC_HYST`, `LLAMA_MEC_SWAPS`,
  `LLAMA_MEC_SWAPS_LAYER`, `LLAMA_MEC_SWAPS_PROMPT`, `LLAMA_MEC_MAX_TOKENS`, `LLAMA_MEC_DYNAMIC`, `LLAMA_MEC_GATHER`.
  Prompt batches of `LLAMA_MEC_PROMPT_COPY` tokens or more (default 128, 0 = off; v9.0.1) copy each layer's experts to
  the device once (`get_rows` of their raw bytes) and run the same `mul_mat_id` there; smaller ones read system memory.
  Also fixed: the Vulkan `get_rows` on I32 rows longer than 512 values copied only the first half.
- `mec-test/` - checks the cache against the plain run token by token.
- `profiles/qwen4_mec.prof` - the bundled starting profile of the Qwen4 experts a chat keeps hot.

## v9.1 (in the same patch)

- Gated delta net: the recurrent state is written in place (`GGML_VK_DISABLE_GDN_INPLACE=1` restores the copy); bit-exact.
- Expert misses are gathered in 16-byte words, `vulkan-shaders/get_rows_x4.comp` (copy it into
  `ggml/src/ggml-vulkan/vulkan-shaders/`; `GGML_VK_DISABLE_GATHER_X4=1` restores the 4-byte gather); bit-exact.
- The expert cache's first fill without a profile spreads the banks over every layer, at least `n_used` experts each.
- `qwen4exp`: an MTP head given as an extra shard (`--shard mtp-*-shared-*.gguf --override-kv
  qwen4exp.block_count=int:N+1,qwen4exp.nextn_predict_layers=int:1`) takes the trunk's QSA pooling ratio, as Qwen4's own
  MTP block does, then drafts with `--spec-type draft-mtp`.
- `profiles/qwen38_mec.prof` - the bundled starting profile of Qwen3.8-Flash-Next.
- v9.1.1: the expert cache sizes its banks from the device memory that is free once the context has reserved its
  compute buffers (a first `sched_reserve` without the cache, then the banks, then the reserve with them), less the
  prompt copy of the largest expert tensor and `LLAMA_MEC_RESERVE_MIB` of headroom (default 1100; negative: no cap).
  `LLAMA_MEC_MIB` above that is cut, with a warning, instead of spilling VRAM into shared memory.
- v9.2: `LLAMA_MOE_SSD_MIRROR_DIR` also takes a sparse copy that holds only some expert slices (the second-drive
  accelerator). The engine lists its allocated ranges once (`FSCTL_QUERY_ALLOCATED_RANGES`) and reads a slice from it
  only if the slice lies inside one, from the drive with fewer slices in flight; a whole copy is read as before
  (`LLAMA_MOE_SSD_MIRROR_FRAC`). A copy older than the model file, or sparse without a hole, is not used.
- v9.2: mnemo-kv 6.0 mode D, `LLAMA_MNEMO_KV_PAGE_FRAC`: the CPU path's page caps grow with the context, to that
  share of its complete pages (`LLAMA_MNEMO_KV_MAX_PAGES`), 1.5x that for the expansion cap and 1/6 for the floor,
  never below the fixed caps; 0 (the default) keeps the fixed caps.

## Build the v9 engine from source (`b12499`; the current 1.0.4 build is above)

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
