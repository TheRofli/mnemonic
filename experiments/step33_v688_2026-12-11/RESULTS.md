# step33 — v6.8.8: Qwen4's own MTP, Qwen4 MAX 2.5 GB, three-tier KV, LITE fix, MTP-aware forecasts

Idle PC, RTX 4070 SUPER + Ryzen 7 5800XT, srv_bench.py (2.4K prompts, 160 new tokens, mean of runs 2-4, VRAM = peak
dedicated memory of the process). One arm at a time, except the runs marked CONTAMINATED: a second chain started too early
and overlapped (srv_*_CONTAMINATED.jsonl). Those runs were repeated.

## Built-in MTP (draft-mtp against the target model, no -md)

- First try (v6.8.7 engines, srv_mtp_self.jsonl): Q8 GEN 18.77 @ 1862, MAX 24.33 @ 2375; Q128 GEN 18.47 @ 2190, MAX
  21.12 @ 2642. That is +500 / +780 MiB at ub 512. --spec-draft-n-ubatch 64: MAX 2154 / 2296, GEN 2013 / 1860.
- What took VRAM (GGML_SCHED_DEBUG=2, _mtplog_dbg2.log): with -nkvo the MTP graph ran its flash attention on Vulkan
  with cache_k/v views (128 + 128 MiB at 128K) as split inputs. Its index pooling also ran on Vulkan, on 4 x 63 MiB
  row views. Compute buffer: 286 MiB at ub 64 (274 at ub 16, 374 at ub 256).
- Engine fixes (engine/kv_split_mtp.patch):
  1. FA output pinned to the CPU when the KV is in host memory.
  2. The pooling chain is on_cpu.
  3. LLAMA_MTP_OP_OFFLOAD=0.
  4. The MTP graph drops non-output rows before its MoE (crop_before_nextn).
  After all four: MTP compute buffer 9.5 / 11.4 MiB. The target's compute buffer also dropped, 306 -> 205 MiB (pooling).
  Drafts unchanged: acceptance 12/18 at 8K, as with v6.8.7.
- Clean A/B, same plans (srv_v688_nomtp.jsonl vs srv_v688_mtp_crop.jsonl):
  - 8K: LITE 11.66 -> 14.17; GEN 14.41 @ 1356 -> 18.48 @ 1572; MAX 19.37 @ 1879 -> 24.42 @ 2047.
  - 128K: LITE 12.56 -> 14.8; GEN 15.21 @ 1310 -> 17.81 @ 1467; MAX 18.34 @ 1743 -> 21.74 @ 1919.
  - CPU: 11.75 -> 13.36 at 8K; 128K 14.65 in the app plan.
  - Prompts: -4..-15%.
- LITE at 128K without MTP: 334 MiB (was 413). T2 fixed.

## Three-tier KV (MiniCPM5)

- -ngl N + -ot blk.=Vulkan0 (srv_split.jsonl) is 20% slower at N=0 than -nkvo: 23.3 vs 29.5 at 32K. N=18: 31.6.
- -nkvo + LLAMA_KV_GPU_LAYERS=N (srv_kvgpu.jsonl):
  - 32K, N 0/9/18/27: 29.7/32.6/35.0/36.9 @ 1054/1240/1300/1585.
  - 128K, N 3/9/12: 31.1/32.1/33.1 @ 1504/1796/2000. The v6.8.7 plan: 29.4 @ 1054.
- cache_check.jsonl: the --cache-ram reload evaluates 1 token in every layout. The continuation differs after ~20 tokens,
  identically for the v6.8.7 plan and N=0 (batch-of-1 numerics).

## App plans (srv_v688_matrix.jsonl), KLD (kld_v688.jsonl)

- Qwen4:
  - 8K: LITE 14.31 @ 335, PROMPT 15.11 @ 419, GEN 16.23 @ 1314, MAX 27.72 @ 2292.
  - 32K: GEN 16.47, MAX 24.74 @ 2261.
  - 128K: LITE 15.18, GEN 16.41 @ 1316, MAX 24.9 @ 2262, CPU 14.65.
- MiniCPM5:
  - 8K: GEN 40.49 @ 1573 with f16 (over the 1536 ceiling; v6.8.7 engine 1653 too). Now q8_0: 39.51 @ 1415. MAX 39.45 @ 1653.
  - 32K: GEN 34.11 @ 1325, MAX 39.65 @ 1733.
  - 128K: GEN 29.79 @ 1054, MAX 32.09 @ 1660.
- KLD of MAX at 128K vs the CPU path: MiniCPM5 0.101 (PPL 15.48 vs 16.33); Qwen4 0.199 (unchanged: in perplexity's
  512-token batches every layer streams through the GPU whatever -ngl is).
