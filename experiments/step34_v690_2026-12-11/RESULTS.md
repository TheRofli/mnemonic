# step34 - v6.9.0: mneme-kv -> mnemo-kv, LFM2.5 out of the list, README numbers on a filled context

## Rename (code, patches, docs; library repo too)

- rename_mnemo.py: case-preserving mneme -> mnemo in tracked text files and paths of both repos and in the changed /
  untracked engine files of third_party/llama.cpp. Not touched: experiments/, docs/benchmarks/ raw logs, the state
  magic "MNKV". keep_prof_magic.py: the expert-profile header stays "MNEME_PROF_V1" (written as before, both read).
- apply_rename_compat.py: settings keys MnemeKvEnabled / MnemeKvRamFraction read when the new ones are absent; the
  prompt-cache key hashes the variables under their old names (v6.8 caches stay valid); old slab files still cleaned.
- check_patch_series.ps1: before 60 files / 0 problems, after 60 / 0 problems (patches reproduce the engine tree).
- Engines rebuilt (build_after_rename.log); check_bins_v690.py: 6 binaries carry LLAMA_MNEMO_KV_*, none the old names.
- Library: build_lib_v5.bat, 28/28 tests. App: 83/83 tests (V690Tests: legacy settings, cache key, lfm25 fallback).
- dist v6.9.0: check_dist_v690.py, engines byte-identical to the measured build dirs.

## Measurements (models_bench.py, plans_v690.json, models_v690.jsonl)

- Method: the app's own v6.9 plans; short = 4K plan, 2,048-token prompts; 32K / 128K = plan of that size, one fill to
  ctx - 1024 tokens, then three appended turns (prefix reused, 15-19 new tokens). 160 tokens, temp 0. Mean of runs /
  turns 2-4. Removed: --cache-disk*, MiniCPM5 ngram-mod drafts. Weights on D: (Samsung 970 EVO Plus), direct I/O;
  mnemo-kv slab in %TEMP% on C: (TEAM TM8FPK001T).
- Smoke (models_v690_smoke.jsonl, 12:38) and the first chain (12:40-12:56) ran while the Claude desktop app was hanging
  (Application Hang 1002 at 12:56:21, restart; CoworkVMService events). The app's restart also killed the chain (it was
  its child). The same short arms repeated at 13:10 were 5-20% faster (M_max 37.5 -> 40.4, M_gen 34.2 -> 41.1,
  M_ssd 18.4 -> 20.8, M_ssd@32 10.1 -> 12.0). Runs before 12:57 are not used. Chain 2 was started through WMI.
- Results: see bench_table_v690.md (= docs/BENCHMARKS.md section 11).

## Findings

1. Filled contexts: MiniCPM5 CPU 23.4 / 12.8 / 11.8 tok/s (short / 32K / 128K). mnemo-kv at 128K: attn 16 ms + io_wait
   19 ms per token, RAM hit 74%. Full RAM keeps RAM_FRAC 0.20, so the KV still waits on NVMe with 60+ GB free.
2. Qwen4 GPU Assist on a filled context is slower than the CPU: MAX 29.8 / 10.2 / 4.0, GENERATE 17.1 / 8.1 vs CPU
   13.7 / 13.4 / 10.5. mnemo-kv time per token is the same as on the CPU (5 ms + 10-13 ms), the GPU path loses
   ~200 ms per token at 128K elsewhere. Not located. Candidates: host-resident caches read by GPU ops each token (QSA
   index / pooling, MTP), per-layer syncs.
3. Qwen4 working set +4 GiB from short to 128K in every mode (SSD 10.9 -> 15.2 GiB with a 9 GiB target; RAM 17.8 -> 21.9).
4. VRAM over the ceiling: M_max@128 2,075 MiB (2,048); Q_lite@32 523 MiB (384).
5. LITE / PROMPT decode = CPU decode (MiniCPM5 23.1 / 22.9 vs 23.4); prompts 2.4-3.2x faster at 2K, 1.7-1.9x at 32K.
6. CFG forecasts (plans_v690.json est_tps) assume short prompts: Q32_max est 25.5, measured 10.2; M128_max est 30.2,
   measured 13.1.
