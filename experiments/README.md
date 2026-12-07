# `mnemonic` — Experiments & C++ Engine Index

This directory contains the reproducible C++ engine implementation, discrete-event simulators, KLD evaluation corpora, and live hardware benchmark artifacts referenced in [`REPORT.md`](../REPORT.md).

## Directory Overview

| Folder | Focus | Key Artifacts |
|---|---|---|
| [`step0/`](step0/) | Baseline `OLMoE-1B-7B` traces & neural prefetcher falsification | `step0_sim.py`, `test_step0_sim.py`, `step0_colab_run.py`, `step0_results.json` |
| [`step05/`](step05/) | Local NVMe Direct I/O characterization, simulator v2, FlashMoE evictor & `KEEP`/`HOBBIT Q2` falsification | `local_hw_bench.py`, `local_hw_bench.json`, `step05_v2_sim.py`, `test_step05_v2_sim.py`, `step05_flashmoe_evict.json`, `step05_hobbit_quality.json` |
| [`step06_qwen36/`](step06_qwen36/) | `Qwen3.6-35B-A3B` routing traces & `Naive0.5L` pre-attention probe discovery | `qwen36_colab_traces.py`, `run_qwen36_sim.py`, `qwen36_sim_results.json`, `qwen36_summary.json` |
| [`step07_stage2_local/`](step07_stage2_local/) | GGUF Direct I/O audit (`3slice_QD6 == 1blob_QD2`) & Windows `mmap` wall proof (`ZeroCommitRAMLimiter`) | `bench_part1_ram_and_nvme.py`, `bench_part2_mmap_16gb.py`, `bench_part2c_cliff_proof.py`, `stage2_*.json` |
| [`step08_stage4_cpp/`](step08_stage4_cpp/) | **Core C++ Engine** (`ggml-moe-ssd`, `minicpm5-moe`, integrated `mneme-kv`, & `llama.cpp b12499` patch) | `ggml-moe-ssd.{h,cpp}`, `llama-mneme-kv.{h,cpp}`, `mneme_kv/`, `minicpm5-moe.cpp`, `moe_ssd_llama_b12499.patch`, `stage4_*.json` |
| [`step09_qwen3_80b/`](step09_qwen3_80b/) | Live `Qwen3-Next-80B-A3B` (`45.09 GiB`) Pure-CPU benchmarks under 16 GB RAM limiter | `bench_qwen3_80b_live.py`, `qwen3_80b_live_results.json` |
| [`step10_gpu_hybrid/`](step10_gpu_hybrid/) | Small-GPU (`1.8–2.5 GiB` VRAM, 0 experts in VRAM) + RAM + NVMe hybrid (`v4.2`) | `bench_gpu_hybrid_live.py`, `gpu_hybrid_live_results.json` |
| [`step11_mnemo_v5/`](step11_mnemo_v5/) | Clang 23.1.7 `v5`, `LFM2.5-24B-A2B` + `DSpark-Q4`, `Qwen4-35B-A3B` + `MTP`, 16 GB limiter | `bench_mnemo_v5_16gb_live.py`, `mnemo_v5_live_results.json` |
| [`step12_qwen4_opt/`](step12_qwen4_opt/) | Zero-lag CPU locking (`E1`), `FR-Spec 65k d2t` MTP (`E3`), & `LLAMA_MOE_NORM_K2=8` KLD audit (`E7`) | `build_frspec_65k_mtp.py`, `eval_kld_corpus.txt`, `verify_v51_and_k2_8.py`, `stage*.json` |
| [`step13_minicpm5_bonsai/`](step13_minicpm5_bonsai/) | `MiniCPM5-15B-A2.5B` PR `#32644` port & Pure-CPU duel vs. dense `Ternary-Bonsai-2.5-27B` | `pr32644_minicpm5_moe.diff`, `bench_step13_minicpm5_bonsai.py`, `step13_results.json` |
| [`step14_qwen4_e5/`](step14_qwen4_e5/) | Surgical `E5` dense requantization KLD matrix (`V2a` / `V4`) & live `<= 7.88 GiB` WS runs | `bench_e5_kld.py`, `bench_e5_live.py`, `e5_kld_matrix.json`, `e5_live_results.json` |
| [`step15_minicpm5_opt/`](step15_minicpm5_opt/) | `MiniCPM5` `E5 C2`/`C3` (`20.1–21.4 tok/s` from NVMe SSD), external 1B drafter falsification | `bench_step15_minicpm5.py`, `bench_step15_winners.py`, `step15_*.json` |
| [`step16_v54_lossless/`](step16_v54_lossless/) | `batch_decode Naive1L` (`LFM2.5` `+15.5%` lossless), auto-profiler, & `80/80` SHA-256 verification | `bench_v54_lossless.py`, `v54_lossless_results.json` |
| [`step17_v6_phase_b1/`](step17_v6_phase_b1/) | **`v6.0` Engine Upgrades:** `QD=6 + ub=2048` 4K prefill, Dynamic Tail-Skip KLD/speed, `Qwen4 E6 Q3_K`, Adaptive MTP | `run_phase_b1_complete.py`, `run_phase_b1_part2_and_prefill.py`, `phase_b1_complete_results.json` |
| [`step18_v6_phase_b2_kv/`](step18_v6_phase_b2_kv/) | **`mneme-kv v2.0` Live `16K–32K` Benchmarks:** `Q8_0 Sparse-V`, cross-step prefetch, `Qwen4` Native QSA | `run_phase_b2_live_kv.py`, `run_phase_b2_qwen4.py`, `phase_b2_live_kv_results.json` |
| [`step19_v6_phase_c_ruler/`](step19_v6_phase_c_ruler/) | **Real `16K–32K` RULER Evaluation:** `v1.x` vs `v2.0` (`100%` across `S-NIAH`/`MK-NIAH`/`VT-4hop`/`CWE-top5`) | `run_ruler_eval.py`, `ruler_eval_results.json` |
| [`step20_v6_phase_c_h2h/`](step20_v6_phase_c_h2h/) | **Competitor Head-to-Head:** `mnemonic v6.0` vs Stock `llama.cpp` vs `Swap-MoE` (`6.5G`/`8.5G`/`4.5G`) & `PR #25294` audit | `run_h2h_competitors.py`, `phase_c_h2h_results.json` |
| [`step21_v61_turbo_and_kv21/`](step21_v61_turbo_and_kv21/) | **`v6.1` + `mneme-kv v2.1`:** Cache-Aware Runtime Turbo on Q4, Prefill-LFU, steady `4K`, `K8V4` + GQA-Tiling + Adaptive + MTP, & `18/18` RULER | `run_v61_turbo_kv21.py`, `v61_turbo_kv21_results.json` |

For the full `v6.0–v6.1` + `mneme-kv v2.0–v2.1` benchmark tables, see [`docs/BENCHMARKS_V6.md`](../docs/BENCHMARKS_V6.md).

## Running Simulator Unit Tests

```powershell
pytest experiments\step0\test_step0_sim.py experiments\step05\test_step05_sim.py experiments\step05\test_step05_v2_sim.py
```

For full C++ engine compilation instructions, see [`CONTRIBUTING.md`](../CONTRIBUTING.md).
