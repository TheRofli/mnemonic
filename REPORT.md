# `mnemonic` — Engineering & Benchmark Report (`v5.6.0`)

**Scope:** Pure-CPU (`-ngl 0`) + NVMe Direct I/O MoE inference and sparse NVMe KV-cache tiering on Windows 10/11 (`4–8 GiB` total RAM Working Set, `0` UI frame drops `> 16.6 ms`, `80/80` SHA-256 bit-exact across 5 MoE architectures), plus optional small-GPU (`1.8–2.5 GiB` VRAM) hybrid benchmarks.

---

## 1. System Architecture (`ggml-moe-ssd` + `mneme-kv`)

`mnemonic` patches `llama.cpp` (`b12499` + upstream `qwen4` pre-tokenizer `74e7f44650` + upstream `minicpm5_moe` PR `#32644`) with an in-process Win32 Direct I/O MoE engine ([`ggml-moe-ssd.h`](experiments/step08_stage4_cpp/ggml-moe-ssd.h), [`ggml-moe-ssd.cpp`](experiments/step08_stage4_cpp/ggml-moe-ssd.cpp)) and integrated [`mneme-kv`](experiments/step08_stage4_cpp/llama-mneme-kv.h) sparse KV engine requiring **zero GGUF repacking** and **zero model training**:

1. **Direct I/O 4-Thread IOCP Pool (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`):** Reads routed expert slices (`GATE -> UP -> DOWN`) directly from stock GGUF files via UTF-16 `CreateFileW`, bypassing the Windows Standby List. On `Samsung 970 EVO Plus`, 3-slice async reads at `QD=6` reach **`3.32 GB/s` (`0.573 ms/expert`)** — identical to contiguous 1-blob `QD=2` (`3.33 GB/s`).
2. **Fixed Pre-Touched `VirtualAlloc` Per-Layer LFU-Decay Pool:** Eliminates OS page-fault storms (`16×–60×` less Windows Standby than stock `mmap`), warms the hottest prompt experts during prefill, and promotes prefetched experts from `N_STAGING_SLOTS = 12` via `O(1)` zero-copy pointer swaps.
3. **Training-Free Prefetch & Intra-Layer Overlap:**
   - **`Naive0.5L`** (pre-attention router probe, `95.9–97.7%` precision on 80B, `RA = 1.006–1.015×`) and **`Naive1L`** (layer `l -> l+1`, including `batch_decode` `1..8` tokens for `DSpark` and auto-profiled `k=8, m=2` for `MiniCPM5`).
   - Early `GGML_OP_ARGSORT` miss dispatch overlapped with resident `ffn_shexp`, plus automatic `Naive1L` suppression under MTP on 256-expert Hyper-Connections (`qwen4exp`, `+12.5%`).
4. **Zero-Lag CPU Threading & `k2 = k_train` Normalization:** Dual static LLVM 23.1.7 `clang-cl` builds (`build-mnemo-noomp --prio -1 --poll 50` and `build-mnemo-clang` with `KMP_BLOCKTIME=1`), plus `LLAMA_MOE_NORM_K2` (`arXiv 2609.04575`) cutting top-K error by `5.3×–7.2×`.
5. **Integrated Sparse NVMe KV-Cache ([`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv)):** Auto-activates at `>= 16K` context up to `256K` (`20% RAM / 80% NVMe` default tier), keeping `4K` lightweight on stock RAM KV while cutting `MiniCPM5-15B` `256K` footprint from `12.45 GiB` (stock FP16) down to **`7.07 GiB`** at **`11.9 tok/s` (`+70–89%` decode, `100%` NIAH)**.

---

## 2. Testbed & Measurement Protocol

- **Hardware:** `AMD Ryzen 7 5800XT` (8C/16T Zen 3, Dual-Channel **DDR4-3200**, `~27–30 GB/s` effective single-process bandwidth) + `Samsung SSD 970 EVO Plus 1TB PCIe 3.0` (`D:`, `3.32 GB/s` Direct I/O, `0%` thermal throttle over 60 s / `188.5 GiB` read) + Windows 11. GPU disabled (`-ngl 0`, `CUDA_VISIBLE_DEVICES=""`) except Section 3.4.
- **16 GB PC Emulation:** Thread-capped `-t 4` / `-t 5` (simulating a 6-core `Ryzen 5 5600` leaving 1–2 cores free for OS/browser) + `ZeroCommitRAMLimiter` (read-only `MapViewOfFile` + `QUOTA_LIMITS_HARDWS_MIN_ENABLE`, zero commit overhead, zero SSD writes). *Caveat: absolute numbers on a physical `Ryzen 5 5600 + 16 GB` PC may differ by ~5–10% due to boost clocks and memory timings.*
- **Verification Gates:**
  - **Bit-Exactness:** **80/80 greedy SHA-256 matches** against stock Full-RAM across all 5 MoE models (`Qwen3.6-35B`, `Qwen3-Next-80B`, `LFM2.5-24B`, `Qwen4-35B`, `MiniCPM5-15B`).
  - **Windows UI Smoothness:** `5 ms` `timeBeginPeriod(1)` scheduler jitter monitor (`p99 < 16 ms`, **`0` frame drops `> 16.6 ms`**).
  - **Quality Audits:** Uncontaminated mixed EN/RU/C++ corpus (`4,096` tokens, [`eval_kld_corpus.txt`](experiments/step12_qwen4_opt/eval_kld_corpus.txt)) evaluated via `llama-perplexity --kl-divergence`.
- **Critical Windows NTFS Findings:**
  1. Never open `CreateFileMapping` (`mmap` / `lazy-mmap`) on the same GGUF file opened with `FILE_FLAG_NO_BUFFERING` — a live `DataSectionObject` serializes `QD=6` down to `QD=1` (`-2.4×`). Split-GGUF loaders (`Qwen4`) must skip `llama_mmap` on splits without lazy tensors.
  2. Under high memory pressure (`mem_load ≥ 93%`), single `ReadFile()` calls incur `~0.28 ms` kernel latency; dispatching from `4` IOCP workers outside `cache_mu`/`io_mu` recovers `+20%` throughput.

---

## 3. Live Hardware Benchmarks

### 3.1. `MiniCPM5-15B-A2.5B` (`8.49 -> 7.97 GiB` E5 `C2`) vs. Dense `Ternary-Bonsai-2.5-27B`

`MiniCPM5-15B-A2.5B` (`90.1%` routed across 27 layers × 160 experts, `top-16 + 1 sh`, `0.84 GiB` dense, `1,502 MiB/tok` active) breaks **`20+ tok/s` straight from NVMe SSD** on 4 Zen 3 cores (`-t 4`, 50% CPU free, `-nr --prio -1 --poll 50`, `0` UI drops in every row):

| Configuration (`n=256`, `-t 4`, `build-mnemo-noomp`) | Prose / Code / RU `tok/s` | Peak RAM WS | UI `max` (`>16.6 ms`) | Quality (`4,096`-tok KLD) |
|---|---:|---:|---:|---|
| `Q4_K_M` orig Full-RAM (`top-16`) | `20.10` (`-t 5`: `20.5/20.6/19.6`) | `8.63 GiB` | `6.0 ms` (`0`) | Reference (`PPL 8.0838`) |
| **`E5 C2` (`13 ffn_down_exps -> Q4_K`) Full-RAM** | **`22.20`** / `top-12`: **`25.70`** | `8.10 GiB` | `6.0–6.9 ms` (`0`) | `ΔPPL +0.40%` (`KLD 0.026`, `Top-1 90.3%`) |
| **`E5 C2` `mnemo 4600 MiB` (`top-16` lossless)** | **`17.30 / 16.80 / 16.90`** | **`5.44 GiB`** | `6.0–6.3 ms` (`0`) | `ΔPPL +0.40%` (`hit+pf 94.7%`) |
| **`E5 C2` `mnemo 4600 MiB` (`top-12 k2=16`)** ⭐ | **`20.10 / 20.10 / 19.90`** | **`5.44 GiB`** | **`6.0–6.2 ms` (`0`)** | **`ΔPPL +1.28%` (`KLD 0.078`, `Top-1 87.1%`)** |
| **`E5 C2` `mnemo 3100 MiB` (`top-16` / `top-12`)** | **`14.30` / `16.70`** (Code `13.6/16.5`) | **`4.00 GiB`** | `6.0–6.2 ms` (`0`) | Ultra-low `4.0 GiB` total RAM + KV |
| **`256K` Long Context (`mneme-kv` 20/80 NVMe)** ⭐ | **`11.90`** *(vs `7.0 / 6.3` stock)* | **`7.07 GiB`** | `0` drops | **`-5.4 GiB` vs stock FP16 (`12.45 GiB`), `100%` NIAH** |
| `E5 C3` (`_exps -> Q3_K`, `6.29 GiB`) `3100 / 4600 MiB` | `18.4–21.4` / `20.9–21.4` | `3.98 / 5.46 GiB` | `6.0–8.6 ms` (`0`) | `ΔPPL +4.25%` (`KLD 0.085`, opt-in speed max) |
| **Busy 16 GB Limiter (`4.53 GiB`, `mem_load=94%`):** | | | | |
| Stock `llama.cpp -lm mmap -nr` | `12.90` (`wall 26.5 s`) | `7.15 GiB` *(+2.6G spill)* | **`210.6 ms` (`2` freezes!)** | Evicts browser/IDE into swap |
| **`mnemo C2` `3100 MiB` (`top-16` / `top-12`)** | `13.70` / **`16.10`** (`wall 20.5 s`) | **`3.98–4.01 GiB`** | **`6.2–6.5 ms` (`0`!)** | `3.17 GiB` less RAM, `28×` lower UI spike |
| **Dense Comparison (`100%` RAM, `-t 4` / `-t 5`):** | | | | |
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp` (`1.76 bpw`) | `3.30` / **`3.90`** *(MTP)* | `7.84–8.31 GiB` | `6.5–10.7 ms` (`0`) | `7.17 GiB/tok` DDR4 wall (`3.5×–5.5×` slower) |

*Note on `k2 = 16` normalization:* Cutting `MiniCPM5` from `top-16` to `top-12` naively (`k2=0`) raises PPL by `+6.04%`; enabling `LLAMA_MOE_NORM_K2=16` drops error **`5.3×`** to **`+1.14%`** (`KLD 0.071`).

### 3.2. `LFM2.5-24B-A2B` (`13.53 GiB`) + `DSpark-Q4_K_M` (`190 MiB`) — 100% Lossless

Quantizing official `DSpark-F16` (`633 MiB`) to `DSpark-Q4_K_M` (`190 MiB`) and enabling **`batch_decode Naive1L`** (`1..8` tokens, `v5.4`, `KMP_BLOCKTIME=1 -t 5`, `0` UI drops) preserves **100% SHA-256 exactness** (`fc886336593667b6`):

| Configuration (`-t 5`, `n=256`, `100%` lossless) | Prose / Code `tok/s` | Peak RAM WS | `hit+pf` / `decode_wait` | Notes |
|---|---:|---:|---:|---|
| Full-RAM + `DSpark-Q4` (`-t 5` / `-t 7`) | **`20.4 / 21.0`** (`21.6 / 21.9`) | `14.0 GiB` | `100%` / `0 ms` | `20+ tok/s` lossless on 5 Zen 3 cores |
| **`mnemo v5.4 8000 MiB` + `DSpark-Q4`** | **`14.70 / 12.90`** | `8.95 GiB` | `90.2%` / `18.2 ms` | `-18.3%` SSD wait vs v5.0, `UI max 6.4 ms` |
| **`mnemo v5.4 6000 MiB` + `DSpark-Q4`** | **`11.90 / 10.20`** | **`6.93 GiB`** | `81.6%` / `32.9 ms` | **`+15.5%`** vs v5.0 (`10.30`), `UI max 6.7 ms` |
| `mnemo v5.4 4000 MiB` + `DSpark-Q4` | **`8.70`** / — | **`4.91 GiB`** | `63.9%` / `59.2 ms` | `UI max 6.2 ms` (`0` drops) |
| **Busy 16 GB Limiter (`4.68 GiB`, `-t 5`):** Stock vs **`mnemo auto`** | `3.80` (`TTFT 25.3 s`) vs **`5.40` (`8.0 s`)** | `7.58` vs **`3.72 GiB`** | `0.61` vs **`2.47 GB/s`** | **`1.42×` decode, `3.16×` TTFT, `2.0×` less RAM** |

### 3.3. `Qwen4-35B-A3B` (`32.77 GiB` = 35B MoE + 20B Engram) in Strict `≤ 8.0 GiB` RAM

Audit revealed `80.3%` (`2,442 MiB/tok`) of active bytes were dense `Q8_0` tensors. Four orthogonal optimizations — (1) `omp -t 5 KMP_BLOCKTIME=1` (`+22.1%` & `0` UI drops), (2) `FR-Spec 65k d2t` MTP head (`273 -> 72 MiB`, `8.3 ms/draft`, `72.2%` acceptance, `+13.4%` lossless), (3) surgical `E5` dense `Q4_K` (`V2a` keeping Hyper-Connections `hc_*` at `Q8_0` and `output` at `Q6_K`), and (4) `LLAMA_MOE_NORM_K2=8` (`7.2×` smaller PPL error than naive `top-6`) — compound cleanly inside **`≤ 7.88 GiB` WS**:

| Configuration (`ompBT1 -t 5`, `FR-Spec 65k MTP n=1 p=0`, `0` UI drops) | Prose / Code / RU `tok/s` | Peak WS | `ΔPPL` / `Mean KLD` | Notes |
|---|---:|---:|---:|---|
| Full-RAM `orig` (`NO-SPEC` / `FR-Spec 65k`) | `9.40` / `11.00` | `22.95 GiB` | `0.00%` / `0.000` | Baseline (`PPL 5.7788`) |
| **Full-RAM `E5 V2a` (`-617 MiB` dense `Q4_K`)** ⭐ | `10.60` / **`13.00`** | `22.34 GiB` | **`-0.89%`** / **`0.041`** | **`+18.2%` Full-RAM**, better p99 KLD than `Q4_0` |
| `orig` `mnemo 3650 MiB` (`top-8`, lossless) | `7.80 / 8.10–8.30 / 7.70` | `7.95 GiB` | `0.00%` / `0.000` | `100%` lossless in `7.95 GiB` |
| **`E5 V2a` `mnemo 4250 MiB` (`top-8`)** ⭐ | **`9.30 / 9.00 / 9.50`** | **`7.87 GiB`** | **`-0.89%`** / **`0.041`** | **`+19–23%` vs `orig`**, RU faster than Full-RAM |
| **`E5 V4` `mnemo 4550 MiB` + `top-6 (k2=8)`** ⭐ | **`10.90 / 10.30 / 10.40`** | **`7.88 GiB`** | `+2.12%` / `0.106` | **`~11 tok/s`** 57B flagship in `7.88 GiB` RAM |
| **Busy 16 GB Limiter (`4.68 GiB`):** Stock vs **`mnemo auto`** | `3.30` vs **`4.20`** (`TTFT 9.9 s`) | `7.69` vs **`4.06 GiB`** | `0.00%` | **`1.27×` decode, `2.80×` TTFT, `6.1×` less Standby** |

### 3.4. `Qwen3-Next-80B-A3B` (`45.09 GiB`, `96.7%` Routed) & `Qwen3.6-35B-A3B` (`20.61 GiB`)

| Model & Mode (`n=256`, `v4.1` Pure CPU / `v4.2` Small-GPU Hybrid, `100%` bit-exact) | Cohesive / Multidomain `tok/s` | TTFT | Peak RAM WS | VRAM / Standby |
|---|---:|---:|---:|---:|
| **`Qwen3-Next-80B` Busy 16 GB (`6.48 GiB` lim.):** Stock `mmap` | `3.10 / 3.02` | `25.3–37.3 s` | `8.33–9.29 GiB` | `0` / `7.7–7.9 GiB` |
| **`Qwen3-Next-80B` Busy 16 GB (`6.48 GiB` lim.):** **`mnemo auto`** ⭐ | **`5.64 / 5.85`** (`1.9×`) | **`8.0–9.9 s`** (`3.8×`) | **`5.77–6.14 GiB`** | `0` / **`0.44–0.49 GiB`** (`16×` less) |
| `Qwen3-Next-80B` Ultra-Low RAM (`1100 MiB`, `2.3%` cache) | **`4.61 / 4.79`** | `6.3–9.5 s` | **`2.80 GiB`** | `Naive0.5L` **`97.3–97.7%` prec** |
| `Qwen3.6-35B` (`5.05 GiB` lim.): Stock vs **`mnemo 1400 MiB`** | `5.14/3.89` vs **`5.52/5.27`** | `24.6` vs **`7.2 s`** | `9.08` vs **`3.94 GiB`** | `Naive0.5L` `94.6–96.0%` prec |
| **Hybrid (`v4.2`, 0 experts in VRAM):** `Qwen3-Next-80B` (`8500 MiB`) | **`9.07–10.01 / 9.64–10.89`** | `6.5–10.3 s` | `9.24 GiB` | **`1.80 GiB` VRAM** |
| **Hybrid (`v4.2`, 0 experts in VRAM):** `Qwen3.6-35B` (`8500 MiB`) | **`16.47 / 14.22`** | `4.9–6.8 s` | `9.47 GiB` | **`2.50 GiB` VRAM** |

---

## 4. Falsified Hypotheses & Negative Results

Recording closed branches prevents wasted engineering:

1. **Trained Neural Prefetchers (`P1`/`P2` MLP, 2 seeds, [`step0`](experiments/step0/)) & FlashMoE 106 KB MLP Evictor ([`step05`](experiments/step05/)) — NO-GO:** Trained prefetchers scored `68.7%/67.8%` ID (`62.7%/61.3%` OOD), losing to zero-training `Naive1L` (`76.5%` ID / `77.4%` OOD); the 106 KB MLP evictor saved `~0.0 ms` over `LFU-decay + Naive1L`.
2. **Global Cache Pool & DP Layer Sizing ([`step05`](experiments/step05/)) — NO-GO:** Global pool degraded stall by `+6–8 ms` vs per-layer LFU; DP non-uniform allocation yielded `< 0.3%` (`-0.1…-0.2 ms`).
3. **Aggressive Expert Dropping (`KEEP`, [`step05`](experiments/step05/)/[`step06_qwen36`](experiments/step06_qwen36/)) & Naive RTN `Q2` (`HOBBIT Q2`) — NO-GO:** `KEEP 50%` exploded PPL by `+21.9%` (`Qwen3.6`) to `+57%…+932%` (`OLMoE`); RTN `Q2` added `+13%…+21%` PPL.
4. **Online `Q4_K_8x8` Repacking on Cold Misses ([`step11_mnemo_v5`](experiments/step11_mnemo_v5/)) — OFF by default:** Under LLVM 23.1.7 `clang-cl`, raw `Q4_K` is already `98.4%` of `8x8` speed (`+0.83 ms/tok`), while IOCP-thread repacking added `+24.6 ms/tok` stall (`-nr` also beats `8x8` by `+10.9%` on narrow `512`-row `MiniCPM5` experts).
5. **External Dense 1B Drafter (`MiniCPM5-1B`) on Ultra-Sparse `top-16` MoE ([`step15_minicpm5_opt`](experiments/step15_minicpm5_opt/)) — NO-GO:** Even after optimizing `MiniCPM5-1B` to `12.8 ms/tok`, batch verification exploded unique active experts (`16 -> 27–38`), slowing `MiniCPM5-15B` from `20.3 -> 14.5 tok/s` (Full-RAM) and `15.8 -> 11.3 tok/s` (SSD). Speculation wins on CPU MoE only when dense share is high or the draft head is ultra-cheap (`FR-Spec 65k MTP` `8.3 ms`, `DSpark-Q4` `190 MiB`, ratio `≥ 1 : 12`).
6. **Blind Tensor Requantization ([`step14_qwen4_e5`](experiments/step14_qwen4_e5/)/[`step15_minicpm5_opt`](experiments/step15_minicpm5_opt/)):** `Q4_K` beats `Q4_0` at identical `4.50 bpw` (`-21.3%` KLD, `1.55×` prefill); `hc_*` Hyper-Connections (`+2.57%` PPL on `Qwen4`) and `output.weight` on `MiniCPM5` (`+3.64%` PPL, `89%` of total error for `65 MiB`) MUST remain high precision (`Q8_0` / `Q6_K`).

---

## 5. Six Architectural Laws for `20+ tok/s` Pure-CPU MoE

1. **Active Bytes Law (`≤ 1.5 GiB/tok` for `20+ tok/s` on DDR4):** Token latency obeys $T_{\text{tok}} \approx T_{\text{compute}}(\text{Active\_Bytes}) + T_{\text{SSD}}(\text{Active\_Routed} \times \text{MissRate})$. On DDR4-3200 (`~27–30 GB/s` effective), only sparse MoEs with `≤ 1.5 GiB/tok` break `20+ tok/s`; on **DDR5-5600/6000 (`~54–75 GB/s`) + PCIe 4.0/5.0 NVMe**, the same engine scales ~`1.8×` (`~30–46 tok/s` on `MiniCPM5`, `~17–22 tok/s` on `Qwen4`).
2. **High Routed Share (`≥ 85–90%`, Dense `≤ 1.0 GiB`):** Maximizes cache slots inside `4–8 GiB` RAM (`MiniCPM5`: `90.1%` routed → `89–95%` hit+pf in `4.0–5.4 GiB`).
3. **50% Zero-Lag CPU Lock (`-t 4` / `-t 5`):** Saturates dual-channel memory bandwidth while leaving 30–50% of cores free → `0` Windows UI frame drops `> 16.6 ms`.
4. **Adaptive Low-RA Prefetch + `k2 = k_train` Norm:** `Naive0.5L` on heavy-attention layers, `Naive1L` on fast-conv/sigmoid-bias layers (`RA ≈ 1.01–1.12×`), `pf=0` under MTP on HC models; `LLAMA_MOE_NORM_K2 = k_train` cuts 25% of tail experts for `+0.72%…+1.28%` PPL.
5. **KLD-Gated Surgical `E5` Requantization:** Compress safe dense/down-proj tensors to `Q4_K` and reinvest the saved RAM directly into `--moe-ssd-mb` expert slots.
6. **Strict Direct I/O Isolation:** Never mix `mmap` and `FILE_FLAG_NO_BUFFERING` on the same GGUF; pair with integrated [`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv) for `16K–256K+` sparse NVMe KV-caches.

---

## 6. Reproducibility Index

See [`experiments/README.md`](experiments/README.md) for the complete file-by-file directory index.

| Folder | Artifact & Purpose |
|---|---|
| [`experiments/step0/`](experiments/step0/) & [`step05/`](experiments/step05/) | `OLMoE-1B-7B` traces, NVMe Direct I/O characterization (`local_hw_bench.json`), simulator v2, neural prefetcher & `KEEP`/`Q2` falsifications |
| [`experiments/step06_qwen36/`](experiments/step06_qwen36/) & [`step07_stage2_local/`](experiments/step07_stage2_local/) | `Qwen3.6-35B` traces (`Naive0.5L` discovery), GGUF audit (`3slice_QD6 == 1blob_QD2`), Windows `mmap` wall proof (`ZeroCommitRAMLimiter`) |
| [`experiments/step08_stage4_cpp/`](experiments/step08_stage4_cpp/) | Core C++ engine (`ggml-moe-ssd.{h,cpp}`, `minicpm5-moe.cpp`, integrated `llama-mneme-kv.{h,cpp}` + `mneme_kv/`, `moe_ssd_llama_b12499.patch`) |
| [`experiments/step09_qwen3_80b/`](experiments/step09_qwen3_80b/) & [`step10_gpu_hybrid/`](experiments/step10_gpu_hybrid/) | Live `Qwen3-Next-80B` Pure-CPU (`1.9×` vs `mmap`) & small-GPU (`1.8–2.5 GiB` VRAM) hybrid results |
| [`experiments/step11_mnemo_v5/`](experiments/step11_mnemo_v5/) .. [`step13_minicpm5_bonsai/`](experiments/step13_minicpm5_bonsai/) | Clang 23.1.7 `LFM2.5` + `DSpark-Q4`, `Qwen4` `FR-Spec 65k` + `k2=8`, `MiniCPM5` `20+ tok/s` vs `Ternary-Bonsai-2.5-27B` |
| [`experiments/step14_qwen4_e5/`](experiments/step14_qwen4_e5/) .. [`step16_v54_lossless/`](experiments/step16_v54_lossless/) | KLD sensitivity matrices (`V2a`/`V4`, `C2`/`C3`), `batch_decode Naive1L`, auto-profiler, & `mnemo` CLI |
| [`app/`](app/) | `.NET 9` + `WebView2` portable Windows tray app (`mnemonic.exe`), First-Run Setup Wizard, xUnit test suite, & `package_portable.ps1` |

---

[Back to README](README.md) · [Experiments Index](experiments/README.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE) · [`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv)
