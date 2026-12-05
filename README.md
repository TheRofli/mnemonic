# `mnemonic` (`mnemo`) — Lossless MoE-on-NVMe Inference Engine for Consumer CPUs

> **Run 24B–80B+ sparse Mixture-of-Experts (MoE) LLMs on a regular Windows CPU PC with 16 GB RAM and a consumer NVMe SSD — leaving RAM free for your browser and IDE, without touching a GPU, and with 100% bit-exact output.**

[![Engine](https://img.shields.io/badge/engine-ggml--moe--ssd%20v5.2-blue)]()
[![Exactness](https://img.shields.io/badge/bit--exactness-66%2F66%20SHA--256%20PASS-brightgreen)]()
[![Compiler](https://img.shields.io/badge/compiler-LLVM%2023.1.7%20clang--cl-0078D6)]()
[![Base](https://img.shields.io/badge/upstream-llama.cpp%20b12499%20%2B%20Qwen4%20%2B%20MiniCPM5-orange)]()
[![Focus](https://img.shields.io/badge/focus-Pure%20CPU%20%2B%204--8GB%20WS%20%2B%2020%2B%20tok%2Fs-purple)]()

---

## Why `mnemonic` (`mnemo`)?

Modern sparse MoE models (`24B–80B+` total parameters, `2B–3B` active per token) are **tiny to compute on CPU** — yet **impossible to fit in 16 GB RAM**. Standard `llama.cpp` falls back to OS `mmap` page faults, which thrash Windows' Standby List (`1.1–1.9 ms/MiB`), choke TTFT to 25–48 seconds, and evict your browser and VS Code into swap.

**`mnemonic` (`mnemo`)** replaces `mmap` for routed MoE experts with a zero-training, 100% lossless C++ Direct I/O engine (`ggml-moe-ssd`) built directly into `ggml` / `llama.cpp`:

```text
  GGUF on NVMe SSD (zero repacking on disk!)
        │
        ▼  Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED
        │  4-thread IOCP pool (3-slice QD=6 == 3.32 GB/s, unlocked ReadFile)
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Fixed Pre-Touched VirtualAlloc Per-Layer LFU-Decay RAM Pool         │
  │  • Zero Windows Standby List bloat (16×–60× lower than stock mmap)  │
  │  • O(1) zero-copy staging slot promotion                            │
  │  • Prefill warm-load of top-cap prompt experts                      │
  ├─────────────────────────────────────────────────────────────────────┤
  │ Free Training-Free Prefetch + Intra-Layer Overlap + Batch Decode    │
  │  • Naive0.5L / Naive1L (supports Hyper-Connections & sigmoid bias)  │
  │  • Batch-decode (1 ≤ n_tokens ≤ 8) for DSpark & Qwen4 native MTP    │
  │  • Early ARGSORT miss dispatch overlapped with resident ffn_shexp   │
  │  • Split-GGUF NTFS guard (Direct I/O on 00001 + lazy mmap on 00002) │
  └─────────────────────────────────────────────────────────────────────┘
        │
        ▼  ggml_compute_forward_mul_mat_id (+ tiled path)
  100% Bit-Exact Token Output (47/47 SHA-256 verified across 4 models)
```

---

## Live Hardware Proof (`mnemo v5` Clang 23.1.7 + `v4.1 / v4.2`)

Measured on `AMD Ryzen 7 5800XT` (plus `-t 5` thread-capped **Ryzen 5 5600** simulation) + `Samsung 970 EVO Plus 1TB PCIe 3.0 (D:)` using a physical **Zero-Commit `HARDWS_MIN` RAM limiter** (verified with Windows PerfMon `\PhysicalDisk(1 D: E:)`, `GetProcessMemoryInfo`, and greedy SHA-256 checks). Full scientific report: **[REPORT.md](REPORT.md)**.

### 1. NEW (`mnemo v5.2`, Pure CPU, Clang 23.1.7) — 2026 Flagships & Dense Ternary Showdown

#### `openbmb/MiniCPM5-15B-A2.5B-Q4_K_M` (`8.49 GiB`, `90.1%` routed, `160` experts, `top-16 + 1 sh`, `1.50 GiB/tok` active) vs `Ternary-Bonsai-2.5-27B` (`7.37 GiB` Dense)

| Configuration (`n=256`, Pure CPU `-ngl 0`, `build-mnemo-noomp`, `-nr --prio -1 --poll 50`, `0` UI drops `>16.6 ms`) | Threads | Prose / Code / RU `tok/s` | Peak RAM WS | UI `p99` / `max` | Notes |
|---|---:|---:|---:|---:|---|
| **`MiniCPM5` Full-RAM (`100%` lossless `top-16`)** | **`-t 4`** / `-t 5` | **`20.10`** / (`-t 5`: **`20.5 / 20.6 / 19.6`**) | `8.63 GiB` | **`5.7 / 6.0 ms` (`0`)** | **20+ tok/s lossless on just 4 Zen 3 cores (50% CPU free!)** |
| **`MiniCPM5` `mnemo 3100 MiB` (`38.8%` cache, lossless)** | **`-t 4`** | **`12.00` / `11.50` / `11.80`** | **`3.98 GiB`** | **`5.7 / 7.0–11.0 ms` (`0`)** | **100% lossless strictly in `< 4.0 GiB` RAM + KV (`Naive1L 99.8%` on-time!)** |
| **`MiniCPM5` `mnemo 3100 MiB` + `top-12 (k2=16)`** ⭐ | **`-t 4`** | **`14.80` / `14.80` / `12.30`** | **`3.98 GiB`** | **`5.7 / 6.1–8.8 ms` (`0`)** | **`PPL +1.14%`, `Mean KLD 0.071`; `4.0×` faster than Bonsai in HALF the RAM!** |
| **`MiniCPM5` `mnemo 4600 MiB` (`58.1%` cache, lossless / `top-12`)** | **`-t 4`** | **`15.80`** / **`18.50`** (`top-8`: **`21.80`**) | **`5.47 GiB`** | **`5.7 / 6.1–6.7 ms` (`0`)** | **`94.5%` hit+pf, `9.5 ms` SSD wait — `~19–22 tok/s` from SSD on 4 cores!** |
| **Busy 16 GB PC (`4.53 GiB` limiter, `-t 4`):** `Stock mmap` vs **`mnemo 3100 top-12`** | `-t 4` | `12.90` (`wall 26.5 s`) vs **`12.30` (`wall 20.5 s`)** | `7.15 GiB` vs **`3.98 GiB`** | **`210.6 ms` (2 freezes!)** vs **`7.5 ms` (`0`)** | **`mnemo` finishes `6.0 s` faster, `-3.17 GiB` RAM, zero UI freeze!** |
| **`Ternary-Bonsai-2.5-27B-Q2_0-mtp`** (Dense 27B Ternary, `100%` RAM) | `-t 4` / `-t 5` | `3.30` / **`3.90`** (MTP `n=1 p=0.6`) | `7.84–8.31 GiB` | `5.8 / 6.5–10.7 ms` (`0`) | **`7.17 GiB/tok` DDR4 wall — `3.1×–4.5×` slower than `MiniCPM5` in `3.98 GiB`!** |

#### `LiquidAI/LFM2.5-24B-A2B-Q4_K_M` (`13.53 GiB`, `24B / 2.3B` active) + `DSpark-Q4_K_M` (`190.4 MiB`)

| Configuration (`n=256`, Pure CPU `-ngl 0`) | Threads | Prose / Code `tok/s` | Peak RAM WS | `decode_SSD` / `wait` | Notes |
|---|---:|---:|---:|---:|---|
| Full-RAM + `DSpark-Q4_K_M` | `-t 7` / **`-t 5`** | **`21.6` / `21.9`** (`-t 5`: **`20.4` / `21.0`**) | `14.0 GiB` | `0` | **20+ tok/s lossless on 5 Zen 3 cores!** |
| **`mnemo v5 8000 MiB` + `DSpark-Q4`** | `-t 7` | **`13.3–14.2`** / `12.2` | `8.98 GiB` | `97.8 MiB/t` / `22.8 ms` | `+15–19%` vs NO-SPEC (`11.6–12.4`) |
| **`mnemo v5 6000 MiB` + `DSpark-Q4`** | `-t 7` / **`-t 5`** | **`10.30`** / **`10.30`** (`-t 5`) | **`6.96 GiB`** | `156.6 MiB/t` / `33.7 ms` | **`+21.2%` vs NO-SPEC; 0% drop on `-t 5`!** |
| **Strict Busy 16 GB PC (`4.68 GiB` limiter, `-t 5`):** | | | | | |
| Stock `llama.cpp -lm mmap -nr` (`-t 5`) | `-t 5` | `3.80` (`TTFT ~25.3 s`) | `7.58 GiB` | `0.61 GB/s` (cliff) | `Standby 3.10 GiB` |
| **`mnemo v5 --moe-ssd-mb auto` + `DSpark-Q4`** | **`-t 5`** | **`5.40` (`1.42×`, `TTFT ~8.0 s`)** | **`3.72 GiB`** | **`2.47 GB/s` (`4.0×`)** | **`3.16×` TTFT, `2.0×` less RAM, `3.3×` less Standby** |

#### `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` (`32.77 GiB` = `22.04 GiB` MoE + `10.73 GiB` 20B PLE Engram) + `FR-Spec 65k MTP` (`820 MiB`) — **`mnemo v5.1` Strict `≤ 8.0 GiB` WS & Zero UI Lag**

| Configuration (`n=256`, Pure CPU `-ngl 0`, `-t 5`, `0` UI drops `>16.6 ms`) | Prose / Code / RU `tok/s` | Peak RAM WS | UI `p99` / `max` | Quality / Notes |
|---|---:|---:|---:|---|
| Full-RAM `-lm dio` (`NO-SPEC`, `ompBT1 -t 5`) | `9.40` / — / — | `21.92 GiB` | `5.8 / 8.4 ms` (`0`) | `+22.1%` vs old `-t 7 ACTIVE` (`7.70`, 2 UI drops) |
| **Full-RAM + `FR-Spec 65k MTP (n=1, p=0)`** | **`11.00`** / — / — | `22.95 GiB` | **`5.6 / 10.7 ms` (`0`)** | **100% lossless (`+13.4%` vs `248k` `9.70`)** |
| **`mnemo v5.1 3650 MiB` + `FR-Spec 65k` (`top-8`, lossless)** | **`7.80`** / **`8.10–8.30`** / **`7.70`** | **`7.95 GiB`** | **`5.5 / 7.1–8.0 ms` (`0`)** | **100% lossless (`+11.6%` RU vs `248k`, `-0.39 GiB`)** |
| **`mnemo v5.1 3650 MiB` + `FR-Spec 65k` + `top-6 (k2=8)`** ⭐ | **`9.10`** / **`9.00`** / **`8.20`** | **`7.95 GiB`** | **`5.5 / 6.8–12.7 ms` (`0`)** | **`PPL +0.72%`, `-38%` KLD vs `std`; `95.8%` of Full-RAM!** |
| `mnemo v5.1 3650 MiB` + `FR-Spec 65k` + `top-4 (k2=8)` | **`9.50`** / — / — | **`7.95 GiB`** | `5.6 / 9.4 ms` (`0`) | `PPL +5.61%` (`4.8×` better than `top-4 std`), `13.2 ms` wait |
| **Strict Busy 16 GB PC (`4.68 GiB` limiter):** | | | | |
| Stock `llama.cpp -lm mmap -nr` (`-t 7`) | `3.30` (`TTFT ~27.7 s`) | `7.69 GiB` | — | `Standby 6.62 GiB`, `0.39 GB/s` cliff |
| **`mnemo v5 --moe-ssd-mb auto` (`4.7%` cache)** | **`4.20` (`1.27×`, `TTFT ~9.9 s`)** | **`4.06 GiB`** | — | **`2.80×` TTFT, `1.9×` less RAM, `6.1×` less Standby** |

### 2. Pure CPU (`-ngl 0`, `v4.1`) — `Qwen3-Next-80B-A3B-Instruct-Q4_K_M` (`45.09 GiB`, `96.7%` routed)

| Mode (same MSVC AVX2 binary, `n=256`) | Cohesive `tok/s` (`TTFT`) | Multidomain `tok/s` (`TTFT`) | Peak RAM WS | Windows Standby | `Naive0.5L` prec / `RA` | Bit-exact |
|---|---:|---:|---:|---:|---:|---:|
| Stock Full-RAM (`80 GB` host ceiling) | `10.99` (`17.97 s`) | `11.27` (`7.28 s`) | `21.9–28.5 GiB` | `55–59 GiB` | — | Reference |
| **Busy 16 GB PC (`6.48 GiB` limiter):** | | | | | | |
| Stock `llama.cpp -lm mmap -nr` | `3.10` (`25.31 s`) | `3.02` (`37.25 s`) | `8.33–9.29 GiB` | `7.68–7.87 GiB` | — | 100% |
| **`mnemo v4.1 --moe-ssd-mb auto`** | **`5.64`** (`7.97 s`) | **`5.85`** (`9.86 s`) | **`5.77–6.14 GiB`** | **`0.44–0.49 GiB`** | **`95.9–96.5%` / `1.011×`** | **100%** |
| **Ultra-low RAM (`2.3%` cache, `97.7%` on SSD):** | | | | | | |
| **`mnemo v4.1 --moe-ssd-mb 1100`** | **`4.61`** (`6.27 s`) | **`4.79`** (`9.52 s`) | **`2.80 GiB`** | — | **`97.3–97.7%` / `1.006×`** | **100%** |

> **Result on 80B Pure CPU (busy 16 GB PC):** **`1.82×–1.94×` faster decode**, **`3.18×–3.78×` faster TTFT**, **`1.5×` less RAM**, and **`16×` less Standby bloat** — all at **100% bit-exact SHA-256 identity**.

### 3. Pure CPU (`-ngl 0`, `v4.1`) — `Qwen3.6-35B-A3B-UD-Q4_K_M` (`20.61 GiB`)

| Mode (`5.05 GiB` RAM limiter, `n=256`) | Cohesive `tok/s` (`TTFT`) | Multidomain `tok/s` (`TTFT`) | Peak RAM WS | Bit-exact |
|---|---:|---:|---:|---:|
| Stock `llama.cpp -lm mmap -nr` | `5.14` (`16.19 s`) | `3.89` (`24.58 s`) | `8.40–9.08 GiB` | 100% |
| **`mnemo v4.1 --moe-ssd-mb auto` (`750 MiB`)** | **`5.27`** (`5.81 s`) | **`4.69`** (`7.93 s`) | **`3.37 GiB`** | **100%** |
| **`mnemo v4.1 --moe-ssd-mb 1400`** | **`5.52`** (`5.33 s`) | **`5.27`** (`7.24 s`) | **`3.94 GiB`** | **100%** |

### 4. Optional Small-GPU Hybrid (`1.8–2.5 GiB` VRAM dense+KV, `0` experts in VRAM, `v4.2`)

| Model | RAM Pool (`Peak WS`) | VRAM (`CUDA0`) | Cohesive / Multidomain `tok/s` | `TTFT` | Bit-exact |
|---|---:|---:|---:|---:|---:|
| `Qwen3-Next-80B-A3B` (`45.09 GiB`) | `8500 MiB` (`9.24 GiB`) | **`1839 MiB`** (`1.80 GiB`) | **`9.07–10.01` / `9.64–10.89`** | `6.46–10.32 s` | **100%** |
| `Qwen3.6-35B-A3B` (`20.61 GiB`) | `8500 MiB` (`9.47 GiB`) | **`2565 MiB`** (`2.50 GiB`) | **`16.47` / `14.22`** | `4.93–6.77 s` | **100%** |

---

## Core Engineering Discoveries & Golden Rules for `20+ tok/s` on Pure CPU (`DDR4` + `4–8 GB` RAM)

Validated across 5 MoE architectures (`66/66` SHA-256 bit-exact) plus a dense 1.76-bit ternary 27B baseline (`Ternary-Bonsai-2.5-27B`):

1. **Golden Rule #1 — Active Bytes/Token `≤ 1.5 GiB` (The DDR4 Law):** Even 1.76-bit dense 27B (`Ternary-Bonsai-2.5`: `7.17 GiB/tok` → `3.3–3.9 tok/s`) and `Q8_0`-heavy dense tensors in `Qwen4` (`3.04 GiB/tok` → `7.8–11.0 tok/s`) hit the `~40 GB/s` DDR4-3200 memory wall. Only sparse MoE models with **`≤ 1.5 GiB/tok` active bytes** (`MiniCPM5-15B-A2.5B`, `LFM2.5-24B-A2B`) break **`20+ tok/s`** on DDR4.
2. **Golden Rule #2 — Routed Share `≥ 85–90%` & Resident Dense `≤ 1.0 GiB`:** High routed sparsity is what lets `mnemo` shrink RAM dramatically (`MiniCPM5`: `90.1%` routed, `0.84 GiB` dense → fits **`38.8%` of experts** inside **`3.98 GiB` total RAM + KV** at `~89%` hit+pf!).
3. **Golden Rule #3 — Unloaded CPU (`-t 4` / `-t 5`) + Zero-Lag Threading (`GGML_OPENMP=OFF --prio -1 --poll 50` or `KMP_BLOCKTIME=1`):** On dual-channel DDR4, 4–5 threads saturate memory bandwidth while leaving 30–50% of cores free for Windows/browser/IDE → **`0` UI frame drops `> 16.6 ms`** and often **faster** than 7–8 threads (plus `-nr` beats `8x8` repack by `+10.9%` on narrow `512`-row experts!).
4. **Golden Rule #4 — Adaptive Prefetch (`Naive0.5L` / `Naive1L`) + `k2 = k_train` Normalization (`arXiv 2609.04575`):** Use `Naive0.5L` on heavy-attention models (`95–98%` prec on 80B) and `Naive1L` on fast-layer models (`99.8%` on-time on `MiniCPM5`); never run low-precision `Naive1L` under MTP on `qwen4exp`. Setting **`LLAMA_MOE_NORM_K2 = k_train`** (`8` on `Qwen4`, `16` on `MiniCPM5`) cuts top-K by 25% (`top-6` / `top-12`) with only **`+0.72%…+1.14%` PPL** (`5.3×–7.2×` smaller error than naive re-normalization!).
5. **Windows NTFS Hard Rule — Never mix `mmap` (`CreateFileMappingA`) and `FILE_FLAG_NO_BUFFERING` on the same GGUF file:** Any live `DataSectionObject` serializes async `QD=6` Direct I/O down to `QD=1` (`-2.4×` throughput); dispatch `ReadFile()` from a 4-thread IOCP pool outside `cache_mu`/`io_mu`.
6. **Universal SSD-MoE Latency Law:**
   $$T_{\text{token}} \approx T_{\text{compute}}(\text{Active\_Bytes}) + T_{\text{SSD\_wait}}\big(\text{Active\_Routed\_Bytes} \times \text{MissRate}(\text{RAM\_Pool} / \text{Total\_Routed})\big)$$

---

## CLI Usage (`mnemo v5.1`, Clang 23.1.7, Zero Windows UI Lag)

```powershell
# 1. Qwen4-35B-A3B (32.77 GiB) strictly <= 8.0 GiB WS (7.95 GiB), 100% lossless, 0 UI drops (>16ms):
$env:KMP_BLOCKTIME="1"
llama-cli -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf `
  -md mtp-Qwen4-35B-A3B-Q4_0-65k.gguf --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0.0 `
  -ngl 0 -t 5 -td 5 -c 4096 -ub 128 -ctk q8_0 -ctv q8_0 `
  --moe-ssd-mb 3650 --moe-ssd-prefetch 0 --moe-ssd-stats -p "..."

# 2. Same in 7.95 GiB WS with KLD-verified top-6 + k2=8 norm (9.0–9.1 tok/s, PPL +0.72%):
$env:KMP_BLOCKTIME="1"; $env:LLAMA_MOE_NORM_K2="8"
llama-cli ... --override-kv qwen4exp.expert_used_count=int:6

# 3. LFM2.5-24B-A2B + quantized DSpark-Q4_K_M (190 MiB) lossless speculative batch-decode:
llama-cli -m LFM2.5-24B-A2B-Q4_K_M.gguf -md LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf `
  --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-p-min 0.5 `
  -ngl 0 -t 5 --moe-ssd-mb 6000 --moe-ssd-stats -p "..."
```

---

## Status & Next Steps (`mnemo v5.1` → `v5.2`)

Completed in **`mnemo v5.1`**:
- [x] **Engine concurrency & responsiveness fixes (`F1/F2/F4/F5` + `ARGSORT` batch barrier):** zero mutex-spin, `seq_cst` wakeups, auto-suppress low-precision `Naive1L` under MTP (`+12.5%`), `-DGGML_OPENMP=OFF` + `KMP_BLOCKTIME=1` (`+22.1%` vs old `-t 7 ACTIVE` and **`0` UI frames `>16.6 ms`**!)
- [x] **`FR-Spec 65k d2t` MTP sidecar (`qwen4exp.cpp` + `build_frspec_65k_mtp.py`):** `output.weight` `272.8 → 72.0 MiB`, `8.3 ms/draft`, `72.2%` acceptance, **`11.0 tok/s` Full-RAM lossless** and **`7.7–8.3 tok/s` strictly inside `7.95 GiB` WS** (including `+11.6%` on Russian!)
- [x] **KLD-verified `top-k2` denominator norm (`LLAMA_MOE_NORM_K2=8`, `arXiv 2609.04575`):** `top-6 (k2=8)` cuts PPL delta `7.2×` (`+5.16% → +0.72%`) and reaches **`9.0–9.1 tok/s` in `7.95 GiB` WS** (`95.8%` of Full-RAM)
- [x] **63/63 SHA-256 bit-exactness verified** across 4 MoE architectures + `100.000%` prefill KLD identity

Next (`v5.2` — see **[NEXT-STEPS.md](NEXT-STEPS.md)**):
- [ ] Evaluate new 2026 candidate architectures: **`Ternary-Bonsai-2.5-27B`** and **`MiniCPM5-15B-A2.5B`**
- [ ] Optional Stage 3 (`E5`): sensitivity-guided surgical requantizing of `Qwen4` dense `Q8_0` (`attn_qkv_gate` `765 MiB → Q4_K`/`Q4_0`) with real KLD gating
- [ ] Enable `Naive1L` prefetch during `batch_decode` (`2 ≤ n_tokens ≤ 8`, `n_experts ≤ 128`) for `LFM2.5`
- [ ] Physical `Ryzen 5 5600 + 16 GB RAM` hardware validation

---

## Repository Structure

```text
mnemonic/
├── README.md                          # Project overview (this file)
├── REPORT.md                          # Full scientific report, tables & audit (Sections 1–12)
├── AGENTS.md                          # Verified facts, closed hypotheses & Windows NTFS rules
├── NEXT-STEPS.md                      # Active mnemo v5.1 engineering roadmap
├── literature/
│   ├── MNEMO-2026-MOE-MODEL-SURVEY.md # 2026 sparse MoE survey for Pure CPU + 16 GB RAM
│   └── CLAUDE-SCIENCE-LIT-REVIEW-2026-12-04.md
└── experiments/
    ├── step0/                         # Step 0: OLMoE traces & neural prefetcher falsification
    ├── step05/                        # Step 0.5: NVMe Direct I/O bench, sim v2, FlashMoE & quality audits
    ├── step06_qwen36/                 # Step 3: Qwen3.6-35B real traces (Naive0.5L discovery, KEEP falsification)
    ├── step07_stage2_local/           # Step 2: GGUF audit, 3slice_QD6 proof, Zero-Commit RAM limiter
    ├── step08_stage4_cpp/             # Core C++ engine: ggml-moe-ssd.{h,cpp} (v5) + llama.cpp b12499 patch
    ├── step09_qwen3_80b/              # Phase C: Live 80B-A3B Pure CPU benchmarks
    ├── step10_gpu_hybrid/             # Step 10: Live small-GPU (1.8–2.5 GiB) + RAM + SSD hybrid
    ├── step11_mnemo_v5/               # Step 11: Live Clang 23.1.7 + LFM2.5/Qwen4 + DSpark/MTP + 16 GB caps
    ├── step12_qwen4_opt/              # Step 12 (v5.1): Qwen4 <= 8 GiB zero-lag, FR-Spec 65k, k2=8 KLD
    └── step13_minicpm5_bonsai/        # Step 13 (v5.2): MiniCPM5 20+ tok/s (-t 4, 3.98 GiB WS) vs Bonsai 2.5 27B
```
