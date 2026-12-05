# `mnemonic` (`mnemo`) — Lossless MoE-on-NVMe Inference Engine for Consumer CPUs

> **Run 24B–80B+ sparse Mixture-of-Experts (MoE) LLMs on a regular Windows CPU PC with 16 GB RAM and a consumer NVMe SSD — leaving RAM free for your browser and IDE, without touching a GPU, and with 100% bit-exact output.**

[![Engine](https://img.shields.io/badge/engine-ggml--moe--ssd%20v5-blue)]()
[![Exactness](https://img.shields.io/badge/bit--exactness-47%2F47%20SHA--256%20PASS-brightgreen)]()
[![Compiler](https://img.shields.io/badge/compiler-LLVM%2023.1.7%20clang--cl-0078D6)]()
[![Base](https://img.shields.io/badge/upstream-llama.cpp%20b12499%20%2B%20Qwen4-orange)]()
[![Focus](https://img.shields.io/badge/focus-Pure%20CPU%20%2B%2016GB%20RAM%20%2B%20NVMe-purple)]()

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

### 1. NEW (`mnemo v5`, Pure CPU, Clang 23.1.7) — 2026 Flagships with Speculative Decoding

#### `LiquidAI/LFM2.5-24B-A2B-Q4_K_M` (`13.53 GiB`, `24B / 2.3B` active) + `DSpark-Q4_K_M` (`190.4 MiB`)

| Configuration (`n=256`, Pure CPU `-ngl 0`) | Threads | Prose / Code `tok/s` | Peak RAM WS | `decode_SSD` / `wait` | Notes |
|---|---:|---:|---:|---:|---|
| Full-RAM + `DSpark-Q4_K_M` | `-t 7` / **`-t 5`** | **`21.6` / `21.9`** (`-t 5`: **`20.4` / `21.0`**) | `14.0 GiB` | `0` | **20+ tok/s lossless on 5 Zen 3 cores!** |
| **`mnemo v5 8000 MiB` + `DSpark-Q4`** | `-t 7` | **`13.3–14.2`** / `12.2` | `8.98 GiB` | `97.8 MiB/t` / `22.8 ms` | `+15–19%` vs NO-SPEC (`11.6–12.4`) |
| **`mnemo v5 6000 MiB` + `DSpark-Q4`** | `-t 7` / **`-t 5`** | **`10.30`** / **`10.30`** (`-t 5`) | **`6.96 GiB`** | `156.6 MiB/t` / `33.7 ms` | **`+21.2%` vs NO-SPEC; 0% drop on `-t 5`!** |
| **Strict Busy 16 GB PC (`4.68 GiB` limiter, `-t 5`):** | | | | | |
| Stock `llama.cpp -lm mmap -nr` (`-t 5`) | `-t 5` | `3.80` (`TTFT ~25.3 s`) | `7.58 GiB` | `0.61 GB/s` (cliff) | `Standby 3.10 GiB` |
| **`mnemo v5 --moe-ssd-mb auto` + `DSpark-Q4`** | **`-t 5`** | **`5.40` (`1.42×`, `TTFT ~8.0 s`)** | **`3.72 GiB`** | **`2.47 GB/s` (`4.0×`)** | **`3.16×` TTFT, `2.0×` less RAM, `3.3×` less Standby** |

#### `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` (`32.77 GiB` = `22.04 GiB` MoE + `10.73 GiB` 20B PLE Engram) + `MTP-Q4_0` (`1.00 GiB`)

| Configuration (`n=256`, Pure CPU `-ngl 0`) | Threads | Prose / Code `tok/s` | Peak RAM WS | `decode_SSD` / `wait` | Notes |
|---|---:|---:|---:|---:|---|
| Full-RAM `-lm dio` + `MTP-Q4_0 (n=3, p=0.5)` | `-t 7` / **`-t 5`** | **`9.70` / `9.50`** (`-t 5`: **`8.80` / `9.50`**) | `23.85 GiB` | `0` | Reference ceiling (`NO-SPEC`: `8.60 / 8.10`) |
| **`mnemo v5 8000 MiB` (`41%`) + `MTP-Q4_0`** | `-t 7` | **`8.00` / `8.70`** | `13.29 GiB` | `53.0 MiB/t` / `10.7–12.2 ms` | **Faster wall-clock (`41.4 s`) than Full-RAM (`50.1 s`)!** |
| **`mnemo v5 6000 MiB` (`31%`) + `MTP-Q4_0`** | `-t 7` / **`-t 5`** | **`7.4–7.8` / `7.3–8.0`** (`-t 5`: **`7.6` / `7.1`**) | `11.37 GiB` | `67.7–74.2 MiB/t` / `13.4–15.6 ms` | **`98.7%` of Full-RAM NO-SPEC; beats `MTP-Q8_0` (`7.2`)** |
| Controlled Lossy Pareto: `top-6` / `top-4` (`6000 MiB`) | `-t 7` | **`8.80` (`+19%`)** / **`9.80` (`+32%`)** | `11.37 GiB` | `49.5` / `36.3 MiB/t` | `top-6` retains near-identical coherent output |
| **Strict Busy 16 GB PC (`4.68 GiB` limiter):** | | | | | |
| Stock `llama.cpp -lm mmap -nr` (`-t 7`) | `-t 7` | `3.30` (`TTFT ~27.7 s`) | `7.69 GiB` | `0.39 GB/s` (cliff) | `Standby 6.62 GiB` |
| **`mnemo v5 --moe-ssd-mb auto` (`4.7%` cache)** | `-t 7` | **`4.20` (`1.27×`, `TTFT ~9.9 s`)** | **`4.06 GiB`** | **`1.44 GB/s` (`3.7×`)** | **`2.80×` TTFT, `1.9×` less RAM, `6.1×` less Standby** |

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

## Core Engineering Discoveries (Windows NTFS + MoE)

1. **Never mix `CreateFileMappingA` (`mmap`) and `FILE_FLAG_NO_BUFFERING` on the same GGUF file:** Windows `ntfs.sys` serializes async `QD=6` Direct I/O down to `QD=1` (`-2.4×` throughput) whenever a live `DataSectionObject` exists on that file.
2. **4-thread IOCP pool with unlocked `ReadFile()`:** Under `mem_load ≥ 93%`, a single Windows `ReadFile()` call can stall ~0.28 ms in kernel space; dispatching from 4 IOCP workers outside `cache_mu`/`io_mu` recovers `+20%` decode throughput.
3. **Training-free `Naive0.5L` beats trained neural prefetchers:** Intercepting fused `RMS_NORM+MUL` and multiplying by the layer's resident router achieves **`92.8%–97.7%` precision** (`RA = 1.006×–1.025×`) with zero training and zero quality loss (closed neural MLP prefetchers/evictors and `KEEP` in Steps 0–3).
4. **Model selection law for SSD MoE:**
   $$T_{\text{token}} \approx T_{\text{compute}}(\text{Active}) + T_{\text{SSD\_wait}}\big(\text{Active\_Routed\_Bytes} \times \text{MissRate}(\text{RAM} / \text{Total})\big)$$

---

## CLI Usage (`mnemo v5`, Clang 23.1.7)

```bash
# 1. Auto-size safe RAM pool (leaves ~2.2 GiB headroom for OS / browser / IDE)
llama-cli -m LFM2.5-24B-A2B-Q4_K_M.gguf -ngl 0 -t 5 --moe-ssd-mb auto --moe-ssd-stats -p "..."

# 2. LFM2.5-24B-A2B + quantized DSpark-Q4_K_M (190 MiB) lossless speculative batch-decode
llama-cli -m LFM2.5-24B-A2B-Q4_K_M.gguf -md LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf \
  --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-p-min 0.5 \
  -ngl 0 -t 5 --moe-ssd-mb 6000 --moe-ssd-stats -p "..."

# 3. Qwen4-35B-A3B (32.77 GiB split + 20B Engram) + quantized MTP-Q4_0 (1.00 GiB)
llama-cli -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -md mtp-Qwen4-35B-A3B-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.5 \
  -ngl 0 -t 5 --moe-ssd-mb 6000 --moe-ssd-stats -p "..."
```

---

## Status & Next Steps (`mnemo v5` → `v5.1`)

Completed in **`mnemo v5`**:
- [x] **Portable LLVM 23.1.7 (`clang-cl` + `lld-link`) AVX2/FMA/OpenMP build** (`+6–8%` over MSVC; raw `Q4_K` within `1.6%` of `8x8` repack!)
- [x] **`batch_decode` (`1 ≤ n_tokens ≤ 8`) Direct I/O engine** + quantized **`DSpark-Q4_K_M` (`190 MiB`)** & **`MTP-Q4_0` (`1.00 GiB`)** lossless speculative decoding
- [x] **Split-GGUF NTFS guard (`init_mappings`)** for `Qwen4-35B-A3B` (`00001` Direct I/O + `00002` lazy 20B Engram with zero `DataSectionObject` conflict)
- [x] **Live 16 GB PC RAM limiter & `-t 5` (`Ryzen 5 5600` sim) verification** + `top-K` Pareto curve (`47/47` SHA-256 bit-exact)

Next (`v5.1` — see **[NEXT-STEPS.md](NEXT-STEPS.md)**):
- [ ] Enable `Naive1L` prefetch during `batch_decode` (`2 ≤ n_tokens ≤ 8`, `n_experts ≤ 128`) to cut `LFM2.5` SSD wait further (`14 → ~16+ tok/s`)
- [ ] Evaluate official sub-4-bit quants (`LFM2.5-24B-A2B-QAD-Q2_K_L` `8.88 GiB` & `Qwen4-35B-A3B-UD-IQ3_XXS` `16.03 GiB`) for `15–20+ tok/s` inside 6–8 GiB RAM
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
    └── step11_mnemo_v5/               # Step 11: Live Clang 23.1.7 + LFM2.5/Qwen4 + DSpark/MTP + 16 GB caps
```
