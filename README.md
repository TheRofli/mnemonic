# `mnemonic` (`mnemo`) — Lossless MoE-on-NVMe Inference Engine for Consumer CPUs

> **Run 24B–80B+ sparse Mixture-of-Experts (MoE) LLMs on a regular Windows CPU PC with 16 GB RAM and a consumer NVMe SSD — leaving RAM free for your browser and IDE, without touching a GPU, and with 100% bit-exact output.**

[![Engine](https://img.shields.io/badge/engine-ggml--moe--ssd%20v4.2-blue)]()
[![Exactness](https://img.shields.io/badge/bit--exactness-45%2F45%20SHA--256%20PASS-brightgreen)]()
[![Platform](https://img.shields.io/badge/platform-Windows%2011%20x64%20(Win32%20IOCP)-0078D6)]()
[![Base](https://img.shields.io/badge/upstream-llama.cpp%20b12499-orange)]()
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
  │ Free Training-Free Prefetch + Intra-Layer Overlap                   │
  │  • Naive0.5L (CPU): intercepts fused RMS_NORM+MUL (92.8%–97.7% prec)│
  │  • Early ARGSORT miss dispatch overlapped with resident ffn_shexp   │
  │  • Phase-first slice scheduling (GATE → UP → DOWN)                  │
  └─────────────────────────────────────────────────────────────────────┘
        │
        ▼  ggml_compute_forward_mul_mat_id (+ tiled path)
  100% Bit-Exact Token Output (45/45 SHA-256 verified vs Full-RAM)
```

---

## Live Hardware Proof (`ggml-moe-ssd v4.1 / v4.2`)

Measured on `AMD Ryzen 7 5800XT` + `Samsung 970 EVO Plus 1TB PCIe 3.0 (D:)` using a physical **Zero-Commit `HARDWS_MIN` RAM limiter** (simulating real 16 GB Windows PCs under load; verified with Windows PerfMon `\PhysicalDisk(1 D: E:)`, `GetProcessMemoryInfo`, and `n=256` greedy SHA-256 checks). Full audit: **[REPORT.md](REPORT.md)**.

### 1. Pure CPU (`-ngl 0`) — `Qwen3-Next-80B-A3B-Instruct-Q4_K_M` (`45.09 GiB`, `96.7%` routed)

| Mode (same MSVC AVX2 binary, `n=256`) | Cohesive `tok/s` (`TTFT`) | Multidomain `tok/s` (`TTFT`) | Peak RAM WS | Windows Standby | `Naive0.5L` prec / `RA` | Bit-exact |
|---|---:|---:|---:|---:|---:|---:|
| Stock Full-RAM (`80 GB` host ceiling) | `10.99` (`17.97 s`) | `11.27` (`7.28 s`) | `21.9–28.5 GiB` | `55–59 GiB` | — | Reference |
| **Busy 16 GB PC (`6.48 GiB` limiter):** | | | | | | |
| Stock `llama.cpp -lm mmap -nr` | `3.10` (`25.31 s`) | `3.02` (`37.25 s`) | `8.33–9.29 GiB` | `7.68–7.87 GiB` | — | 100% |
| **`mnemo v4.1 --moe-ssd-mb auto`** | **`5.64`** (`7.97 s`) | **`5.85`** (`9.86 s`) | **`5.77–6.14 GiB`** | **`0.44–0.49 GiB`** | **`95.9–96.5%` / `1.011×`** | **100%** |
| **Ultra-low RAM (`2.3%` cache, `97.7%` on SSD):** | | | | | | |
| **`mnemo v4.1 --moe-ssd-mb 1100`** | **`4.61`** (`6.27 s`) | **`4.79`** (`9.52 s`) | **`2.80 GiB`** | — | **`97.3–97.7%` / `1.006×`** | **100%** |

> **Result on 80B Pure CPU (busy 16 GB PC):** **`1.82×–1.94×` faster decode**, **`3.18×–3.78×` faster TTFT**, **`1.5×` less RAM**, and **`16×` less Standby bloat** — all at **100% bit-exact SHA-256 identity**.

### 2. Pure CPU (`-ngl 0`) — `Qwen3.6-35B-A3B-UD-Q4_K_M` (`20.61 GiB`)

| Mode (`5.05 GiB` RAM limiter, `n=256`) | Cohesive `tok/s` (`TTFT`) | Multidomain `tok/s` (`TTFT`) | Peak RAM WS | Bit-exact |
|---|---:|---:|---:|---:|
| Stock `llama.cpp -lm mmap -nr` | `5.14` (`16.19 s`) | `3.89` (`24.58 s`) | `8.40–9.08 GiB` | 100% |
| **`mnemo v4.1 --moe-ssd-mb auto` (`750 MiB`)** | **`5.27`** (`5.81 s`) | **`4.69`** (`7.93 s`) | **`3.37 GiB`** | **100%** |
| **`mnemo v4.1 --moe-ssd-mb 1400`** | **`5.52`** (`5.33 s`) | **`5.27`** (`7.24 s`) | **`3.94 GiB`** | **100%** |

### 3. Optional Small-GPU Hybrid (`1.8–2.5 GiB` VRAM dense+KV, `0` experts in VRAM, `v4.2`)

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

## CLI Usage

```bash
# Auto-size safe RAM pool (leaves ~2.2 GiB headroom for OS / browser / IDE)
llama-completion -m model.gguf -ngl 0 -t 7 --moe-ssd-mb auto --moe-ssd-stats -p "..."

# Explicit hot-expert RAM budget (e.g., 4000 MiB)
llama-completion -m model.gguf -ngl 0 -t 7 --moe-ssd-mb 4000 --moe-ssd-prefetch 1 --moe-ssd-stats -p "..."
```

---

## Roadmap — `mnemo v5` (Pure CPU North Star: `20+ tok/s` Lossless on 16 GB RAM)

Current active development targets **`Ryzen 5 5600 + 16 GB RAM` (pure CPU, leaving headroom for Chrome & VS Code)** on two 2026 flagship sparse MoEs ([MNEMO-2026-MOE-MODEL-SURVEY.md](literature/MNEMO-2026-MOE-MODEL-SURVEY.md)):
- **`LiquidAI/LFM2.5-24B-A2B`** (`24B` total / `2.0–2.3B` active, `64` experts `top-4`, `13.53 GiB` Q4_K_M + `LFM2.5-350M` draft)
- **`Qwen/Qwen4-35B-A3B`** (`35B` MoE + `20B` Engram split + `2B` native MTP sidecar, `3B` active)

Key `v5` upgrades:
- [ ] **Online `Q4_K → Q4_K_8x8` repack** inside the hot `VirtualAlloc` cache on IOCP worker threads (zero extra RAM, zero GGUF modification, `+10–20%` CPU speed)
- [ ] **Portable LLVM (`clang-cl`) AVX2 Release build** (`+6–8%` over MSVC)
- [ ] **`batch_decode` (`1 ≤ n_tokens ≤ 8`) Direct I/O path** for lossless **Speculative Decoding (`--spec-type draft-mtp` / draft models)**

---

## Repository Structure

```text
mnemonic/
├── README.md                          # Project overview (this file)
├── REPORT.md                          # Full scientific report, tables & audit (Sections 1–11)
├── AGENTS.md                          # Verified facts, closed hypotheses & Windows NTFS rules
├── NEXT-STEPS.md                      # Active mnemo v5 engineering roadmap
├── literature/
│   ├── MNEMO-2026-MOE-MODEL-SURVEY.md # 2026 sparse MoE survey for Pure CPU + 16 GB RAM
│   └── CLAUDE-SCIENCE-LIT-REVIEW-2026-12-04.md
└── experiments/
    ├── step0/                         # Step 0: OLMoE traces & neural prefetcher falsification
    ├── step05/                        # Step 0.5: NVMe Direct I/O bench, sim v2, FlashMoE & quality audits
    ├── step06_qwen36/                 # Step 3: Qwen3.6-35B real traces (Naive0.5L discovery, KEEP falsification)
    ├── step07_stage2_local/           # Step 2: GGUF audit, 3slice_QD6 proof, Zero-Commit RAM limiter
    ├── step08_stage4_cpp/             # Core C++ engine: ggml-moe-ssd.{h,cpp} + llama.cpp b12499 patch
    ├── step09_qwen3_80b/              # Phase C: Live 80B-A3B Pure CPU benchmarks
    └── step10_gpu_hybrid/             # Step 10: Live small-GPU (1.8–2.5 GiB) + RAM + SSD hybrid
```
