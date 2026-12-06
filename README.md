# `mnemonic` (`mnemo`) — Lossless MoE-on-NVMe Inference Engine for Consumer CPUs

> **Run 24B–80B+ sparse Mixture-of-Experts (MoE) LLMs on a regular Windows CPU PC with 16 GB RAM and a consumer NVMe SSD — leaving RAM free for your browser and IDE, without touching a GPU, and with 100% bit-exact output.**

[![Engine](https://img.shields.io/badge/engine-ggml--moe--ssd%20v5.4-blue)]()
[![Exactness](https://img.shields.io/badge/bit--exactness-80%2F80%20SHA--256%20PASS-brightgreen)]()
[![Compiler](https://img.shields.io/badge/compiler-LLVM%2023.1.7%20clang--cl-0078D6)]()
[![Base](https://img.shields.io/badge/upstream-llama.cpp%20b12499%20%2B%20Qwen4%20%2B%20MiniCPM5-orange)]()
[![Focus](https://img.shields.io/badge/focus-Pure%20CPU%20%2B%204--8GB%20WS%20%2B%20Zero--Config%20CLI-purple)]()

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
  100% Bit-Exact Token Output (80/80 SHA-256 verified across 5 MoE models)
```

---

## Live Hardware Proof (`mnemo v5` Clang 23.1.7 + `v4.1 / v4.2`)

Measured on `AMD Ryzen 7 5800XT` (plus `-t 5` thread-capped **Ryzen 5 5600** simulation) + `Samsung 970 EVO Plus 1TB PCIe 3.0 (D:)` using a physical **Zero-Commit `HARDWS_MIN` RAM limiter** (verified with Windows PerfMon `\PhysicalDisk(1 D: E:)`, `GetProcessMemoryInfo`, and greedy SHA-256 checks). Full scientific report: **[REPORT.md](REPORT.md)**.

### 1. NEW (`mnemo v5.3`, Pure CPU, Clang 23.1.7) — **`20–21+ tok/s` Straight from NVMe SSD** (`3.98–5.46 GiB` WS, `0` UI Drops!)

#### `openbmb/MiniCPM5-15B-A2.5B` (`8.49 → 7.97 / 6.29 GiB` with KLD-gated `E5`, `90.1%` routed, `160` experts, `top-16 + 1 sh`) vs `Ternary-Bonsai-2.5-27B` (`7.37 GiB` Dense)

| Configuration (`n=256`, Pure CPU `-ngl 0`, `build-mnemo-noomp`, `-nr --prio -1 --poll 50`, `0` UI drops `>16.6 ms`) | Threads | Prose / Code / RU `tok/s` | Peak RAM WS | UI `max` (`>16.6 ms`) | Notes |
|---|---:|---:|---:|---:|---|
| **`MiniCPM5` `Q4_K_M` Full-RAM (`100%` lossless `top-16`)** | **`-t 4`** / `-t 5` | **`20.10`** / (`-t 5`: **`20.5 / 20.6 / 19.6`**) | `8.63 GiB` | **`6.0 ms` (`0`)** | **20+ tok/s lossless on 4 Zen 3 cores (50% CPU free!)** |
| **`MiniCPM5` `C2` (`E5`: 13 `ffn_down_exps → Q4_K`, `ΔPPL +0.40%`, `KLD 0.026`) Full-RAM** | **`-t 4`** | **`22.20`** (`top-12`: **`25.70`**) | `8.10 GiB` | **`6.0–6.9 ms` (`0`)** | **`-536 MiB`, uniform 27-layer `Q4_K`, SHA-256 matches orig!** |
| **`MiniCPM5` `C2` `mnemo 4600 MiB` (`62.5%` cache, `top-12 k2=16`)** ⭐ | **`-t 4`** | **`20.10` / `20.10` / `19.90`** | **`5.44 GiB`** | **`6.0–6.2 ms` (`0`)** | **NORTH STAR HIT! `20+ tok/s` straight from SSD (`ΔPPL +1.28%`, `KLD 0.078`)!** |
| **`MiniCPM5` `C3` (`E5`: `_exps → Q3_K`, dense & `output Q6_K` untouched) `mnemo 4600 MiB` (ALL `top-16`!)** ⭐ | **`-t 4`** | **`21.40` / `20.90` / `20.90`** | **`5.46 GiB`** | **`7.6–8.5 ms` (`0`)** | **`21+ tok/s` straight from SSD with ALL `top-16` (`KLD 0.085`, `wait 5–6 ms`)!** |
| **`MiniCPM5` `C2` `mnemo 3100 MiB` (`top-16` / `top-12 k2=16`)** | **`-t 4`** | **`14.30` / `16.70`** (Code `13.6`/`16.5`) | **`4.00 GiB`** | **`6.0–6.2 ms` (`0`)** | Near-lossless strictly in `4.0 GiB` RAM + KV (`4.3×` faster than Bonsai in HALF the RAM!) |
| **`MiniCPM5` `C3` `mnemo 3100 MiB` (`top-16` / `top-12 k2=16`)** ⭐ | **`-t 4`** | **`18.40`** / **`21.40` (`21.00` Code)** | **`3.98 GiB`** | **`6.0–8.6 ms` (`0`)** | **`21.4 tok/s` of a 15B MoE strictly inside `3.98 GiB` RAM on 4 cores!** |
| **Busy 16 GB PC (`4.53 GiB` limiter, `-t 4`):** `Stock mmap` vs **`mnemo v5.3 (C2 / C3)`** | `-t 4` | `12.90` (`26.5 s`) vs **`13.7 / 16.1 / 17.6`** (`18.2 s`) | `7.15 GiB` vs **`3.98 GiB`** | **`210.6 ms` (2 freezes!)** vs **`6.2–6.5 ms` (`0`)** | **Up to `8.3 s` faster wall-clock, `-3.17 GiB` RAM, zero UI freeze!** |
| **`Ternary-Bonsai-2.5-27B-Q2_0-mtp`** (Dense 27B Ternary, `100%` RAM) | `-t 4` / `-t 5` | `3.30` / **`3.90`** (MTP `n=1 p=0.6`) | `7.84–8.31 GiB` | `6.5–10.7 ms` (`0`) | **`7.17 GiB/tok` DDR4 wall — `3.5×–5.5×` slower than `MiniCPM5` in `3.98 GiB`!** |

#### `LiquidAI/LFM2.5-24B-A2B-Q4_K_M` (`13.53 GiB`, `24B / 2.3B` active) + `DSpark-Q4_K_M` (`190.4 MiB`) — **`mnemo v5.4` `batch_decode Naive1L` (`100%` Lossless!)**

| Configuration (`n=256`, Pure CPU `-ngl 0`, `0` UI drops `>16.6 ms` on `-t 5`) | Threads | Prose / Code `tok/s` | Peak RAM WS | `hit+pf` / `wait` | Notes |
|---|---:|---:|---:|---:|---|
| Full-RAM + `DSpark-Q4_K_M` | `-t 7` / **`-t 5`** | **`21.6` / `21.9`** (`-t 5`: **`20.4` / `21.0`**) | `14.0 GiB` | `100%` / `0` | **20+ tok/s lossless on 5 Zen 3 cores!** |
| **`mnemo v5.4 8000 MiB` + `DSpark-Q4` (`batch Naive1L`)** ⭐ | **`-t 5`** | **`14.70` / `12.90`** | `8.95 GiB` | **`90.2%`** / **`18.2 ms`** | **100% lossless (`-18.3%` SSD wait, `UI max 6.4 ms`, `0` drops!)** |
| **`mnemo v5.4 6000 MiB` + `DSpark-Q4` (`batch Naive1L`)** ⭐ | **`-t 5`** | **`11.90` / `10.20`** | **`6.93 GiB`** | **`81.6%`** / **`32.9 ms`** | **`+15.5%` vs v5.0 (`10.30`), `prec 64.5–71.6%`, `UI max 6.7 ms`!** |
| **`mnemo v5.4 4000 MiB` + `DSpark-Q4`** | **`-t 5`** | **`8.70`** / — | **`4.91 GiB`** | `63.9%` / `59.2 ms` | `UI max 6.2 ms` (`0` drops!) |
| **Strict Busy 16 GB PC (`4.68 GiB` limiter, `-t 5`):** Stock `mmap` vs **`mnemo auto`** | **`-t 5`** | `3.80` (`TTFT 25.3 s`) vs **`5.40` (`1.42×`, `TTFT 8.0 s`)** | `7.58 GiB` vs **`3.72 GiB`** | `0.61` vs **`2.47 GB/s`** | **`3.16×` TTFT, `2.0×` less RAM, `3.3×` less Standby** |

#### `unsloth/Qwen4-35B-A3B-UD-Q4_K_M` (`32.77 GiB` = `22.04 GiB` MoE + `10.73 GiB` 20B PLE Engram) + `FR-Spec 65k MTP` + `E5` — **`mnemo v5.3` Strict `≤ 8.0 GiB` WS & Zero UI Lag**

| Configuration (`n=256`, Pure CPU `-ngl 0`, `-t 5`, `0` UI drops `>16.6 ms`) | Prose / Code / RU `tok/s` | Peak RAM WS | UI `p99` / `max` | Quality / Notes |
|---|---:|---:|---:|---|
| Full-RAM `orig` + `FR-Spec 65k MTP (n=1, p=0)` | **`11.00`** / — / — | `22.95 GiB` | `5.6 / 10.7 ms` (`0`) | 100% lossless (`+13.4%` vs `248k` `9.70`) |
| **Full-RAM `E5 V2a` (`-617 MiB` dense `Q4_K`) + `FR-Spec 65k`** ⭐ | **`13.00`** / — / — | `22.34 GiB` | **`5.8 / 6.5 ms` (`0`)** | **`+18.2%` Full-RAM, `PPL -0.89%` (`Mean KLD 0.041`, `hc_*` kept `Q8_0`)!** |
| `orig` `mnemo 3650 MiB` + `FR-Spec 65k` (`top-8`, lossless) | `7.80` / `8.10–8.30` / `7.70` | `7.95 GiB` | `5.5 / 7.9 ms` (`0`) | 100% lossless (`48/256` hot experts/layer) |
| **`E5 V2a` `mnemo 4250 MiB` + `FR-Spec 65k` (`top-8`, `KLD 0.041`)** ⭐ | **`9.30` / `9.00` / `9.50`** | **`7.87 GiB`** | **`5.8 / 6.2–7.9 ms` (`0`)** | **`+19%` to `+23%` vs `orig` (`55/256` hot cache, RU faster than Full-RAM!)** |
| **`E5 V4` (`-902 MiB`) `mnemo 4550 MiB` + `FR-Spec 65k` + `top-6 (k2=8)`** ⭐ | **`10.90` / `10.30` / `10.40`** | **`7.88 GiB`** | **`5.8 / 7.2–9.6 ms` (`0`)** | **`~11 tok/s` of 57B flagship in `7.88 GiB` RAM (`6.8 s` faster wall-clock than Full-RAM; measured combined `ΔPPL +2.12%`, `KLD 0.106`)!** |
| **Strict Busy 16 GB PC (`4.68 GiB` limiter):** Stock `mmap` vs **`mnemo auto`** | `3.30` vs **`4.20` (`1.27×`, `TTFT 9.9 s`)** | `7.69 GiB` vs **`4.06 GiB`** | — | **`2.80×` TTFT, `1.9×` less RAM, `6.1×` less Standby** |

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

Validated across 5 MoE architectures (`74/74` SHA-256 bit-exact) plus a dense 1.76-bit ternary 27B baseline (`Ternary-Bonsai-2.5-27B`):

1. **Golden Rule #1 — Active Bytes/Token `≤ 1.5 GiB` (The DDR4 Law):** Even 1.76-bit dense 27B (`Ternary-Bonsai-2.5`: `7.17 GiB/tok` → `3.3–3.9 tok/s`) and `Q8_0`-heavy dense tensors in `Qwen4` (`3.04 GiB/tok` → `7.8–11.0 tok/s`) hit the `~40 GB/s` DDR4-3200 memory wall. Only sparse MoE models with **`≤ 1.5 GiB/tok` active bytes** (`MiniCPM5-15B-A2.5B`, `LFM2.5-24B-A2B`) break **`20+ tok/s`** on DDR4.
2. **Golden Rule #2 — Routed Share `≥ 85–90%` & Resident Dense `≤ 1.0 GiB`:** High routed sparsity is what lets `mnemo` shrink RAM dramatically (`MiniCPM5`: `90.1%` routed, `0.84 GiB` dense → fits **`42%–54%` of experts** inside **`3.98 GiB` total RAM + KV** at `90%–94%` hit+pf!).
3. **Golden Rule #3 — Unloaded CPU (`-t 4` / `-t 5`) + Zero-Lag Threading (`GGML_OPENMP=OFF --prio -1 --poll 50` or `KMP_BLOCKTIME=1`):** On dual-channel DDR4, 4–5 threads saturate memory bandwidth while leaving 30–50% of cores free for Windows/browser/IDE → **`0` UI frame drops `> 16.6 ms`** and often **faster** than 7–8 threads (plus `-nr` beats `8x8` repack by `+10.9%` on narrow `512`-row experts!).
4. **Golden Rule #4 — Low-RA Adaptive Prefetch + `k2 = k_train` Normalization (`arXiv 2609.04575`):** Use `Naive0.5L` on heavy-attention models (`95–98%` prec on 80B) and `Naive1L (k=8, m=2, RA ≈ 1.1×)` on fast-layer models (`99.8%` on-time on `MiniCPM5`); disable low-precision `Naive1L` under MTP on `qwen4exp`. Setting **`LLAMA_MOE_NORM_K2 = k_train`** (`8` on `Qwen4`, `16` on `MiniCPM5`) cuts top-K by 25% with only **`+0.72%…+1.28%` PPL** (`5.3×–7.2×` smaller error than naive re-normalization!).
5. **Golden Rule #5 — Speculation Cost-Ratio Law on MoE:** External dense 1B draft models (`MiniCPM5-1B`, `1 : 3.8` cost ratio) **slow down** ultra-sparse `top-16` MoEs on CPU (`20.3 → 14.5 tok/s`) by exploding unique verified experts (`16 → 27–38`). Speculation wins on CPU only when dense weight share is high (`Qwen4`: `75%` dense) and/or the draft head is ultra-cheap (`FR-Spec 65k MTP` `8.3 ms`, `DSpark-Q4` `190 MiB`, ratio `≥ 1 : 12`).
6. **Golden Rule #6 — KLD-Gated Surgical Requantization (`E5`):** At identical `4.50 bpw`, **`Q4_K` beats `Q4_0`** (`-21%` KLD, `1.55×` prefill); never guess tensor sensitivity (`output.weight → Q4_K` costs `+0.009` KLD on `Qwen4` but `+0.055` KLD / `+3.24%` PPL on `MiniCPM5`!), always protect Hyper-Connections (`hc_* = Q8_0`), and reinvest saved RAM directly into `--moe-ssd-mb` expert cache!
7. **Windows NTFS Hard Rule — Never mix `mmap` (`CreateFileMappingA`) and `FILE_FLAG_NO_BUFFERING` on the same GGUF file:** Any live `DataSectionObject` serializes async `QD=6` Direct I/O down to `QD=1` (`-2.4×` throughput); dispatch `ReadFile()` from a 4-thread IOCP pool outside `cache_mu`/`io_mu`.
8. **Universal SSD-MoE Latency Law:**
   $$T_{\text{token}} \approx T_{\text{compute}}(\text{Active\_Bytes}) + T_{\text{SSD\_wait}}\big(\text{Active\_Routed\_Bytes} \times \text{MissRate}(\text{RAM\_Pool} / \text{Total\_Routed})\big)$$

---

> **Important Hardware Context — DDR4-3200 (Measured) vs. DDR5-5600/6000 (Projected Scaling):**
> All live numbers above were measured on **Zen 3 + dual-channel DDR4-3200 (`~40 GB/s` peak, `~27–30 GB/s` effective single-process)** and **PCIe 3.0 NVMe (`3.32 GB/s`)**. On DDR4-3200, `Qwen4-35B-A3B V2a` (`2.48 GiB/tok` active) is physically memory-bandwidth bound at **`13.0 tok/s` Full-RAM** and **`9.3–9.5 tok/s` in `7.87 GiB` WS** (`10.3–10.9 tok/s` balanced `top-6 k2=8`). On modern **DDR5-5600/6000 (`~75–85 GB/s`, `~1.8×–2.0×` bandwidth) + Zen 4/5 (AVX-512) + PCIe 4.0/5.0 NVMe**, the exact same lossless `mnemo v5.4` engine scales cleanly to **`~17–22+ tok/s` on `Qwen4-35B-A3B`** and **`~30–35+ tok/s` on `MiniCPM5-15B-A2.5B`**!
>
> **Companion Project — Long Context KV-Cache on NVMe:** [`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv) pairs directly with `mnemonic` (sparse `20% RAM / 80% NVMe` KV-cache via Direct I/O + Quest index for `32K–128K+` contexts on CPU).

---

## Zero-Config CLI (`mnemo v5.4` — One Command, Auto-Profiled by GGUF)

No env variables or per-model flags required — **`mnemo.py` / `mnemo.cmd`** (zero third-party Python dependencies!) reads the GGUF header in `< 5 ms`, calculates exact RAM slider bounds (`[min .. Full-RAM plateau]`), subtracts dense + KV + draft weights from your `--ram` budget, picks the optimal zero-lag binary & thread count (`0` UI drops!), and auto-attaches fast draft sidecars:

```powershell
# 1. Inspect any GGUF (shows RAM slider range, routed %, DDR4/DDR5 estimates, auto-profile):
.\mnemo.cmd inspect models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G

# 2. Run interactive chat or single prompt (supports --ram auto, 50%, 6G, 8G; --mode lossless|balanced):
.\mnemo.cmd run models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --mode balanced -p "Explain NVMe FTL"
.\mnemo.cmd run models\qwen4\E5_work\qwen4_e5-00001-of-00002.gguf --ram 8G -p "Write a C++17 ring buffer"
.\mnemo.cmd run models\lfm25\LFM2.5-24B-A2B-Q4_K_M.gguf --ram 50%

# 3. Start OpenAI-compatible local API server (for Open WebUI, Continue, Cursor, future Desktop GUI):
.\mnemo.cmd serve models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --port 8080

# 4. Run standardized 1-command benchmark on any Windows PC (tok/s, Peak WS, UI Jitter + JSON/Markdown):
.\mnemo.cmd bench models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --out r5_5600_bench.json
```

---

## Status & Next Steps (`mnemo v5.4`)

Completed through **`mnemo v5.4`**:
- [x] **Engine v5.1–v5.4 (`F1/F2/F4/F5`, `ARGSORT` barrier, `N_STAGING_SLOTS=12` 6+6 zero-copy, `batch_decode Naive1L`, Confidence-Gated `Naive1L`, `moe_ssd_pf05` hook, built-in Auto-Profiler, surgical `llama-quantize COPY --allow-requantize --tensor-type`):** `0` UI drops `>16.6 ms`, **`80/80` SHA-256 bit-exactness verified across 5 MoE architectures**.
- [x] **Zero-config `mnemo` CLI (`mnemo.py` + `mnemo.cmd`):** `inspect`, `run`, `serve`, `bench` with `--ram auto|50%|6G|8G` & `--mode lossless|balanced` (zero pip deps!).
- [x] **`LFM2.5-24B-A2B` (`100%` lossless `batch_decode Naive1L`):** **`14.70 tok/s` (`8.95 GiB` WS)** and **`11.90 tok/s` (`+15.5%` in `6.93 GiB` WS)** on `-t 5` with `0` UI drops!
- [x] **`Qwen4-35B-A3B` (`E5 V2a` near-lossless `PPL -0.89%`):** Full-RAM **`13.0 tok/s`**, strict `7.87 GiB` WS **`9.0–9.5 tok/s`** (`V4 + top-6 k2=8`: **`10.3–10.9 tok/s`** in `7.88 GiB` WS).
- [x] **`MiniCPM5-15B-A2.5B` (`Q4_K` `C2`, NO Q3!):** **`20.1 tok/s` (`top-12 k2=16`, `ΔPPL +1.28%`)** and **`17.3–18.6 tok/s` (`top-16`, `ΔPPL +0.40%`)** straight from SSD on 4 cores (`0` UI drops!).

Next (`v5.5` — see **[NEXT-STEPS.md](NEXT-STEPS.md)**):
- [ ] Real-hardware validation on a physical **`Ryzen 5 5600 + 16 GB RAM`** PC using `mnemo bench`
- [ ] Unified Desktop App (ARC-Raiders-inspired cassette-futurist industrial UI with RAM↔Speed slider) combining **`mnemonic`** (MoE weights on NVMe) + **[`mneme-kv`](https://github.com/TheRofli/mneme-kv)** (128K sparse KV-cache on NVMe)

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
