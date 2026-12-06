<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic — Run 15B–80B+ MoE LLMs straight from NVMe SSD on Pure CPU" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/ENGINE-v6.0.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Engine v6.0.0" /></a>
  <img src="https://img.shields.io/badge/BIT--EXACT-100%2B%20SHA--256-18D860?style=for-the-badge&labelColor=111015" alt="100+ SHA-256 Bit-Exact" />
  <img src="https://img.shields.io/badge/16K--32K%20RULER-100%25%20PASS-2EE6C5?style=for-the-badge&labelColor=111015" alt="100% 16K-32K RULER" />
  <img src="https://img.shields.io/badge/UI%20JITTER-0%20DROPS-FFB800?style=for-the-badge&labelColor=111015" alt="0 UI Drops" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="License: MIT" /></a>
</p>

<p align="center">
  <b>Run modern 15B–80B+ Mixture-of-Experts models on a regular 16 GB Windows PC — straight from NVMe SSD, with browser &amp; IDE running smoothly alongside.</b>
</p>

---

### How It Works (`v6.0`)

Standard `llama.cpp` and `mmap`-based stream wrappers (`Swap-MoE`) hit the Windows page-fault wall (`110K–215K` hard faults/s, `8–9 GiB` Standby bloat, `200–338 ms` UI freezes) whenever weights spill to SSD. **`mnemonic v6.0`** bypasses the OS page cache completely:

- **Win32 IOCP Direct I/O (`FILE_FLAG_NO_BUFFERING`):** Streams cold routed experts at up to `2.36 GB/s` into a fixed `4–8 GiB` per-layer LFU cache with **`QD=6` ring prefill** (`18.9×` less prefill stall, `2.8×–3.8×` less SSD read at `ub=2048`), locking CPU usage to ~50% (`0` UI drops `> 16.6 ms`).
- **Per-Token Dynamic Tail-Skip + `k2 = k_train` Renormalization:** Cuts KLD by **`-45.4%`** vs static top-k pruning (and **`75×` lower KLD** than `Swap-MoE --expert-fixation`, which collapses to `+1,566%` PPL).
- **Integrated [`mneme-kv v2.0`](https://github.com/TheRofli/mneme-kv) (`Q8_0 Sparse-V` + `Quest alpha=0.25` + `(b+1)` Co-Fetch + Native QSA):** Tiers `16K–256K` KV pages (`20% RAM / 80% NVMe`) with **`100.0%` real `16K–32K` RULER accuracy** across `MiniCPM5` & `Qwen4-35B` and up to **`2.94×` faster 32K decode**.

<p align="center">
  <img src="assets/pipeline.svg" alt="NVMe SSD -> Direct I/O IOCP -> Fixed RAM Pool -> Pure-CPU Compute" width="100%" />
</p>

---

### Head-to-Head on 16 GB Windows PC (`mnemonic v6.0` vs. Stock `llama.cpp` vs. `Swap-MoE`)

> **Transparency Note:** Measured on `AMD Ryzen 7 5800XT` (Dual-Channel **DDR4-3200**, `4–5` threads, no GPU, `Samsung 970 EVO Plus PCIe 3.0 NVMe`, Windows 11, identical `LLVM 23.1.7 clang-cl` toolchain). `16 GB PC` rows enforce strict RAM pressure via `ZeroCommitRAMLimiter` (live runs on **DDR5-5600/6000** and a physical **16 GB Intel i5** PC are next; DDR5 numbers are bandwidth-scaled `Est.`). Every digit is backed by raw JSON logs in **[docs/BENCHMARKS_V6.md](docs/BENCHMARKS_V6.md)** and **[experiments/](experiments/)**.

| Benchmark (16 GB PC Limiter) | Stock `llama.cpp`<br>*(mmap `-nr`)* | `Swap-MoE`<br>*(same `clang-cl` build)* | **`mnemonic v6.0`**<br>*(Lossless / Full-Stack)* | Verified Gain (Raw JSON) |
|---|---:|---:|---:|---|
| **Qwen4-35B** (`6.5 GiB` busy lim.) | `5.1 tg` · `3.3 pp` · `57.3 s` | `2.4 tg` · `3.0 pp` · `84.5 s` *(`3200M`)* | **`5.9` / `7.0 tg`** · **`17.1 pp`** · **`29.4 s`** | **`2.46×–2.92×` vs `Swap-MoE`, `5.7×` TTFT, `144×` fewer faults/s** · [`step20`](experiments/step20_v6_phase_c_h2h/) |
| **Qwen4-35B** (`8.5 GiB` clean lim.) | `4.6 tg` · `3.7 pp` · `56.7 s` | `2.7–4.4 tg` · `3.5–3.7 pp` · `57–75 s` | **`6.1` / `7.7` / `10.2 tg`** · **`22.9 s`** | **`2.26×–3.78×` vs `Swap-MoE`, `8×` less Standby, `3×` less SSD read** · [`step20`](experiments/step20_v6_phase_c_h2h/) |
| **Qwen4-35B Quality** (`4K` KLD) | `PPL 5.75` *(base)* | `PPL 95.74` *(**`+1,566%`**, `fix 4`)* | **`PPL 5.78` (`+1.14%`, `KLD 0.042`)** | **`75×` lower KLD** than `Swap-MoE --expert-fixation` · [`step17`](experiments/step17_v6_phase_b1/) [`step20`](experiments/step20_v6_phase_c_h2h/) |
| **MiniCPM5-15B** (`4.5 GiB` lim.) | `8.4 tg` · `6.6 pp` · `338 ms` freeze! | *N/A (no `minicpm5_moe`)* | **`11.0` / `15.1 tg`** · **`30.2 pp`** · **`6.5 ms`** | **`1.80×` decode, `4.58×` TTFT, `52×` lower UI spike (`0` drops)** · [`step20`](experiments/step20_v6_phase_c_h2h/) |
| **MiniCPM5 32K Context** (`RULER`) | `3.1 tg` · `8.73 GiB` *(Dense FP16)* | *N/A* | **`9.1 tg`** *(`7.98 GiB`)* · **`6.1 tg` (`5.65 GiB`)** | **`2.94×` decode, `100.0%` 32K RULER (`MK-NIAH/VT/CWE`)** · [`step18`](experiments/step18_v6_phase_b2_kv/) [`step19`](experiments/step19_v6_phase_c_ruler/) |
| **Qwen4-35B 16K Native QSA** (`RULER`) | `5.0 tg` · `7.10 GiB` *(Stock QSA)* | *N/A* | **`5.5 tg`** *(`6.84 GiB`, `95%` hit)* | **`+10%` decode, `100.0%` 4-family 16K RULER (`25/75` NVMe)** · [`step18`](experiments/step18_v6_phase_b2_kv/) [`step19`](experiments/step19_v6_phase_c_ruler/) |

> **Why `llama.cpp PR #25294` wasn't benchmarked head-to-head on Windows:** Source audit of commit `1248fd8` (`src/llama-moe-stream.cpp:60-72`) confirms `_WIN32` ignores `O_DIRECT` (`GGML_UNUSED(direct)`) and serializes buffered `QD=1` `fseek+fread` under a global `static std::mutex io_mtx`, and predates `qwen4exp` / `minicpm5_moe`.

---

### Full Model Matrix: DDR4-3200 (Measured) & DDR5-5600+ (`Est.`)

| Model & Tier | Peak RAM / On NVMe | DDR4-3200<br>*(Measured)* | DDR5-5600+<br>*(Est.)* | Key Highlights (`0` UI Drops `> 16.6 ms`) |
|---|---|---:|---:|---|
| **MiniCPM5-15B-A2.5B** *(4 GiB SSD tier)* | `4.0 GiB` / `4.1 GiB` | **`12.5–15.4 tok/s`** | `~22–28 tok/s` | `Dynamic Tail top_p=0.85` (`KLD 0.072`), `48.5 t/s` 4K prefill (`0.0 ms` wait) · [`step17`](experiments/step17_v6_phase_b1/) |
| **MiniCPM5-15B-A2.5B** *(5.4 GiB SSD tier)* | `5.4 GiB` / `2.7 GiB` | **`14.7–20.1 tok/s`** | `~26–36 tok/s` | `17.5` (`Tail p=0.85`) / `20.1 tok/s` (`E5 C2 top-12`), `32K` `mneme-kv` in `5.65 GiB` · [`step15`](experiments/step15_minicpm5_opt/) [`step17`](experiments/step17_v6_phase_b1/) |
| **MiniCPM5-15B-A2.5B** *(Full-RAM, `E5 C2`)* | `7.3–8.1 GiB` / `0 GiB` | **`17.9–25.7 tok/s`** | `~32–46 tok/s` | `22.2` lossless / `25.7 tok/s` balanced (`-t 4`, 50% CPU free) · [`step15`](experiments/step15_minicpm5_opt/) |
| **Qwen4-35B-A3B** *(57B, `8 GiB` `V2a` + `65k` MTP)* | `7.8 GiB` / `25.9 GiB` | **`8.7–9.6 tok/s`** | `~16–18 tok/s` | `Dynamic Tail top_p=0.88` (`KLD 0.042`), `40.3 t/s` 4K prefill (`18.9×`↓ stall) · [`step17`](experiments/step17_v6_phase_b1/) |
| **Qwen4-35B-A3B** *(57B, `8 GiB` `E6 Q3_K` Turbo)* | `7.8 GiB` / `19.0 GiB` | **`9.8–11.0 tok/s`** | `~19–21 tok/s` | **88–92% of DDR4 Full-RAM ceiling (`12.0 tok/s`)** inside `7.81 GiB` WS · [`step17`](experiments/step17_v6_phase_b1/) |
| **Qwen4-35B-A3B** *(57B, Full-RAM `V2a` + `65k`)* | `24.5 GiB` / `10.7 GiB` | **`12.5–13.3 tok/s`** | `~22–25 tok/s` | Physical DDR4-3200 ceiling (`~3.04 GiB/tok` active weights) · [`step17`](experiments/step17_v6_phase_b1/) |
| **LFM2.5-24B-A2B** *(`6.9–8.9 GiB` + `DSpark-Q4`)* | `6.9–8.9 GiB` / `5–7 GiB` | **`11.9–14.7 tok/s`** | `~21–26 tok/s` | 100% SHA-256 lossless, `batch_decode Naive1L` (`90.2%` hit+pf) · [`step16`](experiments/step16_v54_lossless/) |
| **Qwen3-Next-80B-A3B** *(`45 GiB`, `6.5 GiB` lim.)* | `5.8 GiB` / `39.3 GiB` | **`5.9 tok/s`** | `~10–11 tok/s` | `1.90×` decode & `3.78×` TTFT vs Stock `mmap`, `16×` less Standby · [`step09`](experiments/step09_qwen3_80b/) |

---

### Getting Started

#### Option 1 — Windows Desktop App (1-Click Installer)

Download **`mnemonic-setup-v5.7.0.exe`** (no admin UAC required, custom install path, clean uninstaller) or portable **`mnemonic-win64-v5.7.0.zip`** from [**GitHub Releases**](https://github.com/TheRofli/mnemonic/releases/latest) — **zero Python, zero terminal, zero Electron RAM bloat** *(v6.0 C++ engine updates are live on `main` below and will roll into the next packaged installer build)*:

- **1-Screen First-Run Hardware Scan:** Detects CPU, physical cores, available RAM, DDR4/DDR5 MHz, and NVMe free space.
- **256K `mneme-kv` Auto-Enabled (`>= 16K`):** Compact stock RAM KV at `4K`, automatic **`20% RAM / 80% NVMe`** sparse KV at `16K–256K`.
- **RAM ↔ Speed Slider + Zero-Lag 50% CPU Lock + Local OpenAI API (`http://127.0.0.1:11435`):** Built-in Chat, 1-click `BENCH` hardware telemetry, and custom `.gguf` import.

```powershell
# Build both installer (.exe) and portable zip locally
powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1
```

#### Option 2 — Standalone CLI (`mnemo.cmd`) & Source Build (`v6.0`)

`mnemo.py` / `mnemo.cmd` uses only Python's standard library (`0` pip installs), parses any GGUF header in `< 5 ms`, and drives the `ggml-moe-ssd v6.0` Direct I/O engine:

```powershell
.\mnemo.cmd inspect path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G
.\mnemo.cmd run path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --mode balanced
.\mnemo.cmd serve path\to\qwen4_e5-00001-of-00002.gguf --ram 8G --port 11435
.\mnemo.cmd bench path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G
```

<details>
<summary><b>Build the C++ Engine (<code>ggml-moe-ssd v6.0</code> + <code>mneme-kv v2.0</code>) from Source</b></summary>

1. Clone `llama.cpp` at commit `b12499` into `third_party/llama.cpp`.
2. Apply [`experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch`](experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch) and copy [`ggml-moe-ssd.{h,cpp}`](experiments/step08_stage4_cpp/) into `ggml/src/ggml-cpu/`, [`minicpm5-moe.cpp`](experiments/step08_stage4_cpp/minicpm5-moe.cpp) into `src/models/`, and [`llama-mneme-kv.{h,cpp}`](experiments/step08_stage4_cpp/) + [`mneme_kv/`](experiments/step08_stage4_cpp/mneme_kv/) into `src/`.
3. Compile with **LLVM `clang-cl` + Ninja**:
   - `build-mnemo-noomp` (`-DGGML_OPENMP=OFF`) — fastest on narrow-expert models (`MiniCPM5`)
   - `build-mnemo-clang` (`-DGGML_OPENMP=ON`, run with `KMP_BLOCKTIME=1`) — fastest on speculative / wide-dense models (`Qwen4`, `LFM2.5`)
4. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for full build & test instructions.

</details>

---

### Ecosystem, Documentation & Roadmap

| Resource | Description |
|---|---|
| **[docs/BENCHMARKS_V6.md](docs/BENCHMARKS_V6.md)** | Complete `v6.0` + `mneme-kv v2.0` benchmark archive: `Swap-MoE` H2H, `4K` KLD & prefill, `E6 Q3_K`, & `16K–32K` RULER |
| **[REPORT.md](REPORT.md)** | Historical `v1–v5.4` engineering report: 5 MoE architectures, falsified neural predictors, & DDR4 architectural laws |
| **[`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv)** | Companion `v2.0` zero-training sparse NVMe KV-cache engine (`Q8_0 Sparse-V`, `Quest alpha=0.25 + b+1`, Native QSA, `100%` RULER) |
| **[experiments/README.md](experiments/README.md)** | Full index of `step0`–`step20` scripts, raw JSONs, KLD corpora, & C++ engine source |
| **[app/](app/)** | `.NET 9` + `WebView2` Windows desktop tray app source, Setup Wizard, & xUnit tests |

#### Roadmap
- **Multi-Rig Hardware Validation:** Live non-emulated benchmarks on **DDR5-5600/6000** (verifying `Qwen4-35B` `~19–21 tok/s` & `MiniCPM5` `~30–40 tok/s`) and a **physical 16 GB RAM Intel i5** PC to replace all `Est.` / limiter rows with direct multi-machine measurements.
- **Enterprise Hybrid Local + Cloud MCP Task Routing:** Policy-aware OpenAI-compatible router keeping sensitive private codebases, internal docs, and `32K–256K` local context strictly on-device (`mnemonic` + `mneme-kv`), while selectively delegating non-sensitive frontier reasoning or tool-heavy queries to cloud LLMs/MCP endpoints.
- **Cross-Platform I/O Backends:** Linux `io_uring` (`O_DIRECT`) and macOS Apple Silicon unified-memory / NVMe tiers, plus packaging `v6.0` engine flags (`QD=6`, Dynamic Tail-Skip, `mneme-kv v2.0 Q8_0`) into the Windows `.exe` installer.

---

### Prior Art & License

`mnemonic` builds on `llama.cpp` / `ggml` alongside 2024–2026 MoE & KV offloading work (`llama.cpp PR #25294`, `Swap-MoE`, `Janas`, `Colibrì`, `Strata`, `HOBBIT`, `MoE-Infinity`, `SSD-LLaMA`, `top-k2` `arXiv:2609.04575`, `Quest`, `SolidAttention`, `KVSwap`, `DUAL-BLADE`).

Licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 TheRofli`). Third-party notices (`llama.cpp` / `ggml`, MIT) live in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
