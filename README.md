<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic — Run 15B–80B+ MoE LLMs straight from NVMe SSD on Pure CPU" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v5.7.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v5.7.0" /></a>
  <img src="https://img.shields.io/badge/BIT--EXACT-80%2F80%20SHA--256-18D860?style=for-the-badge&labelColor=111015" alt="80/80 SHA-256 Bit-Exact" />
  <img src="https://img.shields.io/badge/UI%20JITTER-0%20DROPS-FFB800?style=for-the-badge&labelColor=111015" alt="0 UI Drops" />
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(CPU%20ONLY)-FF5722?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="License: MIT" /></a>
</p>

<p align="center">
  <b>Run modern 15B–80B+ Mixture-of-Experts models on a regular 16 GB Windows PC — straight from NVMe SSD, with browser &amp; IDE running smoothly alongside.</b>
</p>

---

### How It Works

Standard `llama.cpp` falls back to OS `mmap` when a model doesn't fit in RAM — causing 25–48 s prompt stalls, 200+ ms Windows freezes, and swap storms. **`mnemonic`** streams cold routed experts directly from NVMe via **Win32 Direct I/O (`FILE_FLAG_NO_BUFFERING`) + 4-thread IOCP** into a fixed `4–8 GiB` per-layer LFU cache, locking CPU usage to ~50% (`0` frame drops `> 16.6 ms`). For long contexts (`16K–256K`), built-in **[`mneme-kv`](https://github.com/TheRofli/mneme-kv)** automatically tiers KV pages (`20% RAM / 80% NVMe`) with zero training and `100%` needle retrieval.

<p align="center">
  <img src="assets/pipeline.svg" alt="NVMe SSD -> Direct I/O IOCP -> Fixed RAM Pool -> Pure-CPU Compute" width="100%" />
</p>

---

### Stock `llama.cpp` vs. `mnemonic` (Matched RAM Budgets)

> **Transparency Note:** Every row below compares `mnemonic` against `llama.cpp` under the **same RAM constraint** on `AMD Ryzen 7 5800XT` (Dual-Channel **DDR4-3200**, `4–5` CPU threads, no GPU, `Samsung 970 EVO Plus PCIe 3.0 NVMe`, Windows 11). `16 GB PC` tight-memory rows use a `ZeroCommitRAMLimiter` hard working-set constraint (physical 16 GB Intel i5 & live DDR5-5600+ multi-rig benchmarks are scheduled next; DDR5 figures below are bandwidth-scaled *estimates* marked `Est.`). Full KLD matrices, exact commands, and raw JSON logs live in **[REPORT.md](REPORT.md)** and **[experiments/](experiments/)**.

| Model & Scenario | RAM Budget / Peak WS | Stock `llama.cpp`<br>*(DDR4, matched)* | **`mnemonic`**<br>*(DDR4, measured)* | DDR5-5600+<br>*(Est.)* | Verified Gain & Raw Proof |
|---|---|---:|---:|---:|---|
| **MiniCPM5-15B-A2.5B** *(Busy 16 GB PC, `4.53 GiB` lim.)* | `4.0 GiB` WS / `4.1 GiB` SSD | `12.9 tok/s` *(`7.15 GiB` spill, `210.6 ms` freeze!)* | **`13.7–16.1 tok/s`** | `~24–28 tok/s` | **`-3.17 GiB` RAM, `28×` lower UI spike (`6.2 ms`, `0` freezes)** · [`step15`](experiments/step15_minicpm5_opt/) |
| **MiniCPM5-15B-A2.5B** *(Mid-RAM SSD tier)* | `5.4 GiB` WS / `2.7 GiB` SSD | — *(spills via OS `mmap`)* | **`17.3–20.1 tok/s`** | `~29–36 tok/s` | **Matches full-RAM speed inside `5.4 GiB`, `0` UI drops** · [`step15`](experiments/step15_minicpm5_opt/) |
| **MiniCPM5-15B-A2.5B** *(Full-RAM, `E5 C2`)* | `8.1 GiB` WS / `0 GiB` SSD | `20.1 tok/s` *(`8.63 GiB`, `Q4_K_M`)* | **`22.2–25.7 tok/s`** | `~39–46 tok/s` | **`+10%` lossless (`E5 C2`) / `+28%` Balanced (`~1%` loss), `0` drops** · [`step15`](experiments/step15_minicpm5_opt/) |
| **MiniCPM5-15B-A2.5B** *(`256K` Context + `mneme-kv`)* | `7.1 GiB` WS / `8.2 GiB` NVMe | `7.0` *(FP16 `12.45 GiB`)* / `6.3` *(Q8 `9.17 GiB`)* | **`11.9 tok/s`** | `~20–22 tok/s` | **`-5.4 GiB` RAM vs FP16, `+70–89%` decode, `100%` NIAH** *(sync Quest)* |
| **Qwen4-35B-A3B** *(57B, Busy 16 GB PC, `4.68 GiB` lim.)* | `4.1 GiB` WS / `29.7 GiB` SSD | `3.3 tok/s` *(`7.69 GiB` spill, `27.7 s` TTFT)* | **`4.2 tok/s`** | `~7–8 tok/s` | **`1.27×` decode, `2.80×` TTFT (`9.9 s`), `6.1×` less Standby** · [`step11`](experiments/step11_mnemo_v5/) |
| **Qwen4-35B-A3B** *(57B + `FR-Spec 65k` MTP, `8 GiB` tier)* | `7.9 GiB` WS / `25.9 GiB` SSD | — *(spills heavily in `8 GiB`)* | **`9.5–10.9 tok/s`** | `~17–21 tok/s` | **`E5 V2a/V4` + `k2=8` norm inside `7.9 GiB`, `0` UI drops** · [`step14`](experiments/step14_qwen4_e5/) |
| **Qwen4-35B-A3B** *(57B, Full-RAM `-t 5 KMP_BLOCKTIME=1`)* | `22.3 GiB` WS / `10.7 GiB` lazy | `9.4` *(no-spec)* / `11.0` *(MTP `65k`)* | **`13.0 tok/s`** | `~22–25 tok/s` | **`+18.2%` over same-thread MTP via `E5 V2a` (`-617 MiB`), `0` drops** · [`step14`](experiments/step14_qwen4_e5/) |
| **LFM2.5-24B-A2B** *(Busy 16 GB PC, `4.68 GiB` lim.)* | `3.7 GiB` WS / `10.0 GiB` SSD | `3.8 tok/s` *(`7.58 GiB` spill, `25.3 s` TTFT)* | **`5.4 tok/s`** | `~9–10 tok/s` | **`1.42×` decode, `3.16×` TTFT (`8.0 s`), `2.0×` less RAM, 100% lossless** · [`step11`](experiments/step11_mnemo_v5/) |
| **LFM2.5-24B-A2B** *(Mid-RAM SSD tier + `DSpark-Q4`)* | `6.9` / `8.9 GiB` WS | — *(100% lossless Direct I/O)* | **`11.9` / `14.7 tok/s`** | `~21` / `~26 tok/s` | **`batch_decode Naive1L` (`90.2%` hit+pf), `0` UI drops** · [`step16`](experiments/step16_v54_lossless/) |
| **Qwen3-Next-80B-A3B** *(45 GiB, `6.48 GiB` lim.)* | `5.8 GiB` WS / `39.3 GiB` SSD | `3.1 tok/s` *(`9.29 GiB` spill, `37.3 s` TTFT)* | **`5.9 tok/s`** | `~10–11 tok/s` | **`1.90×` decode, `3.78×` TTFT (`9.9 s`), `16×` less Standby, bit-exact** · [`step09`](experiments/step09_qwen3_80b/) |

> *Ranges (e.g. `17.3–20.1 tok/s`, `9.5–10.9 tok/s`) denote **Lossless → Balanced** (`~1%` quality loss via `k2 = k_train` router normalization; `LFM2.5` and `Qwen3-Next-80B` are 100% SHA-256 bit-exact).*

---

### Getting Started

#### Option 1 — Windows Desktop App `v5.7.0` (Recommended)

Download **`mnemonic-setup-v5.7.0.exe`** (1-click Windows Installer — no admin UAC required, custom install path, Desktop & Start Menu shortcuts, clean Windows uninstaller) or the portable **`mnemonic-win64-v5.7.0.zip`** archive from [**GitHub Releases**](https://github.com/TheRofli/mnemonic/releases/latest) — **zero Python, zero terminal, zero Electron RAM bloat**:

- **1-Screen First-Run System Scan & Setup:** Launches cleanly into a guided hardware scan detecting your **CPU, physical cores, available RAM, DDR4/DDR5 MHz, and NVMe free space** — confirm your models folder and initialize in one click.
- **256K `mneme-kv` Auto-Enabled (`>= 16K`):** Uses compact stock RAM KV at `4K` and automatically engages **`20% RAM / 80% NVMe`** sparse KV at `16K–256K` (`1` clean KV Tier selector in `CFG`).
- **One-Click Curated Models & Unlimited Local GGUFs:** Download + resume + Auto `E5` optimization for `MiniCPM5-15B`, `LFM2.5-24B`, and `Qwen4-35B (57B)`, plus custom `.gguf` import in a compact scrollable model list.
- **Ultra-Light Tray Host, Chat, & 1-Click `BENCH`:** Interactive **RAM ↔ Speed slider**, plain-language **Lossless / Balanced (`~1% quality loss`)** toggle, **Zero-Lag 50% CPU lock**, built-in streaming **Chat** (`http://127.0.0.1:11435` OpenAI API), **1-click Hardware Benchmark** export, and **GitHub Auto-Updater**.

```powershell
# Or build both dist\mnemonic-setup-v5.7.0.exe and portable dist\mnemonic-win64\ locally
powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1
```

#### Option 2 — Standalone CLI & Source Build (`mnemo.cmd`)

Prefer scripts, terminal workflows, or custom integrations? `mnemo.py` / `mnemo.cmd` uses only Python's standard library (`0` pip installs), parses any GGUF header in `< 5 ms`, and drives the same `ggml-moe-ssd` Direct I/O engine:

```powershell
# Inspect GGUF architecture, routed %, and RAM slider bounds
.\mnemo.cmd inspect path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G

# Interactive chat (supports --ram auto|50%|6G|8G and --mode lossless|balanced)
.\mnemo.cmd run path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --mode balanced

# Local OpenAI-compatible API server (works with Continue, Cursor, Open WebUI)
.\mnemo.cmd serve path\to\qwen4_e5-00001-of-00002.gguf --ram 8G --port 11435

# Standardized hardware benchmark (tok/s, Peak RAM WS, Windows UI Jitter -> JSON + Markdown)
.\mnemo.cmd bench path\to\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G
```

<details>
<summary><b>Build the C++ Engine (<code>ggml-moe-ssd</code> + <code>mneme-kv</code>) from Source</b></summary>

1. Clone `llama.cpp` at commit `b12499` into `third_party/llama.cpp`.
2. Apply [`experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch`](experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch) and copy [`ggml-moe-ssd.h`](experiments/step08_stage4_cpp/ggml-moe-ssd.h) + [`ggml-moe-ssd.cpp`](experiments/step08_stage4_cpp/ggml-moe-ssd.cpp) into `ggml/src/ggml-cpu/`, [`minicpm5-moe.cpp`](experiments/step08_stage4_cpp/minicpm5-moe.cpp) into `src/models/`, and [`llama-mneme-kv.h`](experiments/step08_stage4_cpp/llama-mneme-kv.h) + [`llama-mneme-kv.cpp`](experiments/step08_stage4_cpp/llama-mneme-kv.cpp) + [`mneme_kv/`](experiments/step08_stage4_cpp/mneme_kv/) into `src/`.
3. Compile with **LLVM `clang-cl` + Ninja** in two profiles:
   - `build-mnemo-noomp` (`-DGGML_OPENMP=OFF`) — fastest on narrow-expert models (`MiniCPM5`)
   - `build-mnemo-clang` (`-DGGML_OPENMP=ON`, run with `KMP_BLOCKTIME=1`) — fastest on speculative / wide-dense models (`LFM2.5`, `Qwen4`)
4. Run `app\Scripts\package_portable.ps1` to verify DLL closure and assemble `dist\mnemonic-win64\`. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for full build & test instructions.

</details>

---

### Ecosystem & Documentation

| Resource | Description |
|---|---|
| **[REPORT.md](REPORT.md)** | Full English engineering & benchmark report: 5 MoE architectures, `mneme-kv` 256K results, KLD audits, falsified hypotheses, & architectural laws |
| **[`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv)** | Companion zero-training sparse NVMe KV-cache engine (`20% RAM / 80% NVMe` for `16K–256K+` contexts) |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | C++ / `.NET 9` build steps, simulator tests, & hardware benchmark submission guide |
| **[experiments/README.md](experiments/README.md)** | Index of reproducible experiment scripts, traces, KLD matrices, & `ggml-moe-ssd` C++ engine source |
| **[app/](app/)** | `.NET 9` + `WebView2` portable Windows tray app source code, First-Run Setup Wizard, & xUnit test suite |

---

### Prior Art & Related Work

`mnemonic` builds on `llama.cpp` / `ggml` and sits alongside active 2024–2026 MoE & KV offloading systems:
- **MoE Expert Streaming:** `llama.cpp PR #25294` (`--moe-stream`, POSIX `O_DIRECT` + wave prefill), `Swap-MoE` (CPU 16 GB `mmap`/`madvise`), `Janas` (GPL-3.0 32 GB DDR5/Vulkan experiment), `Colibrì` (3-tier GPU/RAM/NVMe for 284B–744B), `Strata` (GPU+64 GB DDR5 dynamic tail-skip), `HOBBIT` (`arXiv:2411.01433`), `MoE-Infinity` (`arXiv:2401.14361`), `SSD-LLaMA` (`arXiv:2609.18110`), and top-`k2` renormalization (`arXiv:2609.04575`).
- **Sparse NVMe KV-Cache (`mneme-kv`):** `Quest` (ICML'24), `InfiniGen` (OSDI'24), `BasinKV / OasisKV` (`arXiv:2608.08097`, CUDA GPU), `SolidAttention` (USENIX FAST '26), `KVSwap` (ACM MobiSys '26), and `DUAL-BLADE` (ICDCS '26).
- **What `mnemonic` focuses on:** Pure-CPU Windows (`4–8 GiB` fixed RAM), native Win32 IOCP `FILE_FLAG_NO_BUFFERING` Direct I/O, `80/80` SHA-256 bit-exactness, `0` UI frame drops (`> 16.6 ms`), integrated CPU+NVMe sparse KV (`mneme-kv`), and a 1-click Windows desktop app.

---

### License

**`mnemonic`** is open-source software licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 TheRofli`). Third-party notices — including `llama.cpp` / `ggml` (`Copyright (c) 2023-2026 The ggml authors`, MIT License) — are documented in **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
