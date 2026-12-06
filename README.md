<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic — Run 15B–80B+ MoE LLMs straight from NVMe SSD on Pure CPU" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemonic/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v5.6.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v5.6.0" /></a>
  <img src="https://img.shields.io/badge/BIT--EXACT-80%2F80%20SHA--256-18D860?style=for-the-badge&labelColor=111015" alt="80/80 SHA-256 Bit-Exact" />
  <img src="https://img.shields.io/badge/UI%20JITTER-0%20DROPS-FFB800?style=for-the-badge&labelColor=111015" alt="0 UI Drops" />
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(CPU%20ONLY)-FF5722?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-NON--COMMERCIAL-8E87A8?style=for-the-badge&labelColor=111015" alt="License: Non-Commercial" /></a>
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

### Stock `llama.cpp` vs. `mnemonic v5.6.0`

Even when a model fits in RAM, `mnemonic` outperforms stock `llama.cpp` via **zero-lag thread locking, surgical `E5` compression, `k2 = k_train` router normalization, and quantized draft sidecars (`FR-Spec 65k` / `DSpark-Q4`)**. When weights spill to SSD on a 16 GB PC, stock `llama.cpp` hits the **Windows `mmap` hard-fault wall** (`0.4–0.9 GB/s`, even on DDR5 systems) while `mnemonic` streams cold experts via **Direct I/O IOCP** at full NVMe speed with **`0` UI drops**.

| Model | RAM / On NVMe | DDR4-3200<br>Stock → **mnemonic** | DDR5-5600+<br>Stock → **mnemonic** | Key Gain vs. Stock `llama.cpp` |
|---|---|---:|---:|---|
| **Qwen4-35B-A3B** *(57B + MTP)* | **22.3** / **10.7 GiB** | `7.7` → **13.0 tok/s** | `~13–14` → **~22–25 tok/s** | `+69%` faster (`E5 V2a` + `FR-Spec 65k`), `0` UI drops |
| **Qwen4-35B-A3B** *(57B + MTP)* | **7.9** / **25.9 GiB** | `3.3` → **9.5 / 10.9 tok/s** | `~4–5` → **~17–21 tok/s** | **Faster in `7.9 GiB` than stock in `22 GiB`**, `0` drops |
| **Qwen4-35B-A3B** *(57B, 4 GB PC)* | **4.1** / **29.7 GiB** | `3.3` → **4.2 tok/s** | `~4` → **~7–8 tok/s** | **`2.8×` faster TTFT (`9.9s`)**, `6.1×` less Standby |
| **MiniCPM5-15B-A2.5B** *(E5 C2)* | **8.1** / **0 GiB** | `20.1` → **25.7 tok/s** *(22.2 LL)* | `~34–36` → **~42–46 tok/s** | `+28%` speed (`E5 C2` + `k2=16`), `-0.5 GiB` RAM, `0` drops |
| **MiniCPM5-15B-A2.5B** *(E5 C2)* | **5.4** / **2.7 GiB** | `12.9` → **20.1 tok/s** *(17.3 LL)* | `~16–18` → **~32–36 tok/s** | Matches stock 8.6G inside `5.4 GiB`, **`0` UI freezes** |
| **MiniCPM5-15B-A2.5B** *(E5 C2)* | **4.0** / **4.1 GiB** | `12.9` → **16.7 tok/s** *(14.3 LL)* | `~15–17` → **~26–30 tok/s** | **`-3.2 GiB` RAM**, **`28×` lower UI spike** (`6.2` vs `210 ms`) |
| **MiniCPM5-15B** *(`256K` + `mneme-kv`)* | **7.1** / **8.2 GiB** | `7.0 / 6.3` → **11.9 tok/s** | `~11–12` → **~20–22 tok/s** | **`-5.4 GiB` RAM vs FP16, `+70–89%` decode, `100%` NIAH** |
| **LFM2.5-24B-A2B** *(+ DSpark)* | **14.0** / **0 GiB** | `19.3` → **21.6 tok/s** *(21.0 `-t 5`)* | `~33–35` → **~37–40 tok/s** | **100% lossless** + `DSpark-Q4` (`190 MiB`), `0` drops |
| **LFM2.5-24B-A2B** *(+ DSpark)* | **8.9** / **5.1 GiB** | `3.8` → **14.7 tok/s** | `~5` → **~24–27 tok/s** | **100% lossless**, `batch Naive1L` (`90.2%` hit+pf) |
| **LFM2.5-24B-A2B** *(+ DSpark)* | **6.9** / **7.1 GiB** | `3.8` → **11.9 tok/s** | `~5` → **~19–22 tok/s** | **100% lossless**, **`3.2×` faster TTFT**, `0` drops |
| **LFM2.5-24B-A2B** *(+ DSpark)* | **4.9** / **9.1 GiB** | `3.8` → **8.7 tok/s** *(5.4 @ 3.7G)* | `~5` → **~14–16 tok/s** | **`2.0×` less RAM**, `3.3×` less Standby, `0` drops |
| **Qwen3-Next-80B-A3B** *(45 GB)* | **5.8** / **39.3 GiB** | `3.1` → **5.9 tok/s** | `~4` → **~9–11 tok/s** | **`1.9×` decode, `3.8×` TTFT (`8–10s`), `16×` less Standby** |
| **Qwen3-Next-80B-A3B** *(45 GB)* | **2.8** / **42.3 GiB** | `3.0` → **4.8 tok/s** | `~4` → **~7–9 tok/s** | **`3.3×` less RAM** (`97.7%` zero-training prefetch prec) |

> *DDR4-3200 numbers benchmarked on Zen 3 + Dual-Channel DDR4-3200 (`4–5` threads, no GPU, PCIe 3.0 NVMe); DDR5-5600+ scaled by `~1.8×` memory bandwidth + PCIe 4.0/5.0 NVMe. `LL` = lossless (`top-16` / `E5 C2`, `ΔPPL +0.40%`). Full KLD matrices, `Qwen3.6-35B`, `1.8–2.5 GiB` GPU-hybrid, and `Ternary-Bonsai-2.5-27B` (`3.9 tok/s` dense) benchmarks live in **[REPORT.md](REPORT.md)**.*

---

### Getting Started

#### Option 1 — Portable Windows Desktop App `v5.6.0` (Recommended)

Download **`mnemonic-win64-v5.6.0.zip`** from [**GitHub Releases**](https://github.com/TheRofli/mnemonic/releases/latest) — **zero Python, zero terminal, zero Electron RAM bloat**:

- **1-Screen First-Run System Scan & Setup:** Launches cleanly into a guided hardware scan detecting your **CPU, physical cores, available RAM, DDR4/DDR5 MHz, and NVMe free space** — confirm your models folder and initialize in one click.
- **256K `mneme-kv` Auto-Enabled (`>= 16K`):** Uses compact stock RAM KV at `4K` and automatically engages **`20% RAM / 80% NVMe`** sparse KV at `16K–256K` (`1` clean KV Tier selector in `CFG`).
- **One-Click Curated Models & Unlimited Local GGUFs:** Download + resume + Auto `E5` optimization for `MiniCPM5-15B`, `LFM2.5-24B`, and `Qwen4-35B (57B)`, plus custom `.gguf` import in a compact scrollable model list.
- **Ultra-Light Tray Host, Chat, & 1-Click `BENCH`:** Interactive **RAM ↔ Speed slider**, plain-language **Lossless / Balanced (`~1% quality loss`)** toggle, **Zero-Lag 50% CPU lock**, built-in streaming **Chat** (`http://127.0.0.1:11435` OpenAI API), **1-click Hardware Benchmark** export, and **GitHub Auto-Updater**.

```powershell
# Or assemble the self-contained portable folder locally -> dist\mnemonic-win64\
powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1

# Launch into the First-Run Setup / Control Panel (or omit --show for silent system tray)
.\dist\mnemonic-win64\mnemonic.exe --show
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
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | Contributor License Agreement, C++ / `.NET 9` build steps, simulator tests, & hardware benchmark submission guide |
| **[experiments/README.md](experiments/README.md)** | Index of reproducible experiment scripts, traces, KLD matrices, & `ggml-moe-ssd` C++ engine source |
| **[app/](app/)** | `.NET 9` + `WebView2` portable Windows tray app source code, First-Run Setup Wizard, & xUnit test suite |

---

### License

> [!IMPORTANT]
> **Source-Available Non-Commercial License — Copyright (c) 2026 TheRofli**
>
> - **Permitted (Free):** Personal, academic, educational, research, and non-commercial use — including downloading, building from source, customizing, modifying, and sharing non-commercially with attribution.
> - **Prohibited Without Written License:** Commercial sale, resale, bundling into paid/commercial products, or offering as a paid/commercial hosted service. All commercial rights are reserved exclusively to **TheRofli**.
>
> See the full **[LICENSE](LICENSE)** text and **[CONTRIBUTING.md](CONTRIBUTING.md)** for details.
