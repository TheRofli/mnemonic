<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemonic — Run 15B–80B+ MoE LLMs straight from NVMe SSD on Pure CPU" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/RELEASE-v5.4.1-2EE6C5?style=for-the-badge&labelColor=111015" alt="v5.4.1" />
  <img src="https://img.shields.io/badge/BIT--EXACT-80%2F80%20SHA--256-18D860?style=for-the-badge&labelColor=111015" alt="80/80 SHA-256" />
  <img src="https://img.shields.io/badge/UI%20JITTER-0%20DROPS-FFB800?style=for-the-badge&labelColor=111015" alt="0 UI drops" />
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(CPU%20ONLY)-FF5722?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
</p>

<p align="center">
  <b>Run modern 15B–80B+ Mixture-of-Experts models on a regular 16 GB Windows PC — straight from NVMe SSD, with browser &amp; IDE running smoothly alongside.</b>
</p>

---

### How It Works

Standard `llama.cpp` falls back to OS `mmap` when a model doesn't fit in RAM — causing 25–48 s prompt stalls, 200+ ms Windows freezes, and swap storms. **`mnemonic`** streams cold routed experts directly from NVMe via **Win32 Direct I/O (`FILE_FLAG_NO_BUFFERING`) + 4-thread IOCP** into a fixed `4–8 GiB` LFU cache, locking CPU usage to ~50% (`0` frame drops `> 16.6 ms`).

<p align="center">
  <img src="assets/pipeline.svg" alt="NVMe SSD -> Direct I/O IOCP -> Fixed RAM Pool -> Pure-CPU Compute" width="100%" />
</p>

---

### Stock `llama.cpp` vs. `mnemonic v5.4.1`

Why use `mnemonic` instead of stock `llama.cpp`? Even on smaller MoE models, `mnemonic`'s **Direct I/O IOCP cache, zero-lag thread lock, `E5` compression, `k2 = k_train` router norm, and `FR-Spec`/`DSpark` quantization** deliver higher speed, `2×–3×` less RAM, `3×–4×` faster TTFT, and **zero Windows UI freezes** (measured on **Zen 3 + Dual-Channel DDR4-3200**, `4–5` threads, no GPU, PCIe 3.0 NVMe):

<p align="center">
  <img src="assets/benchmarks-vs-stock.svg" alt="Head-to-Head: Stock llama.cpp mmap vs mnemonic v5.4.1 on Pure CPU" width="100%" />
</p>

| Model | RAM / On NVMe | Stock `llama.cpp` *(DDR4)* | **`mnemonic`** *(DDR4)* | **`mnemonic`** *(DDR5-5600+ Est.)* | Key Gain vs. Stock |
|---|---|---:|---:|---:|---|
| **MiniCPM5-15B** *(E5 C2)* | **8.1** / **0 GiB** | `20.1 tok/s` *(8.6G)* | **25.7 tok/s** *(22.2 lossless)* | **~40–46 tok/s** | `+28%` speed, `-0.5 GiB` RAM, `0` drops |
| **MiniCPM5-15B** *(E5 C2)* | **5.4** / **2.7 GiB** | `12.9 tok/s` *(7.2G spill)* | **20.1 tok/s** *(17.3 lossless)* | **~32–36 tok/s** | Matches stock 8.6G in `5.4 GiB`, **`0` freezes** |
| **MiniCPM5-15B** *(E5 C2)* | **4.0** / **4.1 GiB** | `12.9 tok/s` *(210ms freeze)* | **16.7 tok/s** *(16.1 @ 94% RAM)* | **~26–30 tok/s** | **`-3.2 GiB` RAM**, **`28×` lower UI spike** |
| **LFM2.5-24B** *(+ DSpark)* | **8.9–6.9** / **5.1–7.1 GiB** | `3.8 tok/s` *(25.3s TTFT)* | **14.7 / 11.9 tok/s** *(5.4 @ 3.7G)* | **~26 / 21 tok/s** | **100% lossless**, **`3.2×` TTFT**, `0` drops |
| **Qwen4-35B** *(57B + MTP)* | **7.9** / **25.9 GiB** | `3.3 tok/s` *(7.7 @ 21.9G!)* | **9.5 / 10.9 tok/s** *(13.0 @ 22G)* | **~17–22 tok/s** | **Faster in `7.9 GiB` than stock in `22 GiB`!** |
| **Qwen3-Next-80B** *(45 GB)* | **5.8** / **39.3 GiB** | `3.1 tok/s` *(37.3s TTFT)* | **5.9 tok/s** *(4.8 @ 2.8G)* | **~9–11 tok/s** | **`1.9×` decode, `3.8×` TTFT, `16×` less Standby** |

> Because Pure-CPU decode scales directly with memory bandwidth, **DDR5-5600/6000** (~1.8×–2.0× bandwidth vs DDR4-3200) + PCIe 4.0/5.0 NVMe unlocks proportionally higher speed on the exact same engine. Full KLD matrices, `Qwen3.6-35B`, `1.8–2.5 GiB` GPU-hybrid, and `Ternary-Bonsai-2.5-27B` (`3.9 tok/s` dense) benchmarks live in **[REPORT.md](REPORT.md)**.

---

### Getting Started

#### Option 1 — `mnemonic` Desktop App (Recommended)

A lightweight native Windows tray application (`mnemonic.exe`) — **zero Python, zero terminal, zero Electron RAM bloat**:

- Starts silently in the **Windows system tray** (`0` background `WebView2` processes while hidden).
- Auto-detects **CPU, physical cores, RAM, and DDR4/DDR5 MHz** to calculate safe memory limits.
- **One-click download + resume + optional E5 optimization** for all 3 curated models (plus local `.gguf` import).
- Interactive **RAM ↔ Speed slider** with a **Zero-Lag 50% CPU lock**, built-in streaming **Chat** (`http://127.0.0.1:11435`), and a **1-click Benchmark** tab.

```powershell
# Build a self-contained portable folder -> dist\mnemonic-win64\ (includes engine + runtime DLLs)
powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1

# Launch in system tray (or pass --show to open the control panel immediately)
.\dist\mnemonic-win64\mnemonic.exe --show
```

#### Option 2 — Standalone CLI & Self-Build (`mnemo.cmd`)

Prefer scripts, terminal sessions, or integrating the engine directly into your own tooling? `mnemo.py` / `mnemo.cmd` uses only Python's standard library (`0` pip installs), reads any GGUF header in `< 5 ms`, and launches the exact same `ggml-moe-ssd v5.4.1` engine:

```powershell
# Inspect GGUF architecture, routed %, and RAM slider bounds
.\mnemo.cmd inspect models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G

# Interactive chat (supports --ram auto|50%|6G|8G and --mode lossless|balanced)
.\mnemo.cmd run models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --mode balanced

# Local OpenAI-compatible API server (works with Continue, Cursor, Open WebUI)
.\mnemo.cmd serve models\qwen4\E5_work\qwen4_e5-00001-of-00002.gguf --ram 8G --port 11435

# Standardized hardware benchmark (tok/s, Peak RAM WS, Windows UI Jitter -> JSON + Markdown)
.\mnemo.cmd bench models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G
```

<details>
<summary><b>Build the C++ Engine (`ggml-moe-ssd v5.4.1`) from Source</b></summary>

1. Clone `llama.cpp` at commit `b12499` into `third_party/llama.cpp`.
2. Apply [`experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch`](experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch) and copy [`ggml-moe-ssd.h`](experiments/step08_stage4_cpp/ggml-moe-ssd.h) + [`ggml-moe-ssd.cpp`](experiments/step08_stage4_cpp/ggml-moe-ssd.cpp) into `ggml/src/ggml-cpu/`.
3. Compile with **LLVM `clang-cl` + Ninja** in two profiles:
   - `build-mnemo-noomp` (`-DGGML_OPENMP=OFF`) — fastest on narrow-expert models (`MiniCPM5`)
   - `build-mnemo-clang` (`-DGGML_OPENMP=ON`, run with `KMP_BLOCKTIME=1`) — fastest on speculative / wide-dense models (`LFM2.5`, `Qwen4`)
4. Run `app\Scripts\package_portable.ps1` to verify DLL closure and assemble `dist\mnemonic-win64\`.

</details>

---

### Ecosystem & Documentation

| Resource | Description |
|---|---|
| **[REPORT.md](REPORT.md)** | Concise English technical report: benchmarks across 5 MoE models, KLD audits, falsified hypotheses, & design laws |
| **[`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv)** | Companion zero-training sparse NVMe KV-cache engine (`20% RAM / 80% NVMe` for `32K–128K+` contexts) |
| **[app/](app/)** | `.NET 9` + `WebView2` desktop tray app source code, retro-industrial UI, & `27` xUnit tests |
| **[experiments/](experiments/)** | Reproducible experiment scripts, traces, KLD matrices, and `ggml-moe-ssd` C++ engine source |
