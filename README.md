<p align="center">
  <img src="assets/hero-banner.svg" alt="MNEMONIC — Run 15B–80B+ MoE LLMs straight from NVMe SSD on Pure CPU" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/RELEASE-v5.4.1-2FE6FF?style=for-the-badge&labelColor=111015" alt="v5.4.1" />
  <img src="https://img.shields.io/badge/BIT--EXACT-80%2F80%20SHA--256-18D860?style=for-the-badge&labelColor=111015" alt="80/80 SHA-256" />
  <img src="https://img.shields.io/badge/UI%20JITTER-0%20DROPS-FFD600?style=for-the-badge&labelColor=111015" alt="0 UI drops" />
  <img src="https://img.shields.io/badge/GPU%20USAGE-0%25%20PURE%20CPU-FF2A2A?style=for-the-badge&labelColor=111015" alt="Pure CPU" />
</p>

<p align="center">
  <b>Run modern 15B–80B+ Mixture-of-Experts models on a regular 16 GB Windows PC — straight from your NVMe SSD, with browser &amp; IDE running smoothly alongside.</b>
</p>

---

### How It Works

Standard `llama.cpp` falls back to OS `mmap` when a model doesn't fit in RAM — causing 25–48 s prompt stalls, 200+ ms Windows freezes, and swap storms. **`mnemonic`** streams only the cold routed experts directly from NVMe via **Win32 Direct I/O (`FILE_FLAG_NO_BUFFERING`) + 4-thread IOCP** into a fixed `4–8 GiB` LFU cache, locking CPU usage to ~50% (`0` frame drops `> 16.6 ms`).

<p align="center">
  <img src="assets/pipeline.svg" alt="NVMe SSD -> Direct I/O IOCP -> Fixed RAM Pool -> Pure-CPU Compute" width="100%" />
</p>

---

### Curated Models & Live Speed

Measured on **Zen 3 + Dual-Channel DDR4-3200** (`4–5` threads, `0%` GPU, `0` UI drops `> 16.6 ms`, PCIe 3.0 NVMe). Because CPU decode scales directly with memory bandwidth, **DDR5-5600/6000** (~1.8×–2.0× bandwidth) unlocks substantially higher throughput on the exact same engine.

| Model | RAM Used | DDR4-3200 (Measured) | DDR5-5600+ (Est.) | Quality | Best For |
|---|---:|---:|---:|---|---|
| **MiniCPM5-15B-A2.5B** *(E5 C2)* | **5.4 GiB** | **20.1 tok/s** *(17.3 lossless)* | **~32–36 tok/s** | `ΔPPL +1.28%` / `0.40%` | Daily driver on 16 GB PCs |
| **MiniCPM5-15B-A2.5B** *(4 GB Mode)* | **4.0 GiB** | **16.7 tok/s** *(14.3 lossless)* | **~26–30 tok/s** | `ΔPPL +1.28%` / `0.40%` | Ultra-low RAM / gaming PCs |
| **LFM2.5-24B-A2B** *(+ DSpark)* | **6.9 / 8.9 GiB** | **11.9 / 14.7 tok/s** | **~21–26 tok/s** | **100% Lossless** | Strict zero-loss coding & chat |
| **Qwen4-35B-A3B** *(57B + MTP)* | **7.9 GiB** | **9.5 tok/s** *(10.9 balanced)* | **~17–22 tok/s** | `PPL -0.89%` *(V2a)* | Heavy flagship reasoning in 8 GB |

> Looking for **Qwen3-Next-80B-A3B** (in `2.8–6.1 GiB` RAM), **Qwen3.6-35B**, **1.8–2.5 GiB GPU-hybrid**, or the **27B dense ternary comparison** (`3.9 tok/s`)? All full tables and KLD matrices live in **[REPORT.md](REPORT.md)**.

---

### Choose How to Run `mnemonic`

<table>
<tr>
<td width="50%" valign="top">

#### Option A — Desktop Tray App (`Mnemonic.exe`)
*Zero Python. Zero terminal. Zero Electron RAM bloat.*

- Lives cleanly in the **Windows system tray** (`0` background WebView2 processes when hidden)
- Auto-detects **CPU, cores, RAM, and DDR4/DDR5 MHz**
- One-click **model download + resume + optional E5 optimization**
- Live **RAM ↔ Speed slider** with zero-lag 50% CPU lock
- Built-in **streaming Chat** (`:11435` OpenAI API) & **1-click Benchmark**

**Build & Launch Portable Bundle:**
```powershell
# Produces self-contained dist\mnemonic-win64\
powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1

# Start in system tray (or pass --show to open immediately)
.\dist\mnemonic-win64\Mnemonic.exe --show
```

</td>
<td width="50%" valign="top">

#### Option B — Standalone CLI / Self-Build (`mnemo.cmd`)
*For terminal workflows, automation, or custom `llama.cpp` builds.*

- Zero-dependency Python stdlib CLI (`mnemo.py` / `mnemo.cmd`)
- Auto-inspects any GGUF header in `< 5 ms` (`--ram auto|50%|6G|8G`)
- Same Direct I/O engine (`ggml-moe-ssd v5.4.1`) & zero-lag profiles

**CLI Quickstart:**
```powershell
# Inspect any GGUF & RAM slider bounds
.\mnemo.cmd inspect models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G

# Run chat or balanced mode (top-75% with k2=k_train norm)
.\mnemo.cmd run models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --mode balanced

# Local OpenAI API server (Continue, Cursor, Open WebUI)
.\mnemo.cmd serve models\qwen4\E5_work\qwen4_e5-00001-of-00002.gguf --ram 8G --port 11435

# Standardized benchmark (tok/s + Peak WS + Windows UI Jitter)
.\mnemo.cmd bench models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G
```

</td>
</tr>
</table>

<details>
<summary><b>Building the C++ Engine (`ggml-moe-ssd v5.4.1`) from Scratch on Windows</b></summary>

1. Clone `llama.cpp` at commit `b12499` into `third_party/llama.cpp`.
2. Apply [`experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch`](experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch) and copy [`ggml-moe-ssd.h`](experiments/step08_stage4_cpp/ggml-moe-ssd.h) + [`ggml-moe-ssd.cpp`](experiments/step08_stage4_cpp/ggml-moe-ssd.cpp) into `ggml/src/ggml-cpu/`.
3. Build with **LLVM `clang-cl` + Ninja** in two profiles:
   - `build-mnemo-noomp` (`-DGGML_OPENMP=OFF`) — fastest for narrow-expert models (`MiniCPM5`)
   - `build-mnemo-clang` (`-DGGML_OPENMP=ON`, run with `KMP_BLOCKTIME=1`) — fastest for wide-dense / speculative models (`LFM2.5`, `Qwen4`)
4. Run `app\Scripts\package_portable.ps1` to bundle `Mnemonic.exe`, all engine executables, and verified VC++/OpenMP runtime DLLs into `dist/mnemonic-win64/`.

</details>

---

### Ecosystem & Deep Documentation

| Resource | What's Inside |
|---|---|
| **[REPORT.md](REPORT.md)** | Full scientific paper: 5 MoE architectures, KLD sensitivity matrices, 80B benchmarks, GPU hybrid, & methodology |
| **[AGENTS.md](AGENTS.md)** | Verified Golden Rules (`≤ 1.5 GiB/tok` DDR4 law, `k2=k_train` norm, Windows NTFS `mmap` vs Direct I/O law) |
| **[`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv)** | Companion sparse NVMe KV-cache engine (`32K–256K` long context on CPU, planned for `mnemonic v6`) |
| **[app/](app/)** | `.NET 9` + `WebView2` desktop tray application source code, ARC Raiders UI, & `27` xUnit tests |
| **[experiments/](experiments/)** | Full reproducible history (`step0` → `step16_v54_lossless`) and `ggml-moe-ssd` C++ engine source |
