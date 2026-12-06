# `mnemonic` (`mnemo`) — Run 15B–80B+ MoE LLMs Straight from NVMe SSD on Pure CPU

> **20+ tok/s on a regular Windows CPU PC with 4–8 GB RAM, 0% GPU usage, 0 Windows UI frame drops, and 100% bit-exact output.**

[![Engine](https://img.shields.io/badge/engine-ggml--moe--ssd%20v5.4.1-2FE6FF?style=flat-square&labelColor=111015)]()
[![Exactness](https://img.shields.io/badge/bit--exactness-80%2F80%20SHA--256%20PASS-18D860?style=flat-square&labelColor=111015)]()
[![UI Lag](https://img.shields.io/badge/windows%20UI%20jitter-0%20drops%20%3E16.6ms-FFD600?style=flat-square&labelColor=111015)]()
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64%20CPU%20%2B%20NVMe-EAE5D9?style=flat-square&labelColor=111015)]()

---

## What `mnemonic` Does

Modern sparse Mixture-of-Experts (MoE) models activate only **2B–3B parameters per token**, which a consumer CPU computes effortlessly — yet their full weights (**8–45 GB**) cannot fit in a 16 GB PC alongside a browser and IDE. Standard `llama.cpp` falls back to OS `mmap`, thrashing Windows Standby memory (`25–48 s` TTFT and `200+ ms` UI freezes).

**`mnemonic`** replaces `mmap` for routed MoE experts with a zero-training, lossless **Win32 Direct I/O (`FILE_FLAG_NO_BUFFERING`) + 4-thread IOCP** streaming cache (`ggml-moe-ssd`) built directly into `llama.cpp`:

- **Fixed RAM Budget (`4–8 GiB` total Working Set):** Pre-touched `VirtualAlloc` per-layer LFU-decay pool — **16×–60× less Windows Standby bloat**, zero swap storms, browser & VS Code stay untouched.
- **Zero-Lag 50% CPU Lock:** Uses 4–5 threads (`--prio -1 --poll 50` or `KMP_BLOCKTIME=1`), saturating DDR4 bandwidth while leaving 30–50% of CPU cores free → **`0` UI frame drops `> 16.6 ms`**.
- **Training-Free Overlap & Prefetch:** `Naive0.5L` / `Naive1L` (including speculative `batch_decode` `1..8` tokens), early `ARGSORT → ffn_shexp` overlap, and `k2 = k_train` router normalization (`arXiv 2609.04575`).

---

## Verified Flagship Models (Pure CPU `-ngl 0`, DDR4-3200, 0 UI Drops)

Measured on **AMD Ryzen 7 5800XT** (`-t 4`/`-t 5` thread-capped **Ryzen 5 5600** emulation) + **Samsung 970 EVO Plus PCIe 3.0 NVMe (`3.32 GB/s`)**, verified with `GetProcessMemoryInfo`, `5 ms` Windows UI jitter sampling, and greedy SHA-256 parity.

| Curated Model | Total / Active | Mode | Peak RAM WS | Pure-CPU SSD Speed (Prose / Code / RU) | UI `max` (`>16.6 ms`) |
|---|---:|---|---:|---:|---:|
| **`MiniCPM5-15B-A2.5B`** (`E5 C2`, `Q4_K`) ⭐ | `7.97 GiB` / `1.45 GiB` | `Lossless` (`top-16`) | **`5.44 GiB`** | **`17.3 / 16.8 / 16.9 tok/s`** | `6.0 ms` (**`0`**) |
| **`MiniCPM5-15B-A2.5B`** (`E5 C2`, `Q4_K`) ⭐ | `7.97 GiB` / `1.12 GiB` | `Balanced` (`top-12 k2=16`, `ΔPPL +1.28%`) | **`5.44 GiB`** | **`20.1 / 20.1 / 19.9 tok/s`** | `6.2 ms` (**`0`**) |
| **`MiniCPM5-15B-A2.5B`** (`E5 C2`, `Q4_K`) | `7.97 GiB` / `1.12 GiB` | `Balanced` (4 GB Ultra-Low RAM) | **`4.00 GiB`** | **`16.7 / 16.5 tok/s`** | `6.2 ms` (**`0`**) |
| **`LFM2.5-24B-A2B`** + `DSpark-Q4` ⭐ | `13.72 GiB` / `1.66 GiB` | **`100%` Lossless** (`batch Naive1L`) | **`6.93` / `8.95 GiB`** | **`11.9` / `14.7 tok/s`** (`Full-RAM: 21.0`) | `6.4 ms` (**`0`**) |
| **`Qwen4-35B-A3B` (57B)** (`E5 V2a` + `MTP 65k`) ⭐ | `32.9 GiB` / `2.48 GiB` | Near-Lossless (`PPL -0.89%`, `top-8`) | **`7.87 GiB`** | **`9.3 / 9.0 / 9.5 tok/s`** (`Full-RAM: 13.0`) | `7.9 ms` (**`0`**) |
| **`Qwen4-35B-A3B` (57B)** (`E5 V4` + `MTP 65k`) | `32.6 GiB` / `2.28 GiB` | `Balanced` (`top-6 k2=8`, `ΔPPL +2.12%`) | **`7.88 GiB`** | **`10.9 / 10.3 / 10.4 tok/s`** | `9.6 ms` (**`0`**) |

> **DDR4-3200 (Measured) vs. DDR5-5600/6000 (Hardware Scaling):**
> All numbers above were measured on **Zen 3 + dual-channel DDR4-3200 (`~27–30 GB/s` effective single-process)** and **PCIe 3.0 NVMe**. Because Pure-CPU decode is physically memory-bandwidth bound, the exact same `mnemonic v5.4.1` engine on **DDR5-5600/6000 (`~54–75 GB/s`, ~1.8×–2.0× bandwidth) + Zen 4/5 + PCIe 4.0/5.0 NVMe** scales to **`~17–22+ tok/s` on `Qwen4-35B-A3B`** and **`~30–35+ tok/s` on `MiniCPM5-15B-A2.5B`**.
>
> *Additional benchmarks (`Qwen3-Next-80B-A3B` in `2.8–6.1 GiB` RAM, `Qwen3.6-35B-A3B`, `Ternary-Bonsai-2.5-27B` 3.9 tok/s dense comparison, 1.8–2.5 GiB VRAM GPU-hybrid, and full KLD matrices) are documented in **[REPORT.md](REPORT.md)**.*

---

## Desktop App (`Mnemonic.exe` — Portable Windows Tray Overlay + Chat)

No Python, no terminal, no Electron RAM bloat: a native **`.NET 9` + `WebView2`** tray app with an **ARC Raiders** industrial control panel, automatic CPU + RAM + **DDR4/DDR5 MHz** detection, resumable model downloads with optional `E5` optimization, real-time RAM↔Speed slider, built-in streaming **Chat** (keeps streaming in C# even when hidden to tray), and a **1-click Benchmark** tab.

```powershell
# Build & package self-contained portable folder -> dist/mnemonic-win64/ (includes all engine .exe + runtime DLLs)
powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1

# Launch (starts silently in Windows system tray; double-click icon to open panel, or pass --show)
.\dist\mnemonic-win64\Mnemonic.exe --show
```

- **OpenAI-compatible local API:** `http://127.0.0.1:11435/v1/chat/completions` (plug straight into Continue, Cursor, Open WebUI, or use the built-in `CHAT` tab).
- **Zero orphaned processes:** Child `llama-server` / `llama-cli` processes run inside a Win32 Job Object (`KILL_ON_JOB_CLOSE`).

---

## Zero-Config CLI (`mnemo.cmd` — Stdlib Python Only)

Prefer the terminal or scripting? `mnemo.py` / `mnemo.cmd` auto-inspects any GGUF header in `< 5 ms` and runs the exact same zero-lag profiles:

```powershell
.\mnemo.cmd inspect models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G
.\mnemo.cmd run     models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --mode balanced -p "Explain NVMe FTL"
.\mnemo.cmd serve   models\qwen4\E5_work\qwen4_e5-00001-of-00002.gguf --ram 8G --port 11435
.\mnemo.cmd bench   models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf --ram 5.5G --out r5_5600_bench.json
```

---

## Companion & Architecture Notes

- **Long-Context KV-Cache on NVMe (`32K–256K`):** [`TheRofli/mneme-kv`](https://github.com/TheRofli/mneme-kv) — pure C99/Direct I/O sparse KV-cache engine designed to pair with `mnemonic` in upcoming v6 releases.
- **Why Sparse MoE Beats Dense Models on CPU:** Active bytes/token `≤ 1.5 GiB` + `≥ 85%` routed weights + unloaded 4–5 CPU threads + Windows NTFS rule (*never open `CreateFileMapping` `mmap` on the same GGUF used for `FILE_FLAG_NO_BUFFERING` Direct I/O*). Full technical proofs: **[REPORT.md](REPORT.md)** & **[AGENTS.md](AGENTS.md)**.

---

## Repository Map

```text
mnemonic/
├── README.md                          # Product overview & quickstart (this file)
├── REPORT.md                          # Complete scientific report & KLD/speed audit
├── AGENTS.md                          # Verified engineering laws & Windows NTFS rules
├── mnemo.py / mnemo.cmd               # Zero-dependency CLI launcher & benchmarker
├── app/                               # .NET 9 + WebView2 Desktop Tray App (ARC Raiders UI)
│   ├── Core/                          # HardwareProbe, GgufInspector, ModelCatalog, Downloader, Engine, Chat SSE
│   ├── Tray/                          # TrayHost, dispose-on-hide OverlayWindow, BridgeController
│   ├── wwwroot/                       # Vanilla HTML5/CSS3/ES-modules UI (CTRL / CHAT / BENCH)
│   ├── Tests/                         # xUnit automated test suite
│   └── Scripts/package_portable.ps1   # Self-contained win-x64 bundler + llvm-objdump DLL verifier
└── experiments/
    ├── step08_stage4_cpp/             # Core C++ engine: ggml-moe-ssd.{h,cpp} (v5.4.1) + llama.cpp patch
    └── step0 .. step16_v54_lossless/  # Reproducible experiments, traces, KLD matrices & live results
```
