# `mnemonic` Desktop App (Tray Overlay + Built-in Chat) & README Revamp — Design Specification

**Date:** 2026-12-06  
**Repository:** `https://github.com/TheRofli/mnemonic` (monorepo: `app/` + revamped `README.md`)  
**Engine Target:** `ggml-moe-ssd v5.4` (`llama-server.exe`, `llama-cli.exe`, `llama-quantize.exe`, both `build-mnemo-noomp` & `build-mnemo-clang`)

---

## 1. Intent & Why

`mnemonic` (`mnemo`) has proven its core breakthrough on Pure CPU Windows (`DDR4-3200`, `0%` GPU, `0` UI drops `>16.6 ms`, `80/80` SHA-256 bit-exact): running 15B–57B sparse MoE models straight from NVMe SSD inside 4–8 GiB RAM (`20.1 tok/s` on `MiniCPM5-15B C2` in `5.44 GiB`, `14.7 tok/s` on `LFM2.5-24B` lossless, `9.3–10.9 tok/s` on `Qwen4-35B` in `7.88 GiB`).

Until now, using `mnemonic` required terminal commands, manual model paths, and reading dense research logs. The goal of this project is twofold:
1. **Make `mnemonic` effortless for regular Windows users** (first live hardware test: a friend's `Ryzen 5 5600 + 16 GB RAM` PC) via a single portable Windows desktop app (`Mnemonic.exe`) living unobtrusively in the system tray / compact overlay — zero Python, zero CLI, zero Electron RAM bloat.
2. **Revamp `README.md`** into a crisp, showcase-grade landing page (moving deep research history to `REPORT.md`) so visitors immediately grasp what `mnemonic` does, its verified DDR4 vs DDR5 numbers, and how to download/run it.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Ultra-light tray/overlay presence:** Starts hidden in the Windows system tray (notification area). Double-clicking the tray icon opens a sleek, compact **ARC Raiders-inspired** (cassette-futurism / brutalist dark industrial + 4-color diagonal stripe motif + crisp Swiss-grid typography) floating panel; right-clicking the tray icon opens a native Windows context menu (`Open Panel`, `Open Chat`, `Start / Stop Engine`, `Run Benchmark`, `Models Folder`, `Exit`).
- **Automatic hardware detection (no admin rights):** Queries CPU name, physical/logical cores, total/available RAM, and exact DDR generation + clock speed (`Win32_PhysicalMemory`: `SMBIOSMemoryType` DDR4/DDR5 + `ConfiguredClockSpeed` MHz) + NVMe drive free space. Computes safe default RAM budget leaving headroom for Windows + browser/IDE.
- **3 Curated Optimized Launch Models (with in-app download + resume + local discovery):**
  1. **`MiniCPM5-15B-A2.5B`** (`openbmb/MiniCPM5-15B-A2.5B-GGUF`, `8.49 GiB` download → optional auto-`E5` `C2` optimization `-536 MiB`, `ΔPPL +0.40%`, `20.1 tok/s` in `5.44 GiB` RAM).
  2. **`LFM2.5-24B-A2B`** (`LiquidAI/LFM2.5-24B-A2B-GGUF`, `13.53 GiB` + `DSpark-F16` `0.62 GiB` → auto-quantized to `DSpark-Q4_K_M` `190 MiB`, `100%` lossless `11.9–14.7 tok/s`).
  3. **`Qwen4-35B-A3B`** (`unsloth/Qwen4-35B-A3B-GGUF` split-1 `22.04 GiB` + split-2 `10.73 GiB` + `MTP-Q8_0` `1.87 GiB` → auto-`E5` `V2a` `-617.5 MiB`, `PPL -0.89%`, + `MTP-Q4_0` `1.00 GiB`, or uses pre-existing `65k` MTP if present locally).
  - Also automatically detects already-downloaded local models in `<repo>\models\` or user-selected models folder so the author's own PC doesn't re-download anything!
- **Smart RAM Slider + Zero-Lag ~50% CPU Lock:**
  - RAM slider automatically clamps to `[min_ram_gib .. full_ram_plateau_gib]` computed directly from the GGUF header (shows live `% hot experts in RAM` and realistic estimated `tok/s` scaled by detected `DDR4` vs `DDR5` MHz!).
  - CPU load defaults to **~50% zero-lag (`-t 4` on 6-core / `MiniCPM5`, `-t 5` on 8-core `Qwen4`/`LFM2.5`, `--prio -1 --poll 50` / `KMP_BLOCKTIME=1`)**, keeping Windows & browser 100% stutter-free (`0` drops `>16.6 ms`).
  - Quality toggle: **`Lossless` (default, 0% loss)** vs **`Balanced`** (`top-75%` + `LLAMA_MOE_NORM_K2 = k_train`, `ΔPPL ~+0.7–1.3%`).
- **Built-in Chat + Local OpenAI API (`llama-server.exe`):**
  - Runs our patched `llama-server.exe` on `127.0.0.1:11435` (configurable port, OpenAI `/v1/chat/completions` compatible).
  - Compact panel includes a seamless **`CHAT` tab** (streaming tokens, live `tok/s` + `Peak RAM WS` badge, markdown/code formatting, Stop/Clear, system prompt & context selector) so the friend needs **zero** external apps to chat immediately.
- **1-Click Friend Benchmark (`BENCH` tab / action):**
  - Runs standardized `n=256` benchmark (`llama-cli.exe`) measuring `Prompt tok/s`, `Decode tok/s`, `Peak Working Set GiB`, **Windows UI Jitter (`p99` / `max ms`, `>16.6 ms` drops)**, and `[moe-ssd STATS]`, showing results right in the ARC Raiders telemetry panel with a 1-click **"Copy Report / Save JSON"** button.
- **Future-ready for `mneme-kv`:** Settings & engine abstraction reserve clean extension points for long-context sparse KV (`mneme-kv`), without shipping or coupling to `mneme-kv` in v1.
- **Clean Showcase `README.md`:** Short, scannable, product-first README with hero banner/badges, 3-model comparison table, honest DDR4 vs DDR5 scaling note, app & CLI quickstart, and clean pointer to `REPORT.md` for full scientific audit.

### Non-Goals (v1)
- No `mneme-kv` integration in v1 (deferred until `mneme-kv` finishes long-context validation & `llama.cpp` attention hook).
- No GPU/CUDA offloading UI in v1 (Pure CPU `-ngl 0` focus).
- No custom arbitrary-GGUF hub browser/search (3 curated models + "Load custom local `.gguf`" button is sufficient for v1).
- No macOS/Linux support (Windows 10/11 x64 only, matching Win32 Direct I/O IOCP engine).
- No auto-updater or Windows MSI installer (portable zip folder `mnemonic-win64/` that runs anywhere — USB stick, `D:\mnemonic\`, etc.).

### Anti-Goals (Failure Modes to Actively Prevent)
- **RAM bloat in idle tray:** Holding Chromium/Electron (`250–350 MB`) or an idle `msedgewebview2.exe` tree (`80–140 MB`) in memory when hidden defeats `mnemonic`'s mission. When the panel is hidden to tray (after a short 5s grace window), **the WebView2 control is disposed completely**, terminating `msedgewebview2.exe` so total idle process-tree RAM drops to a genuine **`~15–25 MB`** (at a tiny `~350–500 ms` reopen latency). All chat history and active SSE streams are owned by C# (`ChatSessionService`), so hiding the panel mid-generation never interrupts a reply.
- **Cyrillic/Unicode Windows paths & clean-PC DLL crashes:** `ggml-moe-ssd.cpp` MUST be patched from `CreateFileA` → `CreateFileW` (UTF-8 → UTF-16) so Cyrillic paths (`C:\Users\Иван\...`, `D:\Модели\...`) never crash. Packaged engine binaries MUST either be statically linked (`/MT`) or ship their verified app-local VC++/OpenMP runtime DLLs (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `libomp140.x86_64.dll` verified via `llvm-objdump -p`) so a fresh Windows PC without Visual Studio runs on the first click.
- **Silent RAM overshoot / Windows UI freezes:** Never allow the user to start an unguarded `mmap` fallback or allocate a pool that exceeds the slider target; always pass `-lm dio` (Full-RAM) or `--moe-ssd-mb <exact_pool>` (SSD) and keep `C:` untouched by defaulting model storage to the drive where the app resides (or letting the user pick their NVMe drive!).
- **Orphaned `llama-server.exe` processes:** If the app exits or crashes, child `llama-server.exe` / `llama-cli.exe` / `llama-quantize.exe` processes MUST be terminated cleanly via a Win32 **Job Object** (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).

---

## 3. Approaches Considered

| Approach | Summary & Trade-Offs | Verdict |
|---|---|---|
| **1. C# `.NET 9` Native Tray Host + Windows `WebView2` (`HTML/CSS/JS` UI)** | Uses `.NET 9` (already installed) + OS-built-in `WebView2` (already on Windows 10/11). Delivers 100% web-grade ARC Raiders CSS/SVG styling & streaming markdown chat with `~10–25 MB` idle tray RAM (via `TrySuspendAsync`/dispose), native Win32 Tray, native `Win32_PhysicalMemory` DDR MHz detection, resilient HTTP range-resume downloader, and Win32 Job Object process safety. Single portable folder (zero Python on target PC). | **Selected (by user)** |
| **2. Pure C++ (`clang-cl`) Win32 Tray + `WebView2`** | Tiny `~2 MB` `.exe`, `~8 MB` idle RAM, zero .NET dependency. Rejected due to 3× slower development and high maintenance cost for Win32 COM/WebView2 bindings, resumable HTTPS downloads, JSON/SSE parsing, and UI bridge. | Rejected |
| **3. Python + `PySide6` (PyInstaller bundle)** | `PySide6` exists in local conda, but PyInstaller bloats portable zip by `+140 MB`, idle RAM stays `70–90 MB`, and Qt QSS makes glossy ARC Raiders layouts and streaming markdown code chat noticeably clunkier. | Rejected |

---

## 4. Architecture & Component Design (`app/`)

### Directory Layout inside `TheRofli/mnemonic`
```text
mnemonic/
├── README.md                         # Revamped concise product showcase
├── REPORT.md                         # Full scientific report (Sections 1–17)
├── mnemo.py / mnemo.cmd              # Existing zero-dep CLI (kept intact)
├── app/
│   ├── Mnemonic.App.csproj           # .NET 9 Windows Desktop (WinForms NotifyIcon + WebView2, self-contained publishable)
│   ├── Program.cs                    # Single-instance mutex, TrayApplicationContext, JobObject cleanup
│   ├── Core/
│   │   ├── HardwareProbe.cs          # CPU, cores, RAM total/avail, DDR4/DDR5 + MHz (WMI/CIM), drive free space
│   │   ├── GgufInspector.cs          # Fast binary GGUF header parser (<5 ms, split-aware, matches mnemo.py logic)
│   │   ├── ModelCatalog.cs           # 3 curated models (HF URLs, sizes, E5 post-opt recipes, local detection)
│   │   ├── ModelDownloader.cs        # Resumable HTTP Range downloader (.part files, speed/ETA, cancel, E5 quant step)
│   │   ├── EngineManager.cs          # Starts/stops llama-server.exe & llama-cli.exe inside Win32 Job Object, tracks Peak WS & UI Jitter
│   │   ├── ChatSessionService.cs     # Owns conversation history & streams /v1/chat/completions SSE in C# (survives WebView2 hide/dispose!)
│   │   ├── AppSettings.cs            # Persisted JSON config (modelsDir, selectedModel, ramTargetGib, mode, port, minimizeToTray)
│   │   └── Win32JobObject.cs         # P/Invoke JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE + PSAPI GetProcessMemoryInfo + timeBeginPeriod
│   ├── Tray/
│   │   ├── TrayHost.cs               # NotifyIcon (custom ARC-striped icon), double-click toggle, right-click menu
│   │   └── OverlayWindow.cs          # Borderless / custom-chrome WebView2 floating window anchored near bottom-right tray (draggable + resizable)
│   ├── wwwroot/                      # Embedded / local static web UI (zero build step required — vanilla ES modules + crisp CSS!)
│   │   ├── index.html                # Single-page shell: Header + 3 tabs (CONTROL / CHAT / BENCH)
│   │   ├── styles.css                # ARC Raiders cassette-futurist industrial theme
│   │   └── app.js                    # WebView2 postMessage bridge, RAM slider curve, SSE chat streaming, telemetry
│   └── Scripts/
│       └── package_portable.ps1      # Publishes self-contained dist/mnemonic-win64/ (Mnemonic.exe + engine bins + README)
```

### Visual Aesthetic & Window Behavior (ARC Raiders Industrial / Cassette-Futurism)
- **Palette (inspired directly by the ARC Raiders brand card):**
  - Base background: deep warm obsidian charcoal `#111015` / panel `#18171E` / hairline border `#2B2935`
  - Primary typography: warm cream off-white `#EAE5D9` (bold geometric display headers + crisp monospace telemetry readouts)
  - Iconic 4-stripe accent motif (angled diagonal bars on header & active model edge): **Cyan `#2FE6FF` · Emerald `#18D860` · Signal Yellow `#FFD600` · Crimson Red `#FF2A2A`**
  - High-contrast tactile switches, segmented LED-style RAM allocation bar (showing `Dense + KV` | `Hot MoE Cache` | `Windows Free Headroom`), zero generic glassmorphism or purple gradients.
- **Window & Tray Lifecycle:**
  - Launches minimized to the system tray (optional toast balloon on first launch: *"mnemonic is ready in tray — double-click to open"*).
  - **Tray double-click (or single-click configurable; default double-click per user request):** opens compact floating panel (`460 × 680 px`, anchored near system tray above taskbar, draggable, expandable to `780 × 700 px` when switching to `CHAT` tab).
  - **Tray right-click menu:**
    - `Open Control Panel`
    - `Open Chat`
    - `──────────────`
    - `Start <Selected Model>` / `Stop Engine (Running: XX tok/s)`
    - `Run Quick Benchmark`
    - `Open Models Folder`
    - `──────────────`
    - `Exit mnemonic` (kills child `llama-server.exe` cleanly via Job Object)
  - **Closing (`X`) or pressing `Esc`:** hides window back to tray and **disposes the WebView2 instance** after a 5-second grace timer (eliminating `msedgewebview2.exe` completely -> genuine `~15–25 MB` idle RAM while keeping `llama-server.exe` and any active C# `ChatSessionService` stream running cleanly in the background; reopening recreates WebView2 in `~350–500 ms` and immediately rehydrates full state + chat history!).
  - **Single-instance guard:** Named Win32 `Mutex` (`Global\MnemonicDesktopApp_SingleInstance`); launching a second instance simply wakes and shows the existing tray window.

### C++ Engine Pre-Flight Phase (In Scope — `ggml-moe-ssd v5.4.1`)
Before packaging the portable engine into `dist/mnemonic-win64/engine/`, apply three targeted improvements in `experiments/step08_stage4_cpp/ggml-moe-ssd.cpp` and rebuild `build-mnemo-noomp` + `build-mnemo-clang`:
1. **Unicode/Cyrillic GGUF paths:** Convert UTF-8 `file_paths[i]` to UTF-16 (`MultiByteToWideChar(CP_UTF8, ...)`) and open via `CreateFileW(...)` instead of `CreateFileA(...)` so Cyrillic Windows folders never crash.
2. **Live server telemetry (`[moe-ssd LIVE]`):** Emit a compact single-line telemetry update to `stderr` every `32` decode tokens (only when `print_stats` is enabled) so `EngineManager` can display live `hit+pf%` and `decode_wait ms/tok` in `CONTROL`/`CHAT` while `llama-server.exe` stays running!
3. **Zero-DLL-error portability:** Verify runtime DLL imports via `llvm-objdump -p`; either build with static CRT (`/MT`) or bundle app-local Microsoft VC++ redistributable DLLs (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `libomp140.x86_64.dll`) cleanly inside `engine/` in `package_portable.ps1` (verified on-disk before packaging).

### C# ↔ WebView2 Bridge Protocol (`window.chrome.webview.postMessage`)
Clean JSON message bus (all state + SSE chat streaming managed in C# via `ChatSessionService`, zero CORS issues, survives WebView2 disposal/recreation!):
- **UI → C# Commands:**
  - `get_state`: returns hardware info, settings, catalog status (installed / partial / available), engine running state, live telemetry, and current chat session history.
  - `pick_models_dir`: opens native Windows FolderBrowserDialog (defaults to `<appDir>\models` — warns if chosen drive is `C:` with `< 35 GiB` free!).
  - `download_model { id, optimizeE5 }` / `cancel_download { id }` / `delete_model { id }`
  - `add_custom_gguf`: opens FileDialog for any local `.gguf`, runs `GgufInspector`, adds to session list.
  - `compute_plan { modelId, ramTargetGib, mode, ctxSize }`: returns exact slider bounds `[min, max]`, `pool_mb`, `cache_pct`, `threads`, `ddrEstTps`, and exact resolved binary/flags.
  - `start_engine { modelId, ramTargetGib, mode, ctxSize }` / `stop_engine`
  - `chat_send { text, systemPrompt }` / `chat_stop` / `chat_clear`
  - `run_benchmark { modelId, ramTargetGib, mode, tokens }`
  - `window_action { action: "minimize" | "hide" | "resize_chat" | "resize_compact" | "drag" }`
- **C# → UI Events (pushed asynchronously when WebView2 is mounted):**
  - `download_progress { id, fileIndex, fileCount, bytesDone, bytesTotal, mbps, stage: "downloading" | "optimizing_e5" | "done" | "error", message }`
  - `engine_status { state: "stopped" | "loading" | "ready" | "error", port, modelId, peakWsGib, currentWsGib, lastMoeStats, logLine }`
  - `chat_delta { messageId, deltaText, reasoningDelta, tokPerSec, done, error }`
  - `bench_progress` / `bench_result { promptTps, genTps, wallS, peakWsGib, uiP99Ms, uiMaxMs, uiDrops, moeStats, markdownRow }`

### Curated 3-Model Catalog & Post-Download `E5` Pipeline
All URLs verified `HTTP 200` on 2026-12-06:

1. **`minicpm5` — `MiniCPM5-15B-A2.5B` (Recommended Default for 16 GB PCs!)**
   - Badge: `20+ TOK/S ON SSD · 4–6 GB RAM`
   - Download: `openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`8.49 GiB`)
   - Auto-`E5` optimization (opt-in checked by default, ~30s, `-536 MiB`, `ΔPPL +0.40%`): runs bundled `llama-quantize.exe --allow-requantize --tensor-type "ffn_down_exps\.weight$=q4_k" <src> <dst_C2> COPY <threads>` with `LLAMA_QUANT_NO_MMAP=1`, then atomically swaps to `MiniCPM5-15B-A2.5B-Q4_K_exps.gguf` (`7.97 GiB`) and removes original to save disk space!
   - Engine binary: `llama-server-noomp.exe` (`-nr --prio -1 --poll 50`, `-t min(phys-2, 4)`, auto `Naive1L k=8`).

2. **`lfm25` — `LFM2.5-24B-A2B` (`100%` Lossless + `DSpark`)**
   - Badge: `100% LOSSLESS · 24B / 2.3B ACTIVE`
   - Downloads:
     - `LiquidAI/LFM2.5-24B-A2B-GGUF/resolve/main/LFM2.5-24B-A2B-Q4_K_M.gguf` (`13.53 GiB`)
     - `LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF/resolve/main/LFM2.5-24B-A2B-DSpark-F16.gguf` (`0.62 GiB`)
   - Auto post-step (~2s): `llama-quantize.exe --allow-requantize <DSpark-F16> <DSpark-Q4_K_M> Q4_K_M <threads>` (`190 MiB`), deletes F16 source.
   - Engine binary: `llama-server-clang.exe` (`KMP_BLOCKTIME=1`, `-t min(phys-2, 5)`, `batch_decode Naive1L k=4 m=2 BG_QD=6`).

3. **`qwen4` — `Qwen4-35B-A3B` (57B Flagship: 35B MoE + 20B Engram + MTP)**
   - Badge: `FLAGSHIP 57B · FITS IN 8 GB RAM`
   - Downloads:
     - `unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (`22.04 GiB`)
     - `unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` (`10.73 GiB`)
     - `unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (`1.87 GiB`)
   - Auto-`E5` optimization (opt-in checked by default, ~45s, `-617.5 MiB`, `PPL -0.89%` near-lossless `V2a` + `MTP-Q4_0`):
     - Quantizes `00001` with `LLAMA_QUANT_SKIP_UNCHANGED_SPLITS=1` (`V2a`: `attn_qkv_gate|attn_q|ffn_(gate|up|down)_shexp → q4_k`, `output → q6_k`) and keeps `00002` untouched.
     - Quantizes `mtp-Q8_0` → `mtp-Q4_0` (`1.00 GiB`), OR if `mtp-Qwen4-35B-A3B-Q4_0-65k.gguf` already exists locally (author's PC!), automatically prefers the `65k` FR-Spec sidecar! *(Builder note: check if shipping a tiny `frspec_65k_d2t` trimmer or sticking to `MTP-Q4_0` for fresh downloads is cleaner — `MTP-Q4_0` needs zero extra C++ code and already works out of the box!)*
   - Engine binary: `llama-server-clang.exe` (`KMP_BLOCKTIME=1`, `-t min(phys-2, 5)`, `--moe-ssd-prefetch 0`).

### Engine Packaging & Distribution (`dist/mnemonic-win64/`)
To run on the friend's PC (`Ryzen 5 5600 + 16 GB RAM`) with **zero installations**:
```text
mnemonic-win64/
├── Mnemonic.exe                  # .NET 9 self-contained single-file OR framework-dependent (see builder call!)
├── engine/
│   ├── llama-server-noomp.exe    # from build-mnemo-noomp
│   ├── llama-cli-noomp.exe       # from build-mnemo-noomp (for 1-click benchmark)
│   ├── llama-server-clang.exe    # from build-mnemo-clang
│   ├── llama-cli-clang.exe       # from build-mnemo-clang
│   ├── llama-quantize.exe        # from build-mnemo-noomp (for E5 auto-optimization)
│   └── *.dll                     # Verified app-local CRT/OpenMP DLLs (msvcp140, vcruntime140*, libomp140) unless /MT static
├── wwwroot/                      # ARC Raiders HTML/CSS/JS assets (or embedded in Mnemonic.exe)
└── models/                       # Default storage folder (or user selects any NVMe drive, e.g. D:\models)
```

### Builder Decisions Left Explicit (Calls Made by Designer)
1. **Default local API port:** `11435` (avoids colliding with Ollama `11434` and generic `8080`, configurable in settings).
2. **Self-contained `.NET 9` publish vs framework-dependent:** Publish `--self-contained true` (`win-x64`, trimmed where safe with WinForms+WebView2) so the friend's PC does **not** even need `.NET 9 Desktop Runtime` pre-installed! (Adds ~45 MB to zip, guarantees 1-click launch on any clean Windows 10/11 PC.)
3. **Web UI stack:** Vanilla modern HTML5 + CSS3 + ES Modules (no React/Vite/npm build chain required!) — keeps the repo ultra-clean, fast to edit, zero `node_modules` bloat, and 100% self-contained.
4. **CPU lock default:** Defaults to ~50% physical cores (`min(max(2, physCores - 2), 4)` for `MiniCPM5`, `5` for `Qwen4`/`LFM2.5`) with an unobtrusive advanced override only if needed — primary UI keeps CPU simple ("Zero-Lag CPU Lock: 50% ON").
5. **Disk safety during `E5` post-optimization:** Only delete original downloaded GGUF AFTER `llama-quantize.exe` exits with code `0` AND the output file passes `GgufInspector` header validation; show required free disk space clearly BEFORE starting a download (e.g., `MiniCPM5` needs `17 GiB` peak during E5 swap, `8 GiB` final).
6. **README.md Revamp Scope:** Trim `README.md` from ~200 lines of dense historical tables down to a crisp, visually clean ~110-line product showcase:
   - Hero section + badges (`v5.4`, `80/80 SHA-256`, `Windows CPU + NVMe`, `Zero UI Lag`)
   - "How it works" 3-bullet pitch + compact diagram
   - Clean 3-flagship table (`MiniCPM5-15B`, `LFM2.5-24B`, `Qwen4-35B`) + honest **DDR4-3200 vs DDR5-5600/6000** scaling block
   - App (`Mnemonic.exe` ARC Raiders tray launcher) & CLI (`mnemo.cmd`) Quickstart
   - Companion link to `mneme-kv` + pointer to `REPORT.md` for all deep benchmarks (`Qwen3-Next-80B`, `Qwen3.6-35B`, `Bonsai 27B`, GPU hybrid, KLD matrices).

---

## 5. Text Sketch of the ARC Raiders Tray Overlay UI

```text
┌──────────────────────────────────────────────────────────┐
│ ////  MNEMONIC  v5.4          [CTRL] [CHAT] [BENCH]  _ × │  <-- 4-color angled stripes (C/G/Y/R)
├──────────────────────────────────────────────────────────┤
│ SYSTEM TELEMETRY                                         │
│ CPU: Ryzen 5 5600 (6C/12T)   RAM: 16.0 GB DDR4-3200 MHz  │
│ ZERO-LAG CPU: [● 50% LOCKED (-t 4)]   FREE NVMe D: 142GB │
├──────────────────────────────────────────────────────────┤
│ SELECT MODEL (3 OPTIMIZED)             [+ Local GGUF...] │
│ ┌──────────────────────────────────────────────────────┐ │
│ │ █ MiniCPM5-15B-A2.5B  [READY · 7.97 GB]   20+ tok/s  │ │  <-- active left accent bar
│ │   LFM2.5-24B-A2B      [DOWNLOAD · 13.7 GB]  100% LL  │ │
│ │   Qwen4-35B-A3B (57B) [DOWNLOAD · 34.6 GB]  Flagship │ │
│ └──────────────────────────────────────────────────────┘ │
├──────────────────────────────────────────────────────────┤
│ RAM ALLOCATION SLIDER                  [ 5.5 GB / 16 GB ]│
│ 2.0G █████████████░░░░░░░░░░ 8.4G (Full-RAM plateau)     │
│ [Dense+KV 1.1G][Hot MoE 4.4G (60%)][Windows Free 10.5G]  │
│ Mode: (●) LOSSLESS (0% loss)   ( ) BALANCED (+18% speed) │
│ Est. Speed (DDR4-3200): ~17.5 tok/s  |  UI Lag: 0 drops  │
├──────────────────────────────────────────────────────────┤
│ [ ▶ LAUNCH ENGINE ]      Status: IDLE · API :11435       │
└──────────────────────────────────────────────────────────┘
```

*(Switching to `[CHAT]` smoothly expands the panel to `780 × 700 px` with streaming responses, live `tok/s` & `RAM WS` readout in the footer, and one-click `Stop / Clear`.)*
