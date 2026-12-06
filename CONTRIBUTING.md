# Contributing to `mnemonic`

Thank you for your interest in contributing to **`mnemonic`**! Whether you are submitting a hardware benchmark from your PC, reporting a Windows edge case, improving the `.NET 9` tray app, or optimizing the `ggml-moe-ssd` C++ engine, this guide covers how to get started.

---

## Contributor License Agreement (CLA) & Licensing

This repository is licensed under the **[Source-Available Non-Commercial License (v1.0)](LICENSE)** (`Copyright (c) 2026 TheRofli`).

- **Free for Non-Commercial Use:** Anyone may freely download, build from source, customize, modify, and share non-commercial forks with attribution for personal, academic, educational, and research use.
- **Commercial Rights Reserved:** Commercial sale, resale, bundling into paid/commercial products, or offering as a paid hosted service requires a separate written commercial license from **TheRofli**.

By submitting a pull request, patch, code snippet, documentation change, benchmark dataset, or other contribution ("Contribution") to this repository, you agree to the following Contributor Terms:

1. **Right to Contribute:** You represent that your Contribution is your original work (or that you have all necessary rights and permissions to submit it) and that submitting it does not violate any third-party intellectual property rights or obligations.
2. **Grant of Rights:** You retain copyright in your Contribution, and you grant **TheRofli** a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright and patent license to reproduce, prepare derivative works of, publicly display, publicly perform, sublicense, and distribute your Contribution and any derivative works thereof — including under the [Source-Available Non-Commercial License](LICENSE) and under separate commercial licenses granted by TheRofli.
3. **No Obligation & As-Is:** Your Contribution is provided on an "AS IS" basis without warranty, and TheRofli is under no obligation to accept or merge any Contribution.

If you cannot agree to these terms, please do not submit a pull request. You are still welcome to fork and modify the repository privately or non-commercially under the terms of [LICENSE](LICENSE).

---

## Ways to Contribute

1. **Hardware Benchmarks (High Impact):** Run the 1-click **`BENCH`** tab inside the `mnemonic` desktop app (or `.\mnemo.cmd bench <model.gguf> --ram 6G`) on your CPU / DDR4 / DDR5 / NVMe setup and submit a [Hardware Benchmark issue](.github/ISSUE_TEMPLATE/hardware_benchmark.md).
2. **Bug Reports & Windows Edge Cases:** Report crashes, Unicode path issues, NVMe driver quirks, or UI regressions using the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.md).
3. **Engine & Architecture Support (`experiments/step08_stage4_cpp/`):** Add new MoE architecture hooks, improve prefetch heuristics, or optimize AVX2/AVX-512 Direct I/O pipelines.
4. **Desktop App (`app/`):** Improve UX, accessibility, telemetry, or GGUF inspection in the `.NET 9` + `WebView2` tray launcher.

---

## Building from Source

### 1. C++ Engine (`ggml-moe-ssd` + `mneme-kv` atop `llama.cpp`)

**Prerequisites (Windows 10/11 x64):**
- Visual Studio 2022 Build Tools (Desktop C++ workload) or Windows SDK
- LLVM `clang-cl` + `lld-link` (tested with LLVM `23.1.7`)
- `cmake` (`>= 3.24`) and `ninja`

**Setup & Patch:**
1. Clone `llama.cpp` at commit `b12499` into `third_party/llama.cpp`.
2. Apply the core patch [`experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch`](experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch).
3. Copy engine sources into `third_party/llama.cpp`:
   - `experiments/step08_stage4_cpp/ggml-moe-ssd.h` & `ggml-moe-ssd.cpp` -> `ggml/src/ggml-cpu/`
   - `experiments/step08_stage4_cpp/minicpm5-moe.cpp` -> `src/models/`
   - `experiments/step08_stage4_cpp/llama-mneme-kv.h`, `llama-mneme-kv.cpp`, & `mneme_kv/` -> `src/`
4. Compile both performance profiles with `clang-cl` + `Ninja`:
   - **`build-mnemo-noomp`** (`-DGGML_OPENMP=OFF`): fastest on narrow-expert models such as `MiniCPM5-15B-A2.5B`.
   - **`build-mnemo-clang`** (`-DGGML_OPENMP=ON`, run with `KMP_BLOCKTIME=1`): fastest on speculative / wide-dense models such as `LFM2.5-24B-A2B` and `Qwen4-35B-A3B`.

### 2. Windows Desktop App (`.NET 9` + `WebView2`)

**Prerequisites:** `.NET 9 SDK` (`dotnet --version`) on Windows 10/11 x64.

```powershell
# Build the desktop app
dotnet build app\Mnemonic.App.csproj

# Run the xUnit test suite (must pass 100% with 0 warnings)
dotnet test app\Tests\Mnemonic.Tests.csproj

# Assemble the self-contained portable release folder + ZIP + SHA256SUMS.txt
# (requires compiled C++ engine binaries in third_party/llama.cpp/build-mnemo-*)
powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1
```

### 3. Python Simulator Tests

```powershell
pytest experiments\step0\test_step0_sim.py experiments\step05\test_step05_sim.py experiments\step05\test_step05_v2_sim.py
```

---

## Submitting Hardware Benchmarks

Community hardware measurements (especially across DDR5-5600/6000, Ryzen 5/7/9, Intel Core Ultra, and PCIe 4.0/5.0 NVMe drives) directly help calibrate the RAM/speed estimator:

1. **From the Desktop App (Easiest):**
   - Open `mnemonic.exe` -> switch to the **`BENCH`** tab -> click **Run Benchmark**.
   - Click **Copy Report** (Markdown) or **Save JSON**.
   - Open a new issue using the **Hardware Benchmark** template and paste the report.
2. **From the CLI:**
   ```powershell
   .\mnemo.cmd bench path\to\model.gguf --ram 6G --out my_hw_bench.json
   ```
   Paste the printed summary table into a **Hardware Benchmark** issue.

---

## Engineering Standards & PR Checklist

Before opening a pull request, please verify:

- [ ] **100% Bit-Exactness (C++ Engine Changes):** Greedy decode (`--temp 0 --seed 42`) produces an identical SHA-256 output hash against Full-RAM reference execution.
- [ ] **Windows NTFS Direct I/O Isolation:** Never open `CreateFileMapping` (`mmap` / `lazy-mmap`) on a GGUF file simultaneously read with `FILE_FLAG_NO_BUFFERING`.
- [ ] **Zero-Lag UI Target:** No regression in Windows UI scheduler jitter (`0` frame drops `> 16.6 ms` under default 50% CPU lock).
- [ ] **App Tests & Security (`app/`):** `dotnet test app\Tests\Mnemonic.Tests.csproj` passes 100% with `0` warnings; zero `innerHTML` usage in `app/wwwroot/app.js`; forced dark theme preserved.
- [ ] **Clean Repo Hygiene:** No `.gguf` weights, compiled binaries (`.exe`, `.dll`, `.lib`), `dist/`, `bin/`, `obj/`, or personal absolute paths committed.
- [ ] **Honest Metrics:** Never fabricate or extrapolate unmeasured benchmark numbers as measured hardware results.
- [ ] **License & CLA:** You have read and agree to the Contributor License Agreement above and [LICENSE](LICENSE).
