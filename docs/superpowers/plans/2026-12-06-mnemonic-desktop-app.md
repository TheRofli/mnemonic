# `mnemonic` Desktop App (Tray Overlay + Built-in Chat) & README Revamp — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a portable, ultra-light Windows tray/overlay desktop app (`Mnemonic.exe`, ARC Raiders aesthetic, built-in streaming chat & 1-click benchmark, 3 curated MoE models + E5 auto-optimization) atop a Unicode-safe & live-telemetry-enabled `ggml-moe-ssd v5.4.1` engine, and revamp `README.md` into a concise product showcase.

**Architecture:** Pre-flight patch `ggml-moe-ssd.cpp` (`CreateFileW` + periodic `[moe-ssd LIVE]` telemetry) and rebuild both `noomp` and `clang` engine variants. Build `app/Mnemonic.App.csproj` (`.NET 9` WinForms `NotifyIcon` + `WebView2` floating overlay + vanilla HTML5/CSS3/ES-modules UI) where C# owns hardware probing, binary GGUF inspection, resumable HF downloads, Win32 Job Object engine lifecycle, and `/v1/chat/completions` SSE streaming so `WebView2` can be completely disposed 5 seconds after hiding to tray (`~15–25 MB` idle RAM). Package into `dist/mnemonic-win64/` with verified app-local VC++/OpenMP DLLs and refresh `README.md`.

**Tech Stack:** C++17 (`LLVM 23.1.7 clang-cl`, Ninja, Win32 IOCP Direct I/O), C# `.NET 9` (`net9.0-windows`, `UseWindowsForms`, `Microsoft.Web.WebView2`, `System.Management`, `xUnit`), vanilla HTML5 / CSS3 / ES Modules, PowerShell 5.1 packaging.

**Spec:** [docs/superpowers/specs/2026-12-06-mnemonic-desktop-app-design.md](../../docs/superpowers/specs/2026-12-06-mnemonic-desktop-app-design.md)

## Global Constraints

- Platform: Windows 10/11 x64 only; PowerShell 5.1 commands (no `&&`/`||`, use `;` and `$LASTEXITCODE`).
- Pure CPU (`-ngl 0`) focus; zero GPU offloading UI; zero `mneme-kv` runtime coupling in v1 (keep clean config extension point only).
- Default API port: `11435` (`127.0.0.1`), configurable.
- Idle tray RAM: WebView2 disposed 5 seconds after hiding to tray (`~15–25 MB` total idle process-tree RAM); chat history and active SSE streams live in C# (`ChatSessionService`).
- Zero-lag CPU lock: default `-t min(max(2, physCores - 2), 4)` (`noomp` + `-nr --prio -1 --poll 50`) for narrow-expert low-dense models (`MiniCPM5`), `5` (`clang-omp` + `KMP_BLOCKTIME=1`) for `Qwen4`/`LFM2.5`; pass `-td <threads>` whenever `-md` draft is attached.
- Never mix `mmap` and Direct I/O on the same GGUF; never default model storage to `C:` if `< 35 GiB` free; never commit `.exe`, `.dll`, `.gguf`, `dist/`, `app/bin/`, `app/obj/`, or `app/Tests/bin|obj/`.
- HTML/CSS/JS authoring MUST consult `modern-web-guidance` first and escape all model-generated chat content against XSS (zero raw `innerHTML` on untrusted text).

## Review Focus

1. **Cyrillic/Unicode Windows paths (`D:\Модели\модель.gguf`)**: `ggml-moe-ssd.cpp` must open via UTF-8→UTF-16 `CreateFileW` (with `CP_ACP` fallback) and `GgufInspector` must parse UTF-8 paths cleanly — pinned by Task 1 live Cyrillic-path test and Task 3 unit test.
2. **Corrupt settings JSON or invalid/occupied port**: `AppSettings.Load` must recover cleanly to defaults (`port = 11435`) without crashing tray startup, and `EngineManager` must report port-in-use cleanly — pinned by Task 2 and Task 5 unit tests.
3. **Interrupted Hugging Face download or failed `E5` quantize**: `ModelDownloader` must resume `.part` files via HTTP `Range` (`206`), reject insufficient free disk space before downloading, and delete the original GGUF ONLY after `llama-quantize` exits `0` AND `GgufInspector.Inspect` succeeds — pinned by Task 4 unit tests.
4. **Hiding/disposing WebView2 mid-chat stream & partial/malformed SSE frames**: `ChatSessionService` must keep streaming in C#, tolerate chunk boundaries, `reasoning_content`, cancellation, and malformed JSON lines, and replay complete state on WebView2 reopen — pinned by Task 5 unit tests and Task 8 live verification.
5. **Missing CRT/OpenMP DLL on a clean Windows PC or orphaned `llama-server.exe` on crash**: `Win32JobObject` must kill child processes automatically on handle close (Task 2 test), and `package_portable.ps1` must copy and verify via `llvm-objdump -p` all 4 non-OS DLLs (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `libomp140.x86_64.dll`) (Task 8 gate).

---

## File Map

| File | Responsibility |
|---|---|
| `experiments/step08_stage4_cpp/ggml-moe-ssd.cpp` (+ sync to `third_party/llama.cpp/ggml/src/ggml-cpu/ggml-moe-ssd.cpp` & refreshed `.patch`) | `CreateFileW` UTF-16 Direct I/O open + periodic `[moe-ssd LIVE]` stderr line every 32 decode tokens |
| `.gitignore` | Ignore `app/bin/`, `app/obj/`, `app/Tests/bin/`, `app/Tests/obj/`, `dist/` |
| `app/Mnemonic.App.csproj` & `app/Tests/Mnemonic.Tests.csproj` | `.NET 9` WinForms+WebView2 desktop app project & xUnit test suite |
| `app/Core/AppSettings.cs` | JSON persistence (`settings.json`), safe defaults, port & path validation |
| `app/Core/Win32JobObject.cs` | P/Invoke Win32 Job Object (`KILL_ON_JOB_CLOSE`) + `GetProcessMemoryInfo` (`WorkingSetSize`/`PeakWorkingSetSize`) |
| `app/Core/HardwareProbe.cs` | CPU name, physical/logical cores, total/avail RAM, `Win32_PhysicalMemory` DDR4/DDR5 + MHz, drive free space |
| `app/Core/GgufInspector.cs` | `<5 ms` binary GGUF v2/v3 header parser, split discovery, exact tensor byte accounting |
| `app/Core/ModelCatalog.cs` | 3 curated models (verified HF URLs, sizes, E5 recipes) + automatic local model discovery |
| `app/Core/RunPlanCalculator.cs` | RAM slider bounds `[min..max]`, `--moe-ssd-mb` pool math, DDR4/DDR5 `tok/s` estimator, CLI arg & env builder |
| `app/Core/ModelDownloader.cs` | Resumable HTTP `Range` `.part` downloader, free-space guard, atomic `llama-quantize.exe` E5 post-step |
| `app/Core/UiJitterMonitor.cs` | `winmm.dll` 1 ms timer 5 ms sleep jitter sampler (`p50`/`p99`/`max`/`>16.6 ms` drops) |
| `app/Core/EngineManager.cs` | `llama-server` lifecycle in Job Object, `/health` polling, `[moe-ssd LIVE]`/`STATS` parser, `llama-cli` 1-click benchmark runner |
| `app/Core/ChatSessionService.cs` | C#-owned chat history + `/v1/chat/completions` SSE streaming (survives WebView2 dispose) |
| `app/Tray/TrayIconFactory.cs` | Procedural 4-stripe ARC Raiders `Icon` generator (16×16 / 32×32) |
| `app/Tray/TrayHost.cs` | `NotifyIcon`, double-click toggle, native context menu, balloon hint |
| `app/Tray/OverlayWindow.cs` | Borderless custom-chrome WebView2 floating window, bottom-right anchoring, compact↔chat resize, 5s hide-dispose timer |
| `app/Tray/BridgeController.cs` | JSON `postMessage` command/event router connecting `OverlayWindow` to Core services |
| `app/Program.cs` | Single-instance Mutex (`Global\MnemonicDesktopApp_SingleInstance`), wake-existing window message, tray loop |
| `app/wwwroot/{index.html,styles.css,app.js}` | ARC Raiders industrial UI (`CTRL` / `CHAT` / `BENCH` tabs, RAM slider, safe markdown chat, benchmark copy/save) |
| `app/Scripts/package_portable.ps1` | Self-contained `.NET 9` publish + engine binaries + 4 verified DLLs + `llvm-objdump` gate -> `dist/mnemonic-win64/` |
| `README.md` | Crisp ~110-line product showcase (3 models, DDR4 vs DDR5 scaling, App & CLI quickstart, pointer to `REPORT.md`) |

---

### Task 1: C++ Engine Pre-Flight (`ggml-moe-ssd v5.4.1`) — `CreateFileW` & `[moe-ssd LIVE]`

**Files:**
- Modify: `experiments/step08_stage4_cpp/ggml-moe-ssd.cpp:250-276`, `1137-1163`, `1260-1287`, `1485-1495`, `1969-2016`
- Sync: `third_party/llama.cpp/ggml/src/ggml-cpu/ggml-moe-ssd.cpp`
- Update: `experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch`

**Interfaces:**
- Produces stderr live telemetry format parsed by Task 5 (`EngineManager`):
  `[moe-ssd LIVE] toks=<double:.1f> hit_pf=<double:.1f>% main_hit=<double:.1f>% wait=<double:.2f>ms ssd=<double:.1f>MiB/t`
  emitted once every `32` decoded tokens (on layer 0 first op when `print_stats` is enabled).

- [ ] **Step 1: Add `open_direct_io_file_utf8(const std::string & path)` and `[moe-ssd LIVE]` emitter in `experiments/step08_stage4_cpp/ggml-moe-ssd.cpp`**
  - Add helper `static HANDLE open_direct_io_file_utf8(const std::string & path)` using `MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, ...)` with fallback to `CP_ACP`, calling `CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr)`. Replace the `CreateFileA` call in `ggml_moe_ssd_finalize` (`lines 1268-1280`).
  - Add `std::atomic<uint64_t> stat_last_live_tok{0};` to `Engine` (reset to `0` in `ggml_moe_ssd_reset`).
  - Add helper `maybe_emit_live_stats()` called from `ggml_moe_ssd_prepare_op` on decode `is_first_op` when `g_eng.print_stats && tm.layer_idx == 0`: compute `cur_tok = stat_decode_tokens_sum / max(1, n_moe_layers)` (using active MoE layer count); if `cur_tok >= last + 32` and CAS updates `stat_last_live_tok`, print `[moe-ssd LIVE] toks=%.1f hit_pf=%.1f%% main_hit=%.1f%% wait=%.2fms ssd=%.1fMiB/t\n` and `std::fflush(stderr)`.

- [ ] **Step 2: Sync `ggml-moe-ssd.cpp` into `third_party/llama.cpp` and rebuild both `noomp` and `clang` targets**
  - Run:
    ```powershell
    Copy-Item -Force experiments\step08_stage4_cpp\ggml-moe-ssd.cpp third_party\llama.cpp\ggml\src\ggml-cpu\ggml-moe-ssd.cpp
    $ninja = "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    & $ninja -C third_party\llama.cpp\build-mnemo-noomp llama-cli llama-server llama-quantize; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $ninja -C third_party\llama.cpp\build-mnemo-clang llama-cli llama-server llama-quantize; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    ```
  - Expected: both Ninja builds succeed with exit code `0`.

- [ ] **Step 3: Verify SHA-256 bit-exactness, `[moe-ssd LIVE]` output, and Cyrillic path Direct I/O**
  - Create a temporary hardlink `D:\Research\moe-ssd-cpu\tmp_тест_кириллица\модель_c2.gguf` pointing to `models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf` (0 bytes disk cost!), run `llama-cli.exe` (`build-mnemo-noomp`) with `--moe-ssd-mb 3100 --moe-ssd-stats --temp 0 --seed 42 -n 64 -nr -t 4 --single-turn --simple-io -p "Explain NVMe FTL in 2 sentences."`, verify:
    1. Exit code `0` (no `CreateFile` crash on Cyrillic path).
    2. Stderr contains at least one `[moe-ssd LIVE] toks=... hit_pf=...%` line AND final `[moe-ssd STATS]`.
    3. Greedy output matches standard `build-mnemo-noomp` on the ASCII path bit-for-bit by SHA-256.
  - Delete `D:\Research\moe-ssd-cpu\tmp_тест_кириллица` immediately in a `finally` block.

- [ ] **Step 4: Refresh patch file and commit**
  - Run `git -C third_party\llama.cpp diff > experiments\step08_stage4_cpp\moe_ssd_llama_b12499.patch` (ensure UTF-8 encoding via PowerShell `Out-File -Encoding utf8` or `cmd /c`).
  - Commit `experiments/step08_stage4_cpp/ggml-moe-ssd.cpp` and `experiments/step08_stage4_cpp/moe_ssd_llama_b12499.patch`.

---

### Task 2: `.NET 9` Scaffolding, `.gitignore`, `AppSettings`, `Win32JobObject`, & `HardwareProbe`

**Files:**
- Modify: `.gitignore`
- Create: `app/Mnemonic.App.csproj`
- Create: `app/Tests/Mnemonic.Tests.csproj`
- Create: `app/Core/AppSettings.cs`
- Create: `app/Core/Win32JobObject.cs`
- Create: `app/Core/HardwareProbe.cs`
- Test: `app/Tests/CoreFoundationTests.cs`

**Interfaces:**
- Produces:
  - `AppSettings`: `ModelsDir`, `SelectedModelId`, `RamTargetGib`, `Mode` (`"lossless"|"balanced"`), `ContextSize` (`4096`), `ApiPort` (`11435`), `MinimizeToTray` (`true`), `StartMinimized` (`true`), `ThreadsOverride` (`int?`), `CustomGgufPaths` (`List<string>`), `MnemeKvEnabled` (`bool`, reserved false in v1); static `Load(string path)`, `Save(string path)`, `ValidatePort(int port)`.
  - `Win32JobObject : IDisposable`: `AssignProcess(Process proc)`, static `GetProcessMemoryBytes(int pid) -> (long WorkingSet, long PeakWorkingSet, long PrivateBytes)`.
  - `HardwareInfo` record + `HardwareProbe`: `static HardwareInfo Probe(string? modelsDrivePath = null)`, `static string MapSmbiosMemoryType(int code)` (`26 -> "DDR4"`, `34 -> "DDR5"`, `24 -> "DDR3"`, else `"DDR"`), `static double ComputeRecommendedRamGib(double totalGib, double availGib, double minGib, double maxGib)`.

- [ ] **Step 1: Update `.gitignore` and scaffold `app/Mnemonic.App.csproj` & `app/Tests/Mnemonic.Tests.csproj`**
  - Add `app/bin/`, `app/obj/`, `app/Tests/bin/`, `app/Tests/obj/`, `dist/` to `.gitignore`.
  - Create `app/Mnemonic.App.csproj` (`OutputType=WinExe`, `TargetFramework=net9.0-windows`, `UseWindowsForms=true`, `Nullable=enable`, `ImplicitUsings=enable`, package refs `Microsoft.Web.WebView2` `1.0.3124.44` (or latest 1.0.* restored), `System.Management` `9.0.*`, `<Content Include="wwwroot\**" CopyToOutputDirectory="PreserveNewest" />`).
  - Create `app/Tests/Mnemonic.Tests.csproj` (`TargetFramework=net9.0-windows`, `Microsoft.NET.Test.Sdk`, `xunit`, `xunit.runner.visualstudio`, `<ProjectReference Include="..\Mnemonic.App.csproj" />`).
  - Add minimal stub `app/Program.cs` so `dotnet restore` succeeds cleanly.

- [ ] **Step 2: Write failing tests in `app/Tests/CoreFoundationTests.cs`**
  - `AppSettings_LoadCorruptJson_RecoversDefaults`: corrupt JSON file returns `ApiPort == 11435`, `Mode == "lossless"`, `ContextSize == 4096`.
  - `AppSettings_SaveAndReload_RoundTripsAndClampsInvalidPort`: port `0` or `70000` clamps back to `11435`.
  - `HardwareProbe_MapSmbiosMemoryType_MapsDdrGenerations`: `26 -> "DDR4"`, `34 -> "DDR5"`, `24 -> "DDR3"`, `0 -> "DDR"`.
  - `HardwareProbe_LiveProbe_DetectsCpuAndRam`: `Probe()` returns non-empty `CpuName`, `PhysicalCores >= 2`, `TotalRamGib >= 4.0`, `DdrSpeedMhz >= 0`.
  - `Win32JobObject_Dispose_TerminatesAssignedChildProcess`: start hidden `cmd.exe /c ping -n 30 127.0.0.1 >nul`, call `job.AssignProcess(p)`, `job.Dispose()`, assert `p.WaitForExit(3000) == true`.

- [ ] **Step 3: Run `dotnet test app/Tests/Mnemonic.Tests.csproj` to confirm failure**

- [ ] **Step 4: Implement `AppSettings.cs`, `Win32JobObject.cs`, and `HardwareProbe.cs`**
  - `HardwareProbe`: query `GlobalMemoryStatusEx` (P/Invoke), CPU name from Registry `HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString`, physical core count via `Win32_Processor` (fallback `Math.Max(2, Environment.ProcessorCount / 2)`), DDR type + speed via `Win32_PhysicalMemory` (`SMBIOSMemoryType`, `ConfiguredClockSpeed` with fallback to `Speed`), drive free GiB via `DriveInfo`. Catch WMI exceptions gracefully so probe never fails even if WMI is disabled.
  - `Win32JobObject`: `CreateJobObjectW`, `SetInformationJobObject` (`JobObjectExtendedLimitInformation`, `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), `AssignProcessToJobObject`, `psapi.dll!GetProcessMemoryInfo`.

- [ ] **Step 5: Run `dotnet test` to verify PASS and commit**
  - Run: `dotnet test app/Tests/Mnemonic.Tests.csproj --verbosity normal`
  - Expected: 5/5 PASS. Commit.

---

### Task 3: Binary `GgufInspector`, `ModelCatalog`, & `RunPlanCalculator`

**Files:**
- Create: `app/Core/GgufInspector.cs`
- Create: `app/Core/ModelCatalog.cs`
- Create: `app/Core/RunPlanCalculator.cs`
- Test: `app/Tests/ModelPlanningTests.cs`

**Interfaces:**
- Produces:
  - `GgufModelInfo` record + `GgufInspector.Inspect(string path) -> GgufModelInfo` (same math as `mnemo.py:180-343`: `SplitFiles`, `Arch`, `Name`, `NLayer`, `NEmbd`, `NExperts`, `KTrain`, `FfnExpDim`, `NKvHeads`, `HeadDim`, `TotalBytes`, `RoutedBytes`, `DenseBytes`, `LazyBytes`, `BlkNextnBytes`, `ActiveBytesPerTok`, `HasRouterBias`, `HasAttnNorm`, `KvQ84kBytes`, `RoutedPct`, `IsMoe`, `IsNarrowExperts`).
  - `CatalogModelFile`, `CatalogModelSpec`, `CatalogModelStatus` (`InstalledPath`, `DraftPath`, `IsInstalled`, `IsOptimizedE5`, `PartialBytes`) + `ModelCatalog`: `static IReadOnlyList<CatalogModelSpec> CuratedModels`, `static List<CatalogModelStatus> Scan(string modelsDir, IEnumerable<string>? extraSearchRoots = null)`.
  - `EngineRunPlan` record + `RunPlanCalculator`: `static EngineRunPlan Compute(GgufModelInfo info, HardwareInfo host, double ramTargetGib, string mode, int ctxSize, string? draftPath, string engineDir, int? threadsOverride = null)` producing exact `RamMinGib`, `RamMaxGib`, `RamTargetGib`, `PoolMb`, `CachePct`, `UseNoomp`, `UseNr`, `Threads`, `KActive`, `K2Norm`, `PrefetchMode`, `EstimatedTokPerSec`, `EstimatedDdr5TokPerSec`, `BinaryServerPath`, `BinaryCliPath`, `EnvVars`, `BuildServerArgs(string host, int port)`, `BuildBenchArgs(string prompt, int nGen)`.

- [ ] **Step 1: Write failing tests in `app/Tests/ModelPlanningTests.cs`**
  - `GgufInspector_SyntheticMinimalGguf_ParsesMoEMetadataAndTensorBytes`: write a tiny valid GGUF v3 file in temp dir (including a Cyrillic subfolder `тест_gguf`) with `minicpm5_moe`, `expert_count=160`, `expert_used_count=16`, one `blk.0.ffn_gate_exps.weight` (`Q4_K`) and one `output.weight` (`Q6_K`), assert exact `RoutedBytes`, `DenseBytes`, `IsMoe == true`.
  - `GgufInspector_InvalidMagic_ThrowsInvalidDataException`: non-GGUF file throws `InvalidDataException`.
  - `ModelCatalog_CuratedModels_Contains3VerifiedModels`: asserts `minicpm5`, `lfm25`, `qwen4` exist with exact verified HF `https://huggingface.co/...` URLs and required disk GiB values.
  - `RunPlanCalculator_MatchesMnemoPyRules_ForMiniCpm5Lfm25AndQwen4`:
    - `MiniCPM5` (`narrow=512`, `dense=840 MiB`, `routed=7.13 GiB`, `160` experts, `k=16`): `UseNoomp == true`, `UseNr == true`, `Threads == 4` (on 6P/12L host), `Balanced` sets `KActive == 12`, `LLAMA_MOE_NORM_K2 == "16"`.
    - `LFM2.5` (`arch="lfm2moe"`, `draft != null`): `UseNoomp == false`, `KMP_BLOCKTIME == "1"`, `LLAMA_MOE_SSD_PF_1L == "1"`, `LLAMA_MOE_SSD_PF_K == "4"`, server args include `-td`.
    - `Qwen4` (`arch="qwen4exp"`, `draft != null`): `UseNoomp == false`, `PrefetchMode == "off"`, `--moe-ssd-prefetch 0`, server args include `-md` and `-td`.
    - DDR5 (`5600 MHz`) estimated `tok/s` is strictly greater than DDR4 (`3200 MHz`) for identical `MiniCPM5` plan.
  - `GgufInspector_RealLocalModelsIfPresent_ParseUnder50ms`: if `d:\Research\moe-ssd-cpu\models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf` exists, inspect it and assert `Arch == "minicpm5_moe"`, `NExperts == 160`, `KTrain == 16`, `RoutedPct > 88.0`.

- [ ] **Step 2: Run `dotnet test` to verify failure**

- [ ] **Step 3: Implement `GgufInspector.cs`, `ModelCatalog.cs`, and `RunPlanCalculator.cs`**
  - `ModelCatalog.Scan` checks `<modelsDir>\<id>\` AND optional `<repoRoot>\models\` (detecting `E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf`, `E5_work\qwen4_e5-00001-of-00002.gguf`, `MTP\mtp-Qwen4-35B-A3B-Q4_0-65k.gguf`, `MTP\mtp-Qwen4-35B-A3B-Q4_0.gguf`, `LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf`) so existing local models are instantly marked `READY`.
  - `RunPlanCalculator` mirrors `mnemo.py:429-582` exactly, plus passes `--no-webui` and `-td <threads>` (when draft attached) to `llama-server`, and computes realistic DDR-scaled speed estimate (`bwGbs = ddrGen == "DDR5" ? 54.0 * (mhz / 5600.0) : 27.0 * (mhz / 3200.0)`, clamped `[18..85] GB/s`, discounted by cache-miss SSD wait formula `activeRouted * (1 - cachePct/100) / 2.8 GB/s`).

- [ ] **Step 4: Run `dotnet test` to verify PASS and commit**

---

### Task 4: Resumable `ModelDownloader` + Safe Atomic `E5` Post-Optimization

**Files:**
- Create: `app/Core/ModelDownloader.cs`
- Test: `app/Tests/ModelDownloaderTests.cs`

**Interfaces:**
- Produces:
  - `DownloadProgress` record (`ModelId`, `FileIndex`, `FileCount`, `FileName`, `BytesDone`, `BytesTotal`, `MegabytesPerSec`, `Stage` `"downloading"|"optimizing_e5"|"done"|"error"|"cancelled"`, `Message`).
  - `ModelDownloader`: constructor `(HttpClient http, Func<string, long>? freeSpaceProvider = null, Func<string, string, IDictionary<string, string>, CancellationToken, Task<int>>? quantizeRunner = null)`; `Task DownloadAndOptimizeAsync(CatalogModelSpec spec, string modelsDir, string quantizeExePath, bool optimizeE5, int threads, IProgress<DownloadProgress> progress, CancellationToken ct)`.

- [ ] **Step 1: Write failing tests in `app/Tests/ModelDownloaderTests.cs`**
  - `DownloadFile_FreshAndRangeResume_AssemblesExactBytes`: mock `HttpMessageHandler` serving a 128 KB payload supporting `Range: bytes=N-` (`206 Partial Content`); pre-seed `.part` with first 40 KB, run download, verify request sent `Range: bytes=40960-`, final file equals full 128 KB, `.part` deleted.
  - `Download_InsufficientFreeSpace_ThrowsBeforeHttpCall`: `freeSpaceProvider` returns `1 GiB` for a `17 GiB`-peak model → throws `IOException` mentioning required GiB without making any HTTP request.
  - `Download_FailedQuantize_PreservesOriginalGguf`: mock `quantizeRunner` returns exit code `1` (or writes invalid non-GGUF file) → original downloaded `.gguf` MUST still exist intact and partial optimized output is removed!
  - `Download_SuccessfulQuantizeAndValidHeader_SwapsAndDeletesOriginal`: mock `quantizeRunner` writes valid synthetic GGUF and returns `0` → optimized GGUF exists and original is deleted.

- [ ] **Step 2: Run `dotnet test` to verify failure**

- [ ] **Step 3: Implement `app/Core/ModelDownloader.cs`**
  - Use `.part` suffix during HTTP download; check existing `.part` length and send `RangeHeaderValue(existingBytes, null)`; handle `206` (append) vs `200` (truncate & write from 0) vs `416` (already complete); flush and atomic `File.Move(part, dest, overwrite: true)`.
  - For E5 post-step:
    - `minicpm5`: `llama-quantize.exe --allow-requantize --tensor-type "ffn_down_exps\.weight$=q4_k" <src> <dst_tmp> COPY <threads>` with `LLAMA_QUANT_NO_MMAP=1`.
    - `lfm25`: quantize `DSpark-F16.gguf` → `DSpark-Q4_K_M.gguf` (`--allow-requantize <src> <dst_tmp> Q4_K_M <threads>`).
    - `qwen4`: quantize split-1 with `LLAMA_QUANT_NO_MMAP=1` + `LLAMA_QUANT_SKIP_UNCHANGED_SPLITS=1` (`V2a` rules matching `experiments/step14_qwen4_e5/bench_e5_kld.py`) + quantize `mtp-Q8_0` → `mtp-Q4_0`.
    - Validate output with `GgufInspector.Inspect(dst_tmp)` BEFORE moving over destination and removing source!

- [ ] **Step 4: Run `dotnet test` to verify PASS and commit**

---

### Task 5: `UiJitterMonitor`, `EngineManager`, & `ChatSessionService`

**Files:**
- Create: `app/Core/UiJitterMonitor.cs`
- Create: `app/Core/EngineManager.cs`
- Create: `app/Core/ChatSessionService.cs`
- Test: `app/Tests/EngineAndChatTests.cs`

**Interfaces:**
- Produces:
  - `UiJitterStats` record (`NTicks`, `P50Ms`, `P99Ms`, `MaxMs`, `Over16Ms`) + `UiJitterMonitor : IDisposable`: `Start()`, `UiJitterStats Stop()`, `static UiJitterStats ComputeStats(IReadOnlyList<double> deltasMs)`.
  - `EngineTelemetry` record (`State`, `Port`, `ModelId`, `PeakWsGib`, `CurrentWsGib`, `LiveHitPfPct`, `LiveWaitMs`, `LiveSsdMibPerTok`, `LastLogLine`), `BenchmarkResult` record (`PromptTps`, `GenTps`, `WallSec`, `PeakWsGib`, `Ui`, `MoeLines`, `MarkdownRow`, `RawJson`).
  - `EngineManager : IDisposable`: `EngineTelemetry Current`, `event Action<EngineTelemetry>? TelemetryChanged`, `Task StartServerAsync(EngineRunPlan plan, string modelId, int port, CancellationToken ct)`, `Task StopServerAsync()`, `Task<BenchmarkResult> RunBenchmarkAsync(EngineRunPlan plan, int nGen, string prompt, Action<string>? onProgress, CancellationToken ct)`, `static bool TryParseLiveLine(string line, out double hitPf, out double waitMs, out double ssdMib)`, `static bool TryParseTimings(string text, out double promptTps, out double genTps)`.
  - `ChatMessage` record (`Id`, `Role`, `Content`, `Reasoning`, `TokPerSec`, `IsStreaming`, `Error`), `ChatDeltaEvent` record, `ChatSessionService`: `IReadOnlyList<ChatMessage> Messages`, `bool IsGenerating`, `event Action<ChatDeltaEvent>? DeltaReceived`, `Task SendAsync(string userText, string systemPrompt, int port, string modelName)`, `void Stop()`, `void Clear()`, `static IEnumerable<(string? Content, string? Reasoning, bool Done)> ParseSseLines(IEnumerable<string> lines)`.

- [ ] **Step 1: Write failing tests in `app/Tests/EngineAndChatTests.cs`**
  - `UiJitterMonitor_ComputeStats_ComputesPercentilesAndDrops`: given `[5.0, 5.1, 6.0, 17.2, 22.0]`, asserts `Over16Ms == 2`, `MaxMs == 22.0`, `P50Ms == 6.0`.
  - `EngineManager_TryParseLiveLine_ParsesV541Format`: parses `[moe-ssd LIVE] toks=64.0 hit_pf=91.4% main_hit=74.2% wait=8.35ms ssd=12.4MiB/t` -> `91.4, 8.35, 12.4`.
  - `EngineManager_TryParseTimings_ParsesLlamaCliOutput`: parses `[ Prompt: 245.3 t/s | Generation: 20.14 t/s ]` -> `245.3, 20.14`.
  - `ChatSessionService_ParseSseLines_HandlesContentReasoningMalformedAndDone`: verifies `data: {"choices":[{"delta":{"reasoning_content":"think"}}]}`, `data: {"choices":[{"delta":{"content":"hello"}}]}`, `data: {broken json`, `data: [DONE]` all parse safely without throwing.
  - `ChatSessionService_SendAsync_StreamsFromMockServerAndRetainsHistory`: mock `HttpClient` handler emits chunked SSE stream -> `Messages` contains user + assistant message with assembled `Content`, `Reasoning`, and positive `TokPerSec`; `Stop()` cancels cleanly and marks `IsStreaming == false`.

- [ ] **Step 2: Run `dotnet test` to verify failure**

- [ ] **Step 3: Implement `UiJitterMonitor.cs`, `EngineManager.cs`, and `ChatSessionService.cs`**
  - `EngineManager.StartServerAsync`: check port availability (`TcpListener` quick bind test -> clear error if busy!), launch `llama-server` inside `Win32JobObject` with `CUDA_VISIBLE_DEVICES=""` and `plan.EnvVars`, drain stdout/stderr asynchronously, poll `http://127.0.0.1:{port}/health` every 250 ms until `200 OK` (up to 120s), sample `Win32JobObject.GetProcessMemoryBytes(pid)` every 1s.
  - `ChatSessionService`: stores all messages in memory (locked/thread-safe), posts JSON to `http://127.0.0.1:{port}/v1/chat/completions` with `"stream": true`, measures token speed (`Stopwatch`), pushes `ChatDeltaEvent` to any attached UI subscriber — never throws if no WebView2 is attached!

- [ ] **Step 4: Run `dotnet test` to verify PASS and commit**

---

### Task 6: Native Tray Host (`TrayHost`), Floating `OverlayWindow` (Dispose-on-Hide), & `BridgeController`

**Files:**
- Create: `app/Tray/TrayIconFactory.cs`
- Create: `app/Tray/TrayHost.cs`
- Create: `app/Tray/OverlayWindow.cs`
- Create: `app/Tray/BridgeController.cs`
- Modify: `app/Program.cs`

**Interfaces:**
- Consumes: `AppSettings`, `HardwareProbe`, `GgufInspector`, `ModelCatalog`, `RunPlanCalculator`, `ModelDownloader`, `EngineManager`, `ChatSessionService`.
- Produces: JSON WebView2 bridge protocol specified in Spec Section 4 (`get_state`, `pick_models_dir`, `download_model`, `cancel_download`, `delete_model`, `add_custom_gguf`, `compute_plan`, `start_engine`, `stop_engine`, `chat_send`, `chat_stop`, `chat_clear`, `run_benchmark`, `save_bench_json`, `copy_text`, `window_action`).

- [ ] **Step 1: Implement `TrayIconFactory.cs` and `TrayHost.cs`**
  - `TrayIconFactory.CreateArcIcon()`: draws crisp 32×32 dark `#111015` badge with the 4 angled ARC Raiders stripes (`#2FE6FF`, `#18D860`, `#FFD600`, `#FF2A2A`) using `System.Drawing` and converts via `GetHicon()` + `Icon.FromHandle` + `DestroyIcon`.
  - `TrayHost`: `NotifyIcon` with double-click opening `OverlayWindow` (`CTRL` tab), right-click `ContextMenuStrip` (`Open Control Panel`, `Open Chat`, separator, dynamic `Start <Model>` / `Stop Engine`, `Run Quick Benchmark`, `Open Models Folder`, separator, `Exit mnemonic`), and first-launch balloon tip.

- [ ] **Step 2: Implement `OverlayWindow.cs`**
  - Borderless floating `Form` (`FormBorderStyle.None`, `ShowInTaskbar = false`, `TopMost = false`, `StartPosition = Manual`, `BackColor = #111015`, subtle 1px border `#2B2935`).
  - Anchors bottom-right above Windows taskbar (`Screen.PrimaryScreen.WorkingArea`), supports compact `460 × 680` (`CTRL`/`BENCH`) and expanded `780 × 700` (`CHAT`) resizing while staying clamped inside `WorkingArea`, plus borderless drag via Win32 `ReleaseCapture` + `SendMessage(WM_NCLBUTTONDOWN, HTCAPTION)`.
  - **Idle RAM Anti-Goal enforcement:** `HideToTray()` hides the Form and starts a 5-second `System.Windows.Forms.Timer`. When it ticks and the Form is still hidden, calls `_webView.Dispose()` and removes it from `Controls`, dropping total idle RAM to `~15–25 MB`. `ShowPanel(string? initialTab = null)` stops the dispose timer, recreates & initializes `WebView2` (`CoreWebView2Environment` pointing `userDataFolder` to `%LOCALAPPDATA%\mnemonic\webview2`, mapping virtual host `https://mnemonic.local/` → `wwwroot/` via `SetVirtualHostNameToFolderMapping` so ES modules work cleanly!), and pushes full rehydrated state (`get_state`) on load!

- [ ] **Step 3: Implement `BridgeController.cs` and `Program.cs`**
  - `BridgeController` handles all UI→C# JSON commands asynchronously (Marshaling UI callbacks via `Control.BeginInvoke` safely when WebView2 is mounted; silently skipping UI pushes when disposed!).
  - `Program.cs`: `Application.SetHighDpiMode(HighDpiMode.PerMonitorV2)`, single-instance `Mutex("Global\\MnemonicDesktopApp_SingleInstance")` with `RegisterWindowMessageW("MNEMONIC_WAKE_OVERLAY")` broadcast to wake an already-running instance, resolves `engineDir` (checking `<appDir>\engine` first, then repo `third_party\llama.cpp\build-mnemo-*` for dev runs!), and cleanly disposes `EngineManager` on `ApplicationExit`.

- [ ] **Step 4: Build and run tests**
  - Run: `dotnet build app/Mnemonic.App.csproj -c Release; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; dotnet test app/Tests/Mnemonic.Tests.csproj`
  - Expected: build 0 errors, all unit tests PASS. Commit.

---

### Task 7: ARC Raiders WebView2 UI (`app/wwwroot/{index.html,styles.css,app.js}`)

**Files:**
- Create: `app/wwwroot/index.html`
- Create: `app/wwwroot/styles.css`
- Create: `app/wwwroot/app.js`

**Interfaces:**
- Consumes: `window.chrome.webview.postMessage` JSON protocol from `BridgeController.cs` (Task 6).

- [ ] **Step 1: Consult `modern-web-guidance` skill BEFORE authoring HTML/CSS/JS (Mandatory Skill Rule)**
  - Run `npx.cmd -y modern-web-guidance@latest search` for dark-mode range slider / tab navigation / custom scrollbars / HTML sanitization (`"accessible tabs panel"`, `"custom range slider"`, `"sanitize html markdown"`, `"dark mode styling"`), then `retrieve` any matching guides and record exact rules applied.

- [ ] **Step 2: Author `app/wwwroot/index.html` and `app/wwwroot/styles.css`**
  - Exact ARC Raiders industrial cassette-futurism styling:
    - Palette: `#111015` base, `#18171E` card, `#21202A` surface, `#2B2935` hairline borders, `#EAE5D9` warm cream primary ink, `#9A9589` secondary telemetry ink, 4-stripe SVG diagonal emblem (`#2FE6FF`, `#18D860`, `#FFD600`, `#FF2A2A`).
    - Custom draggable header bar (`//// MNEMONIC v5.4` + `[CTRL]` `[CHAT]` `[BENCH]` tabs + `_` minimize-to-tray & `×` hide buttons).
    - `CTRL` tab: System Telemetry grid (CPU + cores, RAM + `DDR4/DDR5 MHz`, `ZERO-LAG CPU 50%`, NVMe free space + folder button), 3 curated model cards + `+ Local GGUF` button + download/E5 progress bar + cancel/delete button, RAM Allocation Slider with segmented LED bar (`Dense+KV | Hot MoE | Windows Free`), `LOSSLESS` vs `BALANCED` radio pills, DDR-aware speed estimate + live `[moe-ssd LIVE]` telemetry line, primary `[ ▶ LAUNCH ENGINE ]` / `[ ■ STOP ENGINE ]` action bar + `API :11435` status pill.
    - `CHAT` tab: streaming message list (safe text/code/reasoning rendering — **zero raw `innerHTML`**), context length (`2048`/`4096`/`8192`) & collapsible system prompt, live `tok/s` & `Peak WS` footer, `Stop` / `Clear` / `Send` (`Enter` sends, `Shift+Enter` newline).
    - `BENCH` tab: 1-click standardized benchmark (`n=256`), live log progress, ARC telemetry readout cards (`Decode tok/s`, `Prompt tok/s`, `Peak RAM WS`, `UI Jitter p99/max & drops`), raw `[moe-ssd STATS]` block, `[ COPY MARKDOWN ]` & `[ SAVE JSON ]` buttons.

- [ ] **Step 3: Author `app/wwwroot/app.js`**
  - Vanilla ES module wiring `window.chrome.webview.addEventListener('message', ...)`, sending `get_state` on load, debouncing slider `compute_plan` calls, rendering safe DOM nodes for chat messages (splitting fenced code blocks ```` ``` ```` and inline `` `code` `` via `document.createElement` + `textContent` — zero XSS!), handling `download_progress`, `engine_status`, `chat_delta`, `bench_progress`, `bench_result`, and `Esc` key to hide to tray.

- [ ] **Step 4: Build and commit**
  - Run: `dotnet build app/Mnemonic.App.csproj -c Release`
  - Expected: clean build with `wwwroot/*` copied to output. Commit.

---

### Task 8: Portable Packaging (`package_portable.ps1`), Live E2E Verification, & `README.md` Showcase Revamp

**Files:**
- Create: `app/Scripts/package_portable.ps1`
- Modify: `README.md`

**Interfaces:**
- Produces: `dist/mnemonic-win64/` portable directory (`Mnemonic.exe`, `engine/{llama-server-noomp,llama-cli-noomp,llama-server-clang,llama-cli-clang,llama-quantize}.exe`, `engine/{msvcp140,vcruntime140,vcruntime140_1,libomp140.x86_64}.dll`, `wwwroot/`, `QUICKSTART.txt`) and revamped ~110-line `README.md`.

- [ ] **Step 1: Create `app/Scripts/package_portable.ps1`**
  - Runs `dotnet publish app\Mnemonic.App.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=false -o dist\mnemonic-win64` (clean fast launch, full WebView2 native loader DLL compatibility!).
  - Copies all 5 engine `.exe` binaries from `build-mnemo-noomp\bin\` and `build-mnemo-clang\bin\` into `dist\mnemonic-win64\engine\` under the exact names expected by `RunPlanCalculator` (`llama-server-noomp.exe`, `llama-cli-noomp.exe`, `llama-server-clang.exe`, `llama-cli-clang.exe`, `llama-quantize.exe`).
  - Copies `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `libomp140.x86_64.dll` from `C:\Windows\System32\` into `dist\mnemonic-win64\engine\`.
  - **Automated DLL Closure Gate:** runs `tools\llvm\bin\llvm-objdump.exe -p` on every `.exe` in `dist\mnemonic-win64\engine\`, checks every imported DLL against Windows OS system allowlist (`KERNEL32`, `ADVAPI32`, `WS2_32`, `PSAPI`, `USER32`, `SHELL32`, `api-ms-win-crt-*`), and **fails with exit code 1** if any non-OS DLL is missing from `dist\mnemonic-win64\engine\`!
  - Writes `dist\mnemonic-win64\QUICKSTART.txt` (Russian + English 5-line instructions for the friend's `Ryzen 5 5600 + 16 GB` PC).

- [ ] **Step 2: Run `package_portable.ps1` and execute live end-to-end verification**
  - Run: `powershell -ExecutionPolicy Bypass -File app\Scripts\package_portable.ps1`
  - Verify `dist\mnemonic-win64\Mnemonic.exe` end-to-end:
    1. Launch `dist\mnemonic-win64\Mnemonic.exe`, confirm single process starts cleanly in tray (`Idle WorkingSet` measured after 8s — confirm `~15–45 MB` with zero `msedgewebview2.exe` child processes!).
    2. Start `engine\llama-server-noomp.exe` against local `MiniCPM5 C2` (`--moe-ssd-mb 4600 --moe-ssd-stats --no-webui --port 11435 -t 4 -nr --prio -1 --poll 50`), send real streaming `/v1/chat/completions` request via PowerShell/C# test harness, verify `200 OK` SSE tokens + `[moe-ssd LIVE]` stderr line + clean process termination (`0` orphaned `llama-server` processes).
    3. Cleanly terminate test `Mnemonic.exe` and verify `0` orphaned processes remain.

- [ ] **Step 3: Revamp `README.md` into a crisp ~110-line product showcase**
  - Rewrite `README.md` per Spec Section 4:
    - Hero title, punchy subtitle, clean badges (`v5.4.1`, `80/80 SHA-256`, `Windows CPU + NVMe`, `Zero UI Lag`, `Desktop App`).
    - Compact 3-bullet "Why `mnemonic`" + lean architecture flow diagram.
    - Focused 3-Flagship table (`MiniCPM5-15B-A2.5B`, `LFM2.5-24B-A2B`, `Qwen4-35B-A3B`) + compact summary row pointing to `Qwen3-Next-80B` & GPU Hybrid in `REPORT.md`.
    - Honest **DDR4-3200 (Measured) vs. DDR5-5600/6000 (Projected)** callout block.
    - **Desktop App (`Mnemonic.exe`)** + **Zero-Config CLI (`mnemo.cmd`)** Quickstart.
    - Companion link to `TheRofli/mneme-kv`, compact Golden Rules summary, and clean pointer to `REPORT.md`.

- [ ] **Step 4: Final verification, `git status` audit, commit & push**
  - Run: `dotnet test app/Tests/Mnemonic.Tests.csproj; git status -s`
  - Verify: ALL tests pass, ZERO `.exe`/`.dll`/`.gguf`/`dist/`/`app/bin/`/`app/obj/` files are staged or untracked.
  - Commit `app/Scripts/package_portable.ps1` and `README.md`, then push `origin main` (after confirming everything is clean).
