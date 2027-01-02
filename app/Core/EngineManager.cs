using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Mnemonic.App.Core;

public sealed record EngineTelemetry(
    string State, // "stopped" | "loading" | "ready" | "error"
    int Port,
    string ModelId,
    string ModelName,
    double PeakWsGib,
    double CurrentWsGib,
    double LiveHitPfPct,
    double LiveWaitMs,
    double LiveSsdMibPerTok,
    string LastLogLine
);

public sealed record BenchmarkResult(
    string ModelName,
    string CpuName,
    string DdrLabel,
    int Threads,
    string Mode,
    double RamTargetGib,
    double PromptTps,
    double GenTps,
    double MsPerTok,
    double WallSec,
    double PeakWsGib,
    UiJitterStats Ui,
    IReadOnlyList<string> MoeLines,
    string MarkdownRow,
    string RawJson,
    // v9.0.3 Bench v2: median of `Runs` measured runs after a warm-up run, their range, the warm-up and time to first token
    int Runs = 1,
    double GenTpsMin = 0.0,
    double GenTpsMax = 0.0,
    double FirstRunGenTps = 0.0,
    double TtftMs = 0.0,
    int DepthTokens = 0,  // v9.5.2: the context the replies were written at (prompt + half of the reply), for the forecast beside them
    // v9.6: the measured replies in order, the load time, and what of the plan's own share the engine holds in shared GPU memory above
    // the weights it keeps in RAM on purpose
    IReadOnlyList<BenchRun>? Replies = null,
    double LoadSec = 0.0,
    double SpilledMib = 0.0
);

public sealed record BenchRun(double PromptTps, double GenTps, double PromptMs, int PromptN, int PredictedN, int DraftN,
    int DraftAccepted, double WallS);

public sealed class EngineManager : IDisposable
{
    private static readonly Regex ReLive = new(
        @"\[moe-ssd LIVE\]\s+toks=[\d.]+\s+hit_pf=([\d.]+)%\s+main_hit=[\d.]+%\s+wait=([\d.]+)ms\s+ssd=([\d.]+)MiB/t",
        RegexOptions.Compiled);

    private static readonly Regex ReTimings = new(
        @"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]",
        RegexOptions.Compiled);

    private readonly object _lock = new();
    private readonly SemaphoreSlim _lifecycleGate = new(1, 1);
    private readonly HttpClient _healthHttp = new() { Timeout = TimeSpan.FromSeconds(2) };
    // the GPU gate is answered between two engine batches, so it may wait for up to one batch of prompt processing
    private readonly HttpClient _gateHttp = new() { Timeout = TimeSpan.FromSeconds(120) };
    private Win32JobObject? _serverJob;
    private Process? _serverProc;
    private string? _serverBinary;
    // v9.3.2: what the last stopped engine held (pid, MiB pinned host memory and VRAM, the adapter's usage before the kill)
    private (int Pid, double SharedMib, double DedicatedMib, double AdapterShared, double AdapterDedicated, DateTime At)? _pendingRelease;

    /// <summary>CFG toggle (AppSettings.IdleBoost); read on every IdleBoost poll, so switching it applies immediately.</summary>
    public bool IdleBoostEnabled { get; set; } = true;

    /// <summary>CFG toggle (AppSettings.GpuIdleBoost); read on every poll of the GPU IdleBoost loop.</summary>
    public bool GpuIdleBoostEnabled { get; set; } = true;
    private CancellationTokenSource? _monitorCts;
    private string _lastStderrLine = "";
    // v9.3.3: the engine's first error line (its "E" lines, the generic "failed to load" ones aside) and its last lines,
    // kept to explain a failed launch and written to logs\engine-last.log
    private string _firstErrorLine = "";
    // v9.3.4: the model buffers the engine reported (load_tensors: "<buffer> model buffer size = N MiB")
    private double _hostModelMib, _deviceModelMib;
    private EngineRunPlan? _runningPlan; // v9.3.5: for the log of an engine that dies after it started
    public double LastHostModelMib { get { lock (_lock) return _hostModelMib; } }
    public double LastDeviceModelMib { get { lock (_lock) return _deviceModelMib; } }
    private static readonly Regex ReModelBuffer = new(@"load_tensors:\s+(\S+) model buffer size =\s*([\d.]+) MiB", RegexOptions.Compiled);
    private readonly Queue<string> _logTail = new();
    private const int LogTailLines = 600;
    private string? _lastMnemoKvDir;
    private EngineTelemetry _current = new("stopped", AppSettings.DefaultApiPort, "", "", 0, 0, 0, 0, 0, "Engine idle");

    public EngineTelemetry Current
    {
        get { lock (_lock) return _current; }
    }

    public event Action<EngineTelemetry>? TelemetryChanged;

    /// <summary>GPU memory of the engine right after the warm-up (GPU Assist generation / max only), null otherwise.</summary>
    public (double DedicatedMib, double SharedMib)? LastGpuMemory { get; private set; }

    /// <summary>OS process ID of the currently running llama-server instance, or null if stopped.</summary>
    public int? RunningPid
    {
        get
        {
            lock (_lock)
            {
                try { return _serverProc != null && !_serverProc.HasExited ? _serverProc.Id : null; }
                catch { return null; }
            }
        }
    }

    public static bool IsPortAvailable(int port)
    {
        try
        {
            using var l = new TcpListener(IPAddress.Loopback, port);
            l.Start();
            l.Stop();
            return true;
        }
        catch
        {
            return false;
        }
    }

    public static bool TryParseLiveLine(string line, out double hitPf, out double waitMs, out double ssdMib)
    {
        hitPf = waitMs = ssdMib = 0;
        if (string.IsNullOrEmpty(line)) return false;
        var m = ReLive.Match(line);
        if (!m.Success) return false;
        return double.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out hitPf)
            && double.TryParse(m.Groups[2].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out waitMs)
            && double.TryParse(m.Groups[3].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out ssdMib);
    }

    public static bool TryParseTimings(string text, out double promptTps, out double genTps)
    {
        promptTps = genTps = 0;
        if (string.IsNullOrEmpty(text)) return false;
        var matches = ReTimings.Matches(text);
        if (matches.Count == 0) return false;
        var m = matches[^1];
        return double.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out promptTps)
            && double.TryParse(m.Groups[2].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out genTps);
    }

    public async Task StartServerAsync(EngineRunPlan plan, string modelId, int port, CancellationToken ct)
    {
        await _lifecycleGate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            await StopServerOrderlyUnlockedAsync().ConfigureAwait(false);
            await WaitForEngineMemoryReleaseAsync(plan.BinaryServerPath, modelId, port, ct).ConfigureAwait(false);

            if (!File.Exists(plan.BinaryServerPath))
            {
                UpdateTelemetry(_current with { State = "error", LastLogLine = $"Engine binary not found: {plan.BinaryServerPath}" });
                throw new FileNotFoundException($"Engine binary not found: {plan.BinaryServerPath}", plan.BinaryServerPath);
            }
            if (!IsPortAvailable(port))
            {
                UpdateTelemetry(_current with { State = "error", Port = port, LastLogLine = $"Port 127.0.0.1:{port} is already in use." });
                throw new IOException($"Port 127.0.0.1:{port} is already in use. Pick another port in settings.");
            }

            lock (_lock)
            {
                _lastStderrLine = "";
                _firstErrorLine = "";
                _logTail.Clear();
                _hostModelMib = 0;
                _deviceModelMib = 0;
                _runningPlan = plan;
                if (plan.EnvVars.TryGetValue("LLAMA_MNEMO_KV_DIR", out var kvDir) && !string.IsNullOrWhiteSpace(kvDir))
                {
                    _lastMnemoKvDir = kvDir;
                }
            }
            CleanupStaleKvSlabs(_lastMnemoKvDir);
            UpdateTelemetry(new EngineTelemetry("loading", port, modelId, plan.Info.Name, 0, 0, 0, 0, 0, $"Launching {Path.GetFileName(plan.BinaryServerPath)}..."));

            var job = new Win32JobObject();
            // v9.3.4: -lv 4 makes the engine name its model buffers (VRAM / host), which the VRAM guard reads
            var psi = CreateCleanProcessStartInfo(plan.BinaryServerPath, plan.BuildServerArgs("127.0.0.1", port).Concat(new[] { "-lv", "4" }).ToList(), plan.EnvVars, plan.Info.Path);
            var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start llama-server process.");
            ApplyZeroLagProcessPolicy(proc, plan);
            job.AssignProcess(proc);

            var monCts = new CancellationTokenSource();
            lock (_lock)
            {
                _serverJob = job;
                _serverProc = proc;
                _serverBinary = plan.BinaryServerPath;
                _monitorCts = monCts;
            }

            proc.OutputDataReceived += (_, e) =>
            {
                if (!string.IsNullOrWhiteSpace(e.Data)) HandleServerLogLine(e.Data, isStderr: false);
            };
            proc.ErrorDataReceived += (_, e) =>
            {
                if (!string.IsNullOrWhiteSpace(e.Data)) HandleServerLogLine(e.Data, isStderr: true);
            };
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();

            var deadline = DateTime.UtcNow.AddSeconds(180);
            bool ready = false;
            while (DateTime.UtcNow < deadline && !ct.IsCancellationRequested)
            {
                if (proc.HasExited)
                {
                    // Flush async stderr callbacks so we report the real failure line
                    try { proc.WaitForExit(1000); } catch { }
                    string detail;
                    lock (_lock)
                    {
                        detail = !string.IsNullOrWhiteSpace(_firstErrorLine) ? _firstErrorLine
                            : string.IsNullOrWhiteSpace(_lastStderrLine) ? _current.LastLogLine : _lastStderrLine;
                    }
                    string? logPath = SaveEngineLog(plan, proc.ExitCode);
                    string errMsg = $"Engine exited prematurely (code {proc.ExitCode}): {detail}" + (logPath != null ? $" (log: {logPath})" : "");
                    StopServerUnlocked();
                    UpdateTelemetry(Current with { State = "error", LastLogLine = errMsg });
                    throw new InvalidOperationException(errMsg);
                }
                SampleMemory(proc);
                try
                {
                    using var resp = await _healthHttp.GetAsync($"http://127.0.0.1:{port}/health", ct).ConfigureAwait(false);
                    if (resp.StatusCode == HttpStatusCode.OK)
                    {
                        ready = true;
                        break;
                    }
                }
                catch { }
                await Task.Delay(250, ct).ConfigureAwait(false);
            }

            if (!ready)
            {
                StopServerUnlocked();
                string msg = ct.IsCancellationRequested ? "Engine startup cancelled." : "Engine timed out waiting for /health.";
                UpdateTelemetry(Current with { State = "error", LastLogLine = msg });
                throw new TimeoutException(msg);
            }

            SampleMemory(proc);
            if (plan.GpuMode != "off")
            {
                // Vulkan compiles its large-batch pipelines on first use: the first prompt after a launch ran 2.4-2.8x slower
                // (RTX 4070 SUPER: 74 vs 206 tok/s streaming, 170 vs 481 tok/s dense). One short prompt here moves that into loading.
                UpdateTelemetry(Current with { LastLogLine = "Warming up GPU kernels..." });
                await WarmUpGpuAsync(port, plan, ct).ConfigureAwait(false);
            }
            LastGpuMemory = null;
            if (plan.Gpu is { ResidentLayers: true })
            {
                // weights and compute buffers are allocated by now: see whether Windows put part of them in shared memory
                await Task.Delay(400, ct).ConfigureAwait(false);
                LastGpuMemory = GpuMemoryProbe.ReadProcess(proc.Id);
            }
            UpdateTelemetry(Current with { State = "ready", LastLogLine = $"READY on http://127.0.0.1:{port}" });

            _ = Task.Run(() => MonitorLoopAsync(proc, monCts.Token));
            // lift the zero-lag mask + EcoQoS while nobody is using the PC (see IdleBoost)
            _ = Task.Run(() => IdleBoost.RunAsync(proc, plan, () => IdleBoostEnabled, null, monCts.Token));
            // v9.8.1: a model with a lookup table on the SSD reads it from RAM after a few seconds (see TableWarmup)
            _ = Task.Run(() => TableWarmup.RunAsync(plan.Info, monCts.Token));
            // GPU Assist: give the GPU back to games / other apps while the user works there (see GpuIdleBoost)
            if (plan.GpuIdleBoostApplies)
            {
                _ = Task.Run(() => GpuIdleBoost.RunAsync(proc, port, () => GpuIdleBoostEnabled, null, _gateHttp, monCts.Token));
            }
        }
        finally
        {
            _lifecycleGate.Release();
        }
    }

    private async Task WarmUpGpuAsync(int port, EngineRunPlan plan, CancellationToken ct)
    {
        try
        {
            // Keep startup warm-up short so SSD-streaming launches do not spend 30-50 s streaming a cold 576-2112 token
            // dummy prompt from NVMe just to compile Vulkan pipelines (48 tokens on SSD / 128 in RAM compiles kernels in ~1-3 s).
            int warmTokens = plan.PoolMb > 0 ? 48 : Math.Min(128, plan.Gpu?.Ubatch ?? 128);
            string prompt = string.Join(" ", Enumerable.Repeat("warm up gpu kernels now", Math.Max(6, warmTokens / 5)));
            string body = JsonSerializer.Serialize(new { prompt, n_predict = 1, temperature = 0, cache_prompt = false });
            using var content = new StringContent(body, Encoding.UTF8, "application/json");
            var sw = Stopwatch.StartNew();
            using var resp = await _gateHttp.PostAsync($"http://127.0.0.1:{port}/completion", content, ct).ConfigureAwait(false);
            // nothing streams from the SSD: the seconds went into compiling (see DriverShaderCache)
            if (resp.IsSuccessStatusCode && plan.PoolMb <= 0) DriverShaderCache.NoteWarmUp(plan.Info.Path, sw.Elapsed.TotalSeconds);
        }
        catch
        {
            // a failed warm-up only means the first real prompt compiles the kernels itself
        }
    }

    public async Task StopServerAsync()
    {
        await _lifecycleGate.WaitAsync().ConfigureAwait(false);
        try
        {
            await StopServerOrderlyUnlockedAsync().ConfigureAwait(false);
        }
        finally
        {
            _lifecycleGate.Release();
        }
    }

    /// <summary>
    /// v9.3.2: a new engine starts only once Windows has freed what the previous one held. Its experts sit in host memory
    /// pinned for the GPU (Qwen4 ~14 GB) next to its VRAM, and Windows frees both some time after the process is gone. A
    /// launch during that (a new VRAM ceiling, another context or model, a relaunch after a spill, an update) held two
    /// engines' pinned memory at once: 28 GB, and the whole desktop froze for minutes (19.12, Qwen4 OVERLOAD + MTP).
    /// Waits until the adapter's shared and dedicated usage drop back by what the engine held, and until no other
    /// mnemonic engine (same folder) runs; at most 90 s.
    /// </summary>
    private async Task WaitForEngineMemoryReleaseAsync(string enginePath, string modelId, int port, CancellationToken ct)
    {
        (int Pid, double SharedMib, double DedicatedMib, double AdapterShared, double AdapterDedicated, DateTime At)? pend;
        lock (_lock) pend = _pendingRelease;
        string? engineDir = Path.GetDirectoryName(Path.GetFullPath(enginePath));
        var sw = Stopwatch.StartNew();
        bool told = false;
        while (sw.Elapsed < TimeSpan.FromSeconds(90) && !ct.IsCancellationRequested)
        {
            bool othersAlive = OtherEnginesAlive(engineDir);
            bool released = true;
            if (pend is { } p)
            {
                var own = GpuMemoryProbe.ReadProcess(p.Pid);
                bool procGone = own is null || own.Value.SharedMib + own.Value.DedicatedMib < 64;
                double? shr = GpuMemoryProbe.ReadAdapterSharedUsedMib();
                double? ded = GpuMemoryProbe.ReadAdapterDedicatedUsedMib();
                bool shrDown = shr is null || p.AdapterShared < 0 || shr.Value <= p.AdapterShared - p.SharedMib * 0.85 + 256;
                bool dedDown = ded is null || p.AdapterDedicated < 0 || ded.Value <= p.AdapterDedicated - p.DedicatedMib * 0.85 + 256;
                released = procGone && shrDown && dedDown;
            }
            if (released && !othersAlive) break;
            if (!told && sw.ElapsedMilliseconds > 400)
            {
                told = true;
                UpdateTelemetry(new EngineTelemetry("loading", port, modelId, Current.ModelName, 0, 0, 0, 0, 0,
                    "Waiting for Windows to free the previous engine's memory..."));
            }
            await Task.Delay(250, ct).ConfigureAwait(false);
        }
        lock (_lock) _pendingRelease = null;
    }

    /// <summary>v9.3.2: what Windows has to free once this engine is gone (see WaitForEngineMemoryReleaseAsync).</summary>
    private void RecordPendingRelease(Process proc)
    {
        try
        {
            lock (_lock) if (_pendingRelease is { } p && p.Pid == proc.Id) return;
            var mem = GpuMemoryProbe.ReadProcess(proc.Id);
            if (mem is { } m && m.SharedMib + m.DedicatedMib > 512)
            {
                var rec = (proc.Id, m.SharedMib, m.DedicatedMib, GpuMemoryProbe.ReadAdapterSharedUsedMib() ?? -1,
                    GpuMemoryProbe.ReadAdapterDedicatedUsedMib() ?? -1, DateTime.UtcNow);
                lock (_lock) _pendingRelease = rec;
            }
        }
        catch { }
    }

    /// <summary>
    /// v9.3.2: asks the engine to exit in order (POST /mnemo/exit, engine 1.0.1): it frees its model, context, VRAM and the
    /// host memory pinned for the GPU itself, and the process ends. Killing it instead left Windows to tear down ~14 GB of
    /// pinned memory at once, which stalled the whole PC for 14.5 s (Qwen4, OVERLOAD), and for ~2 min when a new engine was
    /// loading at the same time; the orderly exit took 2 s and nothing on the desktop waited. Falls back to the kill after
    /// <paramref name="waitSec"/> s, or at once for an engine without the endpoint.
    /// </summary>
    private async Task StopEngineProcessAsync(Process proc, string? binaryPath, int port, double waitSec = 20.0)
    {
        try
        {
            if (proc.HasExited) return;
            RecordPendingRelease(proc);
            // the route's name is too short to show in the binary (clang builds it in registers), so the app asks: an
            // engine without it (before 1.0.1) answers 404 at once and is killed as before
            bool exiting = false;
            if (port > 0)
            {
                try
                {
                    using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(3));
                    using var body = new StringContent("{}", Encoding.UTF8, "application/json");
                    using var resp = await _gateHttp.PostAsync($"http://127.0.0.1:{port}/mnemo/exit", body, cts.Token).ConfigureAwait(false);
                    exiting = resp.IsSuccessStatusCode;
                }
                catch { }
            }
            if (exiting)
            {
                var sw = Stopwatch.StartNew();
                while (!proc.HasExited && sw.Elapsed.TotalSeconds < waitSec) await Task.Delay(100).ConfigureAwait(false);
            }
            if (!proc.HasExited)
            {
                proc.Kill(entireProcessTree: true);
                proc.WaitForExit(5000);
            }
        }
        catch { }
    }

    private async Task StopServerOrderlyUnlockedAsync(double waitSec = 20.0)
    {
        Process? proc;
        string? bin;
        CancellationTokenSource? cts;
        lock (_lock)
        {
            proc = _serverProc;
            bin = _serverBinary;
            cts = _monitorCts;
        }
        if (proc != null && !proc.HasExited)
        {
            // the monitors (GPU IdleBoost, IdleBoost) stop first, so nothing talks to the engine while it exits
            try { cts?.Cancel(); } catch { }
            UpdateTelemetry(Current with { LastLogLine = "Stopping the engine..." });
            await StopEngineProcessAsync(proc, bin, Current.Port, waitSec).ConfigureAwait(false);
        }
        StopServerUnlocked();
    }

    /// <summary>Another mnemonic engine (a llama-server from the same folder) still runs or is still being torn down.</summary>
    private bool OtherEnginesAlive(string? engineDir)
    {
        if (string.IsNullOrEmpty(engineDir)) return false;
        int own;
        lock (_lock) own = _serverProc is { } sp && !sp.HasExited ? sp.Id : -1;
        foreach (var p in Process.GetProcesses())
        {
            try
            {
                if (p.Id == own || !p.ProcessName.StartsWith("llama-server", StringComparison.OrdinalIgnoreCase)) continue;
                string? dir = Path.GetDirectoryName(p.MainModule?.FileName ?? "");
                if (dir != null && string.Equals(Path.GetFullPath(dir), engineDir, StringComparison.OrdinalIgnoreCase)) return true;
            }
            catch { }
            finally { p.Dispose(); }
        }
        return false;
    }

    private void StopServerUnlocked()
    {
        Process? proc;
        Win32JobObject? job;
        CancellationTokenSource? cts;
        lock (_lock)
        {
            proc = _serverProc;
            job = _serverJob;
            cts = _monitorCts;
            _serverProc = null;
            _serverJob = null;
            _monitorCts = null;
        }

        try { cts?.Cancel(); } catch { }
        try { cts?.Dispose(); } catch { }
        try
        {
            if (proc != null && !proc.HasExited)
            {
                RecordPendingRelease(proc);
                proc.Kill(entireProcessTree: true);
                proc.WaitForExit(5000);
            }
        }
        catch { }
        try { proc?.Dispose(); } catch { }
        try { job?.Dispose(); } catch { }
        CleanupStaleKvSlabs(_lastMnemoKvDir);

        UpdateTelemetry(new EngineTelemetry("stopped", Current.Port, Current.ModelId, Current.ModelName, 0, 0, 0, 0, 0, "Engine stopped"));
    }

    // engine log lines that show where the model landed: the Vulkan device it picked, offloaded layers, buffer sizes
    private static readonly Regex ReDeviceLog = new(
        @"ggml_vulkan:|load_tensors:.*(offload|buffer size)|Vulkan\d+.*buffer size|KV buffer size|compute buffer size|mnemo-kv|GGML_VK",
        RegexOptions.Compiled);

    private static int FindFreePort()
    {
        var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int p = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return p;
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetSystemTimes(out long idle, out long kernel, out long user);

    /// <summary>Share of all logical CPUs busy over the next `ms` milliseconds (kernel time includes idle).</summary>
    public static double CpuBusyPct(int ms)
    {
        try
        {
            if (!GetSystemTimes(out long i0, out long k0, out long u0)) return 0.0;
            Thread.Sleep(ms);
            if (!GetSystemTimes(out long i1, out long k1, out long u1)) return 0.0;
            double total = (k1 - k0) + (u1 - u0);
            return total <= 0 ? 0.0 : Math.Round(100.0 * (total - (i1 - i0)) / total, 1);
        }
        catch { return 0.0; }
    }

    private static double JsonNum(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : 0.0;

    public async Task<BenchmarkResult> RunBenchmarkAsync(
        EngineRunPlan plan,
        int nGen,
        string prompt,
        Action<string>? onProgress,
        CancellationToken ct,
        bool applyProcessPolicy = true,
        int runs = 3,
        IReadOnlyList<string>? runPrompts = null)
    {
        // v8.1.2: the benchmark runs the chat engine itself (llama-server with the plan's own arguments), not llama-cli.
        // The package ships CPU builds of llama-cli only, so a GPU Assist plan fell back to the CPU binary, its -ngl 99 was
        // ignored, and a laptop reported 5.6 tok/s for a 3B model that its chat runs on the GPU.
        if (!File.Exists(plan.BinaryServerPath))
        {
            throw new FileNotFoundException($"Benchmark binary not found: {plan.BinaryServerPath}", plan.BinaryServerPath);
        }

        // Stop live server first so benchmark measures pure RAM & CPU without sharing memory!
        if (Current.State is "ready" or "loading")
        {
            onProgress?.Invoke("Stopping active server for clean RAM benchmark...");
            await StopServerAsync().ConfigureAwait(false);
        }

        await WaitForEngineMemoryReleaseAsync(plan.BinaryServerPath, Current.ModelId, Current.Port, ct).ConfigureAwait(false);
        var (availGib, memLoadPct) = HardwareProbe.ReadMemoryNow();
        // v9.0.3 Bench v2: is the PC idle? Other programs on the CPU make every number lower than the planner's
        double cpuBusyPct = CpuBusyPct(1000);
        if (cpuBusyPct > 25.0)
        {
            onProgress?.Invoke(string.Create(CultureInfo.InvariantCulture,
                $"Warning: the CPU is {cpuBusyPct:F0}% busy before the benchmark: close other programs for a clean result."));
        }
        int port = FindFreePort();
        var serverArgs = plan.BuildServerArgs("127.0.0.1", port);
        onProgress?.Invoke(string.Create(CultureInfo.InvariantCulture,
            $"Loading {plan.Info.Name} in {Path.GetFileName(plan.BinaryServerPath)} (-t {plan.Threads}, {plan.Mode}, GPU {plan.GpuMode}, {availGib:F1} GiB RAM free)..."));

        using var job = new Win32JobObject();
        using var jitter = new UiJitterMonitor();
        var psi = CreateCleanProcessStartInfo(plan.BinaryServerPath, serverArgs, plan.EnvVars, plan.Info.Path);

        var moeHead = new List<string>();
        var moeTail = new Queue<string>();
        var deviceLines = new List<string>();
        var tail = new Queue<string>();
        long peakWsBytes = 0;
        var swLoad = Stopwatch.StartNew();

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to start the benchmark engine.");
        if (applyProcessPolicy) ApplyZeroLagProcessPolicy(proc, plan);
        job.AssignProcess(proc);

        void OnLine(string? line)
        {
            if (string.IsNullOrWhiteSpace(line)) return;
            string t = line.Trim();
            lock (tail)
            {
                tail.Enqueue(t);
                while (tail.Count > 6) tail.Dequeue();
            }
            if (t.Contains("[moe-ssd", StringComparison.Ordinal))
            {
                lock (moeTail)
                {
                    if (moeHead.Count < 20) moeHead.Add(t);
                    else
                    {
                        moeTail.Enqueue(t);
                        while (moeTail.Count > 40) moeTail.Dequeue();
                    }
                }
                onProgress?.Invoke(t);
            }
            else if (ReDeviceLog.IsMatch(t))
            {
                lock (deviceLines) { if (deviceLines.Count < 80) deviceLines.Add(t); }
            }
            else if (t.Contains("error", StringComparison.OrdinalIgnoreCase) || t.Contains("fatal", StringComparison.OrdinalIgnoreCase))
            {
                onProgress?.Invoke(t);
            }
        }
        proc.OutputDataReceived += (_, e) => OnLine(e.Data);
        proc.ErrorDataReceived += (_, e) => OnLine(e.Data);
        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();

        void SamplePeak()
        {
            try
            {
                var (ws, peakWs, _) = Win32JobObject.GetProcessMemoryBytes(proc.Id);
                long p = Math.Max(ws, peakWs);
                if (p > peakWsBytes) peakWsBytes = p;
            }
            catch { }
        }
        string Tail()
        {
            lock (tail) return tail.Count == 0 ? "no engine output" : string.Join(" | ", tail.TakeLast(4));
        }

        try
        {
            // a laptop SSD may need minutes to map a 15-20 GB model; the engine answers /health once it is loaded
            var deadline = DateTime.UtcNow.AddMinutes(10);
            bool ready = false;
            while (!ready)
            {
                ct.ThrowIfCancellationRequested();
                if (proc.HasExited)
                {
                    proc.WaitForExit();
                    throw new InvalidOperationException($"Benchmark engine exited with code {proc.ExitCode} while loading: {Tail()}");
                }
                if (DateTime.UtcNow > deadline)
                {
                    throw new TimeoutException($"Benchmark engine did not load within 10 minutes: {Tail()}");
                }
                SamplePeak();
                try
                {
                    using var resp = await _healthHttp.GetAsync($"http://127.0.0.1:{port}/health", ct).ConfigureAwait(false);
                    ready = resp.StatusCode == HttpStatusCode.OK;
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested) { throw; }
                catch { }
                if (!ready) await Task.Delay(250, ct).ConfigureAwait(false);
            }
            double loadSec = Math.Round(swLoad.Elapsed.TotalSeconds, 1);

            if (plan.GpuMode != "off")
            {
                onProgress?.Invoke("Warming up GPU kernels...");
                await WarmUpGpuAsync(port, plan, ct).ConfigureAwait(false);
            }
            // v9.8.1: as in use, where the table is in RAM soon after the start; with it cold, the first plan tried would look the slowest
            if (await TableWarmup.RunAsync(plan.Info, ct).ConfigureAwait(false) is { Bytes: > 0 } table)
                onProgress?.Invoke(string.Create(CultureInfo.InvariantCulture, $"Lookup table: {table.Bytes / 1073741824.0:F1} GiB read into RAM in {table.Sec:F0} s"));
            // where Windows put the GPU allocations: shared MiB well above the plan's host weights means VRAM overflowed into RAM
            (double DedicatedMib, double SharedMib)? gpuMem = plan.GpuMode != "off" ? GpuMemoryProbe.ReadProcess(proc.Id) : null;

            onProgress?.Invoke($"Generating {nGen} tokens...");
            jitter.Start();
            await Task.Delay(120, ct).ConfigureAwait(false);
            var sw = Stopwatch.StartNew();
            // v9.3.3: each run asks something else (runPrompts, in turn). With one prompt every run generated the same answer and
            // the n-gram drafts of the later runs copied it: a laptop went from 62% of drafts accepted in the warm-up to 92% in
            // the third run, 5.4 -> 8.4 tok/s, where a chat gets the first figure
            string BodyFor(int ri) => JsonSerializer.Serialize(new Dictionary<string, object>
            {
                ["messages"] = new[] { new { role = "user", content = runPrompts is { Count: > 0 } ? runPrompts[ri % runPrompts.Count] : prompt } },
                ["max_tokens"] = nGen,
                ["temperature"] = 0,
                ["seed"] = 42,
                ["cache_prompt"] = false,
                ["stream"] = false,
            });
            using var genHttp = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
            // v9.0.3 Bench v2: one warm-up run (the expert cache, the SSD pool and the MTP draft settle on the prompt), then
            // `runs` measured runs of the same request; the result is their median, with their range and the warm-up kept
            var runList = new List<BenchRun>();
            int total = runs > 1 ? runs + 1 : 1;
            for (int ri = 0; ri < total; ri++)
            {
                if (total > 1)
                {
                    onProgress?.Invoke(ri == 0 ? $"Run 1 of {total} (warm-up)..." : $"Run {ri + 1} of {total}...");
                }
                string body = BodyFor(ri);
                var swRun = Stopwatch.StartNew();
                var genTask = Task.Run(async () =>
                {
                    using var content = new StringContent(body, Encoding.UTF8, "application/json");
                    using var resp = await genHttp.PostAsync($"http://127.0.0.1:{port}/v1/chat/completions", content, ct).ConfigureAwait(false);
                    string text = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                    if (!resp.IsSuccessStatusCode)
                    {
                        throw new InvalidOperationException($"Benchmark request failed: HTTP {(int)resp.StatusCode} {text[..Math.Min(text.Length, 300)]}");
                    }
                    return text;
                }, ct);
                while (!genTask.IsCompleted)
                {
                    if (proc.HasExited)
                    {
                        throw new InvalidOperationException($"Benchmark engine exited with code {proc.ExitCode} during generation: {Tail()}");
                    }
                    SamplePeak();
                    await Task.WhenAny(genTask, Task.Delay(100, ct)).ConfigureAwait(false);
                }
                string respText = await genTask.ConfigureAwait(false);
                swRun.Stop();
                using var doc = JsonDocument.Parse(respText);
                if (!doc.RootElement.TryGetProperty("timings", out var tm))
                {
                    throw new InvalidOperationException("Benchmark response has no timings.");
                }
                var run = new BenchRun(
                    PromptTps: Math.Round(JsonNum(tm, "prompt_per_second"), 2),
                    GenTps: Math.Round(JsonNum(tm, "predicted_per_second"), 2),
                    PromptMs: Math.Round(JsonNum(tm, "prompt_ms"), 0),
                    PromptN: (int)JsonNum(tm, "prompt_n"),
                    PredictedN: (int)JsonNum(tm, "predicted_n"),
                    DraftN: (int)JsonNum(tm, "draft_n"),
                    DraftAccepted: (int)JsonNum(tm, "draft_n_accepted"),
                    WallS: Math.Round(swRun.Elapsed.TotalSeconds, 2));
                if (run.GenTps <= 0 || run.PredictedN <= 0)
                {
                    throw new InvalidOperationException($"Benchmark generated no tokens: {Tail()}");
                }
                runList.Add(run);
                if (total > 1)
                {
                    onProgress?.Invoke(string.Create(CultureInfo.InvariantCulture,
                        $"  run {ri + 1}: {run.GenTps:F1} tok/s, prompt {run.PromptTps:F0} tok/s"));
                }
            }
            sw.Stop();
            var uiStats = jitter.Stop();
            SamplePeak();

            var measured = runList.Count > 1 ? runList.Skip(1).ToList() : runList;
            static double Median(IEnumerable<double> xs)
            {
                var a = xs.OrderBy(x => x).ToArray();
                return a.Length == 0 ? 0.0 : a.Length % 2 == 1 ? a[a.Length / 2] : (a[a.Length / 2 - 1] + a[a.Length / 2]) / 2.0;
            }
            double genTps = Math.Round(Median(measured.Select(x => x.GenTps)), 2);
            double promptTps = Math.Round(Median(measured.Select(x => x.PromptTps)), 2);
            double ttftMs = Math.Round(Median(measured.Select(x => x.PromptMs)), 0);
            double genMin = measured.Min(x => x.GenTps), genMax = measured.Max(x => x.GenTps);
            var last = measured[^1];
            int promptN = last.PromptN, predictedN = last.PredictedN, draftN = last.DraftN, draftAccepted = last.DraftAccepted;

            double peakWsGib = Math.Round(peakWsBytes / (1024.0 * 1024.0 * 1024.0), 2);
            double wallSec = Math.Round(sw.Elapsed.TotalSeconds, 2);
            double msPerTok = Math.Round(1000.0 / genTps, 2);
            string ddrLabel = plan.Host.DdrSpeedMhz > 0 ? $"{plan.Host.DdrGeneration}-{plan.Host.DdrSpeedMhz}" : plan.Host.DdrGeneration;

            string mdRow = string.Create(
                CultureInfo.InvariantCulture,
                $"| `{plan.Info.Name}` | `{plan.Host.CpuName}` ({ddrLabel}, `-t {plan.Threads}`) | `{plan.Mode}` | `{peakWsGib:F2} GiB` | **`{genTps:F2} tok/s`** | `max {uiStats.MaxMs:F1} ms ({uiStats.Over16Ms} drops)` |");

            List<string> moeLines;
            lock (moeTail) moeLines = moeHead.Concat(moeTail).ToList();
            List<string> devLines;
            lock (deviceLines) devLines = deviceLines.ToList();

            var payload = new
            {
                timestamp_utc = DateTime.UtcNow.ToString("O"),
                app_version = AppSettings.AppVersion,
                host = plan.Host,
                avail_ram_gib_at_bench = availGib,
                cpu_busy_pct_before = cpuBusyPct,
                mem_load_pct_at_bench = memLoadPct,
                model = plan.Info.Name,
                arch = plan.Info.Arch,
                mode = plan.Mode,
                threads = plan.Threads,
                process_policy = applyProcessPolicy ? "belownormal+affinity (ecoqos off)" : "normal",
                engine = Path.GetFileName(plan.BinaryServerPath),
                server_args = plan.BuildServerArgs("127.0.0.1", 0),
                env = plan.EnvVars,
                gpu = plan.GpuMode == "off" ? null : new
                {
                    mode = plan.GpuMode,
                    device = plan.Gpu?.DeviceName,
                    vulkan_index = plan.Gpu?.DeviceIndex,
                    total_mib = plan.Gpu?.TotalMib,
                    preset = plan.Gpu?.Preset,
                    est_vram_mib = plan.Gpu?.EstVramMib,
                    used_dedicated_mib = gpuMem?.DedicatedMib,
                    used_shared_mib = gpuMem?.SharedMib,
                },
                device_log = devLines,
                ram_target_gib = plan.RamTargetGib,
                pool_mb = plan.PoolMb,
                cache_pct = plan.CachePct,
                n_gen = nGen,
                load_s = loadSec,
                rc = 0,
                wall_s = wallSec,
                prompt_n = promptN,
                prompt_tok_s = promptTps,
                predicted_n = predictedN,
                gen_tok_s = genTps,
                gen_tok_s_min = genMin,
                gen_tok_s_max = genMax,
                ttft_ms = ttftMs,
                runs_measured = measured.Count,
                warmup_run = runList.Count > 1 ? runList[0] : null,
                runs = runList,
                draft_n = draftN,
                draft_accepted = draftAccepted,
                ms_per_tok = msPerTok,
                peak_ws_gib = peakWsGib,
                ui_jitter = uiStats,
                moe_lines = moeLines,
                markdown_row = mdRow,
            };
            string rawJson = JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = true });

            return new BenchmarkResult(
                ModelName: plan.Info.Name,
                CpuName: plan.Host.CpuName,
                DdrLabel: ddrLabel,
                Threads: plan.Threads,
                Mode: plan.Mode,
                RamTargetGib: plan.RamTargetGib,
                PromptTps: promptTps,
                GenTps: genTps,
                MsPerTok: msPerTok,
                WallSec: wallSec,
                PeakWsGib: peakWsGib,
                Ui: uiStats,
                MoeLines: moeLines,
                MarkdownRow: mdRow,
                RawJson: rawJson,
                Runs: measured.Count,
                GenTpsMin: genMin,
                GenTpsMax: genMax,
                FirstRunGenTps: runList[0].GenTps,
                TtftMs: ttftMs,
                DepthTokens: (int)Median(measured.Select(x => x.PromptN + x.PredictedN / 2.0)),
                Replies: measured,
                LoadSec: loadSec,
                SpilledMib: gpuMem is { } gm && plan.Gpu is { } pg ? Math.Max(0.0, Math.Round(gm.SharedMib - pg.HostWeightsMib)) : 0.0
            );
        }
        finally
        {
            await StopEngineProcessAsync(proc, plan.BinaryServerPath, port).ConfigureAwait(false);
            if (plan.EnvVars.TryGetValue("LLAMA_MNEMO_KV_DIR", out var kvDir)) CleanupStaleKvSlabs(kvDir);
        }
    }

    /// <summary>A model buffer in host memory (CPU, Vulkan_Host, Vulkan0_Sysmem), not in VRAM.</summary>
    public static bool IsHostBuffer(string name) =>
        name.StartsWith("CPU", StringComparison.OrdinalIgnoreCase) || name.EndsWith("_Host", StringComparison.OrdinalIgnoreCase)
        || name.EndsWith("_Sysmem", StringComparison.OrdinalIgnoreCase);

    /// <summary>The engine's error line: a line of level E that says what went wrong (not only that loading failed).</summary>
    public static bool IsCauseLine(string line)
    {
        string t = line.Trim();
        var m = System.Text.RegularExpressions.Regex.Match(t, @"^\d+\.\d+\.\d+\.\d+ E (.*)$");
        string body = m.Success ? m.Groups[1].Value : t;
        if (!m.Success && !body.Contains("error", StringComparison.OrdinalIgnoreCase)) return false;
        return !(body.Contains("exiting due to model loading error", StringComparison.Ordinal)
            || body.Contains("failed to load model", StringComparison.Ordinal)
            || body.StartsWith("llama_model_load_from_file_impl", StringComparison.Ordinal));
    }

    private string? SaveEngineLog(EngineRunPlan plan, int exitCode)
    {
        try
        {
            string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "mnemonic", "logs");
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "engine-last.log");
            string[] tail;
            lock (_lock) tail = _logTail.ToArray();
            var sb = new StringBuilder();
            sb.AppendLine($"{DateTime.Now:yyyy-MM-dd HH:mm:ss} {AppSettings.AppVersion} exit code {exitCode}");
            sb.AppendLine(plan.BinaryServerPath + " " + string.Join(' ', plan.BuildServerArgs("127.0.0.1", 0)));
            foreach (var kv in plan.EnvVars) sb.AppendLine($"{kv.Key}={kv.Value}");
            sb.AppendLine();
            foreach (string l in tail) sb.AppendLine(l);
            File.WriteAllText(path, sb.ToString());
            return path;
        }
        catch { return null; }
    }

    private void HandleServerLogLine(string line, bool isStderr)
    {
        lock (_lock)
        {
            _logTail.Enqueue(line);
            while (_logTail.Count > LogTailLines) _logTail.Dequeue();
            if (string.IsNullOrEmpty(_firstErrorLine) && IsCauseLine(line)) _firstErrorLine = line.Trim();
            var mb = ReModelBuffer.Match(line);
            if (mb.Success && double.TryParse(mb.Groups[2].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double mib))
            {
                if (IsHostBuffer(mb.Groups[1].Value)) _hostModelMib += mib; else _deviceModelMib += mib;
            }
        }
        if (isStderr)
        {
            lock (_lock) _lastStderrLine = line.Trim();
        }
        if (TryParseLiveLine(line, out double hitPf, out double waitMs, out double ssdMib))
        {
            UpdateTelemetry(Current with
            {
                LiveHitPfPct = hitPf,
                LiveWaitMs = waitMs,
                LiveSsdMibPerTok = ssdMib,
                LastLogLine = line.Trim(),
            });
            return;
        }
        if (line.Contains("[moe-ssd", StringComparison.Ordinal) || line.Contains("error", StringComparison.OrdinalIgnoreCase))
        {
            UpdateTelemetry(Current with { LastLogLine = line.Trim() });
        }
    }

    private async Task MonitorLoopAsync(Process proc, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested)
            {
                if (proc.HasExited)
                {
                    // v9.3.5: the cause and the log, as for a failed launch
                    try { proc.WaitForExit(1000); } catch { }
                    string cause;
                    EngineRunPlan? runPlan;
                    lock (_lock) { cause = _firstErrorLine; runPlan = _runningPlan; }
                    string? logPath = runPlan != null ? SaveEngineLog(runPlan, proc.ExitCode) : null;
                    string msg = $"Engine exited (code {proc.ExitCode})" + (string.IsNullOrWhiteSpace(cause) ? "" : $": {cause}")
                        + (logPath != null ? $" (log: {logPath})" : "");
                    UpdateTelemetry(Current with { State = "stopped", LastLogLine = msg });
                    return;
                }
                SampleMemory(proc);
                await Task.Delay(1000, ct).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) { }
        catch { }
    }

    private void SampleMemory(Process proc)
    {
        try
        {
            if (proc.HasExited) return;
            var (ws, peakWs, _) = Win32JobObject.GetProcessMemoryBytes(proc.Id);
            if (ws <= 0 && peakWs <= 0) return;
            double curGib = Math.Round(ws / (1024.0 * 1024.0 * 1024.0), 2);
            double pkGib = Math.Round(Math.Max(ws, peakWs) / (1024.0 * 1024.0 * 1024.0), 2);
            var snap = Current;
            if (Math.Abs(curGib - snap.CurrentWsGib) >= 0.02 || Math.Abs(pkGib - snap.PeakWsGib) >= 0.02)
            {
                UpdateTelemetry(snap with { CurrentWsGib = curGib, PeakWsGib = pkGib });
            }
        }
        catch { }
    }

    private void UpdateTelemetry(EngineTelemetry next)
    {
        lock (_lock) _current = next;
        TelemetryChanged?.Invoke(next);
    }

    private static ProcessStartInfo CreateCleanProcessStartInfo(
        string fileName,
        IReadOnlyList<string> args,
        IReadOnlyDictionary<string, string> envOverrides,
        string modelPath)
    {
        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            WorkingDirectory = Path.GetDirectoryName(fileName) ?? AppContext.BaseDirectory,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };
        foreach (var a in args) psi.ArgumentList.Add(a);

        // Remove stale LLAMA_MOE_*, LLAMA_MNEMO_KV*, OMP_*, KMP_* vars before applying plan overrides
        var toRemove = psi.Environment.Keys
            .Where(k => k.StartsWith("LLAMA_MOE_", StringComparison.OrdinalIgnoreCase)
                     || k.StartsWith("LLAMA_MNEMO_KV", StringComparison.OrdinalIgnoreCase)
                     || k.StartsWith("OMP_", StringComparison.OrdinalIgnoreCase)
                     || k.StartsWith("KMP_", StringComparison.OrdinalIgnoreCase)
                     || k.StartsWith("GGML_VK_", StringComparison.OrdinalIgnoreCase)
                     || k.StartsWith("LLAMA_N_OUTPUTS", StringComparison.OrdinalIgnoreCase)
                     || k.StartsWith("LLAMA_OFFLOAD", StringComparison.OrdinalIgnoreCase))
            .ToList();
        foreach (var k in toRemove) psi.Environment.Remove(k);

        foreach (var kv in envOverrides) psi.Environment[kv.Key] = kv.Value;
        // v9.3.6: the engine writes its compiled shaders only into a folder that exists
        if (envOverrides.TryGetValue(RunPlanCalculator.ShaderCacheVar, out var shaderDir) && !string.IsNullOrWhiteSpace(shaderDir))
        {
            try { Directory.CreateDirectory(shaderDir); } catch { }
            DriverShaderCache.Apply(psi.Environment, modelPath);
        }
        return psi;
    }

    private static void ApplyZeroLagProcessPolicy(Process proc, EngineRunPlan plan)
    {
        // v8.1 "fast and polite": the engine is the workload, so it gets every core and full clocks; the desktop stays
        // responsive because the engine runs below normal priority (UI threads always win the scheduler).
        // Measured on a Ryzen 7 5800XT, mneme-1 Q3, full RAM, -t 3: no policy 20.6 tok/s / 139 prompt; IDLE priority alone 22.1 / 140;
        // EcoQoS alone 19.9 / 139; the upper-core mask alone 18.8 / 116; all three (v8.0.8) 18.4 / 115.
        // EcoQoS is switched OFF explicitly, so Windows 11 never throttles the windowless engine as a background process.
        // MEMORY_PRIORITY_NORMAL (5) & soft WS floor stay (keep the hot MoE slab in physical RAM instead of pagefile.sys).
        try { proc.PriorityClass = ProcessPriorityClass.BelowNormal; } catch { }

        try
        {
            nint mask = HardwareProbe.ComputeBackgroundAffinityMask(plan.Host.PhysicalCores, plan.Host.LogicalCores, plan.Threads);
            if (mask != 0)
            {
                proc.ProcessorAffinity = mask;
            }
        }
        catch { }

        // v9.3.3: a GPU plan gets no working-set floor. Its host-side weights sit in the GPU's pinned memory, resident by
        // itself, and the floor is charged to the same physical pages: NemoChonk-Nano-95B in OVERLOAD (46.5 GB pinned, a
        // 37.9 GB floor on an 80 GB PC) lost the GPU while loading ("ggml_vulkan: device lost"), and loaded without it
        Win32JobObject.ApplyZeroLagProcessQoS(proc, enableEcoQoS: false,
            targetRamGib: plan.GpuMode == "off" ? plan.RamTargetGib : 0.0, totalRamGib: plan.Host.TotalRamGib);
        Win32JobObject.SetEcoQoS(proc, enabled: false);
    }

    public static void CleanupStaleKvSlabs(string? extraDir)
    {
        var dirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (!string.IsNullOrWhiteSpace(extraDir) && Directory.Exists(extraDir)) dirs.Add(extraDir);
        try
        {
            string tmp = Path.GetTempPath();
            if (!string.IsNullOrWhiteSpace(tmp) && Directory.Exists(tmp)) dirs.Add(tmp);
        }
        catch { }

        foreach (string dir in dirs)
        {
            try
            {
                // pre-v6.9 engines named their slabs with the old prefix
                foreach (string f in Directory.EnumerateFiles(dir, "mnemo_kv_slab_*.bin")
                    .Concat(Directory.EnumerateFiles(dir, "mn" + "eme_kv_slab_*.bin")))
                {
                    try { File.Delete(f); } catch { /* Active process still holds handle — safely skip */ }
                }
            }
            catch { }
        }
    }

    private int _disposed;

    public void Dispose()
    {
        // v9.3.2: once only; a second call (the updater, then the tray) hit the disposed gate and crashed the app
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try
        {
            _lifecycleGate.Wait(TimeSpan.FromSeconds(5));
            Task.Run(() => StopServerOrderlyUnlockedAsync(waitSec: 10.0)).GetAwaiter().GetResult();
        }
        catch { }
        _healthHttp.Dispose();
        _gateHttp.Dispose();
        _lifecycleGate.Dispose();
    }
}
