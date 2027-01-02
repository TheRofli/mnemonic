using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Mnemonic.App.Core;

namespace Mnemonic.App.Tray;

public sealed partial class BridgeController : IDisposable
{
    private static readonly JsonSerializerOptions CamelJson = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = false,
    };

    private const string DefaultBenchPrompt =
        "Explain in detail how modern NVMe SSDs implement wear leveling, garbage collection, over-provisioning, and FTL mapping tables, and how random 4KB read latency differs from 256KB sequential queue depth 8 throughput under heavy host memory pressure on Windows NTFS.";

    /// <summary>v9.3.3: Bench asks each run something else, of the same kind and length (the warm-up the first).</summary>
    public static readonly string[] BenchPrompts =
    {
        DefaultBenchPrompt,
        "Explain in detail how a CPU cache hierarchy works: L1, L2 and L3 sizes and latencies, cache lines, associativity, write-back policies and hardware prefetchers, and why random memory access on DDR4 can be ten times slower than a sequential scan of the same array.",
        "Describe step by step how a modern GPU executes a matrix multiplication: warps or wavefronts, shared memory tiling, register blocking, memory coalescing and occupancy limits, and how PCIe 4.0 transfer bandwidth compares with GDDR6 bandwidth when the weights do not fit in video memory.",
        "Explain how the Windows memory manager handles a process that maps a 20 GB file: page faults, the standby list, working set trimming, memory compression, the pagefile and prefetching, and what happens to read latency when free RAM drops below one gigabyte.",
    };

    private readonly AppSettings _settings;
    private readonly string _settingsPath;
    private readonly string _engineDir;
    private readonly IReadOnlyList<string> _extraModelRoots;
    private readonly EngineManager _engine;
    private readonly ChatSessionService _chat;
    private readonly ModelDownloader _downloader;
    private readonly Action<string> _postToUi;
    private readonly Action<string, string?> _requestWindowAction;
    private readonly Func<string?> _pickFolderDialog;
    private readonly Func<string?> _pickGgufDialog;
    private readonly Action<string, string> _saveJsonDialog;
    private readonly Action<string> _copyClipboard;
    private readonly Action? _requestAppExit;
    private readonly AppUpdater _updater = new();

    private HardwareInfo _hardware;
    private IReadOnlyList<GpuInfo> _gpus = Array.Empty<GpuInfo>();
    private GpuInfo? _gpu;
    private bool _gpuProbed;
    private int _liveFreeVramCacheMib = -1;
    private DateTime _liveFreeVramCacheUtc = DateTime.MinValue;
    private int _sessionGpuVramCapMib;
    private List<CatalogModelStatus> _catalog = new();
    private readonly ConcurrentDictionary<string, CancellationTokenSource> _activeDownloads = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, Task> _activeDownloadTasks = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, DownloadProgress> _activeDownloadProgress = new(StringComparer.OrdinalIgnoreCase);
    private readonly object _benchLock = new();
    private CancellationTokenSource? _benchCts;
    private bool _isBenchmarking;
    private readonly List<string> _benchLog = new();
    private BenchmarkResult? _lastBench;
    private UpdateCheckResult? _lastUpdateCheck;
    private bool _isUpdating;
    private string? _pendingTab;
    private bool _isAnalyzing;

    public BridgeController(
        AppSettings settings,
        string settingsPath,
        string engineDir,
        IReadOnlyList<string> extraModelRoots,
        EngineManager engine,
        ChatSessionService chat,
        ModelDownloader downloader,
        Action<string> postToUi,
        Action<string, string?> requestWindowAction,
        Func<string?> pickFolderDialog,
        Func<string?> pickGgufDialog,
        Action<string, string> saveJsonDialog,
        Action<string> copyClipboard,
        Action? requestAppExit = null)
    {
        _settings = settings;
        _settingsPath = settingsPath;
        _engineDir = engineDir;
        _extraModelRoots = extraModelRoots;
        _engine = engine;
        _engine.IdleBoostEnabled = settings.IdleBoost;
        _engine.GpuIdleBoostEnabled = settings.GpuIdleBoost;
        _chat = chat;
        _downloader = downloader;
        _postToUi = postToUi;
        _requestWindowAction = requestWindowAction;
        _pickFolderDialog = pickFolderDialog;
        _pickGgufDialog = pickGgufDialog;
        _saveJsonDialog = saveJsonDialog;
        _copyClipboard = copyClipboard;
        _requestAppExit = requestAppExit;

        _hardware = HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir);
        // v9.0: the last Analyze system result of this machine feeds the planner (measured RAM bandwidth)
        RunPlanCalculator.MeasuredRig = RigStore.Current;
        // Preserve v7.x RamTargetGib on first upgrade when no scoped ModelProfile exists yet
        if (_settings.GetProfile(_settings.SelectedModelId, _settings.OverloadMode) is { } own)
        {
            // v9.8.1: the VRAM slider was one for all models until now: what was set stays with the model it was set for
            if (_settings.OverloadMode) own.OverloadVramCapMib ??= _settings.OverloadVramCapMib;
            ApplyProfileFor(_settings.SelectedModelId);
        }
        RefreshCatalog();
        // GPU Assist: list Vulkan devices through the engine binary in the background (initialising Vulkan takes ~0.3-1 s);
        // without a Vulkan engine there is nothing to probe
        if (File.Exists(RunPlanCalculator.ResolveAnyVulkanServer(_engineDir)))
        {
            _ = Task.Run(ProbeGpu);
        }
        else
        {
            _gpuProbed = true;
        }

        _engine.TelemetryChanged += OnEngineTelemetry;
        _chat.DeltaReceived += OnChatDelta;
    }

    public string SelectedModelDisplayName
    {
        get
        {
            var found = _catalog.FirstOrDefault(c => c.Spec.Id.Equals(_settings.SelectedModelId, StringComparison.OrdinalIgnoreCase));
            return found?.Spec.DisplayName ?? LocalGgufs.DisplayName(_settings.SelectedModelId);
        }
    }

    public void SetPendingTab(string tab) => _pendingTab = tab;

    private GpuInfo? GetLiveGpuInfo(bool forceRefresh = false)
    {
        if (_gpu == null || _gpu.IsIntegrated) return _gpu;
        if (_held is { Gpu: { } before }) return before;
        var now = DateTime.UtcNow;
        if (forceRefresh || _liveFreeVramCacheMib < 0 || (now - _liveFreeVramCacheUtc).TotalSeconds >= 2.0)
        {
            int? pdhFree = GpuMemoryProbe.ReadLiveFreeVramMib(_gpu.TotalMib, _engine.RunningPid);
            _liveFreeVramCacheMib = GpuMemoryProbe.ComputeEffectiveFreeMib(_gpu.TotalMib, pdhFree, _gpu.FreeMib);
            _liveFreeVramCacheUtc = now;
        }
        return _gpu with { FreeMib = _liveFreeVramCacheMib };
    }

    /// <summary>
    /// v9.8.2: what was free before the engine of a benchmark or a tuning took its part. Every plan made meanwhile is a plan for the PC
    /// without that engine: the tuner's next candidate, the page, and a launch that ends the tuning. Before, Ornith 122B (41 GB of
    /// experts in RAM) tuned its second plan for what the first one's engine had left, and a launch during a tuning got such a plan.
    /// </summary>
    private (GpuInfo? Gpu, double RamGib)? _held;

    private bool OwnEngineRuns => _isBenchmarking || _engine.Current.State is "ready" or "loading";

    /// <summary>The free RAM a plan is made for: an engine of ours has its model in RAM, and the next start gets that back.</summary>
    public static double FreeRamToPlanWith(bool ownEngineRuns, double beforeGib, double nowGib) =>
        ownEngineRuns ? Math.Max(beforeGib, nowGib) : nowGib;

    private HardwareInfo KeepRam(HardwareInfo now) =>
        now with { AvailRamGib = FreeRamToPlanWith(OwnEngineRuns, _hardware.AvailRamGib, now.AvailRamGib) };

    private void HoldMemory(bool engineRuns)
    {
        var gpu = GetLiveGpuInfo(forceRefresh: true);
        double ram = FreeRamToPlanWith(engineRuns, _hardware.AvailRamGib, HardwareProbe.ReadMemoryNow().AvailGib);
        if (ram > 0) _hardware = _hardware with { AvailRamGib = ram };
        _held = (gpu, ram);
    }

    /// <summary>Waits until Windows has freed what the benchmark's engine held (8 s at most), then reads the PC again.</summary>
    private async Task ReleaseMemoryAsync()
    {
        if (_held is not { } h) return;
        for (int i = 0; i < 80; i++)
        {
            int? vram = h.Gpu is { IsIntegrated: false } g ? GpuMemoryProbe.ReadLiveFreeVramMib(g.TotalMib, _engine.RunningPid) : null;
            if ((vram == null || vram >= h.Gpu!.FreeMib - 384) && HardwareProbe.ReadMemoryNow().AvailGib >= h.RamGib - 2.0) break;
            await Task.Delay(100).ConfigureAwait(false);
        }
        _held = null;
        _liveFreeVramCacheMib = -1;
        double now = HardwareProbe.ReadMemoryNow().AvailGib;
        if (now > 0) _hardware = _hardware with { AvailRamGib = now };
    }

    private void ProbeGpu()
    {
        try
        {
            string vkExe = RunPlanCalculator.ResolveAnyVulkanServer(_engineDir);
            _gpus = GpuProbe.Probe(vkExe);
            _gpu = GpuProbe.PickBest(_gpus);
            // v8.1.2: GGML_VK_VISIBLE_DEVICES counts every Vulkan adapter, --list-devices only the ones ggml keeps
            if (_gpu != null)
            {
                int visible = GpuProbe.ResolveVisibleIndex(vkExe, _gpu);
                if (visible != _gpu.Index) _gpu = _gpu with { Index = visible };
            }
        }
        catch
        {
            _gpus = Array.Empty<GpuInfo>();
            _gpu = null;
        }
        _gpuProbed = true;
        var liveGpu = GetLiveGpuInfo(forceRefresh: true);
        // Auto-heal stale gaming-time VRAM caps (e.g. 3.3 GB recorded while a game held 8 GB of a 12 GB GPU)
        // as soon as the desktop has >=75% real free VRAM again.
        if (liveGpu != null && !liveGpu.IsIntegrated &&
            GpuPlanner.IsStaleGamingCap(_settings.ActiveGpuVramCapMib(DateTime.UtcNow), liveGpu.TotalMib, liveGpu.FreeMib))
        {
            _settings.GpuVramCapMib = 0;
            _settings.GpuVramCapUtc = DateTime.MinValue;
            try { _settings.Save(_settingsPath); } catch { }
        }
        // a small event of its own: a full state push here could consume a pending initial tab
        var plan = BuildPlanFor(_settings.SelectedModelId, _settings.RamTargetGib, _settings.Mode, _settings.ContextSize, allowPreview: true);
        PostObject(new { @event = "gpu", gpuProbed = true, gpuDevice = liveGpu, gpuDevices = _gpus, plan = SerializePlan(plan, RecipeFor(plan)), rig = BuildRigAdvisor(plan) });
    }

    public async Task HandleMessageAsync(string rawJson)
    {
        try
        {
            using var doc = JsonDocument.Parse(rawJson);
            var root = doc.RootElement;
            string cmd = root.TryGetProperty("cmd", out var cEl) ? (cEl.GetString() ?? "") : "";

            switch (cmd)
            {
                case "get_state":
                    _lastPushedChatSig = null; // a (re)loaded page has no chat yet
                    _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir));
                    RefreshCatalog();
                    PushFullState();
                    break;

                case "select_model":
                    if (root.TryGetProperty("modelId", out var midEl) && !string.IsNullOrWhiteSpace(midEl.GetString()))
                    {
                        string nextId = midEl.GetString()!.Trim();
                        if (!string.Equals(nextId, _settings.SelectedModelId, StringComparison.OrdinalIgnoreCase))
                        {
                            SaveActiveToProfile(_settings.SelectedModelId);
                            _settings.SelectedModelId = nextId;
                            _sessionGpuVramCapMib = 0; // what the last model's launch was cut to says nothing about this one
                            ApplyProfileFor(nextId);
                            _settings.Save(_settingsPath);
                            RefreshCatalog();
                        }
                        PushFullState();
                    }
                    break;

                case "set_theme":
                    if (root.TryGetProperty("theme", out var thEl))
                    {
                        _settings.Theme = AppSettings.ValidateTheme(thEl.GetString());
                        _settings.Save(_settingsPath);
                        PushFullState();
                    }
                    break;

                case "set_overload":
                    if (root.TryGetProperty("overload", out var ovEl))
                    {
                        bool nextOv = ovEl.GetBoolean();
                        if (nextOv != _settings.OverloadMode)
                        {
                            SaveActiveToProfile(_settings.SelectedModelId);
                            _settings.OverloadMode = nextOv;
                            if (nextOv && _settings.GpuVramCapMib > 0)
                            {
                                // Switching OVERLOAD ON explicitly requests full VRAM (clears any prior 16GB-Safe / gaming cap)
                                _settings.GpuVramCapMib = 0;
                                _settings.GpuVramCapUtc = DateTime.MinValue;
                            }
                            _sessionGpuVramCapMib = 0;
                            ApplyProfileFor(_settings.SelectedModelId);
                            _settings.Save(_settingsPath);
                            RefreshCatalog();
                            _requestWindowAction("set_icon_overload", nextOv ? "1" : "0");
                        }
                        PushFullState();
                    }
                    break;

                case "reset_chat_sampling":
                    // v9.2.2: back to the chatting model's own recommended sampling
                    _settings.ChatSamplingByModel.Remove(ChatModelId());
                    _settings.Save(_settingsPath);
                    PushFullState();
                    break;

                case "clear_gpu_cap":
                    _settings.GpuVramCapMib = 0;
                    _settings.GpuVramCapUtc = DateTime.MinValue;
                    _sessionGpuVramCapMib = 0;
                    // v9.2.4: the OVERLOAD slider's ceiling too (a ceiling below the model's need locked GPU Assist)
                    _settings.OverloadVramCapMib = 0;
                    SaveActiveToProfile(_settings.SelectedModelId);
                    _settings.Save(_settingsPath);
                    PushFullState();
                    PushToast("ok", "GPU VRAM cap reset — using full detected VRAM.");
                    break;

                case "set_model_gpu":
                    {
                        string gid = root.TryGetProperty("modelId", out var gidEl) && !string.IsNullOrWhiteSpace(gidEl.GetString())
                            ? gidEl.GetString()!.Trim() : _settings.SelectedModelId;
                        var prof = _settings.GetOrCreateProfile(gid, _settings.OverloadMode);
                        if (root.TryGetProperty("gpuEnabled", out var geEl)) prof.GpuEnabled = geEl.GetBoolean();
                        if (root.TryGetProperty("gpuPreset", out var gpEl)) prof.GpuPreset = AppSettings.ValidateGpuPreset(gpEl.GetInt32());
                        _settings.Save(_settingsPath);
                        PushFullState();
                    }
                    break;

                case "switch_model":
                    _ = SwitchSelectedEngineAsync(root);
                    break;

                case "pick_secondary_models_dir":
                    {
                        var secDir = _pickFolderDialog();
                        if (!string.IsNullOrWhiteSpace(secDir))
                        {
                            _settings.SecondaryModelsDir = secDir.Trim();
                            _settings.Save(_settingsPath);
                            _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir));
                            RefreshCatalog();
                            PushFullState();
                            PushToast("ok", $"Secondary NVMe folder set to {secDir}");
                        }
                    }
                    break;

                case "remove_secondary_copy":
                RemoveAccelerator();
                break;
            case "mirror_model_to_secondary":
                    _ = MirrorSelectedModelAsync();
                    break;

                case "clear_secondary_models_dir":
                    _settings.SecondaryModelsDir = "";
                    _settings.Save(_settingsPath);
                    _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir));
                    RefreshCatalog();
                    PushFullState();
                    PushToast("ok", "Secondary NVMe folder cleared");
                    break;

                case "set_model_quant":
                    if (root.TryGetProperty("id", out var qidEl) && !string.IsNullOrWhiteSpace(qidEl.GetString()))
                    {
                        string qid = qidEl.GetString()!;
                        string qv = root.TryGetProperty("quant", out var qvEl) ? AppSettings.ValidateQuant(qvEl.GetString()) : "q4";
                        if (string.Equals(qid, "nanbeige43", StringComparison.OrdinalIgnoreCase))
                        {
                            bool hasGpu4g = _gpu != null && !_gpu.IsIntegrated && _gpu.TotalMib >= 3800;
                            if (qv == "gpu" && !hasGpu4g)
                            {
                                qv = "cpu";
                                PushToast("warn", "Nanbeige4.3-3B GPU mode requires a discrete GPU with >=4 GB VRAM — using CPU mode.");
                            }
                            else if (qv is not ("gpu" or "cpu"))
                            {
                                qv = hasGpu4g ? "gpu" : "cpu";
                            }
                        }
                        _settings.ModelQuants[qid] = qv;
                        var qProf = _settings.GetOrCreateProfile(qid, _settings.OverloadMode);
                        qProf.Quant = qv;
                        qProf.RamTargetGib = 0; // re-auto-fit when switching Q4 <-> Q3 or GPU <-> CPU
                        qProf.OverloadRamGib = 0;
                        SelectForUse(qid);
                        _settings.RamTargetGib = 0;
                        _settings.OverloadRamGib = 0;
                        _settings.Save(_settingsPath);
                        RefreshCatalog();
                        PushFullState();
                    }
                    break;

                case "compute_plan":
                    HandleComputePlan(root);
                    break;

                case "save_settings":
                    HandleSaveSettings(root);
                    break;

                case "complete_setup":
                    HandleCompleteSetup(root);
                    break;

                case "pick_models_dir":
                    var chosenDir = _pickFolderDialog();
                    if (!string.IsNullOrWhiteSpace(chosenDir))
                    {
                        Directory.CreateDirectory(chosenDir);
                        _settings.ModelsDir = chosenDir;
                        if (_settings.SetupCompleted)
                        {
                            _settings.Save(_settingsPath);
                        }
                        _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir));
                        RefreshCatalog();
                        PushFullState();
                        PushToast("ok", $"Models folder set to {chosenDir}");
                    }
                    break;

                case "reset_default_models_dir":
                    string defDir = AppSettings.SuggestedDefaultModelsDir();
                    _settings.ModelsDir = defDir;
                    if (_settings.SetupCompleted)
                    {
                        Directory.CreateDirectory(defDir);
                        _settings.Save(_settingsPath);
                    }
                    _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir));
                    RefreshCatalog();
                    PushFullState();
                    PushToast("ok", _settings.SetupCompleted ? $"Created & switched to {defDir}" : $"Selected default {defDir}");
                    break;

                case "open_models_folder":
                    {
                        string dirToOpen = string.IsNullOrWhiteSpace(_settings.ModelsDir)
                            ? AppSettings.SuggestedDefaultModelsDir()
                            : _settings.ModelsDir;
                        Directory.CreateDirectory(dirToOpen);
                        var psi = new ProcessStartInfo("explorer.exe") { UseShellExecute = false };
                        psi.ArgumentList.Add(dirToOpen);
                        Process.Start(psi);
                    }
                    break;

                case "check_updates":
                    _ = HandleCheckUpdatesAsync();
                    break;

                case "install_update":
                    _ = HandleInstallUpdateAsync();
                    break;

                case "open_url":
                    if (root.TryGetProperty("url", out var urlEl) && urlEl.GetString() is string u &&
                        (u.StartsWith("https://", StringComparison.OrdinalIgnoreCase) || u.StartsWith("http://", StringComparison.OrdinalIgnoreCase)))
                    {
                        Process.Start(new ProcessStartInfo(u) { UseShellExecute = true });
                    }
                    break;

                case "add_custom_gguf":
                    var gguf = _pickGgufDialog();
                    if (!string.IsNullOrWhiteSpace(gguf) && File.Exists(gguf))
                    {
                        try
                        {
                            var extraSplits = string.IsNullOrWhiteSpace(_settings.SecondaryModelsDir)
                                ? null : new[] { _settings.SecondaryModelsDir };
                            _ = GgufInspector.Inspect(gguf, extraSplits);
                            if (!_settings.CustomGgufPaths.Contains(gguf, StringComparer.OrdinalIgnoreCase))
                            {
                                _settings.CustomGgufPaths.Add(gguf);
                            }
                            SaveActiveToProfile(_settings.SelectedModelId);
                            _settings.SelectedModelId = gguf;
                            ApplyProfileFor(gguf);
                            _settings.Save(_settingsPath);
                            PushFullState();
                        }
                        catch (Exception ex)
                        {
                            PushToast("error", $"Invalid GGUF: {ex.Message}");
                        }
                    }
                    break;

                case "hf_search":
                case "hf_repo":
                case "hf_download":
                case "hf_cancel":
                case "hf_remove":
                case "catalog_fit":
                    _ = HandleHfAsync(cmd, root);
                    break;

                case "download_model":
                    _ = HandleDownloadModelAsync(root);
                    break;

                case "cancel_download":
                    _ = HandleCancelDownloadAsync(root);
                    break;

                case "discard_download":
                    _ = HandleDiscardDownloadAsync(root);
                    break;

                case "delete_model":
                    HandleDeleteModel(root);
                    break;

                case "start_engine":
                    _ = StartSelectedEngineAsync(root);
                    break;

                case "stop_engine":
                    _chat.Stop();
                    _sessionGpuVramCapMib = 0;
                    await _engine.StopServerAsync().ConfigureAwait(false);
                    break;

                case "chat_send":
                    _ = HandleChatSendAsync(root);
                    break;

                case "chat_stop":
                    _chat.Stop();
                    break;

                case "chat_regenerate":
                    {
                        string? last = _chat.TakeLastUserTurn();
                        if (last != null)
                        {
                            using var redo = JsonDocument.Parse(JsonSerializer.Serialize(new { text = last }));
                            var redoRoot = redo.RootElement.Clone();
                            PushFullState();
                            _ = HandleChatSendAsync(redoRoot);
                        }
                    }
                    break;

                case "chat_clear":
                    _chat.Clear();
                    PushFullState();
                    break;

                case "analyze_system":
                    _ = HandleAnalyzeSystemAsync();
                    break;
                case "set_overload_ram":
                    {
                        // v9.4.4: OVERLOAD's RAM slider and the SSD slider tied to it (0 = the planner's choice)
                        double gib = root.TryGetProperty("gib", out var gEl) && gEl.TryGetDouble(out double gv) ? gv : 0.0;
                        _settings.OverloadRamGib = double.IsFinite(gib) ? Math.Clamp(gib, 0.0, 4096.0) : 0.0;
                        SaveActiveToProfile(_settings.SelectedModelId);
                        try { _settings.Save(_settingsPath); } catch { }
                        PushFullState();
                    }
                    break;
                case "scan_models":
                    // v9.5.5: Control or the Hub was opened: a file copied into the models folder meanwhile shows up
                    if (ScanLocalGgufs())
                    {
                        HealSelectedModel();
                        PushFullState();
                    }
                    break;
                case "check_ram":
                    CheckFreeRam();
                    break;
                case "set_overload_auto":
                    // v9.4.4: back to the planner's RAM and the whole card's VRAM
                    _settings.OverloadRamGib = 0.0;
                    _settings.OverloadVramCapMib = 0;
                    SaveActiveToProfile(_settings.SelectedModelId);
                    try { _settings.Save(_settingsPath); } catch { }
                    PushFullState();
                    break;
                case "set_overload_vram":
                    {
                        int mib = root.TryGetProperty("mib", out var vEl) && vEl.TryGetInt32(out int v) ? v : 0;
                        _settings.OverloadVramCapMib = Math.Clamp(mib, 0, 1 << 20);
                        SaveActiveToProfile(_settings.SelectedModelId);
                        try { _settings.Save(_settingsPath); } catch { }
                        PushFullState();
                    }
                    break;
                case "run_benchmark":
                    _ = HandleRunBenchmarkAsync(root);
                    break;

                case "cancel_benchmark":
                    _benchCts?.Cancel();
                    break;

                case "tune":
                    _ = HandleTuneAsync(root.TryGetProperty("modelId", out var tm) && !string.IsNullOrWhiteSpace(tm.GetString()) ? tm.GetString() : null);
                    break;

                case "tune_reset":
                    HandleTuneReset();
                    break;

                case "copy_text":
                    if (root.TryGetProperty("text", out var txtEl) && txtEl.GetString() is string txt)
                    {
                        _copyClipboard(txt);
                        PushToast("ok", "Copied to clipboard");
                    }
                    break;

                case "save_bench_json":
                    if (_lastBench != null)
                    {
                        _saveJsonDialog($"mnemonic_bench_{DateTime.Now:yyyyMMdd_HHmmss}.json", _lastBench.RawJson);
                    }
                    break;

                case "window_action":
                    string act = root.TryGetProperty("action", out var aEl) ? (aEl.GetString() ?? "") : "";
                    string? payload = root.TryGetProperty("tab", out var tEl) ? tEl.GetString() : null;
                    _requestWindowAction(act, payload);
                    break;

                case "rig_live":
                    // v9.1 Rig live sensors while the tab is visible
                    SetRigLive(root.TryGetProperty("on", out var rlEl) && rlEl.ValueKind == JsonValueKind.True);
                    break;
            }
        }
        catch (Exception ex)
        {
            PushToast("error", ex.Message);
        }
    }

    public async Task StartQuickFromTrayAsync()
    {
        await EndTuningAsync().ConfigureAwait(false);
        _sessionGpuVramCapMib = 0;
        _ = GetLiveGpuInfo(forceRefresh: true);
        var plan = BuildPlanFor(_settings.SelectedModelId, _settings.RamTargetGib, _settings.Mode, _settings.ContextSize);
        if (plan == null)
        {
            _requestWindowAction("show_tab", "ctrl");
            PushToast("warn", "Model not downloaded yet — download or pick a GGUF first.");
            return;
        }
        try
        {
            await StartEngineWithVramGuardAsync(plan, _settings.SelectedModelId, _settings.RamTargetGib, _settings.Mode, _settings.ContextSize).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            PushToast("error", ex.Message);
        }
    }

    public async Task RunQuickBenchmarkFromTrayAsync()
    {
        _requestWindowAction("show_tab", "bench");
        await HandleRunBenchmarkAsync(null).ConfigureAwait(false);
    }

    private void SaveActiveToProfile(string modelId)
    {
        if (string.IsNullOrWhiteSpace(modelId)) return;
        var p = _settings.GetOrCreateProfile(modelId, _settings.OverloadMode);
        p.RamTargetGib = _settings.RamTargetGib;
        if (_settings.OverloadMode) (p.OverloadRamGib, p.OverloadVramCapMib) = (_settings.OverloadRamGib, _settings.OverloadVramCapMib);
        p.Mode = _settings.Mode;
        p.ContextSize = _settings.ContextSize;
        p.Quant = _settings.GetModelQuant(modelId);
    }

    /// <summary>OVERLOAD's two sliders of a model: the ones shown for the selected model, its profile's for any other, 0 where they were
    /// never moved. Until v9.8.1 the VRAM slider was one for all: a ceiling of 6 GB set for one model also held for the next one
    /// (Muse Glimmer 30B at IQ3_XXS: 5 tok/s in place of 42).</summary>
    private (double RamGib, int VramCapMib) OverloadSlidersOf(string modelId)
    {
        if (!_settings.OverloadMode) return (0.0, 0);
        if (string.Equals(modelId, _settings.SelectedModelId, StringComparison.OrdinalIgnoreCase)) return (_settings.OverloadRamGib, _settings.OverloadVramCapMib);
        var p = _settings.GetProfile(modelId, true);
        return (p?.OverloadRamGib ?? 0.0, p?.OverloadVramCapMib ?? 0);
    }

    /// <summary>A launch or a plan of another model than the one shown: that one becomes the selected model, with its own sliders.</summary>
    private void SelectForUse(string modelId)
    {
        if (string.Equals(modelId, _settings.SelectedModelId, StringComparison.OrdinalIgnoreCase)) return;
        SaveActiveToProfile(_settings.SelectedModelId);
        var (ram, vram) = OverloadSlidersOf(modelId);
        _settings.SelectedModelId = modelId;
        _sessionGpuVramCapMib = 0;
        if (_settings.OverloadMode) (_settings.OverloadRamGib, _settings.OverloadVramCapMib) = (ram, vram);
    }

    private void ApplyProfileFor(string modelId)
    {
        var p = _settings.GetProfile(modelId, _settings.OverloadMode);
        if (_settings.OverloadMode) _settings.OverloadVramCapMib = p?.OverloadVramCapMib ?? 0;
        if (p != null)
        {
            _settings.RamTargetGib = p.RamTargetGib;
            _settings.OverloadRamGib = _settings.OverloadMode ? p.OverloadRamGib : 0.0;
            if (!string.IsNullOrWhiteSpace(p.Mode)) _settings.Mode = AppSettings.ValidateUserMode(p.Mode);
            if (p.ContextSize > 0) _settings.ContextSize = AppSettings.ValidateContextSize(p.ContextSize);
            if (!string.IsNullOrWhiteSpace(p.Quant)) _settings.ModelQuants[modelId] = AppSettings.ValidateQuant(p.Quant);
        }
        else
        {
            // First visit in this scope (16GB SAFE or OVERLOAD): auto-fit RAM cleanly
            _settings.RamTargetGib = 0.0;
            _settings.OverloadRamGib = 0.0;
        }
    }

    private (bool Enabled, int Preset) ResolveEffectiveGpu(string modelId, GgufModelInfo info, CatalogModelStatus? cat)
    {
        if (info.Arch == "nanbeige")
        {
            bool hasGpu4g = _gpu != null && !_gpu.IsIntegrated && _gpu.TotalMib >= 3800;
            if (_settings.OverloadMode)
            {
                // OVERLOAD automatically uses full GPU when a >=4 GB discrete GPU exists, or pure CPU otherwise
                return (hasGpu4g, 3);
            }
            string nbMode = cat?.SelectedQuant ?? _settings.GetModelQuant("nanbeige43");
            return (string.Equals(nbMode, "gpu", StringComparison.OrdinalIgnoreCase) && hasGpu4g, 3);
        }
        if (_settings.OverloadMode)
        {
            // OVERLOAD automatically harnesses the entire discrete GPU (preset 3 / MAX) if present, or full RAM on CPU-only rigs
            bool hasGpu = _gpu != null && !_gpu.IsIntegrated;
            return (hasGpu, 3);
        }
        var prof = _settings.GetProfile(modelId, false);
        if (prof?.GpuEnabled.HasValue == true)
        {
            int pr = prof.GpuPreset ?? _settings.GpuPreset;
            return (prof.GpuEnabled.Value, pr);
        }
        return (_settings.GpuEnabled, prof?.GpuPreset ?? _settings.GpuPreset);
    }

    private int _mirrorBusy;

    /// <summary>
    /// v8.1.1: copy the selected model's files to the 2nd NVMe folder (secondary\&lt;model folder&gt;\), so the engine reads half of
    /// the streamed expert slices from each drive (12 in flight, 6 per drive). Measured on Qwen4 Q3 with a 16 GB laptop plan
    /// (~80 MiB/token from SSD), 10 turns per arm: 8.5 -> 9.6 tok/s mean, slowest turn 5.6 -> 9.1. Idle while the model fits in RAM.
    /// </summary>
    private async Task MirrorSelectedModelAsync()
    {
        if (Interlocked.Exchange(ref _mirrorBusy, 1) == 1)
        {
            PushToast("warn", "A mirror copy is already running.");
            return;
        }
        try
        {
            string sec = _settings.SecondaryModelsDir?.Trim() ?? "";
            if (sec.Length == 0 || !Directory.Exists(sec))
            {
                PushToast("warn", "Pick a folder on your 2nd NVMe first (CFG → 2nd NVMe).");
                return;
            }
            var cat = _catalog.FirstOrDefault(c => c.Spec.Id.Equals(_settings.SelectedModelId, StringComparison.OrdinalIgnoreCase));
            string? mainPath = cat is { IsInstalled: true } ? cat.InstalledPath : (File.Exists(_settings.SelectedModelId) ? _settings.SelectedModelId : null);
            if (mainPath == null)
            {
                PushToast("warn", "Download the model first, then mirror it.");
                return;
            }
            var info = cat?.InspectedInfo ?? GgufInspector.Inspect(mainPath);
            var files = (info.SplitFiles.Count > 0 ? info.SplitFiles : new[] { info.Path }).Where(File.Exists).ToList();
            string modelDir = Path.GetDirectoryName(Path.GetFullPath(mainPath)) ?? "";
            string dst = Path.Combine(sec, Path.GetFileName(modelDir));
            if (string.Equals(Path.GetPathRoot(Path.GetFullPath(dst)), Path.GetPathRoot(modelDir), StringComparison.OrdinalIgnoreCase))
            {
                PushToast("warn", "The 2nd NVMe folder is on the same drive as the model: a copy there cannot add read speed.");
                return;
            }
            var todo = files.Where(f =>
            {
                var m = new FileInfo(Path.Combine(dst, Path.GetFileName(f)));
                return !(m.Exists && m.Length == new FileInfo(f).Length);
            }).ToList();
            long need = todo.Sum(f => new FileInfo(f).Length);
            if (need == 0)
            {
                PushToast("ok", $"Mirror already complete in {dst}.");
                PushFullState();
                return;
            }
            long free = new DriveInfo(Path.GetPathRoot(Path.GetFullPath(dst))!).AvailableFreeSpace;
            // v9.2: the second drive is an accelerator, not a store: past the budget (and 50 GiB kept free) only the experts
            // read from disk most often are copied, into sparse files of the model's names and sizes
            long budget = (long)(AppSettings.ValidateAccelBudget(_settings.AccelBudgetGib) * 1073741824.0);
            budget = Math.Min(budget, free - (50L << 30));
            if (need > budget)
            {
                await BuildAcceleratorAsync(info, files, dst, budget).ConfigureAwait(false);
                return;
            }
            if (free < need + (2L << 30))
            {
                PushToast("error", $"Not enough space on the 2nd NVMe: the copy needs {need / 1073741824.0:F1} GiB plus 2 GiB free, {free / 1073741824.0:F1} GiB available.");
                return;
            }
            Directory.CreateDirectory(dst);
            PushToast("ok", $"Mirroring {info.Name} to {dst} ({need / 1073741824.0:F1} GiB)...");
            long done = 0;
            int lastQuarter = 0;
            var buf = new byte[8 << 20];
            foreach (string f in todo)
            {
                string target = Path.Combine(dst, Path.GetFileName(f));
                string tmp = target + ".partial";
                await using (var src = new FileStream(f, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1 << 16, FileOptions.SequentialScan | FileOptions.Asynchronous))
                await using (var outFs = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 16, FileOptions.SequentialScan | FileOptions.Asynchronous))
                {
                    int n;
                    while ((n = await src.ReadAsync(buf).ConfigureAwait(false)) > 0)
                    {
                        await outFs.WriteAsync(buf.AsMemory(0, n)).ConfigureAwait(false);
                        done += n;
                        int quarter = (int)(done * 4 / need);
                        if (quarter > lastQuarter && quarter < 4)
                        {
                            lastQuarter = quarter;
                            PushToast("ok", $"Mirror {quarter * 25}% ({done / 1073741824.0:F1} / {need / 1073741824.0:F1} GiB)");
                        }
                    }
                }
                File.Move(tmp, target, overwrite: true);
            }
            PushFullState();
            var plan = BuildPlanFor(_settings.SelectedModelId, _settings.RamTargetGib, _settings.Mode, _settings.ContextSize);
            bool active = plan != null && plan.EnvVars.ContainsKey("LLAMA_MOE_SSD_MIRROR_DIR");
            PushToast("ok", active
                ? "Mirror ready: half of the expert reads now go to the 2nd NVMe (relaunch the model to use it)."
                : "Mirror ready. This model fits in RAM in the current mode, so it reads nothing from the SSDs; the mirror is used when it streams.");
        }
        catch (Exception ex)
        {
            PushToast("error", $"Mirror failed: {ex.Message}");
        }
        finally
        {
            Interlocked.Exchange(ref _mirrorBusy, 0);
        }
    }

    /// <summary>
    /// v9.2: the second-drive accelerator: a sparse copy of the experts the current plan reads from disk most often
    /// (ranked by the model's profile, past the ones its RAM pool keeps), within the budget. The engine reads a slice from it
    /// only if the copy holds it, from the drive with fewer reads in flight.
    /// </summary>
    /// <summary>v9.2 Rig: the selected model's copy on the 2nd NVMe (its folder, GiB on disk, sparse or whole), or null.</summary>
    private object? RigAccelerator()
    {
        try
        {
            var (dst, files) = AcceleratorTarget();
            if (dst == null || files.Count == 0) return null;
            var copies = files.Select(f => new FileInfo(Path.Combine(dst, Path.GetFileName(f)))).Where(c => c.Exists).ToList();
            if (copies.Count == 0) return null;
            bool sparse = copies.Any(c => c.Attributes.HasFlag(FileAttributes.SparseFile));
            double gib = SecondDriveAccelerator.AllocatedBytes(dst) / 1073741824.0;
            return new { dir = dst, gib = Math.Round(gib, 1), sparse, drive = Path.GetPathRoot(dst) };
        }
        catch { return null; }
    }

    /// <summary>The 2nd-NVMe folder of the selected model and the model's files (null folder: not set up).</summary>
    private (string? Dst, IReadOnlyList<string> Files) AcceleratorTarget()
    {
        string sec = _settings.SecondaryModelsDir?.Trim() ?? "";
        if (sec.Length == 0 || !Directory.Exists(sec)) return (null, Array.Empty<string>());
        var cat = _catalog.FirstOrDefault(c => c.Spec.Id.Equals(_settings.SelectedModelId, StringComparison.OrdinalIgnoreCase));
        string? mainPath = cat is { IsInstalled: true } ? cat.InstalledPath : (File.Exists(_settings.SelectedModelId) ? _settings.SelectedModelId : null);
        if (mainPath == null) return (null, Array.Empty<string>());
        var info = cat?.InspectedInfo ?? GgufInspector.Inspect(mainPath);
        var files = (info.SplitFiles.Count > 0 ? info.SplitFiles : new[] { info.Path }).ToList();
        string modelDir = Path.GetDirectoryName(Path.GetFullPath(mainPath)) ?? "";
        return (Path.Combine(sec, Path.GetFileName(modelDir)), files);
    }

    /// <summary>v9.2: removes the selected model's copy from the 2nd NVMe (only its own file names; the folder stays).</summary>
    private void RemoveAccelerator()
    {
        try
        {
            var (dst, files) = AcceleratorTarget();
            if (dst == null) { PushToast("warn", "No 2nd NVMe folder is set."); return; }
            int n = 0;
            foreach (string f in files)
            {
                foreach (string c in new[] { Path.Combine(dst, Path.GetFileName(f)), Path.Combine(dst, Path.GetFileName(f)) + ".partial" })
                {
                    if (File.Exists(c)) { File.Delete(c); n++; }
                }
            }
            PushFullState();
            PushToast("ok", n > 0 ? $"Removed the copy from {dst} (relaunch the model)." : "There was no copy of this model on the 2nd NVMe.");
        }
        catch (Exception ex)
        {
            PushToast("error", $"Could not remove the copy: {ex.Message}");
        }
    }

    private async Task BuildAcceleratorAsync(GgufModelInfo info, IReadOnlyList<string> files, string dst, long budget)
    {
        if (budget < (1L << 30))
        {
            PushToast("error", "The 2nd NVMe needs at least 51 GiB free for an accelerator copy (50 GiB stay free).");
            return;
        }
        string? dir = Path.GetDirectoryName(info.Path);
        string stem = Path.GetFileNameWithoutExtension(info.Path);
        string? prof = new[] { stem + ".prof", stem + ".mec.prof" }.Select(n => dir == null ? null : Path.Combine(dir, n))
            .FirstOrDefault(p => p != null && File.Exists(p));
        if (prof == null)
        {
            PushToast("warn", "Chat with this model once first: the accelerator copies the experts its profile says are read most.");
            return;
        }
        var plan = BuildPlanFor(_settings.SelectedModelId, _settings.RamTargetGib, _settings.Mode, _settings.ContextSize);
        long skip = plan != null && plan.PoolMb > 0 ? plan.PoolMb * (1L << 20) : 0;
        var ap = await Task.Run(() => SecondDriveAccelerator.MakePlan(files, prof, skip, budget)).ConfigureAwait(false);
        if (ap.Bytes == 0)
        {
            PushToast("ok", "Nothing to accelerate: the plan keeps every expert it reads in RAM.");
            return;
        }
        PushToast("ok", $"Accelerator: copying {ap.Bytes / 1073741824.0:F1} GiB of {info.Name}'s experts to {dst}...");
        int lastQuarter = 0;
        var progress = new Progress<double>(f =>
        {
            int q = (int)(f * 4);
            if (q > lastQuarter && q < 4) { lastQuarter = q; PushToast("ok", $"Accelerator {q * 25}%"); }
        });
        await SecondDriveAccelerator.BuildAsync(ap, dst, progress, CancellationToken.None).ConfigureAwait(false);
        PushFullState();
        PushToast("ok", $"Accelerator ready: {ap.Bytes / 1073741824.0:F1} GiB on the 2nd NVMe. Reads of those experts go to "
            + "whichever drive is less busy (relaunch the model to use it).");
    }

    private void RefreshCatalog()
    {
        // Only fall back to repo extraModelRoots when user is still pointing at one of them;
        // once user picks a dedicated clean folder (e.g. D:\mnemonic-models), scan ONLY that folder!
        string curDir = string.IsNullOrWhiteSpace(_settings.ModelsDir)
            ? AppSettings.SuggestedDefaultModelsDir()
            : _settings.ModelsDir;
        bool useExtras = _extraModelRoots.Any(r =>
            string.Equals(Path.GetFullPath(r).TrimEnd('\\'), Path.GetFullPath(curDir).TrimEnd('\\'), StringComparison.OrdinalIgnoreCase));
        var extraRoots = new List<string>();
        if (useExtras) extraRoots.AddRange(_extraModelRoots);
        if (!string.IsNullOrWhiteSpace(_settings.SecondaryModelsDir)) extraRoots.Add(_settings.SecondaryModelsDir);
        _catalog = ModelCatalog.Scan(curDir, extraRoots.Count > 0 ? extraRoots : null, _settings.ModelQuants);

        // v9.3.1: a model whose chosen quant is not on disk while another one is switches to the one it has (the Hub
        // downloads any quant, and Control lists only what is downloaded); a download in progress keeps its choice
        bool changed = false;
        foreach (var c in _catalog)
        {
            if (c.IsInstalled || c.Spec.Arch == "nanbeige" || _activeDownloads.ContainsKey(c.Spec.Id)) continue;
            string? alt = c.HasQ4Base ? "q4" : c.HasQ3 ? "q3" : c.HasQ2 ? "q2" : null;
            if (alt == null || string.Equals(alt, c.SelectedQuant, StringComparison.OrdinalIgnoreCase)) continue;
            _settings.ModelQuants[c.Spec.Id] = alt;
            changed = true;
        }
        if (changed)
        {
            try { _settings.Save(_settingsPath); } catch { }
            _catalog = ModelCatalog.Scan(curDir, extraRoots.Count > 0 ? extraRoots : null, _settings.ModelQuants);
        }
        ScanLocalGgufs();
        HealSelectedModel();
    }

    // v9.5.5: the GGUFs in the models folder that the app did not put there itself
    private List<string> _foundGgufs = new();

    /// <summary>Looks through the models folder again; true when the list changed.</summary>
    private bool ScanLocalGgufs()
    {
        var found = LocalGgufs.Find(HfModelsDir(), _catalog.Select(c => c.Spec.Id));
        if (found.SequenceEqual(_foundGgufs, StringComparer.OrdinalIgnoreCase)) return false;
        _foundGgufs = found;
        return true;
    }

    /// <summary>The selected file was deleted: take the quant beside it, or another model, instead of a page with no plan.</summary>
    private void HealSelectedModel()
    {
        string? next = LocalGgufs.Replacement(_settings.SelectedModelId, LocalGgufs.Merge(_settings.CustomGgufPaths, _foundGgufs),
            _catalog.Where(c => c.IsInstalled).Select(c => c.Spec.Id));
        if (next == null) return;
        _settings.SelectedModelId = next;
        ApplyProfileFor(next);
        try { _settings.Save(_settingsPath); } catch { }
    }

    /// <summary>v9.6: models this engine only starts with llama.cpp's own placement; another engine version tries ours again.</summary>
    private string PlainKey(string modelId) => $"{modelId}|{EngineCapabilities.VersionOf(RunPlanCalculator.ResolveAnyVulkanServer(_engineDir))}|{(_settings.OverloadMode ? "overload" : "safe")}";

    private EngineRunPlan? BuildPlanFor(string modelId, double ramTargetGib, string mode, int ctxSize, bool allowPreview = false, int? capOverrideMib = null,
        PlanOverrides? tune = null, bool useRecipe = true)
    {
        string? mainPath = null;
        string? draftPath = null;
        bool isInstalled = true;
        GgufModelInfo? info = null;

        var cat = _catalog.FirstOrDefault(c => c.Spec.Id.Equals(modelId, StringComparison.OrdinalIgnoreCase));
        if (cat != null)
        {
            if (cat.IsInstalled && cat.InstalledPath != null)
            {
                mainPath = cat.InstalledPath;
                draftPath = cat.DraftPath;
                // Prefer the curated display name (fine-tunes like mneme-1 can carry the base model's GGUF general.name)
                info = cat.InspectedInfo != null ? cat.InspectedInfo with { Name = cat.Spec.DisplayName } : null;
            }
            else if (allowPreview)
            {
                isInstalled = false;
                var (previewInfo, previewDraft) = ModelCatalog.BuildPreviewGgufInfo(cat.Spec, _settings.AutoE5, cat.SelectedQuant);
                info = previewInfo;
                draftPath = previewDraft;
            }
            else
            {
                return null;
            }
        }
        else if (File.Exists(modelId))
        {
            mainPath = modelId;
        }
        else
        {
            return null;
        }

        try
        {
            var extraSplits = string.IsNullOrWhiteSpace(_settings.SecondaryModelsDir)
                ? null : new[] { _settings.SecondaryModelsDir };
            info ??= GgufInspector.Inspect(mainPath!, extraSplits);
            if (cat != null) info = info with { Name = cat.Spec.DisplayName };
            // v9.6: a DFlash drafter, or Gemma 4's assistant, beside the model
            else draftPath = LocalGgufs.FindDrafter(mainPath!, info.Arch, info.IsMoe);
            var (effectiveGpuEnabled, effectiveGpuPreset) = ResolveEffectiveGpu(modelId, info, cat);
            int savedCap = _settings.ActiveGpuVramCapMib(DateTime.UtcNow);
            bool selected = string.Equals(modelId, _settings.SelectedModelId, StringComparison.OrdinalIgnoreCase);
            int effCapMib = capOverrideMib ?? (selected && _sessionGpuVramCapMib > 0 ? _sessionGpuVramCapMib : savedCap);
            var sliders = OverloadSlidersOf(modelId);
            if (sliders.VramCapMib > 0)
            {
                // v9.0 OVERLOAD VRAM slider: the user's own ceiling under what Windows gives the engine
                effCapMib = effCapMib > 0 ? Math.Min(effCapMib, sliders.VramCapMib) : sliders.VramCapMib;
            }
            var liveGpu = GetLiveGpuInfo();
            // v9.7: what this PC measured for this model, mode and context
            if (useRecipe) tune = Recipes.Find(RecipeKeyOf(info, liveGpu, ctxSize))?.Overrides;
            lock (_settings.PlainModels) if (tune == null && _settings.PlainModels.Contains(PlainKey(modelId))) tune = new PlanOverrides(Fit: true);
            // v9.4.4: OVERLOAD plans take OVERLOAD's own RAM slider (0 = the planner's choice), never Safe's RAM target
            double ramArg = _settings.OverloadMode ? sliders.RamGib : ramTargetGib;
            return RunPlanCalculator.Compute(
                info, _hardware, ramArg, AppSettings.EffectiveMode(mode), ctxSize, draftPath, _engineDir, _settings.ThreadsOverride,
                _settings.MnemoKvEnabled, _settings.MnemoKvRamFraction, _settings.ModelsDir, isInstalled,
                liveGpu, effectiveGpuEnabled, effectiveGpuPreset, effCapMib,
                overload: _settings.OverloadMode, secondaryModelsDir: _settings.SecondaryModelsDir, tune: tune);
        }
        catch
        {
            return null;
        }
    }

    private void HandleComputePlan(JsonElement root)
    {
        string modelId = root.TryGetProperty("modelId", out var m) && !string.IsNullOrWhiteSpace(m.GetString())
            ? m.GetString()! : _settings.SelectedModelId;
        double ramTarget = root.TryGetProperty("ramTargetGib", out var r) ? r.GetDouble() : _settings.RamTargetGib;
        string mode = root.TryGetProperty("mode", out var md) ? AppSettings.ValidateUserMode(md.GetString()) : _settings.Mode;
        int ctx = root.TryGetProperty("ctxSize", out var cx) ? AppSettings.ValidateContextSize(cx.GetInt32()) : _settings.ContextSize;
        if (root.TryGetProperty("gpuPreset", out var gp)) _settings.GpuPreset = AppSettings.ValidateGpuPreset(gp.GetInt32());

        SelectForUse(modelId);
        _settings.RamTargetGib = ramTarget;
        _settings.Mode = mode;
        _settings.ContextSize = ctx;
        SaveActiveToProfile(modelId);
        if (root.TryGetProperty("gpuPreset", out var gpProf))
        {
            _settings.GetOrCreateProfile(modelId, _settings.OverloadMode).GpuPreset = AppSettings.ValidateGpuPreset(gpProf.GetInt32());
        }
        _settings.Save(_settingsPath);

        var plan = _shownPlan = BuildPlanFor(modelId, ramTarget, mode, ctx, allowPreview: true);
        PostObject(new { @event = "plan", modelId, plan = SerializePlan(plan, RecipeFor(plan)), ctxCurve = BuildCtxCurve(modelId, ramTarget, mode) });
    }

    private void HandleSaveSettings(JsonElement root)
    {
        if (root.TryGetProperty("apiPort", out var p)) _settings.ApiPort = AppSettings.ValidatePort(p.GetInt32());
        if (root.TryGetProperty("accelBudgetGib", out var ab)) _settings.AccelBudgetGib = AppSettings.ValidateAccelBudget(ab.GetDouble());
        if (root.TryGetProperty("ctxSize", out var cx)) _settings.ContextSize = AppSettings.ValidateContextSize(cx.GetInt32());
        if (root.TryGetProperty("mode", out var md)) _settings.Mode = AppSettings.ValidateUserMode(md.GetString());
        if (root.TryGetProperty("ramTargetGib", out var rt)) _settings.RamTargetGib = rt.GetDouble();
        if (root.TryGetProperty("autoE5", out var e5)) _settings.AutoE5 = e5.GetBoolean();
        if (root.TryGetProperty("idleBoost", out var ib)) { _settings.IdleBoost = ib.GetBoolean(); _engine.IdleBoostEnabled = _settings.IdleBoost; }
        if (root.TryGetProperty("theme", out var th)) _settings.Theme = AppSettings.ValidateTheme(th.GetString());
        bool overloadSwitched = false;
        if (root.TryGetProperty("overloadMode", out var ov))
        {
            bool nextOv = ov.GetBoolean();
            if (nextOv != _settings.OverloadMode)
            {
                SaveActiveToProfile(_settings.SelectedModelId);
                _settings.OverloadMode = nextOv;
                if (nextOv && _settings.GpuVramCapMib > 0)
                {
                    _settings.GpuVramCapMib = 0;
                    _settings.GpuVramCapUtc = DateTime.MinValue;
                }
                _sessionGpuVramCapMib = 0;
                ApplyProfileFor(_settings.SelectedModelId);
                overloadSwitched = true;
            }
        }
        bool hasGpuEnabledProp = root.TryGetProperty("gpuEnabled", out var ge);
        bool hasGpuPresetProp = root.TryGetProperty("gpuPreset", out var gps);
        if (hasGpuEnabledProp) _settings.GpuEnabled = ge.GetBoolean();
        if (hasGpuPresetProp) _settings.GpuPreset = AppSettings.ValidateGpuPreset(gps.GetInt32());
        if (hasGpuEnabledProp || hasGpuPresetProp)
        {
            if (_settings.OverloadMode)
            {
                // In OVERLOAD, write explicit GPU choice to the overload profile so ResolveEffectiveGpu honors it instead of auto-forcing MAX
                var ovProf = _settings.GetOrCreateProfile(_settings.SelectedModelId, true);
                if (hasGpuEnabledProp) ovProf.GpuEnabled = _settings.GpuEnabled;
                if (hasGpuPresetProp) ovProf.GpuPreset = _settings.GpuPreset;
            }
            else
            {
                // In 16GB SAFE, Config edits global GPU default and clears the current model's override so the change applies immediately
                var curProf = _settings.GetProfile(_settings.SelectedModelId, false);
                if (curProf != null)
                {
                    if (hasGpuEnabledProp) curProf.GpuEnabled = null;
                    if (hasGpuPresetProp) curProf.GpuPreset = null;
                }
            }
        }
        if (root.TryGetProperty("autoTune", out var atn)) _settings.AutoTune = atn.GetBoolean();
        if (root.TryGetProperty("gpuIdleBoost", out var gib)) { _settings.GpuIdleBoost = gib.GetBoolean(); _engine.GpuIdleBoostEnabled = _settings.GpuIdleBoost; }
        SaveChatSamplingFrom(root, "chatTemperature", "chatTopP", "chatMinP", "chatRepeatPenalty");
        if (root.TryGetProperty("chatAntiLoop", out var cal)) _settings.ChatAntiLoop = cal.GetBoolean();
        if (root.TryGetProperty("chatBlockCjk", out var cbc) && cbc.ValueKind is JsonValueKind.True or JsonValueKind.False) _settings.ChatBlockCjk = cbc.GetBoolean();
        if (root.TryGetProperty("chatReasoningBudget", out var crb)) _settings.ChatReasoningBudget = AppSettings.ValidateChatReasoningBudget(crb.GetInt32());
        if (root.TryGetProperty("chatSystemPrompt", out var csp) && csp.ValueKind == JsonValueKind.String) _settings.ChatSystemPrompt = csp.GetString() ?? "";
        if (root.TryGetProperty("mnemoKvEnabled", out var mk)) _settings.MnemoKvEnabled = mk.GetBoolean();
        if (root.TryGetProperty("mnemoKvRamFraction", out var mf))
        {
            double val = mf.GetDouble();
            if (val <= 0.0)
            {
                _settings.MnemoKvEnabled = false;
            }
            else
            {
                _settings.MnemoKvRamFraction = AppSettings.ValidateMnemoKvRamFraction(val);
            }
        }
        SaveActiveToProfile(_settings.SelectedModelId);
        _settings.Save(_settingsPath);
        if (overloadSwitched) RefreshCatalog();
        PushFullState();
    }

    private void HandleCompleteSetup(JsonElement root)
    {
        if (root.TryGetProperty("modelsDir", out var dirEl) && !string.IsNullOrWhiteSpace(dirEl.GetString()))
        {
            _settings.ModelsDir = dirEl.GetString()!.Trim();
        }
        if (string.IsNullOrWhiteSpace(_settings.ModelsDir))
        {
            _settings.ModelsDir = AppSettings.SuggestedDefaultModelsDir();
        }
        if (root.TryGetProperty("autoE5", out var e5El))
        {
            _settings.AutoE5 = e5El.GetBoolean();
        }
        if (root.TryGetProperty("mnemoKvEnabled", out var mkEl))
        {
            _settings.MnemoKvEnabled = mkEl.GetBoolean();
        }
        if (root.TryGetProperty("mnemoKvRamFraction", out var mfEl))
        {
            double val = mfEl.GetDouble();
            if (val <= 0.0)
            {
                _settings.MnemoKvEnabled = false;
            }
            else
            {
                _settings.MnemoKvRamFraction = AppSettings.ValidateMnemoKvRamFraction(val);
            }
        }
        _settings.SetupCompleted = true;
        Directory.CreateDirectory(_settings.ModelsDir);
        _settings.Save(_settingsPath);
        _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir));
        // Preserve v7.x RamTargetGib on first upgrade when no scoped ModelProfile exists yet
        if (_settings.GetProfile(_settings.SelectedModelId, _settings.OverloadMode) != null)
        {
            ApplyProfileFor(_settings.SelectedModelId);
        }
        RefreshCatalog();
        PushFullState();
        // v9.0: first run measures the machine once (Rig shows it; the planner forecasts from it)
        if (RigStore.Current == null)
        {
            _ = HandleAnalyzeSystemAsync();
        }
        PushToast("ok", $"mnemonic initialized · {_settings.ModelsDir}");
    }

    private async Task HandleCheckUpdatesAsync()
    {
        PostObject(new { @event = "update_progress", data = new UpdateProgress("checking", 0, "Checking GitHub Releases...") });
        var res = await _updater.CheckForUpdateAsync(AppSettings.AppVersion, CancellationToken.None).ConfigureAwait(false);
        _lastUpdateCheck = res;
        PostObject(new { @event = "update_status", data = res });
        if (!string.IsNullOrWhiteSpace(res.Error))
        {
            PushToast("warn", $"Update check: {res.Error}");
        }
        else if (res.UpdateAvailable)
        {
            PushToast("ok", $"New version {res.LatestVersion} available!");
        }
        else
        {
            PushToast("ok", $"You are on the latest version ({res.CurrentVersion}).");
        }
    }

    private async Task HandleInstallUpdateAsync()
    {
        if (_isUpdating) return;
        var info = _lastUpdateCheck;
        if (info == null || !info.UpdateAvailable || string.IsNullOrWhiteSpace(info.AssetUrl))
        {
            PushToast("warn", "Check for updates first — no downloadable update package ready.");
            return;
        }
        _isUpdating = true;
        try
        {
            var prog = new Progress<UpdateProgress>(p => PostObject(new { @event = "update_progress", data = p }));
            string stagedDir = await _updater.DownloadAndStageAsync(info, prog, CancellationToken.None).ConfigureAwait(false);
            PostObject(new { @event = "update_progress", data = new UpdateProgress("applying", 100, "Stopping engine & restarting into new version...") });
            _chat.Stop();
            await _engine.StopServerAsync().ConfigureAwait(false);
            AppUpdater.LaunchSwapScriptAndExit(stagedDir, AppContext.BaseDirectory, Environment.ProcessId);
            _requestAppExit?.Invoke();
        }
        catch (Exception ex)
        {
            PostObject(new { @event = "update_progress", data = new UpdateProgress("error", 0, ex.Message) });
            PushToast("error", $"Update failed: {ex.Message}");
        }
        finally
        {
            _isUpdating = false;
        }
    }

    private async Task HandleDownloadModelAsync(JsonElement root)
    {
        string id = root.TryGetProperty("id", out var idEl) ? (idEl.GetString() ?? "") : "";
        bool optE5 = !root.TryGetProperty("optimizeE5", out var e5El) || e5El.GetBoolean();
        string targetQuant = root.TryGetProperty("quant", out var qEl)
            ? AppSettings.ValidateQuant(qEl.GetString())
            : _settings.GetModelQuant(id);
        var spec = ModelCatalog.FindSpec(id);
        if (spec == null)
        {
            PushToast("error", $"Unknown model id: {id}");
            return;
        }
        var cts = new CancellationTokenSource();
        if (!_activeDownloads.TryAdd(id, cts))
        {
            cts.Dispose();
            return;
        }
        string quantExe = ResolveQuantizeExe();
        int qThreads = Math.Clamp(_hardware.PhysicalCores, 2, 12);

        var initProg = new DownloadProgress(id, 1, spec.Files.Count, spec.DisplayName, 0, 1, 0, "downloading", "Starting download...");
        _activeDownloadProgress[id] = initProg;
        PostObject(new { @event = "download_progress", data = initProg });

        var progress = new Progress<DownloadProgress>(p =>
        {
            _activeDownloadProgress[id] = p;
            PostObject(new { @event = "download_progress", data = p });
        });

        Task dlTask = _downloader.DownloadAndOptimizeAsync(spec, _settings.ModelsDir, quantExe, optE5, qThreads, progress, cts.Token, targetQuant);
        _activeDownloadTasks[id] = dlTask;

        try
        {
            await dlTask.ConfigureAwait(false);
            _activeDownloadProgress.TryRemove(id, out _);
            _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir));
            if (!string.Equals(_settings.SelectedModelId, spec.Id, StringComparison.OrdinalIgnoreCase))
            {
                SaveActiveToProfile(_settings.SelectedModelId);
                _settings.SelectedModelId = spec.Id;
                ApplyProfileFor(spec.Id);
            }
            RefreshCatalog();
            _settings.Save(_settingsPath);
            PushFullState();
            PushToast("ok", $"{spec.DisplayName} ({targetQuant.ToUpperInvariant()}) is ready!");
        }
        catch (OperationCanceledException)
        {
            _activeDownloadProgress.TryRemove(id, out _);
            PostObject(new { @event = "download_progress", data = new DownloadProgress(id, 0, spec.Files.Count, "", 0, 1, 0, "cancelled", "Paused (resumable)") });
            _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir));
            RefreshCatalog();
            PushFullState();
        }
        catch (Exception ex)
        {
            _activeDownloadProgress.TryRemove(id, out _);
            PostObject(new { @event = "download_progress", data = new DownloadProgress(id, 0, spec.Files.Count, "", 0, 1, 0, "error", ex.Message) });
            PushToast("error", ex.Message);
        }
        finally
        {
            _activeDownloads.TryRemove(id, out _);
            _activeDownloadTasks.TryRemove(id, out _);
            _activeDownloadProgress.TryRemove(id, out _);
            cts.Dispose();
        }
    }

    private async Task HandleCancelDownloadAsync(JsonElement root)
    {
        string id = root.TryGetProperty("id", out var cidEl) ? (cidEl.GetString() ?? "") : "";
        if (string.IsNullOrWhiteSpace(id)) return;
        bool deletePartial = root.TryGetProperty("deletePartial", out var dpEl) && dpEl.GetBoolean();

        if (_activeDownloads.TryGetValue(id, out var cts))
        {
            try { cts.Cancel(); } catch { }
        }
        if (deletePartial)
        {
            await WaitDownloadExitAndDiscardAsync(id).ConfigureAwait(false);
        }
    }

    private async Task HandleDiscardDownloadAsync(JsonElement root)
    {
        string id = root.TryGetProperty("id", out var idEl) ? (idEl.GetString() ?? "") : "";
        if (string.IsNullOrWhiteSpace(id)) return;

        if (_activeDownloads.TryGetValue(id, out var cts))
        {
            try { cts.Cancel(); } catch { }
        }
        await WaitDownloadExitAndDiscardAsync(id).ConfigureAwait(false);
    }

    private async Task WaitDownloadExitAndDiscardAsync(string id)
    {
        if (_activeDownloadTasks.TryGetValue(id, out var task))
        {
            try { await Task.WhenAny(task, Task.Delay(5000)).ConfigureAwait(false); } catch { }
        }
        var spec = ModelCatalog.FindSpec(id);
        if (spec == null) return;

        long freed = ModelDownloader.DiscardPartialDownloads(spec, _settings.ModelsDir);
        _activeDownloadProgress.TryRemove(id, out _);
        _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir));
        // Preserve v7.x RamTargetGib on first upgrade when no scoped ModelProfile exists yet
        if (_settings.GetProfile(_settings.SelectedModelId, _settings.OverloadMode) != null)
        {
            ApplyProfileFor(_settings.SelectedModelId);
        }
        RefreshCatalog();
        PushFullState();
        string freedStr = freed > 0 ? $" (freed {freed / (1024.0 * 1024.0 * 1024.0):F2} GB)" : "";
        PushToast("ok", $"Deleted partial download for {spec.DisplayName}{freedStr}");
    }

    private void HandleDeleteModel(JsonElement root)
    {
        string id = root.TryGetProperty("id", out var idEl) ? (idEl.GetString() ?? "") : "";
        if (string.IsNullOrWhiteSpace(id)) return;
        string quant = root.TryGetProperty("quant", out var qEl)
            ? AppSettings.ValidateQuant(qEl.GetString())
            : _settings.GetModelQuant(id);

        if (_engine.Current.State is "ready" or "loading" && _engine.Current.ModelId.Equals(id, StringComparison.OrdinalIgnoreCase))
        {
            PushToast("warn", "Stop the running engine before deleting this model.");
            return;
        }

        var spec = ModelCatalog.FindSpec(id);
        if (spec != null)
        {
            var (deleted, otherKept) = ModelDownloader.DeleteQuantFiles(spec, _settings.ModelsDir, quant);
            if (deleted)
            {
                _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir));
                RefreshCatalog();
                PushFullState();
                string qLabel = quant.ToUpperInvariant();
                PushToast("ok", otherKept
                    ? $"Deleted {qLabel} of {spec.DisplayName} (the other quant is kept)"
                    : $"Deleted {spec.DisplayName} ({qLabel}) from {_settings.ModelsDir}");
                return;
            }
        }

        string targetDir = Path.Combine(_settings.ModelsDir, id);
        if (Directory.Exists(targetDir))
        {
            Directory.Delete(targetDir, recursive: true);
            _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir));
            RefreshCatalog();
            PushFullState();
            PushToast("ok", $"Deleted {id} from {_settings.ModelsDir}");
        }
        else
        {
            PushToast("warn", $"Model is loaded from an external folder outside {_settings.ModelsDir} — delete manually if desired.");
        }
    }

    private async Task SwitchSelectedEngineAsync(JsonElement root)
    {
        _chat.Stop();
        if (_engine.Current.State is "ready" or "loading")
        {
            await _engine.StopServerAsync().ConfigureAwait(false);
        }
        await StartSelectedEngineAsync(root).ConfigureAwait(false);
    }

    private async Task StartSelectedEngineAsync(JsonElement root)
    {
        string modelId = root.TryGetProperty("modelId", out var m) && !string.IsNullOrWhiteSpace(m.GetString())
            ? m.GetString()! : _settings.SelectedModelId;
        double ramTarget = root.TryGetProperty("ramTargetGib", out var r) ? r.GetDouble() : _settings.RamTargetGib;
        string mode = root.TryGetProperty("mode", out var md) ? AppSettings.ValidateUserMode(md.GetString()) : _settings.Mode;
        int ctx = root.TryGetProperty("ctxSize", out var cx) ? AppSettings.ValidateContextSize(cx.GetInt32()) : _settings.ContextSize;
        if (root.TryGetProperty("gpuPreset", out var gp)) _settings.GpuPreset = AppSettings.ValidateGpuPreset(gp.GetInt32());

        // v9.8.2: a running tuning ends first, and its engine's memory is back before the plan is made
        await EndTuningAsync().ConfigureAwait(false);
        SelectForUse(modelId);
        _settings.RamTargetGib = ramTarget;
        _settings.Mode = mode;
        _settings.ContextSize = ctx;
        SaveActiveToProfile(modelId);
        _settings.Save(_settingsPath);

        _sessionGpuVramCapMib = 0;
        _ = GetLiveGpuInfo(forceRefresh: true);
        var plan = BuildPlanFor(modelId, ramTarget, mode, ctx);
        if (plan == null)
        {
            PushToast("error", "Selected model is not installed yet.");
            return;
        }

        try
        {
            await StartEngineWithVramGuardAsync(plan, modelId, ramTarget, mode, ctx).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            PushToast("error", ex.Message);
        }
    }

    /// <summary>
    /// Starts the engine; with GPU Assist generation / max it then checks that the weights really sit in VRAM. Windows can
    /// give a process far less VRAM than Vulkan reports free and silently put the rest in shared memory, which makes
    /// generation slower than with fewer GPU layers. On such a spill the VRAM the engine did get is remembered for a day and
    /// the engine is relaunched once with a plan that fits it.
    /// </summary>
    private async Task StartEngineWithVramGuardAsync(EngineRunPlan plan, string modelId, double ramTarget, string mode, int ctx)
    {
        await EndTuningAsync().ConfigureAwait(false);
        if (HfAdvisor.WhyNot(plan.Info, plan.BinaryServerPath, sure: true) is { } whyNot) { PushToast("error", whyNot); return; }
        var preLaunchGpu = GetLiveGpuInfo(forceRefresh: true);
        int liveFreeMib = preLaunchGpu?.FreeMib ?? 0;
        try
        {
            await _engine.StartServerAsync(plan, modelId, _settings.ApiPort, CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception ex) when (!plan.Plain && ex is InvalidOperationException or TimeoutException)
        {
            // v9.6: any model should run: one that does not start with our own placement gets llama.cpp's
            string first = ex.Message;
            string key = PlainKey(modelId);
            lock (_settings.PlainModels) _settings.PlainModels.Add(key);
            var plain = BuildPlanFor(modelId, _settings.OverloadMode ? 0.0 : ramTarget, mode, ctx);
            try
            {
                if (plain is not { Plain: true }) throw new InvalidOperationException(first);
                PushToast("warn", "The engine did not start with this plan: starting with llama.cpp's own placement.");
                await _engine.StartServerAsync(plain, modelId, _settings.ApiPort, CancellationToken.None).ConfigureAwait(false);
                _settings.Save(_settingsPath);
                PushFullState();
                return;
            }
            catch (Exception)
            {
                // that does not run it either: the model or the PC is the reason, and the first message says more
                lock (_settings.PlainModels) _settings.PlainModels.Remove(key);
                throw new InvalidOperationException(first);
            }
        }
        var mem = _engine.LastGpuMemory;
        if (plan.Gpu is not { ResidentLayers: true }) return;
        var (estVram, hostWeights) = GpuMemoryProbe.AdjustForEngineBuffers(plan.Gpu.EstVramMib, plan.Gpu.HostWeightsMib, _engine.LastHostModelMib);
        if (!GpuMemoryProbe.Spilled(mem, estVram, hostWeights)) return;

        // Re-check live free VRAM (excluding our own engine) in case another app freed or grabbed VRAM mid-load
        var postGpu = GetLiveGpuInfo(forceRefresh: true);
        if (postGpu != null && postGpu.FreeMib > 0) liveFreeMib = postGpu.FreeMib;

        var recovery = GpuPlanner.ComputeSpillRecovery(
            mem!.Value.DedicatedMib, mem.Value.SharedMib, estVram, hostWeights,
            plan.Gpu.TotalMib, liveFreeMib, GpuIdleBoost.FullscreenAppRunning());

        if (recovery.PersistCap)
        {
            _settings.GpuVramCapMib = recovery.RetryCapMib;
            _settings.GpuVramCapUtc = DateTime.UtcNow;
            _settings.GpuVramCapVersion = AppSettings.AppVersion;
            _settings.Save(_settingsPath);
            _sessionGpuVramCapMib = 0;
        }
        else
        {
            _sessionGpuVramCapMib = recovery.RetryCapMib;
        }

        double effRamTarget = _settings.OverloadMode ? 0.0 : ramTarget;
        var fitted = BuildPlanFor(modelId, effRamTarget, mode, ctx, capOverrideMib: recovery.RetryCapMib);
        if (fitted == null || (fitted.GpuMode == plan.GpuMode && fitted.Gpu?.GpuExpertLayers == plan.Gpu.GpuExpertLayers
                                && fitted.Gpu?.DenseLayers == plan.Gpu.DenseLayers && fitted.Gpu?.KvOnGpu == plan.Gpu.KvOnGpu
                                && fitted.Gpu?.KvGpuLayers == plan.Gpu.KvGpuLayers && fitted.Gpu?.KvGpuSparse == plan.Gpu.KvGpuSparse))
        {
            PushFullState();
            return;
        }
        PushToast("warn", recovery.ToastMessage);
        PushFullState();
        await _engine.StartServerAsync(fitted, modelId, _settings.ApiPort, CancellationToken.None).ConfigureAwait(false);

        // If a Vulkan slab-eviction step-down still hit a hard WDDM per-process budget, settle cleanly on DedicatedMib - 128.
        var retryMem = _engine.LastGpuMemory;
        var (estVram2, hostWeights2) = fitted.Gpu is { } fg
            ? GpuMemoryProbe.AdjustForEngineBuffers(fg.EstVramMib, fg.HostWeightsMib, _engine.LastHostModelMib) : (0, 0);
        if (recovery.LikelySlabEviction && fitted.Gpu is { ResidentLayers: true }
            && GpuMemoryProbe.Spilled(retryMem, estVram2, hostWeights2))
        {
            int hardCap = Math.Max(256, (int)(retryMem!.Value.DedicatedMib - 128));
            if (hardCap < recovery.RetryCapMib - 128)
            {
                _sessionGpuVramCapMib = hardCap;
                if (hardCap >= (int)(fitted.Gpu.TotalMib * 0.40))
                {
                    _settings.GpuVramCapMib = hardCap;
                    _settings.GpuVramCapUtc = DateTime.UtcNow;
                    _settings.GpuVramCapVersion = AppSettings.AppVersion;
                    _settings.Save(_settingsPath);
                    _sessionGpuVramCapMib = 0;
                }
                var fitted2 = BuildPlanFor(modelId, effRamTarget, mode, ctx, capOverrideMib: hardCap);
                if (fitted2 != null && !(fitted2.GpuMode == fitted.GpuMode && fitted2.Gpu?.GpuExpertLayers == fitted.Gpu.GpuExpertLayers
                                         && fitted2.Gpu?.DenseLayers == fitted.Gpu.DenseLayers && fitted2.Gpu?.KvOnGpu == fitted.Gpu.KvOnGpu))
                {
                    PushFullState();
                    await _engine.StartServerAsync(fitted2, modelId, _settings.ApiPort, CancellationToken.None).ConfigureAwait(false);
                }
            }
        }
        PushFullState();
    }

    private async Task HandleChatSendAsync(JsonElement root)
    {
        string text = root.TryGetProperty("text", out var t) ? (t.GetString() ?? "") : "";
        string sys = root.TryGetProperty("systemPrompt", out var s) ? (s.GetString() ?? _settings.ChatSystemPrompt) : _settings.ChatSystemPrompt;
        if (string.IsNullOrWhiteSpace(text)) return;

        if (_engine.Current.State != "ready")
        {
            PushToast("warn", "Launch a model on the Control tab first.");
            return;
        }

        bool changed = SaveChatSamplingFrom(root, "temperature", "topP", "minP", "repeatPenalty");
        if (root.TryGetProperty("antiLoop", out var alEl) && alEl.ValueKind is JsonValueKind.True or JsonValueKind.False)
        { _settings.ChatAntiLoop = alEl.GetBoolean(); changed = true; }
        if (root.TryGetProperty("blockCjk", out var bcEl) && bcEl.ValueKind is JsonValueKind.True or JsonValueKind.False)
        { _settings.ChatBlockCjk = bcEl.GetBoolean(); changed = true; }
        if (root.TryGetProperty("reasoningBudget", out var rbEl) && rbEl.ValueKind == JsonValueKind.Number)
        { _settings.ChatReasoningBudget = AppSettings.ValidateChatReasoningBudget(rbEl.GetInt32()); changed = true; }
        if (!string.Equals(_settings.ChatSystemPrompt, sys, StringComparison.Ordinal))
        { _settings.ChatSystemPrompt = sys; changed = true; }
        if (changed) _settings.Save(_settingsPath);

        string chatId = ChatModelId();
        var eff = _settings.EffectiveChatSampling(chatId, SamplingInfoFor(chatId), out _);
        var sampling = new ChatSamplingOptions(
            eff.Temperature,
            eff.TopP,
            eff.MinP,
            eff.RepeatPenalty,
            _settings.ChatAntiLoop,
            _settings.ChatReasoningBudget,
            _settings.ChatBlockCjk,
            eff.TopK);

        // Immediately sync user message to UI then stream in C#
        var task = _chat.SendAsync(text, sys, _engine.Current.Port, _engine.Current.ModelName, sampling);
        PushFullState();
        await task.ConfigureAwait(false);
    }

    private async Task HandleRunBenchmarkAsync(JsonElement? root)
    {
        CancellationTokenSource cts;
        lock (_benchLock)
        {
            if (_isBenchmarking) return;
            _isBenchmarking = true;
            _benchLog.Clear();
            _benchLog.Add("Starting standardized benchmark...");
            cts = new CancellationTokenSource();
            _benchCts = cts;
        }
        HoldMemory(engineRuns: _engine.Current.State is "ready" or "loading");

        string modelId = (root.HasValue && root.Value.TryGetProperty("modelId", out var m) && !string.IsNullOrWhiteSpace(m.GetString()))
            ? m.GetString()! : _settings.SelectedModelId;
        double ramTarget = (root.HasValue && root.Value.TryGetProperty("ramTargetGib", out var r)) ? r.GetDouble() : _settings.RamTargetGib;
        string mode = (root.HasValue && root.Value.TryGetProperty("mode", out var md)) ? AppSettings.ValidateUserMode(md.GetString()) : _settings.Mode;
        int tokens = (root.HasValue && root.Value.TryGetProperty("tokens", out var tk)) ? Math.Clamp(tk.GetInt32(), 32, 1024) : 256;

        var plan = BuildPlanFor(modelId, ramTarget, mode, _settings.ContextSize);
        if (plan == null)
        {
            _held = null;
            lock (_benchLock) { _isBenchmarking = false; _benchCts = null; }
            cts.Dispose();
            PostObject(new { @event = "bench_progress", running = false, line = "Install or select a local model before running benchmark." });
            PushToast("error", "Install or select a local model before running benchmark.");
            return;
        }

        PostObject(new { @event = "bench_progress", running = true, line = "Starting standardized benchmark..." });
        try
        {
            void Log(string line)
            {
                lock (_benchLock) _benchLog.Add(line);
                PostObject(new { @event = "bench_progress", running = true, line });
            }
            // v8.1 rig diagnostics: what this machine delivers (memory channels, bandwidth by threads, EcoQoS, SSD per drive),
            // then the model as the app runs it, then the same plan unthrottled on all physical cores. One JSON for remote tuning.
            RigCalibration? rig = null;
            try
            {
                var samples = plan.Info.SplitFiles.Count > 0 ? plan.Info.SplitFiles : new[] { plan.Info.Path };
                rig = await Task.Run(() => RigCalibrator.Run(_hardware, samples, Log, cts.Token), cts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex) { Log($"Rig calibration skipped: {ex.Message}"); }

            var res = await _engine.RunBenchmarkAsync(plan, tokens, DefaultBenchPrompt, Log, cts.Token, runPrompts: BenchPrompts).ConfigureAwait(false);
            BenchmarkResult? raw = null;
            int allCores = Math.Max(2, _hardware.PhysicalCores);
            Log($"Same plan unthrottled: -t {allCores}, normal priority, no EcoQoS, all cores...");
            try
            {
                raw = await _engine.RunBenchmarkAsync(plan with { Threads = allCores }, tokens, DefaultBenchPrompt, Log, cts.Token,
                    applyProcessPolicy: false, runs: 1, runPrompts: BenchPrompts).ConfigureAwait(false);
                Log($"App policy: {res.GenTps:F2} tok/s (-t {res.Threads})  |  unthrottled: {raw.GenTps:F2} tok/s (-t {allCores})");
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex) { Log($"Unthrottled run failed: {ex.Message}"); }

            var opts = new JsonSerializerOptions { WriteIndented = true };
            string combined = JsonSerializer.Serialize(new
            {
                format = "mnemonic-rig-diagnostics-1",
                app_run = JsonDocument.Parse(res.RawJson).RootElement,
                unthrottled_run = raw != null ? JsonDocument.Parse(raw.RawJson).RootElement : (JsonElement?)null,
                rig_calibration = rig,
                // every Vulkan device the engine sees (index = the GGML_VK_VISIBLE_DEVICES value), and the one GPU Assist picked
                vulkan_devices = _gpus,
                gpu_assist_device = _gpu,
                settings = new { _settings.OverloadMode, _settings.Mode, _settings.ContextSize, _settings.RamTargetGib, _settings.GpuEnabled, _settings.GpuPreset },
            }, opts);
            res = res with { RawJson = combined };
            _lastBench = res;
            if (res.GenTps > 0)
            {
                // v9.7: the measurement is kept with the model's recipe
                var measure = new TuneMeasure("benchmark", Math.Round(res.GenTps, 1), Math.Round(res.PromptTps, 0), Math.Round(AutoTuner.TurnSec(res.PromptTps, res.GenTps), 2));
                Recipes.Put(new Recipe(RecipeKeyOf(plan.Info, GetLiveGpuInfo(), plan.ContextSize), plan.Info.Name, null, null, measure, null,
                    DateTime.UtcNow.ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture)));
            }
            PostObject(new { @event = "bench_result", data = res });
        }
        catch (OperationCanceledException)
        {
            lock (_benchLock) _benchLog.Add("Benchmark cancelled.");
            PostObject(new { @event = "bench_progress", running = false, line = "Benchmark cancelled." });
        }
        catch (Exception ex)
        {
            string msg = $"Benchmark failed: {ex.Message}";
            lock (_benchLock) _benchLog.Add(msg);
            PostObject(new { @event = "bench_progress", running = false, line = msg });
            PushToast("error", ex.Message);
        }
        finally
        {
            await ReleaseMemoryAsync().ConfigureAwait(false);
            lock (_benchLock)
            {
                _isBenchmarking = false;
                if (_benchCts == cts) _benchCts = null;
            }
            cts.Dispose();
        }
    }

    private void OnEngineTelemetry(EngineTelemetry t) =>
        PostObject(new { @event = "engine_status", data = t });

    private void OnChatDelta(ChatDeltaEvent d) =>
        PostObject(new { @event = "chat_delta", data = d });

    private string? _lastPushedChatSig;

    private static string ChatSignature(IReadOnlyList<ChatMessage> msgs)
    {
        if (msgs.Count == 0) return "0";
        var last = msgs[^1];
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"{msgs.Count}|{msgs[0].Id}|{last.Id}|{last.Content.Length}|{last.Reasoning.Length}|{last.TokPerSec:F2}|{last.IsStreaming}|{last.Error}");
    }

    private void PushFullState()
    {
        var activePlan = BuildPlanFor(_settings.SelectedModelId, _settings.RamTargetGib, _settings.Mode, _settings.ContextSize, allowPreview: true);
        var customModels = LocalGgufs.Merge(_settings.CustomGgufPaths, _foundGgufs)
            .Select(p => new { id = p, displayName = LocalGgufs.DisplayName(p), path = p, sizeGib = LocalGgufs.SizeGib(p) })
            .ToList();

        bool hasGpu4gDense = _gpu != null && !_gpu.IsIntegrated && _gpu.TotalMib >= 3800;
        var catDto = _catalog.Select(c => new
        {
            id = c.Spec.Id,
            displayName = c.Spec.DisplayName,
            badge = c.Spec.Badge,
            subtitle = c.Spec.Subtitle,
            downloadGib = c.Spec.DownloadGib,
            q3DownloadGib = c.Spec.Q3DownloadGib > 0 ? c.Spec.Q3DownloadGib : c.Spec.DownloadGib,
            q3FinalDiskGib = c.Spec.Q3FinalDiskGib > 0 ? c.Spec.Q3FinalDiskGib : Math.Round(c.Spec.FinalDiskGib * 0.78, 1),
            hasDirectQ3 = c.Spec.Q3Files is { Count: > 0 },
            hasDirectQ2 = c.Spec.Q2Files is { Count: > 0 },   // v9.1: a third quant (Qwen3.8-Flash-Next UD-Q2_K_XL)
            q2DownloadGib = c.Spec.Q2DownloadGib,
            hasQ2 = c.HasQ2,
            finalDiskGib = c.Spec.FinalDiskGib,
            peakDiskGib = c.Spec.PeakDiskGib,
            supportsE5 = c.Spec.SupportsE5,
            e5Description = c.Spec.E5Description,
            isDenseGpu = c.Spec.Arch == "nanbeige",
            gpuReadyForDense = hasGpu4gDense,
            hasDraft = c.DraftPath != null,
            isInstalled = c.IsInstalled,
            isOptimizedE5 = c.IsOptimizedE5,
            quant = c.Spec.Arch == "nanbeige" ? (hasGpu4gDense && c.SelectedQuant == "gpu" ? "gpu" : "cpu") : c.SelectedQuant,
            hasQ4Base = c.HasQ4Base,
            hasQ3 = c.HasQ3,
            installedPath = c.InstalledPath,
            draftPath = c.DraftPath,
            partialBytes = c.PartialBytes,
            isDownloading = _activeDownloads.ContainsKey(c.Spec.Id),
            sizeGib = c.InspectedInfo != null
                ? Math.Round((c.InspectedInfo.TotalBytes + (c.DraftPath != null && File.Exists(c.DraftPath) ? new FileInfo(c.DraftPath).Length : 0L)) / (1024.0 * 1024.0 * 1024.0), 2)
                : c.Spec.FinalDiskGib,
            routedPct = c.InspectedInfo != null ? Math.Round(c.InspectedInfo.RoutedPct, 1) : 90.0,
            hasProfile = _settings.GetProfile(c.Spec.Id, _settings.OverloadMode) != null,
        }).ToList();

        bool isBench;
        string[] benchLogSnap;
        lock (_benchLock)
        {
            isBench = _isBenchmarking;
            benchLogSnap = _benchLog.ToArray();
        }
        string? tabToSend = _pendingTab;
        _pendingTab = null;

        // v9.1: a settings change re-sent the whole chat and the page rebuilt every message (OVERLOAD felt slow);
        // the chat goes only when it changed since the last state push (or the page asked for everything)
        var chatMsgs = _chat.Messages;
        string chatSig = ChatSignature(chatMsgs);
        bool sendChat = !string.Equals(chatSig, _lastPushedChatSig, StringComparison.Ordinal);
        _lastPushedChatSig = chatSig;

        PostObject(new
        {
            @event = "state",
            version = AppSettings.AppVersion,
            fastModeAvailable = AppSettings.FastModeAvailable,
            engineName = AppSettings.EngineName,
            engineInfo = new
            {
                name = AppSettings.EngineName,
                @base = AppSettings.EngineBase,
                baseDate = AppSettings.EngineBaseDate,
                // the four builds the app ships and the one the selected model's plan runs
                builds = new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" }
                    .Where(f => File.Exists(Path.Combine(_engineDir, f))).ToArray(),
                active = activePlan != null ? Path.GetFileName(activePlan.BinaryServerPath) : "",
            },
            defaultModelsDir = AppSettings.SuggestedDefaultModelsDir(),
            initialTab = tabToSend,
            hardware = _hardware,
            rig = BuildRigAdvisor(activePlan),
            rigCalibration = RigStore.Current,
            isAnalyzing = _isAnalyzing,
            gpuProbed = _gpuProbed,
            gpuDevice = GetLiveGpuInfo(),
            gpuDevices = _gpus,
            settings = _settings,
            catalog = catDto,
            customModels,
            plan = SerializePlan(_shownPlan = activePlan, RecipeFor(activePlan)),
            tuning = _tuning is { } tg ? new { step = tg.Step, of = tg.Of, best = tg.Best, model = tg.Model } : null,
            ctxCurve = BuildCtxCurve(_settings.SelectedModelId, _settings.RamTargetGib, _settings.Mode),
            chatSampling = ChatSamplingDto(),
            engine = _engine.Current,
            messages = sendChat ? chatMsgs : null,
            isGenerating = _chat.IsGenerating,
            activeDownloads = _activeDownloadProgress.ToDictionary(kv => kv.Key, kv => kv.Value),
            isBenchmarking = isBench,
            benchLog = benchLogSnap,
            lastBench = _lastBench,
            lastUpdateCheck = _lastUpdateCheck,
        });
    }

    /// <summary>
    /// v9.0 Analyze system: memory modules and channels, RAM read bandwidth by thread count (with and without EcoQoS),
    /// single-core compute, unbuffered reads of the largest model file on every drive, power. Saved as rig.json; the planner
    /// then forecasts the CPU path from the measured bandwidth.
    /// </summary>
    private async Task HandleAnalyzeSystemAsync()
    {
        lock (_benchLock)
        {
            if (_isAnalyzing || _isBenchmarking) return;
            _isAnalyzing = true;
        }
        void Log(string line) => PostObject(new { @event = "analyze_progress", running = true, line });
        try
        {
            Log("Analyzing this machine (30-60 s)...");
            var samples = AnalyzeSampleFiles();
            var rig = await Task.Run(() => RigCalibrator.Run(_hardware, samples, Log, CancellationToken.None)).ConfigureAwait(false);
            RigStore.Set(rig);
            RunPlanCalculator.MeasuredRig = rig;
            double ram = RigStore.MeasuredRamGbs(rig);
            Log($"Done: RAM {ram:F1} GB/s, {rig.ChannelsGuess} channel(s), {rig.Ssd.Count} drive reads.");
            PostObject(new { @event = "analyze_done", rigCalibration = rig });
        }
        catch (Exception ex)
        {
            PostObject(new { @event = "analyze_progress", running = false, line = $"Analyze failed: {ex.Message}" });
            PushToast("error", $"Analyze system failed: {ex.Message}");
        }
        finally
        {
            lock (_benchLock) _isAnalyzing = false;
            PushFullState();
        }
    }

    /// <summary>The largest GGUF on each drive that holds models (the calibrator reads one file per drive).</summary>
    private List<string> AnalyzeSampleFiles()
    {
        var roots = new List<string>();
        if (!string.IsNullOrWhiteSpace(_settings.ModelsDir)) roots.Add(_settings.ModelsDir);
        if (!string.IsNullOrWhiteSpace(_settings.SecondaryModelsDir)) roots.Add(_settings.SecondaryModelsDir);
        roots.AddRange(_extraModelRoots);
        var best = new Dictionary<string, FileInfo>(StringComparer.OrdinalIgnoreCase);
        foreach (string r in roots.Where(Directory.Exists).Distinct(StringComparer.OrdinalIgnoreCase))
        {
            try
            {
                foreach (string f in Directory.EnumerateFiles(r, "*.gguf", new EnumerationOptions { RecurseSubdirectories = true, MaxRecursionDepth = 3, IgnoreInaccessible = true }))
                {
                    var fi = new FileInfo(f);
                    string drive = Path.GetPathRoot(fi.FullName) ?? fi.FullName;
                    if (!best.TryGetValue(drive, out var cur) || fi.Length > cur.Length) best[drive] = fi;
                }
            }
            catch { }
        }
        return best.Values.Select(f => f.FullName).ToList();
    }

    private object BuildRigAdvisor(EngineRunPlan? activePlan = null)
    {
        int rigCtx = activePlan?.ContextSize > 0 ? activePlan.ContextSize : AppSettings.ValidateContextSize(_settings.ContextSize);
        var drives = _hardware.Drives ?? Array.Empty<StorageDriveInfo>();
        int ssdCount = drives.Count(d => !d.MediaType.Equals("HDD", StringComparison.OrdinalIgnoreCase));
        int nvmeCount = drives.Count(d => d.MediaType.Equals("NVMe", StringComparison.OrdinalIgnoreCase));
        double totalFreeGib = Math.Round(drives.Sum(d => d.FreeGib), 1);
        double maxSingleFreeGib = drives.Count > 0 ? drives.Max(d => d.FreeGib) : _hardware.ModelsDriveFreeGib;
        bool hasMultiSsd = ssdCount >= 2 || drives.Count >= 2;
        bool dualNvmeConfigured = !string.IsNullOrWhiteSpace(_settings.SecondaryModelsDir);
        bool hasDiscreteGpu = _gpu != null && !_gpu.IsIntegrated && _gpu.TotalMib >= 3800;
        double gpuVramGib = _gpu != null ? Math.Round(_gpu.TotalMib / 1024.0, 1) : 0.0;

        string rigTier = (_hardware.TotalRamGib >= 30 && hasDiscreteGpu && gpuVramGib >= 10)
            ? "OVERLOAD BEAST"
            : (_hardware.TotalRamGib >= 30 || (hasDiscreteGpu && gpuVramGib >= 6))
                ? "POWER RIG"
                : (_hardware.TotalRamGib >= 15 ? "16GB SWEET SPOT" : "COMPACT PC");

        var curatedFits = new List<object>();
        // v9.1: the giant card speaks of the catalog's own giant (Qwen3.8-Flash-Next 125B), with its real forecast
        string? giantName = null, giantQuant = null;
        double giantTps = 0, giantDisk = 0, giantRam = 0;
        bool giantInstalled = false;
        foreach (var cat in _catalog)
        {
            var spec = cat.Spec;
            string bestQuant = spec.Arch == "nanbeige" ? (hasDiscreteGpu ? "gpu" : "cpu") : (cat.SelectedQuant ?? "q3");
            GgufModelInfo info;
            string? draftPath;
            if (cat.IsInstalled && cat.InspectedInfo != null)
            {
                info = cat.InspectedInfo with { Name = spec.DisplayName };
                draftPath = cat.DraftPath;
            }
            else
            {
                (info, draftPath) = ModelCatalog.BuildPreviewGgufInfo(spec, _settings.AutoE5, bestQuant);
            }

            // v9.1: one context for every number on screen (the selected one), and the selected model's own mode shows
            // the very plan the hero shows, so Control, the stage curve and Rig never disagree
            // v9.2.1: Fast (balanced), the fastest mode the app offers; Turbo had no button since v9.0
            var safePlan = RunPlanCalculator.Compute(
                info, _hardware, 0.0, AppSettings.EffectiveMode("balanced"), rigCtx, draftPath, _engineDir, _settings.ThreadsOverride,
                _settings.MnemoKvEnabled, _settings.MnemoKvRamFraction, _settings.ModelsDir, cat.IsInstalled,
                _gpu, hasDiscreteGpu, 3, gpuCapMib: 0,
                overload: false, secondaryModelsDir: _settings.SecondaryModelsDir);

            var ovPlan = RunPlanCalculator.Compute(
                info, _hardware, 0.0, AppSettings.EffectiveMode("balanced"), rigCtx, draftPath, _engineDir, _settings.ThreadsOverride,
                _settings.MnemoKvEnabled, _settings.MnemoKvRamFraction, _settings.ModelsDir, cat.IsInstalled,
                _gpu, hasDiscreteGpu, 3, gpuCapMib: 0,
                overload: true, secondaryModelsDir: _settings.SecondaryModelsDir);
            if (activePlan != null && spec.Id.Equals(_settings.SelectedModelId, StringComparison.OrdinalIgnoreCase))
            {
                if (_settings.OverloadMode) ovPlan = activePlan; else safePlan = activePlan;
            }

            double diskNeed = bestQuant == "q3" && spec.Q3FinalDiskGib > 0 ? spec.Q3FinalDiskGib
                : bestQuant == "q2" && spec.Q2FinalDiskGib > 0 ? spec.Q2FinalDiskGib : spec.FinalDiskGib;
            bool diskOk = cat.IsInstalled || maxSingleFreeGib >= diskNeed || (hasMultiSsd && totalFreeGib >= diskNeed);
            double bestTps = Math.Max(safePlan.EstimatedTokPerSec, ovPlan.EstimatedTokPerSec);
            bool fullVramOv = ovPlan.Gpu != null && ovPlan.Gpu.Enabled && ovPlan.Gpu.Mode == "hybrid" && ovPlan.Gpu.GpuExpertLayers >= ovPlan.Gpu.MoeLayers;
            bool allInRamOv = ovPlan.PoolMb <= 0;

            string verdict = !diskOk ? "LOW DISK"
                : (fullVramOv || bestTps >= 24.0) ? "IDEAL"
                : (allInRamOv || bestTps >= 12.0) ? "GREAT"
                : "SSD STREAM";

            string recMode = (ovPlan.EstimatedTokPerSec > safePlan.EstimatedTokPerSec * 1.18) ? "OVERLOAD" : "16GB Safe";
            string note = !diskOk
                ? $"Needs ~{diskNeed:F0} GB free disk"
                : fullVramOv
                    ? $"100% VRAM hybrid in OVERLOAD · {ovPlan.EstimatedTokPerSec:F0} t/s"
                    : ovPlan.Gpu is { Enabled: true, Mode: "mec" }
                        ? $"Expert cache in OVERLOAD \u00b7 {ovPlan.EstimatedTokPerSec:F0} t/s, exact"
                    : (spec.Arch == "nanbeige" && hasDiscreteGpu
                        ? $"All 22L in GPU + DFlash2 · {ovPlan.EstimatedTokPerSec:F0} t/s @ 32K"
                        : (allInRamOv
                            ? $"Fits all-in-RAM · {ovPlan.EstimatedTokPerSec:F1} t/s Turbo"
                            : $"NVMe Direct I/O ({safePlan.RamTargetGib:F1}G RAM) · 0 UI drops"));

            curatedFits.Add(new
            {
                id = spec.Id,
                name = spec.DisplayName,
                badge = spec.Badge,
                isInstalled = cat.IsInstalled,
                verdict,
                recMode,
                recQuant = bestQuant.ToUpperInvariant(),
                diskGib = Math.Round(diskNeed, 1),
                safeTps = Math.Round(safePlan.EstimatedTokPerSec, 1),
                overloadTps = Math.Round(ovPlan.EstimatedTokPerSec, 1),
                safeRamGib = Math.Round(safePlan.RamTargetGib, 1),
                overloadRamGib = Math.Round(ovPlan.RamTargetGib, 1),
                overloadVramGib = ovPlan.Gpu != null && ovPlan.Gpu.Enabled ? Math.Round(ovPlan.Gpu.EstVramMib / 1024.0, 1) : 0.0,
                note,
            });

            if (spec.FinalDiskGib >= 60 && giantName == null)
            {
                giantName = spec.DisplayName;
                giantQuant = bestQuant.ToUpperInvariant();
                giantTps = Math.Max(safePlan.EstimatedTokPerSec, ovPlan.EstimatedTokPerSec);
                giantDisk = diskNeed;
                giantRam = ovPlan.RamTargetGib;
                giantInstalled = cat.IsInstalled;
            }
        }

        // Giant MoE readiness: the catalog's 100B+ model, RAM for its pinned experts, disk for its files, a second SSD
        bool giantRamOk = _hardware.TotalRamGib >= 60.0;
        bool giantDiskOk = giantInstalled || maxSingleFreeGib >= giantDisk || (hasMultiSsd && totalFreeGib >= giantDisk);
        string giantVerdict = !giantRamOk ? "NEEDS 64 GB RAM"
            : !giantDiskOk ? "NEEDS DISK"
            : giantInstalled ? (dualNvmeConfigured ? "INSTALLED \u00b7 2 SSD" : "INSTALLED")
            : (hasMultiSsd ? "READY \u00b7 2 SSD" : "READY");
        string giantNote = !giantRamOk
            ? $"{_hardware.TotalRamGib:F0} GB RAM: the 125B model needs 64 GB (its experts stay pinned in RAM); the 15B\u201357B models fit here"
            : !giantDiskOk
                ? $"Needs ~{giantDisk:F0} GB free on one drive, or across two"
                : hasMultiSsd
                    ? (dualNvmeConfigured
                        ? $"Second SSD set: files load from both drives \u00b7 {giantQuant} \u00b7 ~{giantRam:F0} GB RAM in OVERLOAD"
                        : $"{drives.Count} drives found: set a second SSD in Settings to load from both \u00b7 {giantQuant} \u00b7 ~{giantRam:F0} GB RAM")
                    : $"{giantQuant} \u00b7 ~{giantRam:F0} GB RAM in OVERLOAD \u00b7 a second SSD shortens the load";

        return new
        {
            rigTier,
            cpuShort = (_hardware.CpuName ?? "CPU").Replace(" Processor", "", StringComparison.OrdinalIgnoreCase),
            physicalCores = _hardware.PhysicalCores,
            logicalCores = _hardware.LogicalCores,
            totalRamGib = Math.Round(_hardware.TotalRamGib, 1),
            availRamGib = Math.Round(_hardware.AvailRamGib, 1),
            ddrLabel = _hardware.DdrSpeedMhz > 0 ? $"{_hardware.DdrGeneration}-{_hardware.DdrSpeedMhz}" : _hardware.DdrGeneration,
            gpuName = _gpu?.Name ?? "CPU Only (No Vulkan GPU)",
            gpuVramGib,
            hasDiscreteGpu,
            drives,
            driveCount = drives.Count,
            ssdCount,
            nvmeCount,
            hasMultiSsd,
            dualNvmeConfigured,
            totalFreeGib,
            models = curatedFits,
            ctx = rigCtx,
            // v9.1 Rig: where a token's time goes (expert-cache plans) and the learned expert map of the selected model
            timeSplit = RigTimeSplit(activePlan),
            expertMap = RigExpertMap(activePlan),
            accel = RigAccelerator(),
            giantOverload = new
            {
                title = $"Giant MoE \u00b7 {giantName ?? "Qwen3.8-Flash-Next (125B)"}",
                verdict = giantVerdict,
                diskNeedGib = Math.Round(giantDisk, 1),
                ramOk = giantRamOk,
                multiSsd = hasMultiSsd,
                dualNvmeConfigured,
                estTps = giantRamOk && giantTps > 0 ? $"{giantTps:F0} t/s" : "\u2013",
                note = giantNote,
            },
        };
    }

    // v9.2.2: chat sampling per model. The chat goes to the running model, else the selected one; its GGUF gives the
    // recommended sampling the chat starts from
    private string ChatModelId() =>
        _engine.Current.State is "ready" or "loading" && !string.IsNullOrWhiteSpace(_engine.Current.ModelId)
            ? _engine.Current.ModelId : _settings.SelectedModelId;

    private GgufModelInfo? SamplingInfoFor(string? modelId)
    {
        if (string.IsNullOrWhiteSpace(modelId)) return null;
        return _catalog.FirstOrDefault(c => c.Spec.Id.Equals(modelId, StringComparison.OrdinalIgnoreCase))?.InspectedInfo;
    }

    /// <summary>Writes the sampling sliders into the chatting model's own entry (dropped again when they equal its recommendation).</summary>
    private bool SaveChatSamplingFrom(JsonElement root, string tKey, string pKey, string mKey, string rKey)
    {
        bool hasT = root.TryGetProperty(tKey, out var t) && t.ValueKind == JsonValueKind.Number;
        bool hasP = root.TryGetProperty(pKey, out var p) && p.ValueKind == JsonValueKind.Number;
        bool hasM = root.TryGetProperty(mKey, out var m) && m.ValueKind == JsonValueKind.Number;
        bool hasR = root.TryGetProperty(rKey, out var r) && r.ValueKind == JsonValueKind.Number;
        if (!(hasT || hasP || hasM || hasR)) return false;
        string id = ChatModelId();
        var info = SamplingInfoFor(id);
        var cur = _settings.EffectiveChatSampling(id, info, out _);
        if (hasT) cur.Temperature = t.GetDouble();
        if (hasP) cur.TopP = p.GetDouble();
        if (hasM) cur.MinP = m.GetDouble();
        if (hasR) cur.RepeatPenalty = r.GetDouble();
        cur.Normalize();
        var rec = AppSettings.RecommendedChatSampling(info);
        static bool Same(ChatSamplingPreset a, ChatSamplingPreset b) =>
            Math.Abs(a.Temperature - b.Temperature) < 0.001 && Math.Abs(a.TopP - b.TopP) < 0.001
            && Math.Abs(a.MinP - b.MinP) < 0.001 && Math.Abs(a.RepeatPenalty - b.RepeatPenalty) < 0.001 && a.TopK == b.TopK;
        bool wasCustom = _settings.ChatSamplingByModel.ContainsKey(id);
        if (rec != null && Same(rec, cur))
        {
            _settings.ChatSamplingByModel.Remove(id);
            return wasCustom;
        }
        if (wasCustom && Same(_settings.ChatSamplingByModel[id], cur)) return false;
        if (!wasCustom && rec == null)
        {
            // a model without its own recommendation keeps the app-wide values unless the user moved them
            var app = _settings.EffectiveChatSampling(null, null, out _);
            if (Same(app, cur)) return false;
        }
        _settings.ChatSamplingByModel[id] = cur;
        return true;
    }

    private object ChatSamplingDto()
    {
        string id = ChatModelId();
        var s = _settings.EffectiveChatSampling(id, SamplingInfoFor(id), out string source);
        return new { modelId = id, temperature = s.Temperature, topP = s.TopP, minP = s.MinP, topK = s.TopK, repeatPenalty = s.RepeatPenalty, source };
    }

    // v9.0.5 Control stage on big screens: this model's forecast at every context the selector offers, with the same
    // settings (RAM, mode, OVERLOAD, GPU), so the user sees what each step of context costs before picking it
    private string? _ctxCurveKey;
    private List<object>? _ctxCurve;

    private List<object> BuildCtxCurve(string modelId, double ramTargetGib, string mode)
    {
        // v9.2.1: the model's own GPU switch (the hero chip, kept in its profile) and the VRAM caps are part of the key: with the
        // global switch alone, CPU Only <-> GEN on the hero left the old curve on screen until something else changed
        var gpuProf = _settings.GetProfile(modelId, false);
        string key = string.Join("|", modelId, ramTargetGib.ToString("F2", System.Globalization.CultureInfo.InvariantCulture), mode,
            _settings.GetModelQuant(modelId), _settings.OverloadMode, _settings.GpuEnabled, _settings.GpuPreset,
            gpuProf?.GpuEnabled, gpuProf?.GpuPreset, _settings.ActiveGpuVramCapMib(DateTime.UtcNow), _sessionGpuVramCapMib,
            _settings.OverloadVramCapMib, _gpu?.Index ?? -1, _settings.MnemoKvEnabled,
            // v9.4.5: OVERLOAD's RAM slider (and the SSD slider tied to it) changes the plan too; without it the curve stayed
            _settings.OverloadMode ? _settings.OverloadRamGib.ToString("F2", System.Globalization.CultureInfo.InvariantCulture) : "-",
            _settings.MnemoKvRamFraction.ToString("F2", System.Globalization.CultureInfo.InvariantCulture), _settings.ThreadsOverride ?? 0,
            // v9.5.4: the free VRAM the plans saw; without it the curve stayed when a game or a render took the card
            _settings.OverloadMode ? (GetLiveGpuInfo()?.FreeMib ?? 0) / 128 : -1,
            _hardware); // the record prints every field (RAM, measured bandwidth, drive)
        if (_ctxCurve != null && key == _ctxCurveKey) return _ctxCurve;
        var pts = new List<object>();
        foreach (int c in new[] { 4096, 16384, 32768, 65536, 131072, 262144 })
        {
            EngineRunPlan? p = null;
            try { p = BuildPlanFor(modelId, ramTargetGib, mode, c, allowPreview: true); }
            catch { }
            if (p == null || p.EstimatedTokPerSec <= 0 || (p.Info.MaxContext > 0 && c > p.Info.MaxContext)) continue;
            pts.Add(new
            {
                ctx = c,
                tps = Math.Round(p.EstimatedTokPerSec, 1),
                cacheTps = Math.Round(Math.Max(p.CacheTokPerSec, Math.Max(p.VramTokPerSec, p.FreeTokPerSec)), 1),
                promptTps = Math.Round(p.Gpu is { Enabled: true } g ? g.EstPrefillTps : 0.0, 0),
                gpuMode = p.GpuMode,
            });
        }
        _ctxCurveKey = key;
        _ctxCurve = pts;
        return pts;
    }

    private EngineRunPlan? _shownPlan;

    /// <summary>
    /// v9.5.3: the page asks every few seconds while no engine runs: when the free RAM passes what the expert cache needs, either
    /// way, or the missing part changes, the plan is made again. Before, a closed program was noticed only at the next click.
    /// </summary>
    private void CheckFreeRam()
    {
        var p = _shownPlan;
        if (p is not { Overload: true } || OwnEngineRuns) return;
        double need = p.Info.IsMoe ? RunPlanCalculator.MecRamNeedGib(p.Info, _hardware) : double.PositiveInfinity;
        double now = HardwareProbe.ReadMemoryNow().AvailGib;
        bool ram = RamPlanChanges(p.GpuMode == "mec", p.CacheRamNeedGib > 0, need, _hardware.AvailRamGib, now);
        // v9.5.4: the card too: a game, a render or a model in another program takes it and gives it back
        bool vram = p.VramFreeMib > 0 && GetLiveGpuInfo(forceRefresh: true) is { } live && VramPlanChanges(live.TotalMib, p.VramFreeMib, live.FreeMib);
        if (!ram && !vram) return;
        _hardware = _hardware with { AvailRamGib = now };
        PushFullState();
    }

    /// <summary>
    /// v9.5.4: whether a new reading of the free VRAM is worth a new plan: 384 MiB (three layers of an expert cache's banks), and
    /// nothing above what an idle desktop leaves, where the plan is the same.
    /// </summary>
    public static bool VramPlanChanges(int totalMib, int beforeMib, int nowMib)
    {
        int idle = GpuPlanner.IdleFreeVramMib(totalMib);
        return Math.Abs(Math.Min(idle, nowMib) - Math.Min(idle, beforeMib)) >= 384;
    }

    /// <summary>Whether a new reading of the free RAM is worth a new plan (half a GB of slack keeps it from flapping).</summary>
    public static bool RamPlanChanges(bool cacheRuns, bool cacheWaits, double needGib, double beforeGib, double nowGib)
    {
        if (!(nowGib > 0) || double.IsInfinity(needGib)) return false;
        if (cacheRuns) return nowGib < needGib - 0.5;
        if (!cacheWaits) return false;
        return nowGib >= needGib || Math.Abs(nowGib - beforeGib) >= 0.5;
    }

    private static object? SerializePlan(EngineRunPlan? p, Recipe? recipe = null)
    {
        if (p == null) return null;
        return new
        {
            modelName = p.Info.Name,
            arch = p.Info.Arch,
            recipe = SerializeRecipe(recipe),   // v9.7
            isMoe = p.Info.IsMoe,
            // v9.4.4: OVERLOAD's RAM has a slider too, unless every expert sits in VRAM or the model has no choice to make
            ramLocked = !p.Info.IsMoe || (p.Overload && (p.RamSliderMaxGib - p.RamMinGib < 0.05
                || (p.Gpu != null && p.Gpu.Mode == "hybrid" && p.Gpu.GpuExpertLayers >= p.Gpu.MoeLayers))),
            nLayer = p.Info.NLayer,
            nExperts = p.Info.NExperts,
            kTrain = p.Info.KTrain,
            kActive = p.KActive,
            k2Norm = p.K2Norm,
            routedPct = Math.Round(p.Info.RoutedPct, 1),
            activeMibPerTok = Math.Round(p.Info.ActiveBytesPerTok / (1024.0 * 1024.0), 0),
            ramMinGib = p.RamMinGib,
            ramMaxGib = p.RamMaxGib,
            ramTargetGib = p.RamTargetGib,
            ramManual = p.RamManual,
            ramSliderMaxGib = p.RamSliderMaxGib,
            // v9.5.3: the expert cache that more free RAM would bring
            cacheRamNeedGib = p.CacheRamNeedGib,
            cacheRamFreeGib = p.CacheRamFreeGib,
            cacheTokPerSec = p.CacheTokPerSec,
            cachePromptTps = p.CachePromptTps,
            ramAskedGib = p.RamAskedGib,
            // v9.5.4: the card next to the other programs, and what it would give without them
            vramFreeMib = p.VramFreeMib,
            vramLiveMaxMib = p.VramLiveMaxMib,
            vramHeld = p.VramHeld,
            vramNeedMib = p.VramNeedMib,
            vramTokPerSec = p.VramTokPerSec,
            freeVramNeedMib = p.FreeVramNeedMib,
            freeTokPerSec = p.FreeTokPerSec,
            fixedBytesGib = p.FixedBytesGib,
            kvBytesGib = p.KvBytesGib,
            stockKvBytesGib = p.StockKvBytesGib,
            poolMb = p.PoolMb,
            cachePct = p.CachePct,
            threads = p.Threads,
            useNoomp = p.UseNoomp,
            useNr = p.UseNr,
            mode = p.Mode,
            balancedSupported = p.BalancedSupported,
            balancedKvType = p.BalancedKvType,
            turboSupported = p.TurboSupported,
            turboMinRamGib = p.TurboMinRamGib,
            prefetchMode = p.PrefetchMode,
            hasDraft = p.DraftPath != null || p.SelfMtp,
            draftName = p.DraftPath != null ? Path.GetFileName(p.DraftPath) : (p.SelfMtp ? "built-in MTP" : null),
            contextSize = p.ContextSize,
            maxContext = p.Info.MaxContext,
            mnemoKvActive = p.MnemoKvActive,
            mnemoKvSupported = p.MnemoKvSupported,
            mnemoKvRamFraction = p.MnemoKvRamFraction,
            estimatedTokPerSec = p.EstimatedTokPerSec,
            estimatedBaseTokPerSec = p.EstimatedBaseTokPerSec,
            estimatedKvPenaltyTokPerSec = p.EstimatedKvPenaltyTokPerSec,
            estimatedLosslessTokPerSec = p.EstimatedLosslessTokPerSec,
            estimatedBalancedTokPerSec = p.EstimatedBalancedTokPerSec,
            estimatedTurboTokPerSec = p.EstimatedTurboTokPerSec,
            estimatedDdr5TokPerSec = p.EstimatedDdr5TokPerSec,
            isInstalled = p.IsInstalled,
            overload = p.Overload,
            binaryFound = File.Exists(p.BinaryServerPath),
            gpu = p.Gpu == null ? null : new
            {
                available = p.Gpu.Available,
                lockReason = p.Gpu.LockReason,
                deviceName = p.Gpu.DeviceName,
                totalMib = p.Gpu.TotalMib,
                enabled = p.Gpu.Enabled,
                mode = p.Gpu.Mode,
                budgetMib = p.Gpu.BudgetMib,
                minMib = p.Gpu.MinMib,
                maxMib = p.Gpu.MaxMib,
                denseNeedMib = p.Gpu.DenseNeedMib,
                ubatch = p.Gpu.Ubatch,
                estVramMib = p.Gpu.EstVramMib,
                estPrefillTps = p.Gpu.EstPrefillTps,
                estCpuPrefillTps = p.Gpu.EstCpuPrefillTps,
                prefillSpeedup = p.Gpu.PrefillSpeedup,
                decodeTpsGpu = p.Gpu.DecodeTpsGpu,
                preset = p.Gpu.Preset,
                gpuExpertLayers = p.Gpu.GpuExpertLayers,
                moeLayers = p.Gpu.MoeLayers,
                capMib = p.Gpu.CapMib,
                cacheMib = p.Gpu.CacheMib,
                kvType = p.Gpu.KvType,
                denseLayers = p.Gpu.DenseLayers,
                headOnGpu = p.Gpu.HeadOnGpu,
                kvOnGpu = p.Gpu.KvOnGpu,
                kvGpuLayers = p.Gpu.KvGpuLayers,
                kvGpuSparse = p.Gpu.KvGpuSparse,
                nLayer = p.Info.NLayer,
                hardCapMib = GpuPlanner.HardCap(p.Info, p.Overload, p.Gpu.TotalMib),
                presets = p.Gpu.Presets?.Select(x => new
                {
                    index = x.Index, key = x.Key, mode = x.Mode, ubatch = x.Ubatch, vramMib = x.VramMib,
                    expertLayers = x.ExpertLayers, available = x.Available, lockReason = x.Lock,
                    promptTps = x.PromptTps, decodeTps = x.DecodeTps, kvType = x.KvType,
                    denseLayers = x.DenseLayers, headOnGpu = x.HeadOnGpu, kvOnGpu = x.KvOnGpu, kvGpuLayers = x.KvGpuLayers,
                    kvGpuSparse = x.KvGpuSparse, cacheMib = x.CacheMib,
                }).ToList(),
            },
        };
    }

    private void PushToast(string level, string message) =>
        PostObject(new { @event = "toast", level, message });

    private void PostObject(object obj)
    {
        try
        {
            _postToUi(JsonSerializer.Serialize(obj, CamelJson));
        }
        catch { }
    }

    private string ResolveQuantizeExe()
    {
        string direct = Path.Combine(_engineDir, "llama-quantize.exe");
        if (File.Exists(direct)) return direct;
        string dev = Path.Combine(_engineDir, "build-mnemo-noomp", "bin", "llama-quantize.exe");
        return File.Exists(dev) ? dev : direct;
    }

    private static object? RigTimeSplit(EngineRunPlan? plan)
    {
        if (plan == null) return null;
        var s = RunPlanCalculator.MecSplitOf(plan);
        if (s == null) return null;
        static double R(double x) => Math.Round(x, 2);
        return new
        {
            denseMs = R(s.DenseMs), bankMs = R(s.BankMs), missMs = R(s.MissMs), kvMs = R(s.KvMs), opsMs = R(s.OpsMs), cpuMs = R(s.CpuMs),
            totalMs = R(s.TotalMs), hitRate = Math.Round(s.HitRate, 3), cpuLayers = plan.MecCpuLayers, cacheMib = plan.Gpu?.CacheMib ?? 0,
        };
    }

    private static object? RigExpertMap(EngineRunPlan? plan)
    {
        if (plan?.Gpu is not { ExpertCache: true }) return null;
        string? learned = plan.EnvVars.TryGetValue("LLAMA_MEC_PROF_OUT", out var lo) ? lo : null;
        string? start = plan.EnvVars.TryGetValue("LLAMA_MEC_PROF", out var so) ? so : null;
        var map = MecProfileMap.Read(learned != null && File.Exists(learned) ? learned : start);
        if (map == null) return null;
        int moe = GpuPlanner.MoeLayersOf(plan.Info);
        double gpuShare = Math.Clamp((moe - plan.MecCpuLayers) / (double)Math.Max(1, moe), 0.0, 1.0);
        double bankShare = Math.Clamp(plan.Gpu.CacheMib / Math.Max(1.0, plan.Info.RoutedBytes / 1048576.0 * gpuShare), 0.0, 1.0);
        return new
        {
            layers = map.Layers, experts = map.Experts, columns = map.Columns, rows = map.Rows, source = map.Source,
            learned = learned != null && File.Exists(learned), bankShare = Math.Round(bankShare, 3),
            // the profile holds the cached layers only (the CPU layers and the MTP block are not in it): dim nothing then
            cpuLayers = map.Rows.Count >= map.Layers ? plan.MecCpuLayers : 0,
        };
    }

    // v9.1 Rig live sensors: sampled once a second while the Rig tab is visible
    private RigLiveSampler? _rigLive;
    private System.Threading.Timer? _rigLiveTimer;
    private readonly object _rigLiveLock = new();

    private void SetRigLive(bool on)
    {
        lock (_rigLiveLock)
        {
            if (on && _rigLiveTimer == null)
            {
                _rigLive ??= new RigLiveSampler();
                _rigLiveTimer = new System.Threading.Timer(_ =>
                {
                    try
                    {
                        var s = _rigLive?.Sample();
                        if (s != null) PostObject(new { @event = "rig_live", data = s, engine = _engine.Current?.State });
                    }
                    catch { }
                }, null, 0, 1000);
            }
            else if (!on && _rigLiveTimer != null)
            {
                _rigLiveTimer.Dispose();
                _rigLiveTimer = null;
            }
        }
    }

    public void Dispose()
    {
        lock (_rigLiveLock)
        {
            _rigLiveTimer?.Dispose();
            _rigLiveTimer = null;
            _rigLive?.Dispose();
            _rigLive = null;
        }
        _engine.TelemetryChanged -= OnEngineTelemetry;
        _chat.DeltaReceived -= OnChatDelta;
        foreach (var kv in _activeDownloads)
        {
            // Only Cancel here; HandleDownloadModelAsync's finally block owns cts.Dispose()
            try { kv.Value.Cancel(); } catch { }
        }
        lock (_benchLock)
        {
            try { _benchCts?.Cancel(); } catch { }
        }
    }
}
