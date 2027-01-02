using System.Collections.Concurrent;
using System.Text.Json;
using Mnemonic.App.Core;

namespace Mnemonic.App.Tray;

/// <summary>v9.3 Hugging Face tab: search, repository quants, download with resume, remove.</summary>
public sealed partial class BridgeController
{
    private readonly HfHubClient _hf = new();
    private readonly ConcurrentDictionary<string, CancellationTokenSource> _hfDownloads = new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, HfRepoInfo> _hfRepos = new(StringComparer.OrdinalIgnoreCase);

    private string HfModelsDir() => string.IsNullOrWhiteSpace(_settings.ModelsDir) ? AppSettings.SuggestedDefaultModelsDir() : _settings.ModelsDir;

    private HfHost CurrentHfHost() => new(
        _hardware.TotalRamGib,
        _hardware.AvailRamGib,
        _gpu != null && !_gpu.IsIntegrated ? _gpu.TotalMib : 0,
        _hardware.ModelsDriveFreeGib);

    private static string HfKey(string repo, string quantKey) => repo + "::" + quantKey;

    private async Task HandleHfAsync(string cmd, JsonElement root)
    {
        string S(string name) => root.TryGetProperty(name, out var e) && e.ValueKind == JsonValueKind.String ? (e.GetString() ?? "") : "";
        try
        {
            switch (cmd)
            {
                case "hf_search":
                {
                    string q = S("query");
                    string sort = S("sort");
                    var results = await _hf.SearchAsync(q, CancellationToken.None, sort).ConfigureAwait(false);
                    PostObject(new { @event = "hf_search", data = new { query = q, sort = string.IsNullOrEmpty(sort) ? "downloads" : sort, results } });
                    break;
                }
                case "hf_repo":
                {
                    string id = S("id");
                    var info = await _hf.GetRepoAsync(id, CurrentHfHost(), null, CancellationToken.None).ConfigureAwait(false);
                    _hfRepos[info.Id] = info;
                    PushHfRepo(info);
                    StartHfForecast(info);
                    break;
                }
                case "hf_download":
                    await HfDownloadAsync(S("id"), S("quant")).ConfigureAwait(false);
                    break;
                case "hf_cancel":
                    if (_hfDownloads.TryGetValue(HfKey(S("id"), S("quant")), out var cts)) { try { cts.Cancel(); } catch { } }
                    break;
                case "hf_remove":
                    HfRemove(S("id"), S("quant"));
                    break;
                case "catalog_fit":
                    PushCatalogFit(S("id"));
                    break;
            }
        }
        catch (Exception ex)
        {
            PostObject(new { @event = "hf_error", data = new { cmd, message = ex.Message } });
        }
    }

    /// <summary>v9.8: the passport read from a repository's own file header, kept while the app runs (null: it could not be read).</summary>
    private readonly ConcurrentDictionary<string, GgufModelInfo?> _hfPassports = new(StringComparer.OrdinalIgnoreCase);
    /// <summary>v9.8: files of a repository that no llama.cpp runs beside ones it does, by <see cref="HfAdvisor.StemOf"/>, with the reason.</summary>
    private readonly ConcurrentDictionary<string, string> _hfNotModels = new(StringComparer.OrdinalIgnoreCase);
    private CancellationTokenSource? _hfForecastCts;

    /// <summary>
    /// v9.8: reads one quant's header from the Hub in the background (5-25 MB) and shows the repository again with the planner's own
    /// forecasts. Opening another repository stops it; without a header the verdicts by file size stay.
    /// </summary>
    private void StartHfForecast(HfRepoInfo info)
    {
        var cts = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        var old = Interlocked.Exchange(ref _hfForecastCts, cts);
        try { old?.Cancel(); } catch { }
        if (info.Gated || _hfPassports.ContainsKey(info.Id)) return;
        _ = Task.Run(() =>
        {
            try
            {
                var tried = new List<HfQuant>();
                for (var q = HfAdvisor.Reference(info.Quants); q != null && tried.Count < 3; q = HfAdvisor.NextReference(info.Quants, tried))
                {
                    if (q.Files.Count > 12) { tried.Add(q); continue; }
                    var sizes = q.Files.ToDictionary(f => f.Path, f => f.Size);
                    var head = GgufInspector.InspectRemote(q.Files.Select(f => f.Path).ToList(), n => _hf.OpenHeader(info.Id, n, sizes[n], cts.Token));
                    // a repository may hold tables and other parts beside its models: the first one that is a model speaks for it
                    if (tried.Count == 0 || head.Unsupported.Length == 0) _hfPassports[info.Id] = head;
                    if (head.Unsupported.Length == 0) break;
                    _hfNotModels[$"{info.Id}::{HfAdvisor.StemOf(q)}"] = head.Unsupported;
                    tried.Add(q);
                }
            }
            catch (OperationCanceledException) { return; }
            catch (Exception) { _hfPassports[info.Id] = null; }
            if (!cts.IsCancellationRequested) PushHfRepo(info);
        });
    }

    /// <summary>The planner's forecasts for every quant of a repository whose header has been read, as Control would plan them after the download.</summary>
    private Dictionary<string, (HfForecast Forecast, EngineRunPlan Safe, EngineRunPlan Overload)> HfForecasts(HfRepoInfo repo)
    {
        var map = new Dictionary<string, (HfForecast, EngineRunPlan, EngineRunPlan)>();
        if (!_hfPassports.TryGetValue(repo.Id, out var head) || head == null) return map;
        bool gpu = _gpu != null && !_gpu.IsIntegrated && _gpu.TotalMib >= 3800;
        int ctx = AppSettings.ValidateContextSize(_settings.ContextSize);
        // the drafter that is downloaded with the model counts, where it will lie
        string? draft = HfAdvisor.DrafterOf(head.Arch, head.IsMoe, repo.Sidecars) is { } d ? HfHubClient.LocalPath(HfModelsDir(), repo.Id, d) : null;
        foreach (var q in repo.Quants)
        {
            if (head.Unsupported.Length == 0 && _hfNotModels.ContainsKey($"{repo.Id}::{HfAdvisor.StemOf(q)}")) continue;
            try
            {
                var info = HfAdvisor.Scale(head, q.TotalBytes);
                EngineRunPlan Plan(bool ov) => RunPlanCalculator.Compute(
                    info, _hardware, 0.0, AppSettings.EffectiveMode("balanced"), ctx, draft, _engineDir, _settings.ThreadsOverride,
                    _settings.MnemoKvEnabled, _settings.MnemoKvRamFraction, _settings.ModelsDir, false,
                    _gpu, gpu, 3, gpuCapMib: 0, overload: ov, secondaryModelsDir: _settings.SecondaryModelsDir);
                var safe = Plan(false);
                var ovp = Plan(true);
                map[q.Key] = (new HfForecast(q.Key, q.Label, q.TotalBytes, HfAdvisor.NewChatTps(safe), HfAdvisor.NewChatTps(ovp), HfAdvisor.WholeInVram(ovp)), safe, ovp);
            }
            catch { }
        }
        return map;
    }

    /// <summary>The repository with, for each quant, whether it is on disk, partly downloaded or downloading.</summary>
    private void PushHfRepo(HfRepoInfo info)
    {
        string dir = HfModelsDir();
        var host = CurrentHfHost();
        var fc = HfForecasts(info);
        bool diskOk(HfQuant q) => host.FreeDiskGib <= 0 || q.TotalBytes / 1073741824.0 + 1.0 <= host.FreeDiskGib;
        var pick = HfAdvisor.Pick(info.Quants.Where(q => fc.ContainsKey(q.Key) && diskOk(q)).Select(q => fc[q.Key].Forecast).ToList(), info.ParamCount);
        string arch = _hfPassports.TryGetValue(info.Id, out var head) && head != null ? head.Arch : info.Architecture ?? "";
        // every engine build of a release knows the same architectures: the one of any of the plans tells
        string? whyNot = fc.Count == 0 ? null : HfAdvisor.WhyNot(head!, fc.Values.First().Overload.BinaryServerPath);
        if (whyNot != null) { fc.Clear(); pick = null; }
        var quants = info.Quants.Select(q =>
        {
            long have = 0;
            bool all = true;
            foreach (var f in q.Files)
            {
                string p = HfHubClient.LocalPath(dir, info.Id, f);
                if (File.Exists(p)) have += new FileInfo(p).Length;
                else
                {
                    all = false;
                    if (File.Exists(p + ".part")) have += new FileInfo(p + ".part").Length;
                }
            }
            string state = _hfDownloads.ContainsKey(HfKey(info.Id, q.Key)) ? "downloading"
                : all ? "installed" : have > 0 ? "partial" : "none";
            var mf = HfHubClient.ModeFitOf(q.TotalBytes, host, info.IsMoe);
            string fit = q.Fit, fitNote = q.FitNote;
            double safeTps = 0, overloadTps = 0;
            if (fc.TryGetValue(q.Key, out var f2) && (all || diskOk(q)))
            {
                (safeTps, overloadTps) = (f2.Forecast.SafeTps, f2.Forecast.OverloadTps);
                mf = (HfAdvisor.LevelOf(safeTps), HfAdvisor.NoteOf(f2.Safe), HfAdvisor.LevelOf(overloadTps), HfAdvisor.NoteOf(f2.Overload),
                    overloadTps > safeTps * 1.18 ? "overload" : safeTps > 0 ? "safe" : "");
                fit = HfAdvisor.FitOf(f2.Overload);
                fitNote = HfAdvisor.NoteOf(f2.Overload);
            }
            else if (fc.Count > 0 && _hfNotModels.TryGetValue($"{info.Id}::{HfAdvisor.StemOf(q)}", out var why))
                (fit, fitNote, mf) = ("no_model", why, ("no", why, "no", why, ""));
            return new
            {
                key = q.Key, label = q.Label, totalBytes = q.TotalBytes, parts = q.Files.Count,
                fit, fitNote, state, haveBytes = have,
                safe = mf.Safe, safeNote = mf.SafeNote, overload = mf.Overload, overloadNote = mf.OverloadNote, best = mf.Best,
                safeTps = Math.Round(safeTps, 1), overloadTps = Math.Round(overloadTps, 1), pick = pick != null && pick.Key == q.Key,
            };
        }).ToList();
        PostObject(new
        {
            @event = "hf_repo",
            data = new
            {
                id = info.Id, gated = info.Gated, license = info.License, architecture = head is { Arch.Length: > 0, Unsupported.Length: 0 } ? head.Arch : info.Architecture,
                paramCount = info.ParamCount, archSupported = info.ArchSupported && whyNot == null, whyNot, isMoe = head?.IsMoe ?? info.IsMoe, quants,
                forecast = fc.Count > 0 ? "planner" : info.Gated || _hfPassports.ContainsKey(info.Id) ? "size" : "reading",
                forecastContext = AppSettings.ValidateContextSize(_settings.ContextSize),
                sidecars = info.Sidecars.Select(s => new { path = s.Path, size = s.Size }).ToList(),
            },
        });
    }

    private async Task HfDownloadAsync(string repoId, string quantKey)
    {
        if (!_hfRepos.TryGetValue(repoId, out var info))
        {
            info = await _hf.GetRepoAsync(repoId, CurrentHfHost(), null, CancellationToken.None).ConfigureAwait(false);
            _hfRepos[info.Id] = info;
        }
        var quant = info.Quants.FirstOrDefault(q => q.Key == quantKey) ?? throw new InvalidOperationException("Unknown quant: " + quantKey);
        string key = HfKey(info.Id, quant.Key);
        var cts = new CancellationTokenSource();
        if (!_hfDownloads.TryAdd(key, cts)) { cts.Dispose(); return; }
        string dir = HfModelsDir();
        // the files to fetch: the quant's parts, then the vision projector the repo ships (small, optional)
        var files = quant.Files.ToList();
        files.AddRange(info.Sidecars.Where(s => s.Path.Contains("mmproj", StringComparison.OrdinalIgnoreCase) && s.Size < 2L << 30).Take(1));
        // v9.6: the small model that drafts for this one
        var head = _hfPassports.TryGetValue(info.Id, out var hp) ? hp : null;
        if (HfAdvisor.DrafterOf(head?.Arch ?? info.Architecture, head?.IsMoe ?? info.IsMoe, info.Sidecars) is { } drafter) files.Add(drafter);
        long total = files.Sum(f => Math.Max(0, f.Size));
        void Report(string stage, long done, double mbps, string file, int index, string? message = null) =>
            PostObject(new
            {
                @event = "hf_progress",
                data = new { repo = info.Id, quant = quant.Key, stage, done, total, mbps = Math.Round(mbps, 1), file, index, count = files.Count, message },
            });
        PushHfRepo(info);
        try
        {
            long before = 0;
            for (int i = 0; i < files.Count; i++)
            {
                var f = files[i];
                string dest = HfHubClient.LocalPath(dir, info.Id, f);
                long baseDone = before;
                await _hf.DownloadFileAsync(info.Id, f, dest, (d, _, mbps) => Report("downloading", baseDone + d, mbps, f.Path, i), cts.Token).ConfigureAwait(false);
                before += Math.Max(0, f.Size);
            }
            string main = HfHubClient.LocalPath(dir, info.Id, quant.Files[0]);
            _ = GgufInspector.Inspect(main);
            if (!_settings.CustomGgufPaths.Contains(main, StringComparer.OrdinalIgnoreCase)) _settings.CustomGgufPaths.Add(main);
            _settings.Save(_settingsPath);
            Report("done", total, 0, "", files.Count);
            bool tunes = TuneAfterDownload(main);
            PushToast("ok", $"{info.Id} {quant.Label} is ready{(tunes ? ": mnemonic is finding its fastest settings (see Bench)" : ": pick it in Control")}.");
        }
        catch (OperationCanceledException)
        {
            Report("paused", 0, 0, "", 0, "Paused: the download resumes where it stopped.");
        }
        catch (Exception ex)
        {
            Report("error", 0, 0, "", 0, ex.Message);
        }
        finally
        {
            _hfDownloads.TryRemove(key, out _);
            cts.Dispose();
            _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir));
            PushHfRepo(info);
            PushFullState();
        }
    }

    /// <summary>
    /// v9.3.1 Hub "Saved": each quant of a curated model with what is on disk and the planner's own forecast in Safe and
    /// in OVERLOAD (the same plans Control runs), so the Hub can say which quant to get and in which mode it runs best.
    /// </summary>
    private void PushCatalogFit(string id)
    {
        var cat = _catalog.FirstOrDefault(c => c.Spec.Id.Equals(id, StringComparison.OrdinalIgnoreCase));
        if (cat == null) return;
        var spec = cat.Spec;
        bool hasDiscreteGpu = _gpu != null && !_gpu.IsIntegrated && _gpu.TotalMib >= 3800;
        int ctx = AppSettings.ValidateContextSize(_settings.ContextSize);
        var drives = _hardware.Drives ?? Array.Empty<StorageDriveInfo>();
        double maxFree = drives.Count > 0 ? drives.Max(d => d.FreeGib) : _hardware.ModelsDriveFreeGib;
        bool dense = spec.Arch == "nanbeige";
        bool downloading = _activeDownloads.ContainsKey(spec.Id);
        var keys = dense ? new List<string> { hasDiscreteGpu ? "gpu" : "cpu" } : new List<string> { "q4", "q3" };
        if (!dense && spec.Q2Files is { Count: > 0 }) keys.Add("q2");
        static string Level(double tps) => tps >= 24 ? "great" : tps >= 12 ? "good" : tps >= 4 ? "ok" : tps > 0 ? "slow" : "no";
        var quants = new List<object>();
        foreach (string q in keys)
        {
            bool onDisk = dense ? cat.IsInstalled : q == "q4" ? cat.HasQ4Base : q == "q3" ? cat.HasQ3 : cat.HasQ2;
            bool selected = dense || string.Equals(cat.SelectedQuant, q, StringComparison.OrdinalIgnoreCase);
            GgufModelInfo info;
            string? draft;
            if (onDisk && selected && cat.IsInstalled && cat.InspectedInfo != null)
            {
                info = cat.InspectedInfo with { Name = spec.DisplayName };
                draft = cat.DraftPath;
            }
            else
            {
                (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, _settings.AutoE5, q);
            }
            EngineRunPlan Plan(bool ov) => RunPlanCalculator.Compute(
                info, _hardware, 0.0, AppSettings.EffectiveMode("balanced"), ctx, draft, _engineDir, _settings.ThreadsOverride,
                _settings.MnemoKvEnabled, _settings.MnemoKvRamFraction, _settings.ModelsDir, onDisk && selected,
                _gpu, hasDiscreteGpu, 3, gpuCapMib: 0, overload: ov, secondaryModelsDir: _settings.SecondaryModelsDir);
            var safe = Plan(false);
            var ovp = Plan(true);
            bool directQ3 = spec.Q3Files is { Count: > 0 };
            double diskGib = q == "q3" && spec.Q3FinalDiskGib > 0 ? spec.Q3FinalDiskGib
                : q == "q2" && spec.Q2FinalDiskGib > 0 ? spec.Q2FinalDiskGib : spec.FinalDiskGib;
            double dlGib = q == "q3" ? (spec.Q3DownloadGib > 0 ? spec.Q3DownloadGib : spec.DownloadGib)
                : q == "q2" ? spec.Q2DownloadGib : spec.DownloadGib;
            // a Q3 without its own files is made here from the Q4 download, which needs the room for both for a while
            double needGib = q == "q3" && !directQ3 ? Math.Max(diskGib, spec.PeakDiskGib) : diskGib;
            bool diskOk = onDisk || maxFree >= needGib;
            bool fullVram = ovp.Gpu is { Enabled: true, Mode: "hybrid" } g && g.GpuExpertLayers >= g.MoeLayers;
            string fit = !diskOk ? "no_disk" : fullVram ? "gpu" : ovp.PoolMb <= 0 ? (ovp.Gpu is { Enabled: true } ? "overload" : "ram") : "ssd";
            double safeTps = HfAdvisor.NewChatTps(safe), ovTps = HfAdvisor.NewChatTps(ovp);
            string safeLvl = diskOk ? Level(safeTps) : "no";
            string ovLvl = diskOk ? Level(ovTps) : "no";
            string best = !diskOk ? "" : ovTps > safeTps * 1.18 ? "overload" : "safe";
            string ovVram = ovp.Gpu is { Enabled: true } og ? $"{og.EstVramMib / 1024.0:F1} GB VRAM + " : "";
            quants.Add(new
            {
                key = q,
                label = dense ? (q == "gpu" ? "GPU" : "CPU") : q.ToUpperInvariant(),
                onDisk,
                selected,
                partialBytes = selected && !onDisk ? cat.PartialBytes : 0L,
                downloading = downloading && selected,
                downloadGib = Math.Round(dlGib, 1),
                diskGib = Math.Round(diskGib, 1),
                needGib = Math.Round(needGib, 1),
                buildsLocally = q == "q3" && !directQ3,
                fit,
                safe = safeLvl,
                safeTps = Math.Round(safeTps, 1),
                safeNote = diskOk ? $"{HfAdvisor.SpeedOf(safe)} \u00b7 {safe.RamTargetGib:F1} GB RAM{(safe.PoolMb > 0 ? ", experts from the SSD" : "")}" : $"needs ~{needGib:F0} GB free disk",
                overload = ovLvl,
                overloadTps = Math.Round(ovTps, 1),
                overloadNote = diskOk ? $"{HfAdvisor.SpeedOf(ovp)} \u00b7 {ovVram}{ovp.RamTargetGib:F1} GB RAM" : $"needs ~{needGib:F0} GB free disk",
                best,
            });
        }
        PostObject(new
        {
            @event = "catalog_fit",
            data = new { id = spec.Id, name = spec.DisplayName, subtitle = spec.Subtitle, badge = spec.Badge, dense, quants },
        });
    }

    private void HfRemove(string repoId, string quantKey)
    {
        if (!_hfRepos.TryGetValue(repoId, out var info)) return;
        var quant = info.Quants.FirstOrDefault(q => q.Key == quantKey);
        if (quant == null || _hfDownloads.ContainsKey(HfKey(repoId, quantKey))) return;
        string dir = HfModelsDir();
        long freed = 0;
        foreach (var f in quant.Files)
        {
            string p = HfHubClient.LocalPath(dir, info.Id, f);
            foreach (var c in new[] { p, p + ".part" })
            {
                if (!File.Exists(c)) continue;
                freed += new FileInfo(c).Length;
                try { File.Delete(c); } catch { }
            }
        }
        string main = HfHubClient.LocalPath(dir, info.Id, quant.Files[0]);
        _settings.CustomGgufPaths.RemoveAll(p => string.Equals(p, main, StringComparison.OrdinalIgnoreCase));
        if (string.Equals(_settings.SelectedModelId, main, StringComparison.OrdinalIgnoreCase))
        {
            _settings.SelectedModelId = "minicpm5";
            ApplyProfileFor("minicpm5");
        }
        _settings.Save(_settingsPath);
        _hardware = KeepRam(HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir));
        PushHfRepo(info);
        PushFullState();
        PushToast("ok", $"Removed {info.Id} {quant.Label} ({freed / 1073741824.0:F1} GB freed)");
    }
}
