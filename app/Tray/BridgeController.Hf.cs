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

    /// <summary>The repository with, for each quant, whether it is on disk, partly downloaded or downloading.</summary>
    private void PushHfRepo(HfRepoInfo info)
    {
        string dir = HfModelsDir();
        var host = CurrentHfHost();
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
            return new
            {
                key = q.Key, label = q.Label, totalBytes = q.TotalBytes, parts = q.Files.Count,
                fit = q.Fit, fitNote = q.FitNote, state, haveBytes = have,
                safe = mf.Safe, safeNote = mf.SafeNote, overload = mf.Overload, overloadNote = mf.OverloadNote, best = mf.Best,
            };
        }).ToList();
        PostObject(new
        {
            @event = "hf_repo",
            data = new
            {
                id = info.Id, gated = info.Gated, license = info.License, architecture = info.Architecture,
                paramCount = info.ParamCount, archSupported = info.ArchSupported, isMoe = info.IsMoe, quants,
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
        // v9.6: the small model that drafts for this one (the smallest): Gemma 4's assistant, or the DFlash drafter of a model without experts
        string? drafts = (info.Architecture ?? "").StartsWith("gemma4", StringComparison.OrdinalIgnoreCase) ? "mtp-" : info.IsMoe ? null : "dflash-";
        if (drafts != null)
            files.AddRange(info.Sidecars.Where(s => !s.Path.Contains('/') && s.Path.StartsWith(drafts, StringComparison.OrdinalIgnoreCase) && s.Size is > 0 and < 3L << 30)
                .OrderBy(s => s.Size).Take(1));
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
            _hardware = HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir);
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
            string safeLvl = diskOk ? Level(safe.EstimatedTokPerSec) : "no";
            string ovLvl = diskOk ? Level(ovp.EstimatedTokPerSec) : "no";
            string best = !diskOk ? "" : ovp.EstimatedTokPerSec > safe.EstimatedTokPerSec * 1.18 ? "overload" : "safe";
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
                safeTps = Math.Round(safe.EstimatedTokPerSec, 1),
                safeNote = diskOk ? $"~{safe.EstimatedTokPerSec:F0} t/s \u00b7 {safe.RamTargetGib:F1} GB RAM{(safe.PoolMb > 0 ? ", experts from the SSD" : "")}" : $"needs ~{needGib:F0} GB free disk",
                overload = ovLvl,
                overloadTps = Math.Round(ovp.EstimatedTokPerSec, 1),
                overloadNote = diskOk ? $"~{ovp.EstimatedTokPerSec:F0} t/s \u00b7 {ovVram}{ovp.RamTargetGib:F1} GB RAM" : $"needs ~{needGib:F0} GB free disk",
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
        if (string.Equals(_settings.SelectedModelId, main, StringComparison.OrdinalIgnoreCase)) _settings.SelectedModelId = "minicpm5";
        _settings.Save(_settingsPath);
        _hardware = HardwareProbe.Probe(_settings.ModelsDir, _settings.SecondaryModelsDir);
        PushHfRepo(info);
        PushFullState();
        PushToast("ok", $"Removed {info.Id} {quant.Label} ({freed / 1073741824.0:F1} GB freed)");
    }
}
