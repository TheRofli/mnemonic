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
                    var results = await _hf.SearchAsync(q, CancellationToken.None).ConfigureAwait(false);
                    PostObject(new { @event = "hf_search", data = new { query = q, results } });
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
            return new
            {
                key = q.Key, label = q.Label, totalBytes = q.TotalBytes, parts = q.Files.Count,
                fit = q.Fit, fitNote = q.FitNote, state, haveBytes = have,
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
        // the files to fetch: the quant's parts, then the vision projector / MTP head the repo ships (small, optional)
        var files = quant.Files.ToList();
        files.AddRange(info.Sidecars.Where(s => s.Path.Contains("mmproj", StringComparison.OrdinalIgnoreCase) && s.Size < 2L << 30).Take(1));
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
            PushToast("ok", $"{info.Id} {quant.Label} is ready: pick it in Control.");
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
