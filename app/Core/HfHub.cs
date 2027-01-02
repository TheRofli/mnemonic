using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Mnemonic.App.Core;

/// <summary>A GGUF repository in the Hugging Face search results.</summary>
public sealed record HfRepoSummary(string Id, long Downloads, long Likes, string? LastModified, bool Gated, IReadOnlyList<string> Tags);

/// <summary>One file of a repository: its path in the repo, size and SHA-256 (from the LFS pointer; null when unknown).</summary>
public sealed record HfFile(string Path, long Size, string? Sha256, string? SaveAs = null);

/// <summary>One quant of a repository: its files (split parts in order) and the sidecars that run with it.</summary>
public sealed record HfQuant(string Key, string Label, IReadOnlyList<HfFile> Files, long TotalBytes, string Fit, string FitNote);

/// <summary>A repository with its quants and side files (vision projector, MTP head, drafter).</summary>
public sealed record HfRepoInfo(
    string Id,
    bool Gated,
    string? License,
    string? Architecture,
    long? ParamCount,
    bool ArchSupported,
    bool IsMoe,
    IReadOnlyList<HfQuant> Quants,
    IReadOnlyList<HfFile> Sidecars);

/// <summary>What the fit of a quant is measured against.</summary>
public sealed record HfHost(double TotalRamGib, double AvailRamGib, int VramMib, double FreeDiskGib);

/// <summary>
/// v9.3 Hugging Face tab: search the Hub for GGUF repositories, list their quants with a fit for this PC, download one with
/// resume and SHA-256 check. Anonymous only: gated repositories open on the website. No token is stored.
/// </summary>
public sealed class HfHubClient
{
    public const string Host = "https://huggingface.co";
    private readonly HttpClient _http;
    private readonly Dictionary<string, (DateTime At, string Json)> _cache = new(StringComparer.OrdinalIgnoreCase);
    private static readonly TimeSpan CacheTtl = TimeSpan.FromMinutes(10);

    public HfHubClient(HttpClient? http = null)
    {
        _http = http ?? new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
    }

    private async Task<string> GetJsonAsync(string url, CancellationToken ct)
    {
        lock (_cache)
        {
            if (_cache.TryGetValue(url, out var hit) && DateTime.UtcNow - hit.At < CacheTtl) return hit.Json;
        }
        using var req = new HttpRequestMessage(HttpMethod.Get, url);
        req.Headers.UserAgent.ParseAdd($"mnemonic-desktop/{AppSettings.AppVersion.TrimStart('v')}");
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        cts.CancelAfter(TimeSpan.FromSeconds(20));
        using var resp = await _http.SendAsync(req, cts.Token).ConfigureAwait(false);
        if (resp.StatusCode == (HttpStatusCode) 429) throw new HttpRequestException("Hugging Face rate limit: try again in a few minutes.");
        if (resp.StatusCode == HttpStatusCode.Unauthorized || resp.StatusCode == HttpStatusCode.Forbidden)
            throw new HttpRequestException("This repository needs a Hugging Face account: open it on the website.");
        if (resp.StatusCode == HttpStatusCode.NotFound) throw new HttpRequestException("Repository not found.");
        resp.EnsureSuccessStatusCode();
        string json = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
        lock (_cache) _cache[url] = (DateTime.UtcNow, json);
        return json;
    }

    /// <summary>The Hub's sort orders and the Hugging Face API field each one sorts by.</summary>
    public static string SortField(string? sort) => (sort ?? "").Trim().ToLowerInvariant() switch
    {
        "trending" => "trendingScore",
        "likes" => "likes",
        "updated" => "lastModified",
        "newest" => "createdAt",
        _ => "downloads",
    };

    public async Task<IReadOnlyList<HfRepoSummary>> SearchAsync(string query, CancellationToken ct, string? sort = null)
    {
        string q = Uri.EscapeDataString((query ?? "").Trim());
        string url = $"{Host}/api/models?search={q}&filter=gguf&sort={SortField(sort)}&direction=-1&limit=40";
        return ParseSearch(await GetJsonAsync(url, ct).ConfigureAwait(false));
    }

    public async Task<HfRepoInfo> GetRepoAsync(string repoId, HfHost host, ISet<string>? supportedArchs, CancellationToken ct)
    {
        if (!IsValidRepoId(repoId)) throw new ArgumentException("Not a repository id: " + repoId);
        string url = $"{Host}/api/models/{repoId}?blobs=true";
        return ParseRepo(await GetJsonAsync(url, ct).ConfigureAwait(false), host, supportedArchs);
    }

    public static bool IsValidRepoId(string? id) =>
        !string.IsNullOrWhiteSpace(id) && Regex.IsMatch(id, @"^[A-Za-z0-9][A-Za-z0-9_.\-]*/[A-Za-z0-9][A-Za-z0-9_.\-]*$") && !id.Contains("..");

    public static IReadOnlyList<HfRepoSummary> ParseSearch(string json)
    {
        using var doc = JsonDocument.Parse(json);
        var list = new List<HfRepoSummary>();
        if (doc.RootElement.ValueKind != JsonValueKind.Array) return list;
        foreach (var m in doc.RootElement.EnumerateArray())
        {
            string? id = Str(m, "id") ?? Str(m, "modelId");
            if (id == null) continue;
            var tags = m.TryGetProperty("tags", out var t) && t.ValueKind == JsonValueKind.Array
                ? t.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!).ToList()
                : new List<string>();
            list.Add(new HfRepoSummary(id, Long(m, "downloads"), Long(m, "likes"), Str(m, "lastModified") ?? Str(m, "createdAt"),
                IsGated(m), tags));
        }
        return list;
    }

    public static HfRepoInfo ParseRepo(string json, HfHost host, ISet<string>? supportedArchs)
    {
        using var doc = JsonDocument.Parse(json);
        var r = doc.RootElement;
        string id = Str(r, "id") ?? Str(r, "modelId") ?? "";
        var files = new List<HfFile>();
        if (r.TryGetProperty("siblings", out var sib) && sib.ValueKind == JsonValueKind.Array)
        {
            foreach (var s in sib.EnumerateArray())
            {
                string? path = Str(s, "rfilename");
                if (path == null) continue;
                long size = Long(s, "size");
                string? sha = null;
                if (s.TryGetProperty("lfs", out var lfs) && lfs.ValueKind == JsonValueKind.Object)
                {
                    sha = Str(lfs, "sha256") ?? Str(lfs, "oid");
                    if (size <= 0) size = Long(lfs, "size");
                }
                files.Add(new HfFile(path, size, sha));
            }
        }
        string? license = null;
        if (r.TryGetProperty("cardData", out var card) && card.ValueKind == JsonValueKind.Object) license = Str(card, "license");
        var tags = r.TryGetProperty("tags", out var tg) && tg.ValueKind == JsonValueKind.Array
            ? tg.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!).ToList()
            : new List<string>();
        license ??= tags.FirstOrDefault(t => t.StartsWith("license:", StringComparison.OrdinalIgnoreCase))?.Substring(8);
        string? arch = null;
        long? parameters = null;
        if (r.TryGetProperty("gguf", out var gg) && gg.ValueKind == JsonValueKind.Object)
        {
            arch = Str(gg, "architecture");
            long tot = Long(gg, "total");
            if (tot > 0) parameters = tot;
        }
        bool moe = LooksMoe(id, tags);
        bool supported = arch == null || supportedArchs == null || supportedArchs.Count == 0 || supportedArchs.Contains(arch);
        var (quants, sidecars) = GroupQuants(files, host, moe);
        return new HfRepoInfo(id, IsGated(r), license, arch, parameters, supported, moe, quants, sidecars);
    }

    private static readonly Regex SplitRx = new(@"-(\d{5})-of-(\d{5})\.gguf$", RegexOptions.IgnoreCase | RegexOptions.Compiled);
    private static readonly Regex QuantRx = new(
        @"(?:^|[-_.])((?:UD-)?(?:IQ\d_[A-Z0-9]+(?:_[A-Z0-9]+)?|Q\d_K(?:_[A-Z0-9]+)?|Q\d_\d|Q\d_[A-Z0-9]+|TQ\d_\d|MXFP4(?:_MOE)?|NVFP4|FP8|F16|BF16|F32))(?=[-_.]|$)",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    /// <summary>A side file that runs next to a quant instead of being one: vision projector, MTP head, drafter, imatrix.</summary>
    public static bool IsSidecar(string path)
    {
        string n = System.IO.Path.GetFileName(path).ToLowerInvariant();
        return n.StartsWith("mmproj") || n.Contains("mmproj-") || n.StartsWith("mtp-") || n.Contains("-mtp-") || n.Contains("dflash") || n.Contains("dspark") ||
               n.Contains("imatrix") || n.Contains("draft");
    }

    /// <summary>
    /// The same with the sizes of the repository known: a model with its draft block inside ("...-MTP-Q4_K_M.gguf") is a quant, a LoRA or a
    /// lookup table ("ngram/...") is not.
    /// </summary>
    public static bool IsSidecar(HfFile f, long largest)
    {
        string n = System.IO.Path.GetFileName(f.Path).ToLowerInvariant();
        if (f.Path.StartsWith("ngram/", StringComparison.OrdinalIgnoreCase)) return true;
        if (Regex.IsMatch(n, @"(?:^|[-_.])lora(?:[-_.]|$)") && f.Size < largest / 10) return true;
        // a drafter under a name of its own, beside a model many times its size; the first part of a split model can be as small
        if (f.Size > 0 && f.Size < largest / 40 && !SplitRx.IsMatch(f.Path)) return true;
        return IsSidecar(f.Path) && !(n.Contains("-mtp-") && !IsSidecar(n.Replace("-mtp-", "-")) && f.Size > largest / 4);
    }

    public static string QuantLabelOf(string path)
    {
        string stem = System.IO.Path.GetFileName(path);
        stem = SplitRx.Replace(stem, ".gguf");
        stem = Regex.Replace(stem, @"\.gguf$", "", RegexOptions.IgnoreCase);
        var ms = QuantRx.Matches(stem);
        if (ms.Count > 0) return ms[^1].Groups[1].Value.ToUpperInvariant().Replace("UD-", "UD-");
        // a quant folder (unsloth: UD-Q4_K_XL/...)
        string? dir = System.IO.Path.GetDirectoryName(path)?.Replace('\\', '/');
        if (!string.IsNullOrEmpty(dir))
        {
            var md = QuantRx.Match("-" + dir.Split('/').Last());
            if (md.Success) return md.Groups[1].Value.ToUpperInvariant();
        }
        return stem;
    }

    public static (IReadOnlyList<HfQuant> Quants, IReadOnlyList<HfFile> Sidecars) GroupQuants(IEnumerable<HfFile> files, HfHost host, bool moe)
    {
        var ggufs = files.Where(f => f.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)).ToList();
        long largest = ggufs.Count > 0 ? ggufs.Max(f => f.Size) : 0;
        var sidecars = ggufs.Where(f => IsSidecar(f, largest)).OrderBy(f => f.Path, StringComparer.OrdinalIgnoreCase).ToList();
        var groups = new Dictionary<string, List<HfFile>>(StringComparer.OrdinalIgnoreCase);
        foreach (var f in ggufs.Where(f => !IsSidecar(f, largest)))
        {
            string key = SplitRx.Replace(f.Path, ".gguf");
            if (!groups.TryGetValue(key, out var g)) groups[key] = g = new List<HfFile>();
            g.Add(f);
        }
        var quants = new List<HfQuant>();
        foreach (var (key, g) in groups)
        {
            var parts = g.OrderBy(f => f.Path, StringComparer.OrdinalIgnoreCase).ToList();
            // a split set is complete only with every part
            var m = SplitRx.Match(parts[0].Path);
            if (m.Success && int.TryParse(m.Groups[2].Value, out int nParts) && parts.Count != nParts)
            {
                // v9.8: one lookup table for every quant of the repository ("ngram/...-Q8_0.gguf"): it is the last part of each, under its name
                var table = ggufs.Where(f => f.Path.StartsWith("ngram/", StringComparison.OrdinalIgnoreCase)).OrderBy(f => f.Size).FirstOrDefault();
                string last = SplitRx.Replace(System.IO.Path.GetFileName(parts[0].Path), $"-{nParts:D5}-of-{nParts:D5}.gguf");
                if (table == null || parts.Count != nParts - 1 || parts.Any(p => p.Path.EndsWith(last, StringComparison.OrdinalIgnoreCase))) continue;
                parts.Add(table with { SaveAs = last });
            }
            long total = parts.Sum(p => Math.Max(0, p.Size));
            var (fit, note) = FitOf(total, host, moe);
            quants.Add(new HfQuant(key, QuantLabelOf(parts[0].Path), parts, total, fit, note));
        }
        quants.Sort((a, b) => a.TotalBytes.CompareTo(b.TotalBytes));
        return (quants, sidecars);
    }

    public static bool LooksMoe(string id, IEnumerable<string> tags) =>
        Regex.IsMatch(id, @"(?i)(?:^|[-_/])A\d+(?:\.\d+)?B(?:$|[-_])|moe|mixtral") ||
        tags.Any(t => t.Equals("moe", StringComparison.OrdinalIgnoreCase) || t.Contains("mixture", StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// Where a quant of this size runs on this PC: "gpu" (weights and a working margin in VRAM), "overload" (GPU + RAM),
    /// "ram" (CPU with the weights in RAM), "ssd" (a MoE that streams its experts from the SSD), "too_big"; "no_disk" when
    /// the models drive lacks the room.
    /// </summary>
    public static (string Fit, string Note) FitOf(long totalBytes, HfHost host, bool moe)
    {
        double gib = totalBytes / (1024.0 * 1024 * 1024);
        if (host.FreeDiskGib > 0 && gib + 1.0 > host.FreeDiskGib) return ("no_disk", $"needs {gib:F1} GB, {host.FreeDiskGib:F0} GB free");
        double vramGib = host.VramMib / 1024.0;
        double ramGib = host.TotalRamGib * 0.80;
        if (vramGib >= 3.5 && gib + 1.5 <= vramGib) return ("gpu", "fits in VRAM");
        if (vramGib >= 3.5 && gib <= ramGib + vramGib - 2.0) return ("overload", "GPU + RAM");
        if (gib <= ramGib - 2.0) return ("ram", "CPU, in RAM");
        if (moe && gib <= host.TotalRamGib * 4.0) return ("ssd", "experts from the SSD");
        return ("too_big", $"{gib:F1} GB is too large for this PC");
    }

    /// <summary>
    /// How well a quant of this size runs in each mode, from its size alone (the file is not on disk yet): "great",
    /// "good", "ok", "slow" or "no", with a short reason. Safe keeps the model within 16 GB of RAM (a MoE streams the
    /// rest of its experts from the SSD); OVERLOAD takes the RAM and the VRAM the PC has. Best names the mode to pick:
    /// Safe when it runs as well, since it leaves the PC its memory.
    /// </summary>
    public static (string Safe, string SafeNote, string Overload, string OverloadNote, string Best) ModeFitOf(long totalBytes, HfHost host, bool moe)
    {
        double gib = totalBytes / (1024.0 * 1024 * 1024);
        if (host.FreeDiskGib > 0 && gib + 1.0 > host.FreeDiskGib)
            return ("no", "not enough free disk", "no", "not enough free disk", "");
        double vram = host.VramMib / 1024.0;
        bool gpu = vram >= 3.5;
        double ramOv = host.TotalRamGib * 0.80;
        const double safeRam = 16.0;
        // a dense model reads all of its weights for each token: RAM bandwidth sets its speed
        static (string, string) Dense(double gibInRam, string where) =>
            gibInRam <= 4.0 ? ("good", where) : gibInRam <= 10.0 ? ("ok", where + ", reads all weights per token") : ("slow", where + ", reads all weights per token");

        (string L, string N) ov;
        if (gpu && gib + 1.5 <= vram) ov = ("great", "all in VRAM");
        else if (gib <= ramOv + (gpu ? vram - 2.0 : 0.0))
            ov = moe ? ("great", gpu ? "VRAM + RAM" : "all in RAM") : Dense(gib - (gpu ? vram - 2.0 : 0.0), gpu ? "VRAM + RAM" : "in RAM");
        else if (moe && gib <= host.TotalRamGib * 4.0) ov = ("slow", "experts from the SSD");
        else ov = ("no", "too large for this PC");

        (string L, string N) safe;
        if (gpu && gib + 1.5 <= vram) safe = ("great", "all in VRAM");
        else if (gib <= safeRam - 2.0) safe = moe ? ("great", "all in RAM") : Dense(gib, "in RAM");
        else if (moe && gib <= safeRam * 3.5) safe = ("ok", "hot experts in 16 GB, the rest from the SSD");
        else if (moe && gib <= host.TotalRamGib * 4.0) safe = ("slow", "most experts from the SSD");
        else safe = ("no", "over the 16 GB budget: use OVERLOAD");

        static int Rank(string l) => l switch { "great" => 4, "good" => 3, "ok" => 2, "slow" => 1, _ => 0 };
        string best = Rank(ov.L) > Rank(safe.L) ? "overload" : Rank(safe.L) > 0 ? "safe" : "";
        return (safe.L, safe.N, ov.L, ov.N, best);
    }

    /// <summary>v9.8: the start of a repository file, read as it is needed (its GGUF header).</summary>
    public Stream OpenHeader(string repoId, string path, long size, CancellationToken ct) => new HttpRangeStream(_http, ResolveUrl(repoId, path), size, ct);

    /// <summary>The download URL of a repository file (each path segment escaped).</summary>
    public static string ResolveUrl(string repoId, string path) =>
        $"{Host}/{repoId}/resolve/main/{string.Join('/', path.Split('/').Select(Uri.EscapeDataString))}";

    /// <summary>
    /// Downloads one file to destPath with resume from destPath.part and checks its SHA-256 when known. Progress gets
    /// (bytes done, bytes total, MB/s).
    /// </summary>
    public async Task DownloadFileAsync(string repoId, HfFile file, string destPath, Action<long, long, double> progress, CancellationToken ct)
    {
        string part = destPath + ".part";
        Directory.CreateDirectory(System.IO.Path.GetDirectoryName(destPath)!);
        if (LinkShared(destPath, file)) return;
        if (File.Exists(destPath) && (file.Size <= 0 || new FileInfo(destPath).Length == file.Size)) return;
        long existing = File.Exists(part) ? new FileInfo(part).Length : 0L;
        if (file.Size > 0 && existing > file.Size) { File.Delete(part); existing = 0; }

        using var req = new HttpRequestMessage(HttpMethod.Get, ResolveUrl(repoId, file.Path));
        req.Headers.UserAgent.ParseAdd($"mnemonic-desktop/{AppSettings.AppVersion.TrimStart('v')}");
        if (existing > 0) req.Headers.Range = new RangeHeaderValue(existing, null);
        using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        if (resp.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && existing > 0 && (file.Size <= 0 || existing == file.Size))
        {
            // the part is already complete
        }
        else
        {
            if (resp.StatusCode == HttpStatusCode.Unauthorized || resp.StatusCode == HttpStatusCode.Forbidden)
                throw new HttpRequestException("This file needs a Hugging Face account: download it on the website.");
            resp.EnsureSuccessStatusCode();
            bool resuming = resp.StatusCode == HttpStatusCode.PartialContent && existing > 0;
            long done = resuming ? existing : 0L;
            long total = file.Size > 0 ? file.Size : (resp.Content.Headers.ContentLength ?? 0) + done;
            await using (var src = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false))
            await using (var dst = new FileStream(part, resuming ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20, useAsync: true))
            {
                var buf = new byte[1 << 20];
                var sw = Stopwatch.StartNew();
                long session = 0, lastMs = -1000;
                while (true)
                {
                    int n = await src.ReadAsync(buf.AsMemory(0, buf.Length), ct).ConfigureAwait(false);
                    if (n == 0) break;
                    await dst.WriteAsync(buf.AsMemory(0, n), ct).ConfigureAwait(false);
                    done += n; session += n;
                    if (sw.ElapsedMilliseconds - lastMs >= 250)
                    {
                        lastMs = sw.ElapsedMilliseconds;
                        progress(done, Math.Max(total, done), sw.Elapsed.TotalSeconds > 0.05 ? session / 1048576.0 / sw.Elapsed.TotalSeconds : 0);
                    }
                }
            }
            if (file.Size > 0 && new FileInfo(part).Length != file.Size)
                throw new IOException($"Download of {file.Path} stopped early: the part file is kept for resume.");
        }
        if (!string.IsNullOrEmpty(file.Sha256) && file.Sha256!.Length == 64)
        {
            string got = await Sha256Async(part, ct).ConfigureAwait(false);
            if (!got.Equals(file.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                File.Delete(part);
                throw new IOException($"{file.Path}: checksum does not match, the file was deleted.");
            }
        }
        File.Move(part, destPath, overwrite: true);
    }

    public static async Task<string> Sha256Async(string path, CancellationToken ct)
    {
        await using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, useAsync: true);
        using var sha = SHA256.Create();
        byte[] hash = await sha.ComputeHashAsync(fs, ct).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    /// <summary>The local folder of a repository quant: &lt;models&gt;\hf\&lt;owner&gt;\&lt;repo&gt;.</summary>
    public static string LocalDir(string modelsDir, string repoId) =>
        System.IO.Path.Combine(modelsDir, "hf", repoId.Replace('/', System.IO.Path.DirectorySeparatorChar));

    public static string LocalPath(string modelsDir, string repoId, HfFile f) =>
        System.IO.Path.Combine(LocalDir(modelsDir, repoId), f.SaveAs ?? System.IO.Path.GetFileName(f.Path));

    /// <summary>
    /// v9.8: a part that several quants share and another one already brought: the same file under this quant's name too (a hard link,
    /// no second copy on the disk). False: there is none, it has to be downloaded.
    /// </summary>
    public static bool LinkShared(string dest, HfFile f)
    {
        if (f.SaveAs == null || f.Size <= 0 || File.Exists(dest) || File.Exists(dest + ".part")) return false;
        string tail = SplitRx.Match(f.SaveAs).Value;
        string? twin = tail.Length == 0 ? null : Directory.EnumerateFiles(System.IO.Path.GetDirectoryName(dest)!, "*" + tail)
            .FirstOrDefault(p => new FileInfo(p).Length == f.Size);
        return twin != null && OperatingSystem.IsWindows() && CreateHardLinkW(dest, twin, IntPtr.Zero);
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode, SetLastError = true)]
    [return: System.Runtime.InteropServices.MarshalAs(System.Runtime.InteropServices.UnmanagedType.Bool)]
    private static extern bool CreateHardLinkW(string link, string target, IntPtr security);

    private static string? Str(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static long Long(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt64(out long x) ? x : 0L;

    private static bool IsGated(JsonElement e) =>
        e.TryGetProperty("gated", out var g) && (g.ValueKind == JsonValueKind.True || (g.ValueKind == JsonValueKind.String && g.GetString() is "auto" or "manual"));
}
