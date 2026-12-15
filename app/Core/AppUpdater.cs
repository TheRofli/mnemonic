using System.Diagnostics;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;

namespace Mnemonic.App.Core;

public sealed record UpdateCheckResult(
    string CurrentVersion,
    string LatestVersion,
    bool UpdateAvailable,
    string ReleaseUrl,
    string ReleaseNotes,
    string? AssetName,
    string? AssetUrl,
    long AssetBytes,
    string? ChecksumUrl,
    string? Error = null
);

public sealed record UpdateProgress(
    string Stage, // "downloading" | "verifying" | "extracting" | "applying" | "error"
    double Percent,
    string Message
);

public sealed class AppUpdater
{
    private readonly HttpClient _http;
    private readonly string _apiUrl;

    public AppUpdater(HttpClient? httpClient = null, string? apiUrl = null)
    {
        _http = httpClient ?? new HttpClient { Timeout = TimeSpan.FromMinutes(15) };
        if (!_http.DefaultRequestHeaders.UserAgent.Any())
        {
            _http.DefaultRequestHeaders.UserAgent.ParseAdd($"mnemonic/{AppSettings.AppVersion.TrimStart('v')}");
        }
        _apiUrl = apiUrl ?? $"https://api.github.com/repos/{AppSettings.GitHubRepo}/releases/latest";
    }

    /// <summary>
    /// Compares semantic versions like "v5.4.1" and "v5.5.0". Returns &lt;0 if current &lt; latest, 0 if equal, &gt;0 if current &gt; latest.
    /// </summary>
    public static int CompareSemVer(string current, string latest)
    {
        var a = ParseVersionParts(current);
        var b = ParseVersionParts(latest);
        for (int i = 0; i < 3; i++)
        {
            int cmp = a[i].CompareTo(b[i]);
            if (cmp != 0) return cmp;
        }
        return 0;
    }

    private static int[] ParseVersionParts(string? v)
    {
        if (string.IsNullOrWhiteSpace(v)) return new[] { 0, 0, 0 };
        string cleaned = v.Trim().TrimStart('v', 'V');
        int dash = cleaned.IndexOf('-');
        if (dash >= 0) cleaned = cleaned[..dash];
        var parts = cleaned.Split('.');
        int[] res = { 0, 0, 0 };
        for (int i = 0; i < Math.Min(3, parts.Length); i++)
        {
            int.TryParse(parts[i], out res[i]);
        }
        return res;
    }

    public async Task<UpdateCheckResult> CheckForUpdateAsync(string currentVersion, CancellationToken ct)
    {
        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, _apiUrl);
            req.Headers.Accept.ParseAdd("application/vnd.github+json");
            using var resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                // Fallback for GitHub API HTTP 403/429 (shared VPN/NAT 60 req/hr rate limit):
                // Resolve latest tag directly via github.com/<repo>/releases/latest redirect (no API rate limit!).
                if (((int)resp.StatusCode == 403 || (int)resp.StatusCode == 429) &&
                    _apiUrl.Contains("api.github.com", StringComparison.OrdinalIgnoreCase))
                {
                    var fallback = await TryCheckViaWebRedirectAsync(currentVersion, ct).ConfigureAwait(false);
                    if (fallback != null) return fallback;
                }

                return new UpdateCheckResult(
                    currentVersion, currentVersion, false,
                    $"https://github.com/{AppSettings.GitHubRepo}/releases",
                    "", null, null, 0, null,
                    $"GitHub API HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase})");
            }

            string json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return ParseReleaseJson(currentVersion, json);
        }
        catch (Exception ex)
        {
            return new UpdateCheckResult(
                currentVersion, currentVersion, false,
                $"https://github.com/{AppSettings.GitHubRepo}/releases",
                "", null, null, 0, null,
                ex.Message);
        }
    }

    private async Task<UpdateCheckResult?> TryCheckViaWebRedirectAsync(string currentVersion, CancellationToken ct)
    {
        try
        {
            string latestWebUrl = $"https://github.com/{AppSettings.GitHubRepo}/releases/latest";
            using var req = new HttpRequestMessage(HttpMethod.Get, latestWebUrl);
            using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            string? finalUrl = resp.RequestMessage?.RequestUri?.ToString();
            if (string.IsNullOrWhiteSpace(finalUrl)) return null;

            const string marker = "/releases/tag/";
            int idx = finalUrl.IndexOf(marker, StringComparison.OrdinalIgnoreCase);
            if (idx < 0) return null;

            string tag = finalUrl[(idx + marker.Length)..].Trim().Trim('/');
            int qIdx = tag.IndexOfAny(new[] { '?', '#' });
            if (qIdx >= 0) tag = tag[..qIdx];
            if (string.IsNullOrWhiteSpace(tag)) return null;

            string zipName = $"mnemonic-win64-{tag}.zip";
            string zipUrl = $"https://github.com/{AppSettings.GitHubRepo}/releases/download/{tag}/{zipName}";
            string shaUrl = $"https://github.com/{AppSettings.GitHubRepo}/releases/download/{tag}/SHA256SUMS.txt";
            long zipBytes = 0;
            try
            {
                using var headReq = new HttpRequestMessage(HttpMethod.Head, zipUrl);
                using var headResp = await _http.SendAsync(headReq, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                if (headResp.IsSuccessStatusCode && headResp.Content.Headers.ContentLength is long cl && cl > 0)
                {
                    zipBytes = cl;
                }
            }
            catch { }

            bool newer = CompareSemVer(currentVersion, tag) < 0;
            return new UpdateCheckResult(
                CurrentVersion: currentVersion,
                LatestVersion: tag,
                UpdateAvailable: newer,
                ReleaseUrl: finalUrl,
                ReleaseNotes: $"mnemonic {tag} (resolved via GitHub web redirect — API rate limit bypassed).",
                AssetName: zipName,
                AssetUrl: zipUrl,
                AssetBytes: zipBytes,
                ChecksumUrl: shaUrl,
                Error: null
            );
        }
        catch
        {
            return null;
        }
    }

    public static UpdateCheckResult ParseReleaseJson(string currentVersion, string json)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        string tag = root.TryGetProperty("tag_name", out var tEl) ? (tEl.GetString() ?? currentVersion) : currentVersion;
        string htmlUrl = root.TryGetProperty("html_url", out var uEl)
            ? (uEl.GetString() ?? $"https://github.com/{AppSettings.GitHubRepo}/releases")
            : $"https://github.com/{AppSettings.GitHubRepo}/releases";
        string body = root.TryGetProperty("body", out var bEl) ? (bEl.GetString() ?? "") : "";

        string? zipName = null;
        string? zipUrl = null;
        long zipBytes = 0;
        string? shaUrl = null;

        if (root.TryGetProperty("assets", out var assets) && assets.ValueKind == JsonValueKind.Array)
        {
            foreach (var asset in assets.EnumerateArray())
            {
                string name = asset.TryGetProperty("name", out var nEl) ? (nEl.GetString() ?? "") : "";
                string dl = asset.TryGetProperty("browser_download_url", out var dEl) ? (dEl.GetString() ?? "") : "";
                long sz = asset.TryGetProperty("size", out var sEl) ? sEl.GetInt64() : 0;

                if (name.EndsWith(".zip", StringComparison.OrdinalIgnoreCase) &&
                    name.Contains("win64", StringComparison.OrdinalIgnoreCase))
                {
                    zipName = name;
                    zipUrl = dl;
                    zipBytes = sz;
                }
                else if (name.Equals("SHA256SUMS.txt", StringComparison.OrdinalIgnoreCase))
                {
                    shaUrl = dl;
                }
            }
        }

        bool newer = CompareSemVer(currentVersion, tag) < 0;
        return new UpdateCheckResult(
            CurrentVersion: currentVersion,
            LatestVersion: tag,
            UpdateAvailable: newer,
            ReleaseUrl: htmlUrl,
            ReleaseNotes: body.Length > 2400 ? body[..2400] + "..." : body,
            AssetName: zipName,
            AssetUrl: zipUrl,
            AssetBytes: zipBytes,
            ChecksumUrl: shaUrl,
            Error: null
        );
    }

    public async Task<string> DownloadAndStageAsync(
        UpdateCheckResult info,
        IProgress<UpdateProgress>? progress,
        CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(info.AssetUrl) || string.IsNullOrWhiteSpace(info.AssetName))
        {
            throw new InvalidOperationException("No portable Windows x64 zip asset attached to this release.");
        }

        string root = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "mnemonic", "updates");
        string zipPath = Path.Combine(root, info.AssetName);
        string stageDir = Path.Combine(root, "staged_" + info.LatestVersion.TrimStart('v'));

        Directory.CreateDirectory(root);
        if (File.Exists(zipPath)) File.Delete(zipPath);
        if (Directory.Exists(stageDir)) Directory.Delete(stageDir, recursive: true);

        progress?.Report(new UpdateProgress("downloading", 0, $"Downloading {info.AssetName}..."));
        using (var resp = await _http.GetAsync(info.AssetUrl, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false))
        {
            resp.EnsureSuccessStatusCode();
            long total = resp.Content.Headers.ContentLength ?? info.AssetBytes;
            await using var src = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
            await using var dst = new FileStream(zipPath, FileMode.Create, FileAccess.Write, FileShare.None, 262144, useAsync: true);
            byte[] buf = new byte[262144];
            long done = 0;
            int read;
            var lastRep = Stopwatch.StartNew();
            while ((read = await src.ReadAsync(buf, ct).ConfigureAwait(false)) > 0)
            {
                await dst.WriteAsync(buf.AsMemory(0, read), ct).ConfigureAwait(false);
                done += read;
                if (lastRep.ElapsedMilliseconds >= 150)
                {
                    double pct = total > 0 ? Math.Min(99.0, 100.0 * done / total) : 0.0;
                    progress?.Report(new UpdateProgress("downloading", pct, $"Downloading {done / (1024.0 * 1024.0):F1} / {Math.Max(done, total) / (1024.0 * 1024.0):F1} MB"));
                    lastRep.Restart();
                }
            }
            if (total > 0 && done < total)
            {
                throw new IOException($"Incomplete update download ({done}/{total} bytes).");
            }
        }

        if (!string.IsNullOrWhiteSpace(info.ChecksumUrl))
        {
            progress?.Report(new UpdateProgress("verifying", 100, "Verifying SHA-256 checksum..."));
            string sums = await _http.GetStringAsync(info.ChecksumUrl, ct).ConfigureAwait(false);
            string? expected = FindExpectedSha256(sums, info.AssetName);
            if (!string.IsNullOrWhiteSpace(expected))
            {
                string actual = await ComputeSha256Async(zipPath, ct).ConfigureAwait(false);
                if (!actual.Equals(expected, StringComparison.OrdinalIgnoreCase))
                {
                    File.Delete(zipPath);
                    throw new InvalidDataException($"SHA-256 mismatch on {info.AssetName}!");
                }
            }
        }

        progress?.Report(new UpdateProgress("extracting", 100, "Extracting update package..."));
        ZipFile.ExtractToDirectory(zipPath, stageDir, overwriteFiles: true);
        File.Delete(zipPath);

        // Support either flat archive (mnemonic.exe at root) or single top-level folder (mnemonic-win64/mnemonic.exe)
        string payloadDir = stageDir;
        if (!File.Exists(Path.Combine(payloadDir, "mnemonic.exe")))
        {
            var subDirs = Directory.GetDirectories(stageDir);
            if (subDirs.Length == 1 && File.Exists(Path.Combine(subDirs[0], "mnemonic.exe")))
            {
                payloadDir = subDirs[0];
            }
            else
            {
                throw new InvalidDataException("Downloaded archive does not contain mnemonic.exe.");
            }
        }

        return payloadDir;
    }

    public static void LaunchSwapScriptAndExit(string stagedPayloadDir, string installDir, int currentPid)
    {
        string scriptPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "mnemonic", "updates", "apply_update.cmd");

        string src = stagedPayloadDir.TrimEnd('\\');
        string dst = installDir.TrimEnd('\\');
        string exe = Path.Combine(dst, "mnemonic.exe");

        var cmdLines = new[]
        {
            "@echo off",
            "setlocal",
            ":waitloop",
            $"tasklist /FI \"PID eq {currentPid}\" 2>nul | find \"{currentPid}\" >nul",
            "if not errorlevel 1 (",
            "  ping -n 2 127.0.0.1 >nul",
            "  goto waitloop",
            ")",
            $"robocopy \"{src}\" \"{dst}\" /E /IS /IT /R:6 /W:1 /NFL /NDL /NJH /NJS /NP >nul",
            "ie4uinit.exe -show >nul 2>&1",
            $"start \"\" \"{exe}\" --show",
            $"rmdir /s /q \"{Path.GetDirectoryName(src) ?? src}\" >nul 2>&1",
            "del \"%~f0\" >nul 2>&1",
        };
        string cmd = string.Join("\r\n", cmdLines) + "\r\n";

        File.WriteAllText(scriptPath, cmd, new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        var psi = new ProcessStartInfo
        {
            FileName = "cmd.exe",
            Arguments = $"/c \"{scriptPath}\"",
            UseShellExecute = false,
            CreateNoWindow = true,
            WindowStyle = ProcessWindowStyle.Hidden,
        };
        Process.Start(psi);
    }

    public static string? FindExpectedSha256(string sha256SumsContent, string fileName)
    {
        foreach (var raw in sha256SumsContent.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
        {
            var parts = raw.Trim().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2)
            {
                string fname = parts[^1].TrimStart('*');
                if (fname.Equals(fileName, StringComparison.OrdinalIgnoreCase) && parts[0].Length == 64)
                {
                    return parts[0];
                }
            }
        }
        return null;
    }

    private static async Task<string> ComputeSha256Async(string path, CancellationToken ct)
    {
        await using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 262144, useAsync: true);
        byte[] hash = await SHA256.HashDataAsync(fs, ct).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }
}
