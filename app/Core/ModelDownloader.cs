using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Runtime.InteropServices;

namespace Mnemonic.App.Core;

public sealed record DownloadProgress(
    string ModelId,
    int FileIndex,
    int FileCount,
    string FileName,
    long BytesDone,
    long BytesTotal,
    double MegabytesPerSec,
    string Stage, // "downloading" | "optimizing_e5" | "done" | "error" | "cancelled"
    string Message
);

public sealed class ModelDownloader
{
    private readonly HttpClient _http;
    private readonly Func<string, long> _freeSpaceProvider;
    private readonly Func<string, IReadOnlyList<string>, IDictionary<string, string>, CancellationToken, Task<int>> _quantizeRunner;

    public ModelDownloader(
        HttpClient? http = null,
        Func<string, long>? freeSpaceProvider = null,
        Func<string, IReadOnlyList<string>, IDictionary<string, string>, CancellationToken, Task<int>>? quantizeRunner = null)
    {
        _http = http ?? new HttpClient { Timeout = Timeout.InfiniteTimeSpan };
        _freeSpaceProvider = freeSpaceProvider ?? GetDriveFreeSpaceBytes;
        _quantizeRunner = quantizeRunner ?? RunQuantizeProcessAsync;
    }

    public async Task DownloadAndOptimizeAsync(
        CatalogModelSpec spec,
        string modelsDir,
        string quantizeExePath,
        bool optimizeE5,
        int threads,
        IProgress<DownloadProgress> progress,
        CancellationToken ct,
        string targetQuant = "q4")
    {
        string modelDir = Path.Combine(modelsDir, spec.Id);
        Directory.CreateDirectory(modelDir);

        bool wantQ3 = string.Equals(targetQuant, "q3", StringComparison.OrdinalIgnoreCase);
        string? existingQ4 = FindLocalQ4Base(spec, modelDir);

        if (!(wantQ3 && existingQ4 != null))
        {
            // Pre-flight free disk space check (accounting for bytes already downloaded in modelDir)
            long alreadyOnDisk = 0;
            foreach (var f in spec.Files)
            {
                string full = Path.Combine(modelDir, f.FileName);
                string part = full + ".part";
                if (File.Exists(full)) alreadyOnDisk += new FileInfo(full).Length;
                else if (File.Exists(part)) alreadyOnDisk += new FileInfo(part).Length;
            }
            double requiredGib = optimizeE5 && spec.SupportsE5 ? spec.PeakDiskGib : spec.DownloadGib;
            long requiredBytes = Math.Max(0L, (long)(requiredGib * 1024.0 * 1024.0 * 1024.0) - alreadyOnDisk);
            long availBytes = _freeSpaceProvider(modelDir);
            if (availBytes < requiredBytes)
            {
                double availGib = availBytes / (1024.0 * 1024.0 * 1024.0);
                double needGib = requiredBytes / (1024.0 * 1024.0 * 1024.0);
                throw new IOException($"Not enough free disk space on {Path.GetPathRoot(Path.GetFullPath(modelDir))}: need {needGib:F1} GiB, only {availGib:F1} GiB available.");
            }

            // Download every file in spec with HTTP Range resume
            for (int i = 0; i < spec.Files.Count; i++)
            {
                ct.ThrowIfCancellationRequested();
                var f = spec.Files[i];
                string destPath = Path.Combine(modelDir, f.FileName);
                if (File.Exists(destPath) && new FileInfo(destPath).Length > 0)
                {
                    long sz = new FileInfo(destPath).Length;
                    progress.Report(new DownloadProgress(spec.Id, i + 1, spec.Files.Count, f.FileName, sz, sz, 0, "downloading", "Already downloaded"));
                    continue;
                }
                await DownloadSingleFileAsync(spec.Id, i + 1, spec.Files.Count, f, destPath, progress, ct).ConfigureAwait(false);
            }

            // Safe atomic post-download E5 / draft optimization
            if (optimizeE5 && spec.SupportsE5)
            {
                await RunPostOptimizationAsync(spec, modelDir, quantizeExePath, threads, progress, ct).ConfigureAwait(false);
            }
        }

        if (wantQ3)
        {
            await BuildQ3VariantAsync(spec, modelDir, quantizeExePath, threads, progress, ct).ConfigureAwait(false);
        }

        progress.Report(new DownloadProgress(spec.Id, spec.Files.Count, spec.Files.Count, spec.DisplayName, 1, 1, 0, "done", "Ready"));
    }

    private static string? FindLocalQ4Base(CatalogModelSpec spec, string modelDir)
    {
        string[] cands = spec.Id switch
        {
            "minicpm5" => new[] { "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf" },
            "lfm25" => new[] { "LFM2.5-24B-A2B-Q4_K_E5.gguf", "LFM2.5-24B-A2B-Q4_K_M.gguf" },
            "flint11" => new[] { "Flint-v1.1-Q4_K_M.gguf" },
            "qwen4" => new[] { "qwen4_e5_v2a-00001-of-00002.gguf", "qwen4_e5-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" },
            _ => Array.Empty<string>(),
        };
        foreach (var f in cands)
        {
            string p = Path.Combine(modelDir, f);
            if (File.Exists(p)) return p;
        }
        return null;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool CreateHardLinkW(string lpFileName, string lpExistingFileName, IntPtr lpSecurityAttributes);

    private async Task BuildQ3VariantAsync(
        CatalogModelSpec spec,
        string modelDir,
        string quantizeExePath,
        int threads,
        IProgress<DownloadProgress> progress,
        CancellationToken ct)
    {
        string? src = FindLocalQ4Base(spec, modelDir);
        if (src == null) throw new FileNotFoundException($"Base Q4 GGUF not found in {modelDir} to build Q3_K.");

        var env = new Dictionary<string, string>(StringComparer.Ordinal) { ["LLAMA_QUANT_NO_MMAP"] = "1" };
        int qThreads = Math.Clamp(threads, 2, 12);

        if (spec.Id == "qwen4")
        {
            string s1Out = Path.Combine(modelDir, "qwen4_e6_q3k-00001-of-00002.gguf");
            string s2Out = Path.Combine(modelDir, "qwen4_e6_q3k-00002-of-00002.gguf");
            if (File.Exists(s1Out) && File.Exists(s2Out)) return;

            string s2Src = src.Replace("-00001-of-00002", "-00002-of-00002");
            string tmpPrefix = Path.Combine(modelDir, "qwen4_q3k_tmp");
            string s1Tmp = Path.Combine(modelDir, "qwen4_q3k_tmp-00001-of-00002.gguf");
            TryDelete(s1Tmp);
            progress.Report(new DownloadProgress(spec.Id, 1, 1, "Qwen4 E6 Q3_K", 0, 1, 0, "optimizing_e5", "Building Qwen4 E6 Q3_K (_exps -> Q3_K, keeping Q4 intact)..."));
            env["LLAMA_QUANT_SKIP_UNCHANGED_SPLITS"] = "1";
            var qArgs = new[]
            {
                "--allow-requantize", "--keep-split",
                "--tensor-type", @"ffn_.*_exps\.weight$=q3_k",
                src, tmpPrefix, "COPY", qThreads.ToString(),
            };
            int rc = await _quantizeRunner(quantizeExePath, qArgs, env, ct).ConfigureAwait(false);
            if (rc != 0 || !File.Exists(s1Tmp)) { TryDelete(s1Tmp); throw new IOException($"Q3_K build failed (rc={rc})."); }
            _ = GgufInspector.Inspect(s1Tmp);
            File.Move(s1Tmp, s1Out, overwrite: true);
            if (!File.Exists(s2Out) && File.Exists(s2Src))
            {
                if (!CreateHardLinkW(s2Out, s2Src, IntPtr.Zero)) File.Copy(s2Src, s2Out, overwrite: true);
            }
            return;
        }

        string dstName = spec.Id switch
        {
            "minicpm5" => "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf",
            "lfm25" => "LFM2.5-24B-A2B-Q3_K_exps.gguf",
            "flint11" => "Flint-v1.1-Q3_K_exps.gguf",
            _ => Path.GetFileNameWithoutExtension(src) + "-Q3_K_exps.gguf",
        };
        string dst = Path.Combine(modelDir, dstName);
        if (File.Exists(dst)) return;
        string tmp = dst + ".e6tmp";
        TryDelete(tmp);
        progress.Report(new DownloadProgress(spec.Id, 1, 1, $"{spec.DisplayName} Q3_K", 0, 1, 0, "optimizing_e5", $"Building {spec.DisplayName} Q3_K (_exps -> Q3_K, keeping Q4 intact)..."));
        var args = new[]
        {
            "--allow-requantize",
            "--tensor-type", @"ffn_.*_exps\.weight$=q3_k",
            src, tmp, "COPY", qThreads.ToString(),
        };
        int code = await _quantizeRunner(quantizeExePath, args, env, ct).ConfigureAwait(false);
        if (code != 0 || !File.Exists(tmp)) { TryDelete(tmp); throw new IOException($"Q3_K build failed (rc={code})."); }
        _ = GgufInspector.Inspect(tmp);
        File.Move(tmp, dst, overwrite: true);
    }

    private async Task DownloadSingleFileAsync(
        string modelId,
        int fileIndex,
        int fileCount,
        CatalogModelFile file,
        string destPath,
        IProgress<DownloadProgress> progress,
        CancellationToken ct)
    {
        string partPath = destPath + ".part";
        long existing = File.Exists(partPath) ? new FileInfo(partPath).Length : 0L;

        using var req = new HttpRequestMessage(HttpMethod.Get, file.Url);
        req.Headers.UserAgent.ParseAdd($"mnemonic-desktop/{AppSettings.AppVersion.TrimStart('v')}");
        if (existing > 0)
        {
            req.Headers.Range = new RangeHeaderValue(existing, null);
        }

        using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);

        if (resp.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && existing > 0)
        {
            // .part already contains complete file
            File.Move(partPath, destPath, overwrite: true);
            return;
        }

        resp.EnsureSuccessStatusCode();

        bool resuming = resp.StatusCode == HttpStatusCode.PartialContent && existing > 0;
        long bytesDone = resuming ? existing : 0L;
        long? serverExpectedTotal = resp.Content.Headers.ContentRange?.Length
            ?? (resp.Content.Headers.ContentLength.HasValue ? bytesDone + resp.Content.Headers.ContentLength.Value : null);
        long totalBytes = serverExpectedTotal ?? file.ExpectedBytes;

        var fileMode = resuming ? FileMode.Append : FileMode.Create;
        await using (var src = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false))
        await using (var dst = new FileStream(partPath, fileMode, FileAccess.Write, FileShare.None, 262144, useAsync: true))
        {
            var buf = new byte[262144];
            var sw = Stopwatch.StartNew();
            long sessionBytes = 0;
            long lastReportMs = -500;

            while (true)
            {
                int read = await src.ReadAsync(buf.AsMemory(0, buf.Length), ct).ConfigureAwait(false);
                if (read == 0) break;
                await dst.WriteAsync(buf.AsMemory(0, read), ct).ConfigureAwait(false);
                bytesDone += read;
                sessionBytes += read;

                long nowMs = sw.ElapsedMilliseconds;
                if (nowMs - lastReportMs >= 200 || bytesDone >= totalBytes)
                {
                    lastReportMs = nowMs;
                    double mbps = sw.Elapsed.TotalSeconds > 0.05
                        ? (sessionBytes / (1024.0 * 1024.0)) / sw.Elapsed.TotalSeconds
                        : 0.0;
                    progress.Report(new DownloadProgress(
                        modelId, fileIndex, fileCount, file.FileName, bytesDone, Math.Max(totalBytes, bytesDone),
                        Math.Round(mbps, 1), "downloading", $"Downloading {file.FileName}"));
                }
            }
            await dst.FlushAsync(ct).ConfigureAwait(false);
        }

        if (serverExpectedTotal.HasValue && bytesDone < serverExpectedTotal.Value)
        {
            throw new IOException($"Download truncated for {file.FileName} ({bytesDone}/{serverExpectedTotal.Value} bytes) — .part preserved for resume.");
        }

        File.Move(partPath, destPath, overwrite: true);
    }

    private async Task RunPostOptimizationAsync(
        CatalogModelSpec spec,
        string modelDir,
        string quantizeExePath,
        int threads,
        IProgress<DownloadProgress> progress,
        CancellationToken ct)
    {
        var env = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["LLAMA_QUANT_NO_MMAP"] = "1",
        };
        int qThreads = Math.Clamp(threads, 2, 12);

        if (spec.Id == "minicpm5")
        {
            string src = Path.Combine(modelDir, "MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
            string tmp = Path.Combine(modelDir, "MiniCPM5-15B-A2.5B-Q4_K_exps.e5tmp.gguf");
            string dst = Path.Combine(modelDir, "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf");
            if (!File.Exists(src) || File.Exists(dst)) return;

            progress.Report(new DownloadProgress(spec.Id, 1, 1, "E5 C2", 0, 1, 0, "optimizing_e5", "Optimizing MiniCPM5 (E5 C2: -536 MiB)..."));
            var args = new[]
            {
                "--allow-requantize",
                "--tensor-type", @"ffn_down_exps\.weight$=q4_k",
                src, tmp, "COPY", qThreads.ToString(),
            };
            await RunValidatedQuantizeSwapAsync(quantizeExePath, args, env, src, tmp, dst, ct).ConfigureAwait(false);
        }
        else if (spec.Id == "lfm25")
        {
            // 1. Compress DSpark draft F16 -> Q4_K_M (618 -> 183 MiB)
            string dSrc = Path.Combine(modelDir, "LFM2.5-24B-A2B-DSpark-F16.gguf");
            string dTmp = Path.Combine(modelDir, "LFM2.5-24B-A2B-DSpark-Q4_K_M.e5tmp.gguf");
            string dDst = Path.Combine(modelDir, "LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf");
            if (File.Exists(dSrc) && !File.Exists(dDst))
            {
                progress.Report(new DownloadProgress(spec.Id, 2, 2, "DSpark Q4", 0, 1, 0, "optimizing_e5", "Compressing DSpark draft F16 -> Q4_K_M (183 MiB)..."));
                var dArgs = new[] { "--allow-requantize", dSrc, dTmp, "Q4_K_M", qThreads.ToString() };
                await RunValidatedQuantizeSwapAsync(quantizeExePath, dArgs, env, dSrc, dTmp, dDst, ct).ConfigureAwait(false);
            }

            // 2. Auto-E5 C2 on main LFM2.5: 18 Q6_K ffn_down_exps -> Q4_K (-891 MiB, PPL -0.49%, +21% SSD!)
            string mSrc = Path.Combine(modelDir, "LFM2.5-24B-A2B-Q4_K_M.gguf");
            string mTmp = Path.Combine(modelDir, "LFM2.5-24B-A2B-Q4_K_E5.e5tmp.gguf");
            string mDst = Path.Combine(modelDir, "LFM2.5-24B-A2B-Q4_K_E5.gguf");
            if (File.Exists(mSrc) && !File.Exists(mDst))
            {
                progress.Report(new DownloadProgress(spec.Id, 1, 2, "LFM2.5 E5", 0, 1, 0, "optimizing_e5", "Optimizing LFM2.5 (E5 C2: -891 MiB, +21% SSD)..."));
                var mArgs = new[]
                {
                    "--allow-requantize",
                    "--tensor-type", @"ffn_down_exps\.weight$=q4_k",
                    mSrc, mTmp, "COPY", qThreads.ToString(),
                };
                await RunValidatedQuantizeSwapAsync(quantizeExePath, mArgs, env, mSrc, mTmp, mDst, ct).ConfigureAwait(false);
            }
        }
        else if (spec.Id == "qwen4")
        {
            // 1. Compress MTP Q8_0 -> Q4_0
            string mtpSrc = Path.Combine(modelDir, "mtp-Qwen4-35B-A3B-Q8_0.gguf");
            string mtpTmp = Path.Combine(modelDir, "mtp-Qwen4-35B-A3B-Q4_0.e5tmp.gguf");
            string mtpDst = Path.Combine(modelDir, "mtp-Qwen4-35B-A3B-Q4_0.gguf");
            if (File.Exists(mtpSrc) && !File.Exists(mtpDst))
            {
                progress.Report(new DownloadProgress(spec.Id, 3, 3, "MTP Q4_0", 0, 1, 0, "optimizing_e5", "Compressing Qwen4 MTP sidecar Q8_0 -> Q4_0..."));
                var mArgs = new[] { "--allow-requantize", mtpSrc, mtpTmp, "Q4_0", qThreads.ToString() };
                await RunValidatedQuantizeSwapAsync(quantizeExePath, mArgs, env, mtpSrc, mtpTmp, mtpDst, ct).ConfigureAwait(false);
            }

            // 2. Optimize split-1 via E5 V2a into a staging prefix so cancellation/abort never leaves corrupt final filename!
            string s1Src = Path.Combine(modelDir, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
            string s2Src = Path.Combine(modelDir, "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf");
            string tmpPrefix = Path.Combine(modelDir, "qwen4_e5_tmp");
            string s1Tmp = Path.Combine(modelDir, "qwen4_e5_tmp-00001-of-00002.gguf");
            string s1Out = Path.Combine(modelDir, "qwen4_e5-00001-of-00002.gguf");
            string s2Out = Path.Combine(modelDir, "qwen4_e5-00002-of-00002.gguf");
            if (File.Exists(s1Src) && File.Exists(s2Src) && !File.Exists(s1Out))
            {
                TryDelete(s1Tmp);
                progress.Report(new DownloadProgress(spec.Id, 1, 3, "Qwen4 E5 V2a", 0, 1, 0, "optimizing_e5", "Optimizing Qwen4 dense weights (E5 V2a: -617 MiB)..."));
                env["LLAMA_QUANT_SKIP_UNCHANGED_SPLITS"] = "1";
                var qArgs = new[]
                {
                    "--allow-requantize",
                    "--keep-split",
                    "--output-tensor-type", "q6_k",
                    "--tensor-type", @"^blk\.([0-9]|[1-3][0-9])\.(attn_qkv_gate|attn_q|ffn_(gate|up|down)_shexp)\.weight$=q4_k",
                    s1Src, tmpPrefix, "COPY", qThreads.ToString(),
                };
                try
                {
                    int rc = await _quantizeRunner(quantizeExePath, qArgs, env, ct).ConfigureAwait(false);
                    if (rc == 0 && File.Exists(s1Tmp))
                    {
                        _ = GgufInspector.Inspect(s1Tmp);
                        File.Move(s1Tmp, s1Out, overwrite: true);
                        File.Move(s2Src, s2Out, overwrite: true);
                        File.Delete(s1Src);
                    }
                    else
                    {
                        TryDelete(s1Tmp);
                    }
                }
                catch
                {
                    TryDelete(s1Tmp);
                    throw;
                }
            }
        }
    }

    private async Task RunValidatedQuantizeSwapAsync(
        string quantizeExePath,
        IReadOnlyList<string> args,
        IDictionary<string, string> env,
        string srcPath,
        string tmpPath,
        string dstPath,
        CancellationToken ct)
    {
        TryDelete(tmpPath);
        int rc;
        try
        {
            rc = await _quantizeRunner(quantizeExePath, args, env, ct).ConfigureAwait(false);
        }
        catch
        {
            TryDelete(tmpPath);
            throw;
        }
        if (rc != 0 || !File.Exists(tmpPath))
        {
            TryDelete(tmpPath);
            return; // Keep original GGUF intact on any quantize failure
        }

        try
        {
            // Validate GGUF header before atomic swap & source deletion!
            _ = GgufInspector.Inspect(tmpPath);
            File.Move(tmpPath, dstPath, overwrite: true);
            File.Delete(srcPath);
        }
        catch
        {
            TryDelete(tmpPath);
        }
    }

    private static async Task<int> RunQuantizeProcessAsync(
        string exePath,
        IReadOnlyList<string> args,
        IDictionary<string, string> env,
        CancellationToken ct)
    {
        if (!File.Exists(exePath)) return -1;
        using var job = new Win32JobObject();
        var psi = new ProcessStartInfo
        {
            FileName = exePath,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var a in args) psi.ArgumentList.Add(a);
        foreach (var kv in env) psi.Environment[kv.Key] = kv.Value;

        using var proc = Process.Start(psi);
        if (proc == null) return -1;
        job.AssignProcess(proc);

        var drainOut = proc.StandardOutput.ReadToEndAsync(ct);
        var drainErr = proc.StandardError.ReadToEndAsync(ct);
        try
        {
            await proc.WaitForExitAsync(ct).ConfigureAwait(false);
            await Task.WhenAll(drainOut, drainErr).ConfigureAwait(false);
            return proc.ExitCode;
        }
        catch (OperationCanceledException)
        {
            try { if (!proc.HasExited) proc.Kill(entireProcessTree: true); } catch { }
            throw;
        }
    }

    private static long GetDriveFreeSpaceBytes(string path)
    {
        try
        {
            string root = Path.GetPathRoot(Path.GetFullPath(path)) ?? @"C:\";
            return new DriveInfo(root).AvailableFreeSpace;
        }
        catch
        {
            return 0;
        }
    }

    private static void TryDelete(string path)
    {
        try { if (File.Exists(path)) File.Delete(path); } catch { }
    }
}
