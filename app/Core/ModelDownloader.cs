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

        if (string.Equals(targetQuant, "q2", StringComparison.OrdinalIgnoreCase) && spec.Q2Files is { Count: > 0 })
        {
            // v9.1: a published third quant (Qwen3.8-Flash-Next UD-Q2_K_XL), downloaded as is
            double q2DlGib = spec.Q2DownloadGib > 0 ? spec.Q2DownloadGib : spec.DownloadGib;
            await DownloadFileSetAsync(spec.Id, spec.Q2Files, modelDir, q2DlGib, progress, ct).ConfigureAwait(false);
            progress.Report(new DownloadProgress(spec.Id, spec.Q2Files.Count, spec.Q2Files.Count, spec.DisplayName, 1, 1, 0, "done", "Ready"));
            return;
        }

        bool wantQ3 = string.Equals(targetQuant, "q3", StringComparison.OrdinalIgnoreCase);
        bool hasDirectHfQ3 = spec.Q3Files is { Count: > 0 };
        bool isPrecalibratedQ3 = hasDirectHfQ3 && spec.Q3Files![0].FileName.Contains("imatrix", StringComparison.OrdinalIgnoreCase);
        string? existingQ4 = FindLocalQ4Base(spec, modelDir);
        bool hadQ4Before = existingQ4 != null;

        if (wantQ3 && isPrecalibratedQ3)
        {
            // Pre-calibrated imatrix-protected Q3 (e.g. mneme-1 Q3_K_M-imatrix-prot: Q6_K always-active + Q4_K ffn_down_exps + Q3_K gate/up):
            // NEVER requantize locally (would destroy imatrix calibration and protected Q4_K down_exps!).
            double q3DlGib = spec.Q3DownloadGib > 0 ? spec.Q3DownloadGib : spec.DownloadGib;
            await DownloadFileSetAsync(spec.Id, spec.Q3Files!, modelDir, q3DlGib, progress, ct).ConfigureAwait(false);
            string imxPath = Path.Combine(modelDir, spec.Q3Files![0].FileName);
            if (File.Exists(imxPath))
            {
                _ = GgufInspector.Inspect(imxPath);
                // Clean up obsolete broken pre-imatrix Q3 files if present in the same folder
                foreach (string legacy in new[]
                {
                    "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf",
                    "mneme-1-15B-A2.5B-preview-Q3_K_exps.prof",
                    "mneme-1-15B-A2.5B-preview-Q3_K_M.gguf",
                    "mneme-1-15B-A2.5B-preview-Q3_K_M.prof",
                    Path.Combine("E5_work", "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf"),
                })
                {
                    string lp = Path.Combine(modelDir, legacy);
                    if (!string.Equals(lp, imxPath, StringComparison.OrdinalIgnoreCase)) TryDelete(lp);
                }
            }
            progress.Report(new DownloadProgress(spec.Id, spec.Q3Files!.Count, spec.Q3Files.Count, spec.DisplayName, 1, 1, 0, "done", "Ready"));
            return;
        }

        if (wantQ3 && hadQ4Before && optimizeE5)
        {
            // Fast local path: Q4 is already installed -> convert local Q4 to E6 Q3_K (0 download, keeps Q4 intact)
            await BuildQ3VariantAsync(spec, modelDir, quantizeExePath, threads, optimizeE5, deleteSourceAfter: false, srcOverride: existingQ4, progress, ct).ConfigureAwait(false);
            progress.Report(new DownloadProgress(spec.Id, 1, 1, spec.DisplayName, 1, 1, 0, "done", "Ready"));
            return;
        }

        if (wantQ3 && hasDirectHfQ3)
        {
            // Download HF Q3 directly (smaller download + quantized from BF16/imatrix directly)
            double q3DlGib = spec.Q3DownloadGib > 0 ? spec.Q3DownloadGib : spec.DownloadGib;
            double reqGib = optimizeE5 ? (q3DlGib + (spec.Q3FinalDiskGib > 0 ? spec.Q3FinalDiskGib : q3DlGib * 0.85)) : q3DlGib;
            await DownloadFileSetAsync(spec.Id, spec.Q3Files!, modelDir, reqGib, progress, ct).ConfigureAwait(false);

            if (optimizeE5 && spec.SupportsE5)
            {
                string hfQ3Main = Path.Combine(modelDir, spec.Q3Files![0].FileName);
                await BuildQ3VariantAsync(spec, modelDir, quantizeExePath, threads, optimizeE5: true, deleteSourceAfter: true, srcOverride: hfQ3Main, progress, ct).ConfigureAwait(false);
            }
            progress.Report(new DownloadProgress(spec.Id, spec.Q3Files!.Count, spec.Q3Files.Count, spec.DisplayName, 1, 1, 0, "done", "Ready"));
            return;
        }

        if (!(wantQ3 && hadQ4Before))
        {
            double requiredGib = (wantQ3 || (optimizeE5 && spec.SupportsE5)) ? spec.PeakDiskGib : spec.DownloadGib;
            await DownloadFileSetAsync(spec.Id, spec.Files, modelDir, requiredGib, progress, ct).ConfigureAwait(false);

            // For Q4 target: run E5 post-optimization now (replaces raw Q4_K_M atomically).
            // For Q3 target (models without HF Q3 like MiniCPM5): BuildQ3VariantAsync converts Q4 -> E6 Q3_K in one pass and deletes temp Q4.
            if (!wantQ3 && optimizeE5 && spec.SupportsE5)
            {
                await RunPostOptimizationAsync(spec, modelDir, quantizeExePath, threads, progress, ct).ConfigureAwait(false);
            }
        }

        if (wantQ3)
        {
            await BuildQ3VariantAsync(spec, modelDir, quantizeExePath, threads, optimizeE5, deleteSourceAfter: !hadQ4Before, srcOverride: null, progress, ct).ConfigureAwait(false);
        }

        progress.Report(new DownloadProgress(spec.Id, spec.Files.Count, spec.Files.Count, spec.DisplayName, 1, 1, 0, "done", "Ready"));
    }

    private async Task DownloadFileSetAsync(
        string modelId,
        IReadOnlyList<CatalogModelFile> files,
        string modelDir,
        double requiredGib,
        IProgress<DownloadProgress> progress,
        CancellationToken ct)
    {
        // Pre-flight free disk space check (accounting for bytes already downloaded in modelDir, and for shards that another
        // quant of the model already holds: those are linked, not downloaded)
        var spec = ModelCatalog.FindSpec(modelId);
        long alreadyOnDisk = 0;
        foreach (var f in files)
        {
            string full = Path.Combine(modelDir, f.FileName);
            string part = full + ".part";
            if (File.Exists(full)) alreadyOnDisk += new FileInfo(full).Length;
            else if (spec != null && FindSharedCopy(spec, f, modelDir, full) != null) alreadyOnDisk += f.ExpectedBytes;
            else if (File.Exists(part)) alreadyOnDisk += new FileInfo(part).Length;
        }
        long requiredBytes = Math.Max(0L, (long)(requiredGib * 1024.0 * 1024.0 * 1024.0) - alreadyOnDisk);
        long availBytes = _freeSpaceProvider(modelDir);
        if (availBytes < requiredBytes)
        {
            double availGib = availBytes / (1024.0 * 1024.0 * 1024.0);
            double needGib = requiredBytes / (1024.0 * 1024.0 * 1024.0);
            throw new IOException($"Not enough free disk space on {Path.GetPathRoot(Path.GetFullPath(modelDir))}: need {needGib:F1} GiB, only {availGib:F1} GiB available.");
        }

        // Download every file with HTTP Range resume
        for (int i = 0; i < files.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            var f = files[i];
            string destPath = Path.Combine(modelDir, f.FileName);
            if (File.Exists(destPath) && new FileInfo(destPath).Length > 0)
            {
                long sz = new FileInfo(destPath).Length;
                progress.Report(new DownloadProgress(modelId, i + 1, files.Count, f.FileName, sz, sz, 0, "downloading", "Already downloaded"));
                continue;
            }
            string? shared = spec != null ? FindSharedCopy(spec, f, modelDir, destPath) : null;
            if (shared != null && CreateHardLinkW(destPath, shared, IntPtr.Zero))
            {
                // the same bytes as in the other quant (Qwen3.8's Engram table): a hard link, 0 bytes downloaded or written
                progress.Report(new DownloadProgress(modelId, i + 1, files.Count, f.FileName, f.ExpectedBytes, f.ExpectedBytes, 0, "downloading",
                    "Linked from the installed quant"));
                continue;
            }
            await DownloadSingleFileAsync(modelId, i + 1, files.Count, f, destPath, progress, ct).ConfigureAwait(false);
        }
    }

    /// <summary>
    /// v9.1: an installed copy of a shard that every quant of the model shares (<see cref="ModelCatalog.IsSharedAcrossQuants"/>),
    /// in the model folder or one of its quant folders, on the same volume and of the expected size; null if none.
    /// </summary>
    public static string? FindSharedCopy(CatalogModelSpec spec, CatalogModelFile file, string modelDir, string destPath)
    {
        if (!ModelCatalog.IsSharedAcrossQuants(spec, file) || !Directory.Exists(modelDir)) return null;
        string pattern;
        if (ModelCatalog.IsOptionalFile(file))
        {
            // the MTP head has no quant tag: the same name in the model folder or one of its folders (MTP/, a quant folder)
            pattern = file.FileName;
        }
        else
        {
            // the shard's name without the quant tag: "Qwen3.8-Flash-Next-" ... "-00004-of-00004.gguf"
            int dash = file.FileName.IndexOf("-UD-", StringComparison.Ordinal);
            int tail = file.FileName.LastIndexOf("-0000", StringComparison.Ordinal);
            if (dash <= 0 || tail <= dash) return null;
            pattern = file.FileName[..dash] + "*" + file.FileName[tail..];
        }
        string destRoot = Path.GetPathRoot(Path.GetFullPath(destPath)) ?? "";
        IEnumerable<string> candidates;
        try
        {
            candidates = Directory.EnumerateFiles(modelDir, pattern, SearchOption.TopDirectoryOnly)
                .Concat(Directory.EnumerateDirectories(modelDir).SelectMany(d => Directory.EnumerateFiles(d, pattern, SearchOption.TopDirectoryOnly)));
        }
        catch
        {
            return null;
        }
        foreach (string c in candidates)
        {
            try
            {
                if (string.Equals(Path.GetFullPath(c), Path.GetFullPath(destPath), StringComparison.OrdinalIgnoreCase)) continue;
                if (!string.Equals(Path.GetPathRoot(Path.GetFullPath(c)), destRoot, StringComparison.OrdinalIgnoreCase)) continue;
                if (new FileInfo(c).Length == file.ExpectedBytes) return Path.GetFullPath(c);
            }
            catch { }
        }
        return null;
    }

    /// <summary>
    /// Deletes ONLY the files belonging to the specified quantization ("q4" or "q3").
    /// Leaves the other quantization completely intact (including NTFS hardlinked split-2 on Qwen4).
    /// Cleans up prompt cache and removes the model directory only when no installed or partial files remain.
    /// </summary>
    public static (bool DeletedAny, bool OtherQuantKept) DeleteQuantFiles(CatalogModelSpec spec, string modelsDir, string quant)
    {
        string modelDir = Path.Combine(modelsDir, spec.Id);
        if (!Directory.Exists(modelDir)) return (false, false);

        bool delQ3 = string.Equals(quant, "q3", StringComparison.OrdinalIgnoreCase);
        bool delQ2 = string.Equals(quant, "q2", StringComparison.OrdinalIgnoreCase) && spec.Q2Files is { Count: > 0 };
        string delQuant = spec.Arch == "nanbeige" ? "q4" : (delQ2 ? "q2" : delQ3 ? "q3" : "q4");
        var targets = GetQuantFileNames(spec, delQuant);
        // v9.1: with a third quant, "the other quant" is any of the others (a hard-linked shared shard keeps its other link)
        var otherTargets = spec.Arch == "nanbeige" ? Array.Empty<string>()
            : new[] { "q4", "q3", "q2" }.Where(q => q != delQuant && (q != "q2" || spec.Q2Files is { Count: > 0 }))
                .SelectMany(q => GetQuantFileNames(spec, q)).ToArray();

        bool deletedAny = false;
        foreach (string rel in targets)
        {
            string full = Path.Combine(modelDir, rel);
            if (File.Exists(full))
            {
                TryDelete(full);
                deletedAny = true;
            }
            string prof = Path.ChangeExtension(full, ".prof");
            if (!string.IsNullOrEmpty(prof) && File.Exists(prof)) TryDelete(prof);
            string part = full + ".part";
            if (File.Exists(part))
            {
                TryDelete(part);
                deletedAny = true;
            }
        }

        // Check whether the other quant still exists in modelDir
        bool otherExists = otherTargets.Any(rel => File.Exists(Path.Combine(modelDir, rel)));
        bool anyPartRemains = Directory.EnumerateFiles(modelDir, "*.part", SearchOption.TopDirectoryOnly).Any();

        if (!otherExists && !anyPartRemains)
        {
            try { Directory.Delete(modelDir, recursive: true); } catch { }
            return (deletedAny, false);
        }

        return (deletedAny, otherExists);
    }

    /// <summary>
    /// Deletes in-progress/paused partial downloads (.part, temp quantize outputs, and incomplete raw split files)
    /// without touching any already-complete installed quantization. Returns total freed bytes.
    /// </summary>
    public static long DiscardPartialDownloads(CatalogModelSpec spec, string modelsDir)
    {
        string modelDir = Path.Combine(modelsDir, spec.Id);
        if (!Directory.Exists(modelDir)) return 0L;

        long freed = 0L;
        // 1. Delete all *.part and temporary quantize artifacts
        foreach (string pattern in new[] { "*.part", "*.e5tmp*", "*.e6tmp*", "*_tmp*.gguf" })
        {
            foreach (string f in Directory.EnumerateFiles(modelDir, pattern, SearchOption.TopDirectoryOnly))
            {
                freed += DeleteAndCount(f);
            }
        }

        // 2. For multi-split models (e.g. Qwen4), if one split finished while the other was cancelled (.part deleted above),
        //    delete the orphaned single split so the user doesn't lose 22 GB to an unusable half-download.
        foreach (var fileSet in new[] { spec.Files, spec.Q3Files, spec.Q2Files })
        {
            if (fileSet == null || fileSet.Count < 2) continue;
            // an optional file (the MTP head) never makes an install incomplete, and is not deleted with it
            var paths = fileSet.Where(f => !ModelCatalog.IsOptionalFile(f)).Select(f => Path.Combine(modelDir, f.FileName)).ToList();
            bool allPresent = paths.All(File.Exists);
            if (!allPresent)
            {
                foreach (string p in paths) freed += DeleteAndCount(p);
            }
        }

        // 3. Remove empty folder if nothing remains
        bool anyFilesLeft = Directory.EnumerateFileSystemEntries(modelDir).Any();
        if (!anyFilesLeft)
        {
            try { Directory.Delete(modelDir, recursive: false); } catch { }
        }
        return freed;
    }

    private static IReadOnlyList<string> GetQuantFileNames(CatalogModelSpec spec, string quant)
    {
        bool isQ3 = string.Equals(quant, "q3", StringComparison.OrdinalIgnoreCase);
        return (spec.Id.ToLowerInvariant(), isQ3) switch
        {
            ("minicpm5", false) => new[] { "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", Path.Combine("E5_work", "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf") },
            ("minicpm5", true) => new[] { "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf", "MiniCPM5-15B-A2.5B-Q3_K_M.gguf", Path.Combine("E5_work", "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf") },
            ("mneme1", false) => new[] { "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf", "mneme-1-15B-A2.5B-preview-Q4_K_M.gguf", Path.Combine("E5_work", "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf") },
            ("mneme1", true) => new[] { "mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf", "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf", "mneme-1-15B-A2.5B-preview-Q3_K_M.gguf", Path.Combine("E5_work", "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf") },
            ("nanbeige43", _) => new[]
            {
                "Nanbeige4.3-3B-Q4_K_M.gguf",
                "Nanbeige4.3-3B-Q6_K.gguf",
                "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf",
                "Nanbeige4.3-3B-DFlash2-Q8_0.gguf",
            },
            ("qwen4", false) => new[]
            {
                "qwen4_e5_v2a-00001-of-00002.gguf", "qwen4_e5_v2a-00002-of-00002.gguf",
                "qwen4_e5-00001-of-00002.gguf", "qwen4_e5-00002-of-00002.gguf",
                Path.Combine("E5_work", "qwen4_e5-00001-of-00002.gguf"), Path.Combine("E5_work", "qwen4_e5-00002-of-00002.gguf"),
                "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                Path.Combine("UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"), Path.Combine("UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"),
            },
            ("qwen4", true) => new[]
            {
                "qwen4_e6_q3k-00001-of-00002.gguf", "qwen4_e6_q3k-00002-of-00002.gguf",
                Path.Combine("E5_work", "qwen4_e6_q3k-00001-of-00002.gguf"), Path.Combine("E5_work", "qwen4_e6_q3k-00002-of-00002.gguf"),
                "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                Path.Combine("UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"), Path.Combine("UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"),
            },
            ("qwen38-flash-next", _) => Enumerable.Range(1, 4).SelectMany(i =>
            {
                string tag = string.Equals(quant, "q2", StringComparison.OrdinalIgnoreCase) ? "UD-Q2_K_XL" : isQ3 ? "UD-Q3_K_XL" : "UD-Q4_K_XL";
                return new[] { $"Qwen3.8-Flash-Next-{tag}-0000{i}-of-00004.gguf", Path.Combine(tag, $"Qwen3.8-Flash-Next-{tag}-0000{i}-of-00004.gguf") };
            }).ToArray(),
            _ => spec.Files.Select(f => f.FileName).ToArray(),
        };
    }

    private static long DeleteAndCount(string path)
    {
        if (!File.Exists(path)) return 0L;
        long len = 0L;
        try { len = new FileInfo(path).Length; } catch { }
        TryDelete(path);
        return File.Exists(path) ? 0L : len;
    }

    private static string? FindLocalQ4Base(CatalogModelSpec spec, string modelDir)
    {
        string[] cands = spec.Id switch
        {
            "minicpm5" => new[] { "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf" },
            "mneme1" => new[] { "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf", "mneme-1-15B-A2.5B-preview-Q4_K_M.gguf" },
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
        bool optimizeE5,
        bool deleteSourceAfter,
        string? srcOverride,
        IProgress<DownloadProgress> progress,
        CancellationToken ct)
    {
        string? src = srcOverride ?? FindLocalQ4Base(spec, modelDir);
        if (src == null || !File.Exists(src)) throw new FileNotFoundException($"Base GGUF not found in {modelDir} to build Q3_K.");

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
            string note = deleteSourceAfter
                ? "Optimizing Qwen4 E6 Q3_K (_exps -> Q3_K, removing temp base after)..."
                : "Building Qwen4 E6 Q3_K (_exps -> Q3_K, keeping Q4 intact)...";
            progress.Report(new DownloadProgress(spec.Id, 1, 1, "Qwen4 E6 Q3_K", 0, 1, 0, "optimizing_e5", note));
            env["LLAMA_QUANT_SKIP_UNCHANGED_SPLITS"] = "1";
            string srcName = Path.GetFileName(src);
            bool srcNeedsV2aDense = srcName.Contains("UD-Q4_K_M", StringComparison.OrdinalIgnoreCase)
                || srcName.Contains("UD-Q3_K_XL", StringComparison.OrdinalIgnoreCase);
            var qArgs = new List<string> { "--allow-requantize", "--keep-split" };
            if (optimizeE5 && srcNeedsV2aDense)
            {
                // Single-pass E5 V2a dense + E6 Q3_K experts: saves intermediate write and keeps all 41 dense layers under 2.5 GB VRAM
                qArgs.Add("--output-tensor-type");
                qArgs.Add("q6_k");
                qArgs.Add("--tensor-type");
                qArgs.Add(@"^blk\.([0-9]|[1-3][0-9])\.(attn_qkv_gate|attn_q|ffn_(gate|up|down)_shexp)\.weight$=q4_k");
            }
            qArgs.Add("--tensor-type");
            qArgs.Add(@"ffn_.*_exps\.weight$=q3_k");
            qArgs.Add(src);
            qArgs.Add(tmpPrefix);
            qArgs.Add("COPY");
            qArgs.Add(qThreads.ToString());
            int rc = await _quantizeRunner(quantizeExePath, qArgs, env, ct).ConfigureAwait(false);
            if (rc != 0 || !File.Exists(s1Tmp)) { TryDelete(s1Tmp); throw new IOException($"Q3_K build failed (rc={rc})."); }
            _ = GgufInspector.Inspect(s1Tmp);
            File.Move(s1Tmp, s1Out, overwrite: true);
            if (!File.Exists(s2Out) && File.Exists(s2Src))
            {
                if (!CreateHardLinkW(s2Out, s2Src, IntPtr.Zero)) File.Copy(s2Src, s2Out, overwrite: true);
            }
            if (deleteSourceAfter)
            {
                // Safe: s2Out is an NTFS hardlink (or copy) of s2Src, so deleting s2Src keeps s2Out intact
                TryDelete(src);
                if (!string.Equals(s2Src, s2Out, StringComparison.OrdinalIgnoreCase)) TryDelete(s2Src);
            }
            return;
        }

        string dstName = spec.Id switch
        {
            "minicpm5" => "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf",
            "mneme1" => "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf",
            _ => Path.GetFileNameWithoutExtension(src) + "-Q3_K_exps.gguf",
        };
        string dst = Path.Combine(modelDir, dstName);
        if (File.Exists(dst)) return;
        string tmp = dst + ".e6tmp";
        TryDelete(tmp);
        string msg = deleteSourceAfter
            ? $"Optimizing {spec.DisplayName} E6 Q3_K (_exps -> Q3_K, removing temp base after)..."
            : $"Building {spec.DisplayName} E6 Q3_K (_exps -> Q3_K, keeping Q4 intact)...";
        progress.Report(new DownloadProgress(spec.Id, 1, 1, $"{spec.DisplayName} Q3_K", 0, 1, 0, "optimizing_e5", msg));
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
        if (deleteSourceAfter)
        {
            TryDelete(src);
        }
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

        if (spec.Id == "minicpm5" || spec.Id == "mneme1")
        {
            string stem = spec.Id == "mneme1" ? "mneme-1-15B-A2.5B-preview" : "MiniCPM5-15B-A2.5B";
            string src = Path.Combine(modelDir, $"{stem}-Q4_K_M.gguf");
            string tmp = Path.Combine(modelDir, $"{stem}-Q4_K_exps.e5tmp.gguf");
            string dst = Path.Combine(modelDir, $"{stem}-Q4_K_exps.gguf");
            if (!File.Exists(src) || File.Exists(dst)) return;

            progress.Report(new DownloadProgress(spec.Id, 1, 1, "E5 C2", 0, 1, 0, "optimizing_e5", $"Optimizing {spec.DisplayName} (E5 C2: -536 MiB)..."));
            var args = new[]
            {
                "--allow-requantize",
                "--tensor-type", @"ffn_down_exps\.weight$=q4_k",
                src, tmp, "COPY", qThreads.ToString(),
            };
            await RunValidatedQuantizeSwapAsync(quantizeExePath, args, env, src, tmp, dst, ct).ConfigureAwait(false);
        }
        else if (spec.Id == "qwen4")
        {
            // (no MTP sidecar to compress since v6.8.9: the model drafts with its own MTP block)
            // Optimize split-1 via E5 V2a into a staging prefix so cancellation/abort never leaves corrupt final filename!
            string s1Src = Path.Combine(modelDir, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
            string s2Src = Path.Combine(modelDir, "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf");
            string tmpPrefix = Path.Combine(modelDir, "qwen4_e5_tmp");
            string s1Tmp = Path.Combine(modelDir, "qwen4_e5_tmp-00001-of-00002.gguf");
            string s1Out = Path.Combine(modelDir, "qwen4_e5-00001-of-00002.gguf");
            string s2Out = Path.Combine(modelDir, "qwen4_e5-00002-of-00002.gguf");
            if (File.Exists(s1Src) && File.Exists(s2Src) && !File.Exists(s1Out))
            {
                TryDelete(s1Tmp);
                progress.Report(new DownloadProgress(spec.Id, 1, 1, "Qwen4 E5 V2a", 0, 1, 0, "optimizing_e5", "Optimizing Qwen4 dense weights (E5 V2a: -617 MiB)..."));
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
