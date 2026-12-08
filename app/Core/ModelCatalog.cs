namespace Mnemonic.App.Core;

public sealed record CatalogModelFile(
    string Role,        // "main" | "split2" | "draft"
    string FileName,
    string Url,
    long ExpectedBytes
);

public sealed record CatalogModelSpec(
    string Id,
    string DisplayName,
    string Badge,
    string Subtitle,
    string Arch,
    double DownloadGib,
    double FinalDiskGib,
    double PeakDiskGib,
    bool SupportsE5,
    string E5Description,
    IReadOnlyList<CatalogModelFile> Files
);

public sealed record CatalogModelStatus(
    CatalogModelSpec Spec,
    bool IsInstalled,
    bool IsOptimizedE5,
    string? InstalledPath,
    string? DraftPath,
    long PartialBytes,
    GgufModelInfo? InspectedInfo,
    string SelectedQuant = "q4",
    bool HasQ4Base = false
);

public static class ModelCatalog
{
    public static IReadOnlyList<CatalogModelSpec> CuratedModels { get; } = new[]
    {
        new CatalogModelSpec(
            Id: "minicpm5",
            DisplayName: "MiniCPM5-15B-A2.5B",
            Badge: "20+ TOK/S ON SSD · 4–6 GB RAM",
            Subtitle: "Best all-rounder for 16 GB PCs · 160 experts · 4-core zero-lag",
            Arch: "minicpm5_moe",
            DownloadGib: 8.49,
            FinalDiskGib: 7.97,
            PeakDiskGib: 16.5,
            SupportsE5: true,
            E5Description: "E5 C2: 13 ffn_down_exps -> Q4_K (-536 MiB, ΔPPL +0.40%, +12% speed)",
            Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                    Url: "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                    ExpectedBytes: 9_116_000_000L
                ),
            }
        ),
        new CatalogModelSpec(
            Id: "lfm25",
            DisplayName: "LFM2.5-24B-A2B",
            Badge: "100% LOSSLESS · 24B / 2.3B ACTIVE",
            Subtitle: "E5 Q4 + DSpark draft · 11.5–18.2 tok/s · <5 ms 128K KV",
            Arch: "lfm2moe",
            DownloadGib: 14.15,
            FinalDiskGib: 12.84,
            PeakDiskGib: 26.8,
            SupportsE5: true,
            E5Description: "E5 C2: 18 ffn_down_exps -> Q4_K (-891 MiB, PPL -0.49%, +21% SSD) + DSpark Q4",
            Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "LFM2.5-24B-A2B-Q4_K_M.gguf",
                    Url: "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/resolve/main/LFM2.5-24B-A2B-Q4_K_M.gguf",
                    ExpectedBytes: 14_527_000_000L
                ),
                new CatalogModelFile(
                    Role: "draft",
                    FileName: "LFM2.5-24B-A2B-DSpark-F16.gguf",
                    Url: "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF/resolve/main/LFM2.5-24B-A2B-DSpark-F16.gguf",
                    ExpectedBytes: 663_500_000L
                ),
            }
        ),
        new CatalogModelSpec(
            Id: "flint11",
            DisplayName: "Flint v1.1 (40B-A2.5B)",
            Badge: "256K CODING MoE · 6–8 GB RAM",
            Subtitle: "Recursive 40B/2.5B · 35 SWA + 14 NoPE · 256K native · Apache 2.0",
            Arch: "flint",
            DownloadGib: 21.78,
            FinalDiskGib: 21.78,
            PeakDiskGib: 21.8,
            SupportsE5: false,
            E5Description: "AMAX_SKIP + Naive1L built-in (+19% free lossless speedup, dense Q8_0 preserved)",
            Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "Flint-v1.1-Q4_K_M.gguf",
                    Url: "https://huggingface.co/ggml-org/Flint-v1.1-GGUF/resolve/main/Flint-v1.1-Q4_K_M.gguf",
                    ExpectedBytes: 23_386_000_000L
                ),
            }
        ),
        new CatalogModelSpec(
            Id: "qwen4",
            DisplayName: "Qwen4-35B-A3B (57B)",
            Badge: "FLAGSHIP 57B · FITS IN 8 GB RAM",
            Subtitle: "35B MoE + 20B Engram + native MTP · up to 10.0 tok/s Turbo Q4 · 5 ms 128K KV",
            Arch: "qwen4exp",
            DownloadGib: 34.64,
            FinalDiskGib: 33.1,
            PeakDiskGib: 56.5,
            SupportsE5: true,
            E5Description: "E5 V2a (-617 MiB, PPL -0.89%) + MTP Q4_0 (1.00 GiB)",
            Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                    Url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                    ExpectedBytes: 23_664_000_000L
                ),
                new CatalogModelFile(
                    Role: "split2",
                    FileName: "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                    Url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                    ExpectedBytes: 11_520_000_000L
                ),
                new CatalogModelFile(
                    Role: "draft",
                    FileName: "mtp-Qwen4-35B-A3B-Q8_0.gguf",
                    Url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
                    ExpectedBytes: 2_007_000_000L
                ),
            }
        ),
    };

    public static CatalogModelSpec? FindSpec(string id) =>
        CuratedModels.FirstOrDefault(m => string.Equals(m.Id, id, StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// Returns exact measured architectural specs for curated models BEFORE they are downloaded,
    /// enabling live hardware-matched RAM slider bounds & Lossless/Balanced speed previews.
    /// </summary>
    public static (GgufModelInfo Info, string? PreviewDraftName) BuildPreviewGgufInfo(CatalogModelSpec spec, bool assumeE5 = true, string quant = "q4")
    {
        var (info, draft) = BuildPreviewQ4Info(spec, assumeE5);
        if (string.Equals(quant, "q3", StringComparison.OrdinalIgnoreCase) && info.RoutedBytes > 0)
        {
            // Measured E6 Q3_K (_exps -> Q3_K, dense preserved): routed tensors shrink by ~27% (0.73x)
            long routedQ3 = (long)(info.RoutedBytes * 0.73);
            long totalQ3 = routedQ3 + info.DenseBytes + info.LazyBytes;
            long routedActive = Math.Max(0L, info.ActiveBytesPerTok - info.DenseBytes);
            long activeQ3 = info.DenseBytes + (long)(routedActive * 0.73);
            return (info with { TotalBytes = totalQ3, RoutedBytes = routedQ3, ActiveBytesPerTok = activeQ3 }, draft);
        }
        return (info, draft);
    }

    private static (GgufModelInfo Info, string? PreviewDraftName) BuildPreviewQ4Info(CatalogModelSpec spec, bool assumeE5)
    {
        return spec.Id.ToLowerInvariant() switch
        {
            "minicpm5" => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: "minicpm5_moe",
                    Name: spec.DisplayName,
                    NLayer: 28,
                    NEmbd: 2048,
                    NExperts: 160,
                    KTrain: 16,
                    FfnExpDim: 512,
                    NKvHeads: 2,
                    HeadDim: 128,
                    TotalBytes: assumeE5 ? 8_560_000_000L : 9_116_000_000L,
                    RoutedBytes: assumeE5 ? 7_660_000_000L : 8_214_000_000L,
                    DenseBytes: assumeE5 ? 880_000_000L : 890_000_000L,
                    LazyBytes: 0L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: assumeE5 ? 1_450_000_000L : 1_575_000_000L,
                    HasRouterBias: true,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L,
                    NAttnLayers: 28,
                    MaxContext: 524288),
                null
            ),
            "lfm25" => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: "lfm2moe",
                    Name: spec.DisplayName,
                    NLayer: 40,
                    NEmbd: 2048,
                    NExperts: 64,
                    KTrain: 4,
                    FfnExpDim: 1536,
                    NKvHeads: 8,
                    HeadDim: 64,
                    TotalBytes: assumeE5 ? 13_590_000_000L : 14_527_000_000L,
                    RoutedBytes: assumeE5 ? 12_915_000_000L : 13_850_000_000L,
                    DenseBytes: 675_000_000L,
                    LazyBytes: 0L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: assumeE5 ? 1_450_000_000L : 1_650_000_000L,
                    HasRouterBias: true,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L,
                    NAttnLayers: 10,
                    MaxContext: 131072),
                assumeE5 ? "LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf" : "LFM2.5-24B-A2B-DSpark-F16.gguf"
            ),
            "flint11" => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: "flint",
                    Name: spec.DisplayName,
                    NLayer: 49,
                    NEmbd: 2048,
                    NExperts: 256,
                    KTrain: 6,
                    FfnExpDim: 512,
                    NKvHeads: 4,
                    HeadDim: 128,
                    TotalBytes: 23_386_000_000L,
                    RoutedBytes: 21_292_000_000L,
                    DenseBytes: 2_094_000_000L,
                    LazyBytes: 0L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: 2_250_000_000L,
                    HasRouterBias: false,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L,
                    NAttnLayers: 14,
                    MaxContext: 262144),
                null
            ),
            "qwen4" => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: "qwen4exp",
                    Name: spec.DisplayName,
                    NLayer: 40,
                    NEmbd: 2048,
                    NExperts: 256,
                    KTrain: 8,
                    FfnExpDim: 512,
                    NKvHeads: 2,
                    HeadDim: 256,
                    TotalBytes: assumeE5 ? 34_550_000_000L : 35_184_000_000L,
                    RoutedBytes: assumeE5 ? 20_300_000_000L : 20_900_000_000L,
                    DenseBytes: 2_700_000_000L,
                    LazyBytes: 11_520_000_000L,
                    BlkNextnBytes: 590_000_000L,
                    ActiveBytesPerTok: assumeE5 ? 2_900_000_000L : 3_150_000_000L,
                    HasRouterBias: false,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L,
                    NAttnLayers: 10,
                    MaxContext: 1048576),
                assumeE5 ? "mtp-Qwen4-35B-A3B-Q4_0-65k.gguf" : "mtp-Qwen4-35B-A3B-Q8_0.gguf"
            ),
            _ => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: spec.Arch,
                    Name: spec.DisplayName,
                    NLayer: 32,
                    NEmbd: 2048,
                    NExperts: 64,
                    KTrain: 8,
                    FfnExpDim: 512,
                    NKvHeads: 4,
                    HeadDim: 128,
                    TotalBytes: (long)(spec.FinalDiskGib * 1024 * 1024 * 1024),
                    RoutedBytes: (long)(spec.FinalDiskGib * 0.85 * 1024 * 1024 * 1024),
                    DenseBytes: (long)(spec.FinalDiskGib * 0.15 * 1024 * 1024 * 1024),
                    LazyBytes: 0L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: 1_800_000_000L,
                    HasRouterBias: false,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L),
                null
            ),
        };
    }

    public static List<CatalogModelStatus> Scan(
        string modelsDir,
        IEnumerable<string>? extraSearchRoots = null,
        IDictionary<string, string>? modelQuants = null)
    {
        var roots = new List<string>();
        if (!string.IsNullOrWhiteSpace(modelsDir)) roots.Add(modelsDir);
        if (extraSearchRoots != null)
        {
            foreach (var r in extraSearchRoots)
            {
                if (!string.IsNullOrWhiteSpace(r) && !roots.Contains(r, StringComparer.OrdinalIgnoreCase))
                {
                    roots.Add(r);
                }
            }
        }

        var results = new List<CatalogModelStatus>();
        foreach (var spec in CuratedModels)
        {
            string quant = (modelQuants != null && modelQuants.TryGetValue(spec.Id, out var q) &&
                            string.Equals(q, "q3", StringComparison.OrdinalIgnoreCase)) ? "q3" : "q4";
            results.Add(ProbeSpec(spec, roots, quant));
        }
        return results;
    }

    private static CatalogModelStatus ProbeSpec(CatalogModelSpec spec, IReadOnlyList<string> roots, string quant)
    {
        string? q4Main = null;
        string? q3Main = null;
        string? installedDraft = null;
        bool q4IsE5 = false;
        long partialBytes = 0;

        foreach (var root in roots)
        {
            string sub = Path.Combine(root, spec.Id);
            if (!Directory.Exists(sub)) continue;

            if (spec.Id == "minicpm5")
            {
                q3Main ??= FirstExisting(
                    Path.Combine(sub, "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf"),
                    Path.Combine(sub, "E5_work", "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf"));
                if (q4Main == null)
                {
                    var c2 = FirstExisting(
                        Path.Combine(sub, "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"),
                        Path.Combine(sub, "E5_work", "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"));
                    if (c2 != null) { q4Main = c2; q4IsE5 = true; }
                    else q4Main = FirstExisting(Path.Combine(sub, "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"));
                }
            }
            else if (spec.Id == "lfm25")
            {
                q3Main ??= FirstExisting(Path.Combine(sub, "LFM2.5-24B-A2B-Q3_K_exps.gguf"));
                if (q4Main == null)
                {
                    var e5 = FirstExisting(Path.Combine(sub, "LFM2.5-24B-A2B-Q4_K_E5.gguf"));
                    var main = e5 ?? FirstExisting(Path.Combine(sub, "LFM2.5-24B-A2B-Q4_K_M.gguf"));
                    if (main != null)
                    {
                        q4Main = main;
                        installedDraft ??= FirstExisting(
                            Path.Combine(sub, "LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf"),
                            Path.Combine(sub, "LFM2.5-24B-A2B-DSpark-F16.gguf"));
                        q4IsE5 = e5 != null || (installedDraft != null && installedDraft.Contains("Q4_K_M", StringComparison.OrdinalIgnoreCase));
                    }
                }
                installedDraft ??= FirstExisting(
                    Path.Combine(sub, "LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf"),
                    Path.Combine(sub, "LFM2.5-24B-A2B-DSpark-F16.gguf"));
            }
            else if (spec.Id == "flint11")
            {
                q3Main ??= FirstExisting(Path.Combine(sub, "Flint-v1.1-Q3_K_exps.gguf"));
                q4Main ??= FirstExisting(Path.Combine(sub, "Flint-v1.1-Q4_K_M.gguf"));
            }
            else if (spec.Id == "qwen4")
            {
                if (q3Main == null)
                {
                    var q3s1 = FirstExisting(
                        Path.Combine(sub, "qwen4_e6_q3k-00001-of-00002.gguf"),
                        Path.Combine(sub, "E5_work", "qwen4_e6_q3k-00001-of-00002.gguf"));
                    var q3s2 = q3s1 != null
                        ? Path.Combine(Path.GetDirectoryName(q3s1)!, Path.GetFileName(q3s1).Replace("-00001-of-00002", "-00002-of-00002"))
                        : null;
                    if (q3s1 != null && q3s2 != null && File.Exists(q3s2)) q3Main = q3s1;
                }
                if (q4Main == null)
                {
                    var e5s1 = FirstExisting(
                        Path.Combine(sub, "qwen4_e5_v2a-00001-of-00002.gguf"),
                        Path.Combine(sub, "qwen4_e5-00001-of-00002.gguf"),
                        Path.Combine(sub, "E5_work", "qwen4_e5-00001-of-00002.gguf"));
                    var e5s2 = e5s1 != null
                        ? Path.Combine(Path.GetDirectoryName(e5s1)!, Path.GetFileName(e5s1).Replace("-00001-of-00002", "-00002-of-00002"))
                        : null;
                    if (e5s1 != null && e5s2 != null && File.Exists(e5s2))
                    {
                        q4Main = e5s1;
                        q4IsE5 = true;
                    }
                    else
                    {
                        var s1 = FirstExisting(
                            Path.Combine(sub, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
                            Path.Combine(sub, "UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"));
                        var s2 = s1 != null
                            ? Path.Combine(Path.GetDirectoryName(s1)!, "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf")
                            : null;
                        if (s1 != null && s2 != null && File.Exists(s2)) q4Main = s1;
                    }
                }
                installedDraft ??= FirstExisting(
                    Path.Combine(sub, "MTP", "mtp-Qwen4-35B-A3B-Q4_0-65k.gguf"),
                    Path.Combine(sub, "mtp-Qwen4-35B-A3B-Q4_0-65k.gguf"),
                    Path.Combine(sub, "MTP", "mtp-Qwen4-35B-A3B-Q4_0.gguf"),
                    Path.Combine(sub, "mtp-Qwen4-35B-A3B-Q4_0.gguf"),
                    Path.Combine(sub, "MTP", "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
                    Path.Combine(sub, "mtp-Qwen4-35B-A3B-Q8_0.gguf"));
            }
        }

        string? installedMain = quant == "q3" ? q3Main : q4Main;
        bool isE5 = quant == "q3" ? (q3Main != null) : q4IsE5;

        // Check partial download progress in primary modelsDir
        if (installedMain == null && q4Main == null && roots.Count > 0)
        {
            string primarySub = Path.Combine(roots[0], spec.Id);
            if (Directory.Exists(primarySub))
            {
                foreach (var f in spec.Files)
                {
                    string part = Path.Combine(primarySub, f.FileName + ".part");
                    string full = Path.Combine(primarySub, f.FileName);
                    if (File.Exists(full)) partialBytes += new FileInfo(full).Length;
                    else if (File.Exists(part)) partialBytes += new FileInfo(part).Length;
                }
            }
        }

        GgufModelInfo? info = null;
        if (installedMain != null)
        {
            try { info = GgufInspector.Inspect(installedMain); } catch { installedMain = null; }
        }

        return new CatalogModelStatus(
            Spec: spec,
            IsInstalled: installedMain != null && info != null,
            IsOptimizedE5: isE5,
            InstalledPath: installedMain,
            DraftPath: installedDraft,
            PartialBytes: partialBytes,
            InspectedInfo: info,
            SelectedQuant: quant,
            HasQ4Base: q4Main != null
        );
    }

    private static string? FirstExisting(params string[] paths)
    {
        foreach (var p in paths)
        {
            if (File.Exists(p)) return Path.GetFullPath(p);
        }
        return null;
    }
}
