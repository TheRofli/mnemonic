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
    IReadOnlyList<CatalogModelFile> Files,
    IReadOnlyList<CatalogModelFile>? Q3Files = null,
    double Q3DownloadGib = 0.0,
    double Q3FinalDiskGib = 0.0,
    // v9.1: a third quant for models that need it (Qwen3.8-Flash-Next UD-Q2_K_XL: its experts nearly fit the shared GPU memory)
    IReadOnlyList<CatalogModelFile>? Q2Files = null,
    double Q2DownloadGib = 0.0,
    double Q2FinalDiskGib = 0.0
)
{
    /// <summary>The files of one quant ("q2" / "q3" / anything else = the q4 base).</summary>
    public IReadOnlyList<CatalogModelFile> FilesFor(string quant) =>
        string.Equals(quant, "q2", StringComparison.OrdinalIgnoreCase) && Q2Files is { Count: > 0 } ? Q2Files
        : string.Equals(quant, "q3", StringComparison.OrdinalIgnoreCase) && Q3Files is { Count: > 0 } ? Q3Files
        : Files;
}

public sealed record CatalogModelStatus(
    CatalogModelSpec Spec,
    bool IsInstalled,
    bool IsOptimizedE5,
    string? InstalledPath,
    string? DraftPath,
    long PartialBytes,
    GgufModelInfo? InspectedInfo,
    string SelectedQuant = "q4",
    bool HasQ4Base = false,
    bool HasQ3 = false,
    bool HasQ2 = false
);

public static class ModelCatalog
{
    public static IReadOnlyList<CatalogModelSpec> CuratedModels { get; } = new[]
    {
        new CatalogModelSpec(
            Id: "qwen4",
            DisplayName: "Qwen4-35B-A3B (57B)",
            Badge: "FLAGSHIP 57B · FITS IN 8 GB RAM",
            Subtitle: "35B MoE + 20B Engram + native MTP · 9–10 tok/s from SSD on 16 GB · 13–14 in RAM · 21–30 with GPU Assist",
            Arch: "qwen4exp",
            DownloadGib: 32.77,
            FinalDiskGib: 32.2,
            PeakDiskGib: 53.6,
            SupportsE5: true,
            E5Description: "E5 V2a (-617 MiB, PPL -0.89%); drafts with its own MTP block",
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
                // no separate MTP draft: the model file carries its MTP block (blk.40, nextn_predict_layers = 1),
                // which drafts against the model itself (v6.8.8); the 2.0 GB mtp-Qwen4 sidecar is never loaded
            },
            Q3Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                    Url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                    ExpectedBytes: 19_359_000_000L
                ),
                new CatalogModelFile(
                    Role: "split2",
                    FileName: "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                    Url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                    ExpectedBytes: 11_520_000_000L
                ),
            },
            Q3DownloadGib: 28.76,
            Q3FinalDiskGib: 26.1
        ),
        new CatalogModelSpec(
            Id: "mneme1",
            DisplayName: "mneme-1 Preview (15B-A2.5B)",
            Badge: "LOCAL AGENT · 4–6 GB RAM · APACHE 2.0",
            Subtitle: "Local-first coding & tool-calling agent · 160 experts · MiniCPM5 fine-tune",
            Arch: "minicpm5_moe",
            DownloadGib: 8.55,
            FinalDiskGib: 8.02,
            PeakDiskGib: 16.6,
            SupportsE5: true,
            E5Description: "E5 C2 on Q4 (-536 MiB); Q3 uses official EN/RU/Python imatrix-prot (Q6_K dense + Q4_K down_exps)",
            Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "mneme-1-15B-A2.5B-preview-Q4_K_M.gguf",
                    Url: "https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF/resolve/main/mneme-1-15B-A2.5B-preview-Q4_K_M.gguf",
                    ExpectedBytes: 9_180_638_368L
                ),
            },
            Q3Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf",
                    Url: "https://huggingface.co/TheRofli/mneme-1-15B-A2.5B-preview-GGUF/resolve/main/mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf",
                    ExpectedBytes: 7_698_410_880L
                ),
            },
            Q3DownloadGib: 7.17,
            Q3FinalDiskGib: 7.2
        ),
        new CatalogModelSpec(
            Id: "minicpm5",
            DisplayName: "MiniCPM5-15B-A2.5B",
            Badge: "160 EXPERTS · RUNS IN 4–6 GB RAM",
            Subtitle: "Best all-rounder for 16 GB PCs · ~22 tok/s CPU · ~40 GPU Assist · 150+ OVERLOAD (12 GB GPU)",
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
            },
            Q3FinalDiskGib: 6.3
        ),
        new CatalogModelSpec(
            Id: "nanbeige43",
            DisplayName: "Nanbeige4.3-3B (4B Looped)",
            Badge: "DENSE 3B + DFLASH2 · ~110 TOK/S ON GPU",
            Subtitle: "22×2 looped agentic 3B + DFlash2 · 110–116 tok/s GPU at 4K · 74–104 at 32K · ~15 on the CPU",
            Arch: "nanbeige",
            DownloadGib: 3.08,
            FinalDiskGib: 3.08,
            PeakDiskGib: 3.2,
            SupportsE5: false,
            E5Description: "Official QAD+RL-QAT Q4_K_M (2.60 GiB) + DFlash2 block-diffusion drafter (490 MiB)",
            Files: new[]
            {
                new CatalogModelFile(
                    Role: "main",
                    FileName: "Nanbeige4.3-3B-Q4_K_M.gguf",
                    Url: "https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf",
                    ExpectedBytes: 2_793_675_360L
                ),
                new CatalogModelFile(
                    Role: "draft",
                    FileName: "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf",
                    Url: "https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF/resolve/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf",
                    ExpectedBytes: 513_918_272L
                ),
            }
        ),
        // v9.0.4: Qwen4's architecture at 125B (48 layers x 512 experts, top-10) + a 27 GB Engram table. Four shards per quant
        // (the fourth is the Engram table, the same bytes in every quant). Measured on 80 GB DDR4 + RTX 4070 SUPER, 16K:
        // OVERLOAD UD-Q3_K_XL 11.7 tok/s (prompts 198), UD-Q4_K_XL 8.8 (34); Safe UD-Q3_K_XL 5.2.
        new CatalogModelSpec(
            Id: "qwen38-flash-next",
            DisplayName: "Qwen3.8-Flash-Next (125B)",
            Badge: "125B MoE + 27 GB ENGRAM · 64 GB+ RAM",
            Subtitle: "Qwen4's architecture at 125B · 512 experts · 80 GB RAM + 12 GB GPU: 11.7 tok/s (Q3) / 8.8 (Q4) in OVERLOAD",
            Arch: "qwen4exp",
            DownloadGib: 105.47,
            FinalDiskGib: 105.47,
            PeakDiskGib: 105.47,
            SupportsE5: false,
            E5Description: "Unsloth Dynamic UD-Q4_K_XL / UD-Q3_K_XL as published (no local requantization)",
            Files: new[]
            {
                new CatalogModelFile("main", "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", 10_946_618L),
                new CatalogModelFile("split2", "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf", 49_720_539_552L),
                new CatalogModelFile("split3", "Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf", 32_803_030_176L),
                new CatalogModelFile("split4", "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf", 28_800_138_432L),
                new CatalogModelFile("mtp", "mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf", 1_907_151_936L),
            },
            Q3Files: new[]
            {
                new CatalogModelFile("main", "Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf", 10_946_618L),
                new CatalogModelFile("split2", "Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00004.gguf", 49_742_117_248L),
                new CatalogModelFile("split3", "Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00004.gguf", 10_911_746_208L),
                new CatalogModelFile("split4", "Qwen3.8-Flash-Next-UD-Q3_K_XL-00004-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00004-of-00004.gguf", 28_800_138_432L),
                new CatalogModelFile("mtp", "mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf", 1_907_151_936L),
            },
            Q3DownloadGib: 85.10,
            Q3FinalDiskGib: 85.10,
            // v9.1: UD-Q2_K_XL (42.9 GiB of experts vs 52.3 for Q3): 40 of 48 layers' experts fit the shared GPU memory of an
            // 80 GB PC, the expert cache runs at 17.2 tok/s (Q3 dense 11.7). The fourth shard is the same Engram table as in Q3
            // and Q4 (sha256 5de8b5db...ec36 in all of them): the downloader links it instead of fetching it again.
            Q2Files: new[]
            {
                new CatalogModelFile("main", "Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf", 10_946_618L),
                new CatalogModelFile("split2", "Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00002-of-00004.gguf", 49_732_486_272L),
                new CatalogModelFile("split3", "Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00003-of-00004.gguf", 1_037_181_344L),
                new CatalogModelFile("split4", "Qwen3.8-Flash-Next-UD-Q2_K_XL-00004-of-00004.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q2_K_XL/Qwen3.8-Flash-Next-UD-Q2_K_XL-00004-of-00004.gguf", 28_800_138_432L),
                new CatalogModelFile("mtp", "mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf",
                    "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf", 1_907_151_936L),
            },
            Q2DownloadGib: 75.89,
            Q2FinalDiskGib: 75.89
        ),
    };

    /// <summary>
    /// v9.1: shards that hold the same bytes in every quant of a model (Qwen3.8-Flash-Next: the Engram table, shard 4 of 4,
    /// 28,800,138,432 B, one sha256 in UD-Q2/Q3/Q4_K_XL). A download links an existing copy (same volume) instead of
    /// fetching 28.8 GB again.
    /// </summary>
    public static bool IsSharedAcrossQuants(CatalogModelSpec spec, CatalogModelFile file) =>
        string.Equals(spec.Id, "qwen38-flash-next", StringComparison.OrdinalIgnoreCase)
        && ((file.Role == "split4" && file.ExpectedBytes == 28_800_138_432L) || file.Role == "mtp");

    /// <summary>
    /// v9.1: an optional file of a quant's set (Qwen3.8-Flash-Next's MTP head): downloaded with the model, but an install without
    /// it is complete (the model then runs without its MTP draft) and it is never part of a quant's own files on deletion.
    /// </summary>
    public static bool IsOptionalFile(CatalogModelFile file) => file.Role == "mtp";

    public static CatalogModelSpec? FindSpec(string id) =>
        CuratedModels.FirstOrDefault(m => string.Equals(m.Id, id, StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// Returns exact measured architectural specs for curated models BEFORE they are downloaded,
    /// enabling live hardware-matched RAM slider bounds & Lossless/Balanced speed previews.
    /// </summary>
    public static (GgufModelInfo Info, string? PreviewDraftName) BuildPreviewGgufInfo(CatalogModelSpec spec, bool assumeE5 = true, string quant = "q4")
    {
        var (info, draft) = BuildPreviewGgufInfoNoSidecar(spec, assumeE5, quant);
        if (string.Equals(spec.Id, "qwen38-flash-next", StringComparison.OrdinalIgnoreCase) && info.MtpLayers == 0
            && spec.FilesFor(quant).Any(IsOptionalFile))
        {
            // v9.1: the download brings the shared MTP head (blk.48: 1,835,008,000 B of experts, 61,197,312 B dense), which the
            // engine appends to the model (GgufInspector.WithMtpSidecar)
            info = info with
            {
                NLayer = info.NLayer + 1,
                MtpLayers = 1,
                MoeLayers = info.MoeLayers > 0 ? info.MoeLayers + 1 : 0,
                TotalBytes = info.TotalBytes + 1_907_151_936L,
                RoutedBytes = info.RoutedBytes + 1_835_008_000L,
                DenseBytes = info.DenseBytes + 61_197_312L,
            };
        }
        return (info, draft);
    }

    private static (GgufModelInfo Info, string? PreviewDraftName) BuildPreviewGgufInfoNoSidecar(CatalogModelSpec spec, bool assumeE5, string quant)
    {
        var (info, draft) = BuildPreviewQ4Info(spec, assumeE5);
        if (string.Equals(quant, "q2", StringComparison.OrdinalIgnoreCase) && info.RoutedBytes > 0
            && string.Equals(spec.Id, "qwen38-flash-next", StringComparison.OrdinalIgnoreCase))
        {
            // v9.1: UD-Q2_K_XL, the tensor table summed (79.6 GB with the Engram table; Q2_0 / IQ2_S / IQ3_XXS / IQ4_NL experts)
            return (info with
            {
                TotalBytes = 79_569_728_000L,
                RoutedBytes = 46_032_486_400L,
                DenseBytes = 4_737_103_360L,
                ActiveBytesPerTok = 5_298_454_528L,
                OutputBytes = 521_472_000L,
            }, draft);
        }
        if (string.Equals(quant, "q3", StringComparison.OrdinalIgnoreCase) && info.RoutedBytes > 0)
        {
            if (string.Equals(spec.Id, "qwen38-flash-next", StringComparison.OrdinalIgnoreCase))
            {
                // UD-Q3_K_XL, the tensor table summed (89.5 GB with the Engram table; v9.1: was 92.3 / 59.1 GB routed while the
                // inspector counted the Q2_0 tensors at 2 bytes a weight)
                return (info with
                {
                    TotalBytes = 89_453_923_840L,
                    RoutedBytes = 56_177_459_200L,
                    DenseBytes = 4_476_326_400L,
                    ActiveBytesPerTok = 5_235_540_000L,
                    OutputBytes = 521_472_000L,
                }, draft);
            }
            if (string.Equals(spec.Id, "mneme1", StringComparison.OrdinalIgnoreCase))
            {
                // Official mneme-1 Q3_K_M-imatrix-prot (7,698,410,880 B = 7.17 GiB):
                // Q8_0 output + 225x Q6_K always-active dense (~1.25 GB) + 27x Q4_K ffn_down_exps + 54x Q3_K ffn_gate/up_exps (6.44 GB routed).
                return (info with
                {
                    TotalBytes = 7_698_410_880L,
                    RoutedBytes = 6_440_878_080L,
                    DenseBytes = 1_250_000_000L,
                    ActiveBytesPerTok = 1_685_000_000L,
                }, draft);
            }
            // Exact GGML Q3_K/Q4_K block ratio: 110/144 = 0.763889 for Q4_K-exps (MiniCPM5 -> exact 5,839,257,600 B);
            // Qwen4 UD-Q4_K_M has mixed Q5_K/Q6_K routed tensors so E6 Q3_K shrinks by 14,187,233,280 / 20,300,000,000 = 0.6989.
            double q3Ratio = info.Arch == "qwen4exp" ? (14_187_233_280.0 / 20_300_000_000.0) : (110.0 / 144.0);
            long routedQ3 = (long)Math.Round(info.RoutedBytes * q3Ratio);
            long totalQ3 = routedQ3 + info.DenseBytes + info.LazyBytes;
            long routedActiveDelta = info.NExperts > 0 && info.KTrain > 0
                ? (long)Math.Round((info.RoutedBytes - routedQ3) * ((double)info.KTrain / info.NExperts))
                : 0L;
            long activeQ3 = Math.Max(info.DenseBytes / 2, info.ActiveBytesPerTok - routedActiveDelta);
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
                    TotalBytes: assumeE5 ? 8_548_434_816L : 9_116_000_000L,
                    RoutedBytes: assumeE5 ? 7_644_119_040L : 8_214_000_000L,
                    DenseBytes: 904_315_776L,
                    LazyBytes: 0L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: assumeE5 ? 1_553_800_000L : 1_610_000_000L,
                    HasRouterBias: true,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L,
                    NAttnLayers: 28,
                    MaxContext: 524288,
                    MoeLayers: 27,
                    OutputBytes: 219_340_800L),
                null
            ),
            "mneme1" => (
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
                    TotalBytes: assumeE5 ? 8_613_192_576L : 9_180_638_080L,
                    RoutedBytes: assumeE5 ? 7_644_119_040L : 8_206_417_920L,
                    DenseBytes: 969_073_536L,
                    LazyBytes: 0L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: assumeE5 ? 1_583_080_320L : 1_639_310_208L,
                    HasRouterBias: true,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L,
                    NAttnLayers: 28,
                    MaxContext: 524288,
                    MoeLayers: 27,
                    OutputBytes: 284_098_560L),
                null
            ),
            "qwen4" => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: "qwen4exp",
                    Name: spec.DisplayName,
                    NLayer: 41,
                    NEmbd: 2048,
                    NExperts: 256,
                    KTrain: 8,
                    FfnExpDim: 512,
                    NKvHeads: 2,
                    HeadDim: 256,
                    TotalBytes: assumeE5 ? 34_123_041_024L : 35_154_258_048L,
                    RoutedBytes: assumeE5 ? 20_300_000_000L : 20_714_000_000L,
                    DenseBytes: assumeE5 ? 2_302_782_976L : 2_920_000_000L,
                    LazyBytes: 11_520_258_048L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: assumeE5 ? 2_651_000_000L : 3_281_000_000L,
                    HasRouterBias: false,
                    HasAttnNorm: true,
                    KvQ84kBytes: 64_000_000L,
                    NAttnLayers: 10,
                    MaxContext: 1048576,
                    MoeLayers: 41,
                    OutputBytes: 417_177_600L,
                    MtpLayers: 1),
                null   // drafts with its own MTP block
            ),
            "qwen38-flash-next" => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: "qwen4exp",
                    Name: spec.DisplayName,
                    NLayer: 48,
                    NEmbd: 2560,
                    NExperts: 512,
                    KTrain: 10,
                    FfnExpDim: 640,
                    NKvHeads: 2,
                    HeadDim: 256,
                    TotalBytes: 111_323_630_080L,
                    RoutedBytes: 77_017_907_200L,
                    DenseBytes: 5_505_584_640L,
                    LazyBytes: 28_800_138_240L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: 6_334_410_240L,
                    HasRouterBias: false,
                    HasAttnNorm: false,
                    KvQ84kBytes: 217_432_719L,
                    NAttnLayers: 48,
                    MaxContext: 262144,
                    MoeLayers: 48,
                    OutputBytes: 675_430_400L),
                null
            ),
            "nanbeige43" => (
                new GgufModelInfo(
                    Path: "",
                    SplitFiles: Array.Empty<string>(),
                    Arch: "nanbeige",
                    Name: spec.DisplayName,
                    NLayer: 22,
                    NEmbd: 3072,
                    NExperts: 0,
                    KTrain: 0,
                    FfnExpDim: 0,
                    NKvHeads: 8,
                    HeadDim: 128,
                    TotalBytes: 2_793_675_360L,
                    RoutedBytes: 0L,
                    DenseBytes: 2_793_675_360L,
                    LazyBytes: 0L,
                    BlkNextnBytes: 0L,
                    ActiveBytesPerTok: 4_550_000_000L,
                    HasRouterBias: false,
                    HasAttnNorm: true,
                    KvQ84kBytes: 380_000_000L,
                    NAttnLayers: 44,
                    MaxContext: 524288,
                    OutputBytes: 420_000_000L,
                    NLoops: 2),
                "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"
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
            string quant;
            if (spec.Arch == "nanbeige")
            {
                quant = (modelQuants != null && modelQuants.TryGetValue(spec.Id, out var qn) &&
                         string.Equals(qn, "cpu", StringComparison.OrdinalIgnoreCase)) ? "cpu" : "gpu";
            }
            else
            {
                string? want = modelQuants != null && modelQuants.TryGetValue(spec.Id, out var q) ? q : null;
                quant = string.Equals(want, "q3", StringComparison.OrdinalIgnoreCase) ? "q3"
                    : string.Equals(want, "q2", StringComparison.OrdinalIgnoreCase) && spec.Q2Files is { Count: > 0 } ? "q2"
                    : "q4";
            }
            results.Add(ProbeSpec(spec, roots, quant));
        }
        return results;
    }

    private static CatalogModelStatus ProbeSpec(CatalogModelSpec spec, IReadOnlyList<string> roots, string quant)
    {
        string? q4Main = null;
        string? q3Main = null;
        string? q2Main = null;
        string? installedDraft = null;
        bool q4IsE5 = false;
        bool q3IsE6 = false;
        long partialBytes = 0;

        foreach (var root in roots)
        {
            string sub = Path.Combine(root, spec.Id);
            if (!Directory.Exists(sub)) continue;

            if (spec.Id == "minicpm5")
            {
                if (q3Main == null)
                {
                    var e6 = FirstExisting(
                        Path.Combine(sub, "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf"),
                        Path.Combine(sub, "E5_work", "MiniCPM5-15B-A2.5B-Q3_K_exps.gguf"));
                    if (e6 != null) { q3Main = e6; q3IsE6 = true; }
                }
                if (q4Main == null)
                {
                    var c2 = FirstExisting(
                        Path.Combine(sub, "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"),
                        Path.Combine(sub, "E5_work", "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"));
                    if (c2 != null) { q4Main = c2; q4IsE5 = true; }
                    else q4Main = FirstExisting(Path.Combine(sub, "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"));
                }
            }
            else if (spec.Id == "mneme1")
            {
                if (q3Main == null)
                {
                    // Only accept the fixed imatrix-protected Q3_K_M (the earlier non-imatrix Q3_K_M / Q3_K_exps was removed on HF)
                    var imx = FirstExisting(Path.Combine(sub, "mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf"));
                    if (imx != null) { q3Main = imx; q3IsE6 = true; }
                }
                if (q4Main == null)
                {
                    var c2 = FirstExisting(
                        Path.Combine(sub, "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf"),
                        Path.Combine(sub, "E5_work", "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf"));
                    if (c2 != null) { q4Main = c2; q4IsE5 = true; }
                    else q4Main = FirstExisting(Path.Combine(sub, "mneme-1-15B-A2.5B-preview-Q4_K_M.gguf"));
                }
            }
            else if (spec.Id == "qwen38-flash-next")
            {
                // four shards per quant (the fourth: the Engram table), flat or in a folder named after the quant
                static string? AllShards(string dir, string quantTag)
                {
                    for (int i = 1; i <= 4; i++)
                    {
                        if (!File.Exists(Path.Combine(dir, $"Qwen3.8-Flash-Next-{quantTag}-0000{i}-of-00004.gguf"))) return null;
                    }
                    return Path.Combine(dir, $"Qwen3.8-Flash-Next-{quantTag}-00001-of-00004.gguf");
                }
                q4Main ??= AllShards(sub, "UD-Q4_K_XL") ?? AllShards(Path.Combine(sub, "UD-Q4_K_XL"), "UD-Q4_K_XL");
                q3Main ??= AllShards(sub, "UD-Q3_K_XL") ?? AllShards(Path.Combine(sub, "UD-Q3_K_XL"), "UD-Q3_K_XL");
                q2Main ??= AllShards(sub, "UD-Q2_K_XL") ?? AllShards(Path.Combine(sub, "UD-Q2_K_XL"), "UD-Q2_K_XL");
            }
            else if (spec.Id == "nanbeige43")
            {
                q4Main ??= FirstExisting(
                    Path.Combine(sub, "Nanbeige4.3-3B-Q4_K_M.gguf"),
                    Path.Combine(sub, "Nanbeige4.3-3B-Q6_K.gguf"));
                installedDraft ??= FirstExisting(
                    Path.Combine(sub, "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"),
                    Path.Combine(sub, "Nanbeige4.3-3B-DFlash2-Q8_0.gguf"));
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
                    if (q3s1 != null && q3s2 != null && File.Exists(q3s2))
                    {
                        q3Main = q3s1;
                        q3IsE6 = true;
                    }
                    else
                    {
                        var xl1 = FirstExisting(
                            Path.Combine(sub, "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"),
                            Path.Combine(sub, "UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"));
                        var xl2 = xl1 != null
                            ? Path.Combine(Path.GetDirectoryName(xl1)!, "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
                            : null;
                        if (xl1 != null && xl2 != null && File.Exists(xl2)) q3Main = xl1;
                    }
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

        string? installedMain = quant == "q3" ? q3Main : quant == "q2" ? q2Main : q4Main;
        bool isE5 = quant == "q3" ? q3IsE6 : quant == "q2" ? false : q4IsE5;

        // Check partial download progress for the selected quant in primary modelsDir
        if (installedMain == null && roots.Count > 0)
        {
            string primarySub = Path.Combine(roots[0], spec.Id);
            if (Directory.Exists(primarySub))
            {
                var checkFiles = spec.FilesFor(quant);
                bool quantComplete = quant == "q3" ? q3Main != null : quant == "q2" ? q2Main != null : q4Main != null;
                if (!quantComplete)
                {
                    foreach (var f in checkFiles)
                    {
                        string part = Path.Combine(primarySub, f.FileName + ".part");
                        string full = Path.Combine(primarySub, f.FileName);
                        if (File.Exists(full)) partialBytes += new FileInfo(full).Length;
                        else if (File.Exists(part)) partialBytes += new FileInfo(part).Length;
                    }
                }
            }
        }

        GgufModelInfo? info = null;
        if (installedMain != null)
        {
            try
            {
                // Prefer curated DisplayName (fine-tunes like mneme-1 carry the base model's GGUF general.name)
                info = GgufInspector.Inspect(installedMain) with { Name = spec.DisplayName };
            }
            catch { installedMain = null; }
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
            HasQ4Base: q4Main != null,
            HasQ3: q3Main != null,
            HasQ2: q2Main != null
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
