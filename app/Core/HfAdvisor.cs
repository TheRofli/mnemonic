using System.Text.RegularExpressions;

namespace Mnemonic.App.Core;

/// <summary>v9.8: how a quant of a repository would run here: the planner's forecast in both modes, before any download.</summary>
public sealed record HfForecast(string Key, string Label, long TotalBytes, double SafeTps, double OverloadTps, bool InVram = false);

/// <summary>
/// v9.8: speed forecasts for models that are not on this PC. One quant's header is read from the Hub (HttpRangeStream) and planned like
/// a local model; the repository's other quants have the same tensors in other types, so their weights are scaled by file size.
/// </summary>
public static class HfAdvisor
{
    /// <summary>Generation speed from which a quant is fast enough to read along, tok/s: above it precision counts more than speed.</summary>
    public const double ComfortTps = 30.0;

    /// <summary>Bits of a quant by its name ("UD-Q3_K_XL" 3, "IQ4_XS" 4, "BF16" 16), 0 when it does not say.</summary>
    public static int BitsOf(string label)
    {
        var m = Regex.Match(label ?? "", @"(?:^|[^A-Za-z0-9])(?:UD-)?I?Q(\d+)(?:_|$)", RegexOptions.IgnoreCase);
        if (m.Success) return int.Parse(m.Groups[1].Value);
        return Regex.IsMatch(label ?? "", @"(?i)(?:^|[^A-Za-z0-9])B?F16") ? 16 : Regex.IsMatch(label ?? "", @"(?i)F32") ? 32 : 0;
    }

    /// <summary>The quant whose header is read: the nearest to 4 bits, the larger of two.</summary>
    public static HfQuant? Reference(IReadOnlyList<HfQuant> quants) => quants.Where(q => BitsOf(q.Label) > 0)
        .OrderBy(q => Math.Abs(BitsOf(q.Label) - 4)).ThenByDescending(q => q.TotalBytes).FirstOrDefault() ?? quants.FirstOrDefault();

    /// <summary>A quant's file name without its quant and folder: the quants of one model share it, a table or another program's files do not.</summary>
    public static string StemOf(HfQuant q)
    {
        string name = Regex.Replace(q.Key[(q.Key.LastIndexOf('/') + 1)..], @"(?i)\.gguf$", "");
        int i = q.Label.Length > 0 ? name.LastIndexOf(q.Label, StringComparison.OrdinalIgnoreCase) : -1;
        return (i < 0 ? name : name.Remove(i, q.Label.Length)).Trim('-', '_', '.').ToLowerInvariant();
    }

    /// <summary>The next one to read when the files read so far are no models: a quant with another name.</summary>
    public static HfQuant? NextReference(IReadOnlyList<HfQuant> quants, IReadOnlyCollection<HfQuant> tried) =>
        Reference(quants.Where(q => tried.All(t => StemOf(t) != StemOf(q))).ToList());

    /// <summary>The passport of another quant of the same model: the same shape, every weight in proportion to the files.</summary>
    public static GgufModelInfo Scale(GgufModelInfo info, long totalBytes)
    {
        double r = info.TotalBytes > 0 ? totalBytes / (double)info.TotalBytes : 1.0;
        if (Math.Abs(r - 1.0) < 0.02) return info;
        long S(long b) => (long)(b * r);
        return info with
        {
            TotalBytes = S(info.TotalBytes), RoutedBytes = S(info.RoutedBytes), DenseBytes = S(info.DenseBytes), LazyBytes = S(info.LazyBytes),
            BlkNextnBytes = S(info.BlkNextnBytes), ActiveBytesPerTok = S(info.ActiveBytesPerTok), OutputBytes = S(info.OutputBytes),
            TokEmbdBytes = S(info.TokEmbdBytes), Fingerprint = "",
        };
    }

    /// <summary>
    /// The quant to get: the most precise one that still runs at a comfortable speed, else the fastest. 2 bits only for a model above 80
    /// billion parameters, which keeps its answers at that size. More than 4 bits only while the whole model stays in VRAM: past it the
    /// small gain in precision costs a third of the speed and more, and nothing is gained above 8.
    /// </summary>
    public static HfForecast? Pick(IReadOnlyList<HfForecast> list, long? paramCount)
    {
        static double Tps(HfForecast f) => Math.Max(f.SafeTps, f.OverloadTps);
        int low = paramCount >= 80_000_000_000L ? 2 : 3;
        var runs = list.Where(f => Tps(f) >= 1.0).ToList();
        var ok = runs.Where(f => BitsOf(f.Label) is var b && b >= low && (b <= 4 || b <= 8 && f.InVram)).ToList();
        if (ok.Count == 0) ok = runs;
        return ok.Where(f => Tps(f) >= ComfortTps).OrderByDescending(f => Precision(f.Label)).ThenByDescending(f => f.TotalBytes).FirstOrDefault()
            ?? ok.OrderByDescending(Tps).ThenByDescending(f => f.TotalBytes).FirstOrDefault();
    }

    /// <summary>
    /// How precise a quant is, by its name: the bits first. Among as many bits the mixes that give each tensor its own (UD-Q4_K_XL, GSQ-RCO) come
    /// before the plain ones, and the old formats with one type for everything (Q4_0, Q4_1) last, though their files are larger.
    /// </summary>
    public static int Precision(string label) =>
        BitsOf(label) * 4 + (Regex.IsMatch(label, @"(?i)UD-|_XL$") ? 3 : Regex.IsMatch(label, @"(?i)Q\d+_[01]$") && BitsOf(label) < 8 ? 0 : 2);

    /// <summary>
    /// The small model of a repository that drafts for its big one, downloaded with any of its quants: Gemma 4's assistant, or the DFlash
    /// drafter of a model without experts. The smallest file when there are several.
    /// </summary>
    public static HfFile? DrafterOf(string? arch, bool isMoe, IReadOnlyList<HfFile> sidecars)
    {
        string? prefix = (arch ?? "").StartsWith("gemma4", StringComparison.OrdinalIgnoreCase) ? "mtp-" : isMoe ? null : "dflash-";
        return prefix == null ? null : sidecars.Where(s => !s.Path.Contains('/') && s.Path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) && s.Size is > 0 and < 3L << 30)
            .OrderBy(s => s.Size).FirstOrDefault();
    }

    public static string LevelOf(double tps) => tps >= 24 ? "great" : tps >= 12 ? "good" : tps >= 4 ? "ok" : tps > 0 ? "slow" : "no";

    public static bool WholeInVram(EngineRunPlan p) => p.Gpu is { Enabled: true } g && (p.Info.IsMoe
        ? g.Mode == "hybrid" && g.GpuExpertLayers >= g.MoeLayers
        : g.ResidentLayers && g.DenseLayers == 0);

    /// <summary>Where a plan keeps the model, in the words of the Hugging Face tab's fit pill.</summary>
    public static string FitOf(EngineRunPlan p) => WholeInVram(p) ? "gpu"
        : p.PoolMb > 0 ? "ssd" : p.Gpu is { Enabled: true } ? "overload" : "ram";

    /// <summary>
    /// The speed of a new chat, which is what a first reply shows; EstimatedTokPerSec is the one with the whole context filled. Measured / this, 16K,
    /// RTX 4070 SUPER: Qwen3-Coder-30B UD-Q3 139 / 124, LFM2.5-24B 114 / 130, Gemma 4 E4B 200 / 230, 26B 130 / 140, Qwen4 Q3 132 / 125.
    /// </summary>
    public static double NewChatTps(EngineRunPlan p) => p.EstimatedBaseTokPerSec > 0.0 ? p.EstimatedBaseTokPerSec : p.EstimatedTokPerSec;

    public static string SpeedOf(EngineRunPlan p)
    {
        double now = NewChatTps(p), full = p.EstimatedTokPerSec;
        return string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"~{now:F0} t/s{(full > 0 && full < 0.9 * now ? $" in a new chat, ~{full:F0} with {p.ContextSize / 1024}K filled" : "")}");
    }

    public static string NoteOf(EngineRunPlan p) => string.Create(System.Globalization.CultureInfo.InvariantCulture,
        $"{SpeedOf(p)} \u00b7 {(p.Gpu is { Enabled: true } g ? $"{g.EstVramMib / 1024.0:F1} GB VRAM + " : "")}{p.RamTargetGib:F1} GB RAM{(p.PoolMb > 0 ? ", experts from the SSD" : "")}");

    /// <summary>
    /// Why this model cannot run here at all, in a sentence; null: nothing speaks against it. Before a launch (sure) a weight format unknown to
    /// the app is no reason: a newer engine may know it, and says so itself when it does not.
    /// </summary>
    public static string? WhyNot(GgufModelInfo info, string enginePath, bool sure = false) =>
        info.Unsupported.Length > 0 && !(sure && info.Unsupported.Contains("(type ", StringComparison.Ordinal)) ? info.Unsupported
        : info.Arch.StartsWith("dflash", StringComparison.Ordinal) || info.Arch.StartsWith("eagle", StringComparison.Ordinal)
            ? "This is a draft model: it runs beside the model it drafts for, not alone."
        : EngineRuns(enginePath, info.Arch) ? null : $"The engine does not know the architecture \"{info.Arch}\" yet.";

    /// <summary>Whether the engine's binary names this architecture: a model newer than the engine does not load.</summary>
    public static bool EngineRuns(string enginePath, string arch) =>
        string.IsNullOrEmpty(arch) || !File.Exists(enginePath) || EngineCapabilities.HasAsciiFlag(enginePath, "\0" + arch + "\0");
}
