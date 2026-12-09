using System.Text.RegularExpressions;

namespace Mnemonic.App.Core;

/// <summary>What GPU Assist will do for one launch: off, prompt weight streaming, or dense layers + KV on the GPU.</summary>
public sealed record GpuPlan(
    bool Available,
    string LockReason,
    string DeviceName,
    int DeviceIndex,
    int TotalMib,
    bool Enabled,
    string Mode,          // "off" | "stream" | "dense"
    int BudgetMib,        // the VRAM the user gives GPU Assist
    int MinMib,           // smallest useful budget (ub 128 streaming)
    int MaxMib,           // slider ceiling
    int DenseNeedMib,     // budget from which dense mode starts at this context
    int Ubatch,
    int EstVramMib,
    double EstPrefillTps,
    double EstCpuPrefillTps,
    double DecodeTpsGpu)  // dense mode only (0 otherwise); filled in by RunPlanCalculator
{
    public static GpuPlan Locked(string reason, GpuInfo? gpu = null) => new(
        false, reason, gpu?.Name ?? "", gpu?.Index ?? -1, gpu?.TotalMib ?? 0, false, "off", 0, 0, 0, 0, 0, 0, 0, 0, 0);

    public double PrefillSpeedup => EstCpuPrefillTps > 0 && EstPrefillTps > 0 ? Math.Round(EstPrefillTps / EstCpuPrefillTps, 1) : 1.0;
}

/// <summary>
/// GPU Assist planning (v6.7). Calibrated on an RTX 4070 SUPER (MiniCPM5-15B-A2.5B Q4_K, Qwen4 e6 Q3_K):
/// with the LM head kept on the CPU and outputs capped at 80, weight streaming needs about one expert tensor of the
/// largest layer for the compute buffer (cb = T + 0.19..0.20 MiB per ubatch token) plus ~1.3 T of transfer staging, so
/// VRAM ~ 2.3 T + 0.23 ub + 16 MiB (measured peaks: MiniCPM5 237/271/318/630 MiB at ub 128/256/512/2048, Qwen4
/// 275/309/367/492/719 MiB at ub 128..2048). Prefill per ubatch = transfer of all streamed weights + compute per token
/// (MiniCPM5 0.74 s + 0.25 ms/token, Qwen4 1.12 s + 0.64 ms/token on that card). Dense mode (all non-expert layers + KV on
/// the GPU): decode = routed experts on the CPU + ~0.74 ms of CPU/GPU hand-off per layer (MiniCPM5 23.1 / Qwen4 19.7 tok/s
/// at depth 0; 28.3 / 26.1 tok/s at 8K / 16K vs 16.9 / 13.7 on mneme-kv Balanced, CPU).
/// Weak GPUs are scaled by a coarse FP32 TFLOPS / PCIe class from the device name; the numbers are estimates.
/// </summary>
public static class GpuPlanner
{
    public static readonly int[] Ubatches = { 128, 256, 512, 1024, 2048 };
    public const int DefaultBudgetMib = 512;
    public const double SafetyFraction = 0.92;     // plan within 92% of the budget (sampled peaks can miss short spikes)
    public const double HandoffMsPerLayer = 0.74;  // dense mode: two CPU<->GPU splits per layer (measured, Windows/Vulkan)

    private const double MiB = 1024.0 * 1024.0;
    private const double GiB = 1024.0 * 1024.0 * 1024.0;

    /// <summary>Largest per-layer expert tensor (gate/up/down) in MiB, from the GGUF totals.</summary>
    public static double ExpertTensorMib(GgufModelInfo info) =>
        info.IsMoe && info.NLayer > 0 ? info.RoutedBytes / (double)info.NLayer / 3.0 / MiB * 1.04 : 64.0;

    public static double SlopeMibPerToken(GgufModelInfo info) => 0.23 * Math.Max(1.0, info.NEmbd / 2048.0);

    public static int StreamVramMib(GgufModelInfo info, int ubatch) =>
        (int)Math.Ceiling(2.3 * ExpertTensorMib(info) + SlopeMibPerToken(info) * ubatch + 16.0);

    /// <summary>Non-expert weights that move to the GPU in dense mode (token embeddings stay on the CPU, ~15% of dense).</summary>
    public static double DenseGpuMib(GgufModelInfo info) => info.DenseBytes * 0.85 / MiB;

    public static double KvF16Mib(GgufModelInfo info, int ctx) =>
        2.0 * info.EffectiveAttnLayers * Math.Max(1, info.NKvHeads) * Math.Max(64, info.HeadDim) * 2.0 * Math.Max(512, ctx) / MiB;

    public static int DenseVramMib(GgufModelInfo info, int ctx, int ubatch) =>
        (int)Math.Ceiling(DenseGpuMib(info) + KvF16Mib(info, ctx) + StreamVramMib(info, ubatch) + 160.0); // MiniCPM5 16K ub 2048: 2039 MiB peak

    // ---- coarse GPU class (FP32 TFLOPS, effective host->device GiB/s, memory GB/s) ----------------------------------
    private static readonly (Regex Re, double Tflops)[] TflopsTable =
    {
        (new Regex(@"RTX\s*50(90)", RegexOptions.IgnoreCase), 105), (new Regex(@"RTX\s*5080", RegexOptions.IgnoreCase), 56),
        (new Regex(@"RTX\s*5070\s*Ti", RegexOptions.IgnoreCase), 44), (new Regex(@"RTX\s*5070", RegexOptions.IgnoreCase), 31),
        (new Regex(@"RTX\s*5060", RegexOptions.IgnoreCase), 19),
        (new Regex(@"RTX\s*4090", RegexOptions.IgnoreCase), 82), (new Regex(@"RTX\s*4080", RegexOptions.IgnoreCase), 49),
        (new Regex(@"RTX\s*4070\s*Ti", RegexOptions.IgnoreCase), 40), (new Regex(@"RTX\s*4070\s*SUPER", RegexOptions.IgnoreCase), 35.5),
        (new Regex(@"RTX\s*4070", RegexOptions.IgnoreCase), 29), (new Regex(@"RTX\s*4060\s*Ti", RegexOptions.IgnoreCase), 22),
        (new Regex(@"RTX\s*4060", RegexOptions.IgnoreCase), 15), (new Regex(@"RTX\s*4050", RegexOptions.IgnoreCase), 13),
        (new Regex(@"RTX\s*3090", RegexOptions.IgnoreCase), 35), (new Regex(@"RTX\s*3080", RegexOptions.IgnoreCase), 30),
        (new Regex(@"RTX\s*3070", RegexOptions.IgnoreCase), 20), (new Regex(@"RTX\s*3060\s*Ti", RegexOptions.IgnoreCase), 16),
        (new Regex(@"RTX\s*3060", RegexOptions.IgnoreCase), 12.7), (new Regex(@"RTX\s*3050", RegexOptions.IgnoreCase), 9),
        (new Regex(@"RTX\s*20[78]0", RegexOptions.IgnoreCase), 9), (new Regex(@"RTX\s*2060", RegexOptions.IgnoreCase), 6.5),
        (new Regex(@"GTX\s*1660", RegexOptions.IgnoreCase), 5), (new Regex(@"GTX\s*1650", RegexOptions.IgnoreCase), 3),
        (new Regex(@"GTX\s*10[78]0", RegexOptions.IgnoreCase), 7.5), (new Regex(@"GTX\s*1060", RegexOptions.IgnoreCase), 4),
        (new Regex(@"GTX\s*1050", RegexOptions.IgnoreCase), 2.1), (new Regex(@"GTX\s*9[5-8]0", RegexOptions.IgnoreCase), 3),
        (new Regex(@"RX\s*79[05]0", RegexOptions.IgnoreCase), 50), (new Regex(@"RX\s*78[05]0", RegexOptions.IgnoreCase), 37),
        (new Regex(@"RX\s*77[05]0", RegexOptions.IgnoreCase), 35), (new Regex(@"RX\s*76[05]0", RegexOptions.IgnoreCase), 21),
        (new Regex(@"RX\s*9070", RegexOptions.IgnoreCase), 45), (new Regex(@"RX\s*9060", RegexOptions.IgnoreCase), 25),
        (new Regex(@"RX\s*69[05]0", RegexOptions.IgnoreCase), 23), (new Regex(@"RX\s*68[05]0", RegexOptions.IgnoreCase), 17),
        (new Regex(@"RX\s*67[05]0", RegexOptions.IgnoreCase), 13), (new Regex(@"RX\s*66[05]0", RegexOptions.IgnoreCase), 9),
        (new Regex(@"RX\s*65[05]0", RegexOptions.IgnoreCase), 5.5), (new Regex(@"RX\s*64[05]0", RegexOptions.IgnoreCase), 3.5),
        (new Regex(@"RX\s*5[67]00", RegexOptions.IgnoreCase), 8), (new Regex(@"RX\s*5500", RegexOptions.IgnoreCase), 5),
        (new Regex(@"RX\s*5[789]0\b", RegexOptions.IgnoreCase), 6), (new Regex(@"RX\s*5[56]0\b", RegexOptions.IgnoreCase), 2.5),
        (new Regex(@"Arc.*B580", RegexOptions.IgnoreCase), 14), (new Regex(@"Arc.*A7[57]0", RegexOptions.IgnoreCase), 17),
        (new Regex(@"Arc.*A580", RegexOptions.IgnoreCase), 12), (new Regex(@"Arc.*A3[18]0", RegexOptions.IgnoreCase), 4),
    };

    public static double EstimateTflops(string name, int totalMib)
    {
        foreach (var (re, tf) in TflopsTable)
        {
            if (re.IsMatch(name ?? "")) return tf;
        }
        // unknown card: guess from its VRAM size class
        return totalMib <= 2304 ? 1.5 : totalMib <= 4352 ? 3.0 : totalMib <= 6400 ? 6.0 : totalMib <= 8448 ? 10.0 : totalMib <= 12544 ? 20.0 : 30.0;
    }

    /// <summary>Effective host->device rate for streamed weights (measured 10.6-13.5 GiB/s on PCIe 4.0 x16).</summary>
    public static double EstimateStreamGibs(double tflops) => tflops >= 9.0 ? 12.0 : 7.0;

    public static double EstimateMemGbs(double tflops) => 55.0 * Math.Pow(Math.Max(1.0, tflops), 0.6);

    public static double ActiveGib(GgufModelInfo info) => Math.Max(0.3, info.ActiveBytesPerTok / GiB);

    /// <summary>CPU-only prompt speed of this engine (MiniCPM5 111.6 / Qwen4 78.3 tok/s at -t 8 on a 6-core Zen 3).</summary>
    public static double EstimateCpuPrefillTps(GgufModelInfo info, int prefillThreads) =>
        111.6 * Math.Pow(1.35 / ActiveGib(info), 0.8) * Math.Pow(Math.Clamp(prefillThreads, 2, 32) / 8.0, 0.8);

    public static double EstimateStreamPrefillTps(GgufModelInfo info, int ubatch, double tflops)
    {
        double streamedGib = (info.RoutedBytes + info.DenseBytes * 0.85) / GiB;
        double transferS = streamedGib / EstimateStreamGibs(tflops);
        double computeSPerTok = 0.25e-3 * Math.Pow(ActiveGib(info) / 1.35, 2.0) * (35.5 / Math.Max(0.5, tflops));
        return ubatch / (transferS + computeSPerTok * ubatch);
    }

    public static int LargestUbatchWithin(GgufModelInfo info, int budgetMib)
    {
        int best = 0;
        foreach (int ub in Ubatches)
        {
            if (StreamVramMib(info, ub) <= budgetMib * SafetyFraction) best = ub;
        }
        return best;
    }

    public static GpuPlan Plan(GgufModelInfo info, GpuInfo? gpu, bool enabled, int budgetMib, int ctxSize, int prefillThreads,
        bool vulkanEngineFound)
    {
        if (!vulkanEngineFound) return GpuPlan.Locked("ENGINE WITHOUT VULKAN");
        if (gpu == null) return GpuPlan.Locked("NO VULKAN GPU");
        if (gpu.IsIntegrated) return GpuPlan.Locked("INTEGRATED GPU", gpu);
        if (!info.IsMoe) return GpuPlan.Locked("MoE MODELS ONLY", gpu);

        int minMib = (int)Math.Ceiling(StreamVramMib(info, 128) / SafetyFraction / 32.0) * 32;
        // leave the desktop / a game at least 1 GiB (or a quarter of a small card)
        int maxMib = Math.Max(minMib, (gpu.TotalMib - Math.Max(1024, gpu.TotalMib / 4)) / 32 * 32);
        if (gpu.TotalMib < minMib + 256) return GpuPlan.Locked("NOT ENOUGH VRAM", gpu);

        int budget = budgetMib <= 0 ? Math.Max(minMib, DefaultBudgetMib) : budgetMib;
        budget = Math.Clamp(budget, minMib, maxMib);

        double tflops = EstimateTflops(gpu.Name, gpu.TotalMib);
        double cpuTps = EstimateCpuPrefillTps(info, prefillThreads);
        int denseNeed = DenseVramMib(info, ctxSize, 512);

        string mode = "stream";
        int ub = Math.Max(128, LargestUbatchWithin(info, budget));
        int est = StreamVramMib(info, ub);
        if (budget * SafetyFraction >= denseNeed)
        {
            mode = "dense";
            ub = 512;
            foreach (int u in Ubatches)
            {
                if (u > 512 && DenseVramMib(info, ctxSize, u) <= budget * SafetyFraction) ub = u;
            }
            est = DenseVramMib(info, ctxSize, ub);
        }
        double gpuTps = EstimateStreamPrefillTps(info, ub, tflops);

        return new GpuPlan(true, "", gpu.Name, gpu.Index, gpu.TotalMib, enabled, enabled ? mode : "off", budget, minMib, maxMib,
            (int)Math.Ceiling(denseNeed / SafetyFraction / 32.0) * 32, ub, est, Math.Round(gpuTps, 0), Math.Round(cpuTps, 0), 0.0);
    }

    /// <summary>Dense-mode decode: routed experts stay on the CPU, every layer hands off to the GPU twice.</summary>
    public static double EstimateDenseDecodeMs(GgufModelInfo info, double routedMs, double ssdWaitMs, double tflops, int ctxSize)
    {
        double denseGpuMs = DenseGpuMib(info) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;
        double kvGpuMs = KvF16Mib(info, ctxSize) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;
        return routedMs + ssdWaitMs + HandoffMsPerLayer * Math.Max(1, info.NLayer) + denseGpuMs + kvGpuMs;
    }
}
