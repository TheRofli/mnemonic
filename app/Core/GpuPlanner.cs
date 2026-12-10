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
    string Mode,          // "off" | "stream" | "dense" | "hybrid" (dense + routed experts of the last layers in VRAM)
    int BudgetMib,        // the VRAM the user gives GPU Assist
    int MinMib,           // smallest useful budget (ub 128 streaming)
    int MaxMib,           // slider ceiling
    int DenseNeedMib,     // budget from which dense mode starts at this context
    int Ubatch,
    int EstVramMib,
    double EstPrefillTps,
    double EstCpuPrefillTps,
    double DecodeTpsGpu,  // dense / hybrid only (0 otherwise); filled in by RunPlanCalculator
    int Preset = 1,               // the CFG preset this plan follows (0 lite, 1 prompt, 2 generation, 3 max)
    int GpuExpertLayers = 0,      // hybrid: routed experts of the last N MoE layers live in VRAM
    int MoeLayers = 0,
    IReadOnlyList<GpuPresetInfo>? Presets = null,
    int CapMib = 0,               // VRAM this PC actually gave the engine last time (0 = not measured)
    int HostWeightsMib = 0,       // weights left in RAM, which llama.cpp keeps in pinned (GPU-shared) host memory
    string KvType = "f16")        // generate / max: KV cache type in VRAM ("f16", "q8_0", "q8_0/q4_0")
{
    public static GpuPlan Locked(string reason, GpuInfo? gpu = null) => new(
        false, reason, gpu?.Name ?? "", gpu?.Index ?? -1, gpu?.TotalMib ?? 0, false, "off", 0, 0, 0, 0, 0, 0, 0, 0, 0);

    public bool ResidentLayers => Mode is "dense" or "hybrid";

    public double PrefillSpeedup => EstCpuPrefillTps > 0 && EstPrefillTps > 0 ? Math.Round(EstPrefillTps / EstCpuPrefillTps, 1) : 1.0;
}

/// <summary>One of the four CFG presets, sized for the current model and context.</summary>
public sealed record GpuPresetInfo(int Index, string Key, string Mode, int Ubatch, int VramMib, int ExpertLayers, bool Available, string Lock,
    double PromptTps = 0, double DecodeTps = 0, string KvType = "f16");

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
    /// <summary>
    /// GPU Assist never takes more than this, on any card: it is meant for office laptops and 4 GB GPUs next to everything
    /// else the user runs. The presets stay under LITE 384 / PROMPT 768 / GENERATE 1536 / MAX 2048 MiB.
    /// </summary>
    public const int HardCapMib = 2048;
    public static readonly int[] PresetCapMib = { 384, 768, 1536, 2048 };
    public const double SafetyFraction = 0.92;     // plan within 92% of the budget (sampled peaks can miss short spikes)
    // dense mode: two CPU<->GPU splits per layer (measured, Windows/Vulkan). 0.74 before v6.8.3, when the CPU split read its
    // three inputs from the GPU one synchronous round trip at a time; with one batched read a dense-mode token is 10.7 ms
    // (MiniCPM5, 28 layers) and 12.0 ms (Qwen4, 41 layers) shorter, i.e. 0.38 / 0.29 ms less per layer.
    public const double HandoffMsPerLayer = 0.40;
    /// <summary>
    /// The app loads with -lm dio, so llama.cpp keeps the RAM-side weights in pinned host memory: llama-server prompts run
    /// 1.3-2.0x the llama-bench (mmap) calibration (Qwen4 stream ub 2048 1190 vs 853; MiniCPM5 generation preset ~2900 vs
    /// 1773 predicted, max with 11 expert layers ~3500 vs 2242). Applied as a conservative 1.4x.
    /// </summary>
    public const double PinnedHostPrefillUplift = 1.4;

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

    /// <summary>KV cache bytes for a llama.cpp cache type: "f16", "q8_0" (8.5 bits) or "q8_0/q4_0" (K 8.5 + V 4.5 bits).</summary>
    public static double KvMib(GgufModelInfo info, int ctx, string kvType) =>
        KvF16Mib(info, ctx) * (kvType == "q8_0" ? 8.5 / 16.0 : kvType == "q8_0/q4_0" ? 6.5 / 16.0 : 1.0);

    /// <summary>
    /// Generate: dense weights + KV in VRAM. Compute = expert staging for prompt batches (2.3 T) + 80 MiB + 0.12 MiB per
    /// ubatch token + 0.002 MiB per context token + the F16 attention mask (ub x ctx). MiniCPM5 measured: 4K ub 2048 f16
    /// 1376 MiB (est 1383), 8K ub 1024 f16 1320 (1382), 128K ub 2048 q8_0/q4_0 3487 (3479).
    /// </summary>
    public static int DenseVramMib(GgufModelInfo info, int ctx, int ubatch, string kvType = "f16") =>
        (int)Math.Ceiling(DenseGpuMib(info) + KvMib(info, ctx, kvType) + 2.3 * ExpertTensorMib(info) + 80.0
            + 0.12 * ubatch + 0.002 * Math.Max(512, ctx) + ubatch * (double)Math.Max(512, ctx) * 2.0 / MiB);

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

    public static readonly string[] PresetKeys = { "lite", "prompt", "gen", "max" };

    public static int MoeLayersOf(GgufModelInfo info) => info.MoeLayers > 0 ? info.MoeLayers : Math.Max(1, info.NLayer);

    /// <summary>Routed experts of one MoE layer in MiB (VRAM measured: 264 MiB MiniCPM5 Q4_K, 298 MiB Qwen4 e6 Q3_K).</summary>
    public static double ExpertLayerMib(GgufModelInfo info) => info.RoutedBytes / (double)MoeLayersOf(info) / MiB;

    public static int HybridVramMib(GgufModelInfo info, int ctx, int ubatch, int layers) =>
        (int)Math.Ceiling(DenseVramMib(info, ctx, ubatch) + layers * ExpertLayerMib(info));

    /// <summary>
    /// Prompt speed when the dense layers stay in VRAM and a fraction of the routed experts too: only the experts left in RAM
    /// are streamed per batch.
    /// </summary>
    public static double EstimateResidentPrefillTps(GgufModelInfo info, int ubatch, double tflops, double gpuExpertFrac)
    {
        double streamedGib = info.RoutedBytes * Math.Clamp(1.0 - gpuExpertFrac, 0.0, 1.0) / GiB;
        double transferS = streamedGib / EstimateStreamGibs(tflops);
        double computeSPerTok = 0.25e-3 * Math.Pow(ActiveGib(info) / 1.35, 2.0) * (35.5 / Math.Max(0.5, tflops));
        return ubatch / (transferS + computeSPerTok * ubatch);
    }

    /// <summary>
    /// The four CFG presets for this model and context, all under the 2 GiB ceiling: 0 lite (ub 256 streaming), 1 prompt
    /// (fastest streaming ubatch that fits 768 MiB), 2 generate (attention, router, shared expert and KV resident, f16 KV when
    /// it fits 1.5 GiB, else q8_0), 3 max (the same in 2 GiB with q8_0 or q8_0/q4_0 KV and a larger ubatch: longer contexts).
    /// Routed experts stay in RAM: under 2 GiB a layer of them (~270 MiB) buys a few percent, the dense part ~40% (step28).
    /// KV quality vs f16 (MiniCPM5, 8K): q8_0 KLD 0.003, q8_0/q4_0 0.021; decode speed unchanged.
    /// </summary>
    public static GpuPlan Plan(GgufModelInfo info, GpuInfo? gpu, bool enabled, int preset, int ctxSize, int prefillThreads,
        bool vulkanEngineFound, bool mnemeKv = false, int capMib = 0)
    {
        if (!vulkanEngineFound) return GpuPlan.Locked("ENGINE WITHOUT VULKAN");
        if (gpu == null) return GpuPlan.Locked("NO VULKAN GPU");
        if (gpu.IsIntegrated) return GpuPlan.Locked("INTEGRATED GPU", gpu);
        if (!info.IsMoe) return GpuPlan.Locked("MoE MODELS ONLY", gpu);

        int minMib = (int)Math.Ceiling(StreamVramMib(info, 128) / SafetyFraction / 32.0) * 32;
        // leave the desktop / a game at least 1 GiB (or a quarter of a small card), and never more than the ceiling
        int maxMib = Math.Min(HardCapMib, Math.Max(minMib, (gpu.TotalMib - Math.Max(1024, gpu.TotalMib / 4)) / 32 * 32));
        if (gpu.TotalMib < minMib + 256) return GpuPlan.Locked("NOT ENOUGH VRAM", gpu);
        // what Windows really gave the engine on this PC (Vulkan and DXGI can report far more than a process gets)
        if (capMib > 0) maxMib = Math.Max(minMib, Math.Min(maxMib, capMib));
        double Room(int i) => Math.Min(PresetCapMib[i], maxMib) * SafetyFraction;

        double tflops = EstimateTflops(gpu.Name, gpu.TotalMib);
        double cpuTps = EstimateCpuPrefillTps(info, prefillThreads);
        int moeLayers = MoeLayersOf(info);
        string Need(int mib) => $"NEEDS ~{Math.Ceiling(mib / SafetyFraction / 1024.0 * 10) / 10:0.0} GB";

        var presets = new List<GpuPresetInfo>(4);
        int ubLite = StreamVramMib(info, 256) <= Room(0) ? 256 : 128;
        int vLite = StreamVramMib(info, ubLite);
        presets.Add(new(0, "lite", "stream", ubLite, vLite, 0, vLite <= Room(0), vLite <= Room(0) ? "" : Need(vLite)));

        // mneme-kv attention stays on the CPU and peaks at ub 1024 (v4.3 tiles); the llama.cpp path keeps gaining up to 2048
        int ubPrompt = mnemeKv ? 1024 : 2048;
        while (ubPrompt > ubLite && StreamVramMib(info, ubPrompt) > Room(1)) ubPrompt /= 2;
        int vPrompt = StreamVramMib(info, ubPrompt);
        bool promptOk = vPrompt <= Room(1) && ubPrompt > ubLite;
        presets.Add(new(1, "prompt", "stream", ubPrompt, vPrompt, 0, promptOk, promptOk ? "" : Need(StreamVramMib(info, mnemeKv ? 1024 : 2048))));

        // generate: lossless f16 KV first, q8_0 (KLD 0.003 on MiniCPM5) when f16 does not fit
        GpuPresetInfo Resident(int index, string key, (string Kv, int Ub)[] order)
        {
            foreach (var (kv, ub) in order)
            {
                int v = DenseVramMib(info, ctxSize, ub, kv);
                if (v <= Room(index)) return new(index, key, "dense", ub, v, 0, true, "", KvType: kv);
            }
            var (lastKv, lastUb) = order.Last();
            return new(index, key, "dense", lastUb, DenseVramMib(info, ctxSize, lastUb, lastKv), 0, false,
                Need(DenseVramMib(info, ctxSize, lastUb, lastKv)), KvType: lastKv);
        }
        var gen = Resident(2, "gen", new[] { ("f16", 1024), ("f16", 512), ("q8_0", 1024), ("q8_0", 512) });
        presets.Add(gen);
        presets.Add(Resident(3, "max", new[] { ("q8_0", 2048), ("q8_0", 1024), ("q8_0/q4_0", 2048), ("q8_0/q4_0", 1024),
            ("q8_0", 512), ("q8_0/q4_0", 512) }));

        int want = Math.Clamp(preset, 0, 3);
        var chosen = presets.Take(want + 1).LastOrDefault(x => x.Available) ?? presets.FirstOrDefault(x => x.Available);
        if (chosen == null) return GpuPlan.Locked("NOT ENOUGH VRAM", gpu) with { Presets = presets, MoeLayers = moeLayers, CapMib = capMib };

        double gpuTps = PinnedHostPrefillUplift * (chosen.Mode == "stream"
            ? EstimateStreamPrefillTps(info, chosen.Ubatch, tflops)
            : EstimateResidentPrefillTps(info, chosen.Ubatch, tflops, 0.0));
        int genNeed = DenseVramMib(info, ctxSize, 512, "q8_0");

        return new GpuPlan(true, "", gpu.Name, gpu.Index, gpu.TotalMib, enabled, enabled ? chosen.Mode : "off", chosen.VramMib, minMib, maxMib,
            (int)Math.Ceiling(genNeed / SafetyFraction / 32.0) * 32, chosen.Ubatch, chosen.VramMib, Math.Round(gpuTps, 0), Math.Round(cpuTps, 0), 0.0,
            chosen.Index, chosen.ExpertLayers, moeLayers, presets, capMib, KvType: chosen.KvType);
    }

    /// <summary>Plan of another (lower) preset of the same list, e.g. when the model does not fit in RAM for max.</summary>
    public static GpuPlan WithPreset(GpuPlan plan, GgufModelInfo info, int index, string lockMax)
    {
        if (plan.Presets == null || index < 0 || index >= plan.Presets.Count) return plan;
        var list = plan.Presets.Select(x => x.Index == 3 && lockMax != "" ? x with { Available = false, Lock = lockMax } : x).ToList();
        var p = list.Take(index + 1).LastOrDefault(x => x.Available);
        if (p == null) return plan with { Presets = list };
        double tflops = EstimateTflops(plan.DeviceName, plan.TotalMib);
        double gpuTps = PinnedHostPrefillUplift * (p.Mode == "stream"
            ? EstimateStreamPrefillTps(info, p.Ubatch, tflops)
            : EstimateResidentPrefillTps(info, p.Ubatch, tflops, p.ExpertLayers / (double)Math.Max(1, plan.MoeLayers)));
        return plan with
        {
            Presets = list, Preset = p.Index, Mode = plan.Enabled ? p.Mode : "off", Ubatch = p.Ubatch, EstVramMib = p.VramMib,
            BudgetMib = p.VramMib, GpuExpertLayers = p.ExpertLayers, EstPrefillTps = Math.Round(gpuTps, 0), KvType = p.KvType,
        };
    }

    /// <summary>Dense-mode decode: routed experts stay on the CPU, every layer hands off to the GPU twice.</summary>
    public static double EstimateDenseDecodeMs(GgufModelInfo info, double routedMs, double ssdWaitMs, double tflops, int ctxSize)
    {
        double denseGpuMs = DenseGpuMib(info) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;
        double kvGpuMs = KvF16Mib(info, ctxSize) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;
        return routedMs + ssdWaitMs + HandoffMsPerLayer * Math.Max(1, info.NLayer) + denseGpuMs + kvGpuMs;
    }
}
