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
    string KvType = "f16",        // generate / max: KV cache type in VRAM ("f16", "q8_0", "q8_0/q4_0")
    int DenseLayers = 0,          // dense: 0 = the dense part of every block; N = only that of the last N blocks (+ the LM head)
    bool HeadOnGpu = false,       // the LM head (output.weight) in VRAM (dense mode)
    bool KvOnGpu = true,          // dense: false = KV cache and attention stay in RAM (-nkvo, mnemo-kv kept on)
    int KvGpuLayers = 0,          // KV in RAM: the KV cache of the last N blocks in VRAM all the same (three-tier KV)
    bool MtpOff = false,          // the built-in MTP did not fit next to this preset's layers: run without it
    bool KvGpuSparse = false,     // dense + mnemo-kv: native Vulkan GPU sparse attention over K8V4 pages in RAM/VRAM
    int CacheMib = 0)             // v9.0 "mec": VRAM banks of the expert cache (hot experts of every layer)
{
    public static GpuPlan Locked(string reason, GpuInfo? gpu = null) => new(
        false, reason, gpu?.Name ?? "", gpu?.Index ?? -1, gpu?.TotalMib ?? 0, false, "off", 0, 0, 0, 0, 0, 0, 0, 0, 0);

    public bool ResidentLayers => Mode is "dense" or "hybrid" or "mec";

    /// <summary>v9.0 expert cache: routed experts in pinned RAM read over PCIe, the hottest of every layer in VRAM banks.</summary>
    public bool ExpertCache => Mode == "mec";

    /// <summary>Dense mode with only the last DenseLayers blocks (and the LM head) on the GPU.</summary>
    public bool PartialDense => Mode == "dense" && DenseLayers > 0;

    /// <summary>Dense / hybrid mode with the KV cache in VRAM (mnemo-kv off); false for the long-context weights-only plan.</summary>
    public bool KvInVram => ResidentLayers && KvOnGpu;

    public double PrefillSpeedup => EstCpuPrefillTps > 0 && EstPrefillTps > 0 ? Math.Round(EstPrefillTps / EstCpuPrefillTps, 1) : 1.0;
}

/// <summary>One of the four CFG presets, sized for the current model and context.</summary>
public sealed record GpuPresetInfo(int Index, string Key, string Mode, int Ubatch, int VramMib, int ExpertLayers, bool Available, string Lock,
    double PromptTps = 0, double DecodeTps = 0, string KvType = "f16", int DenseLayers = 0, bool HeadOnGpu = false,
    bool KvOnGpu = true, int KvGpuLayers = 0, bool MtpOff = false, bool KvGpuSparse = false, int CacheMib = 0);

/// <summary>Decision produced when post-launch VRAM verification detects Windows WDDM shared-memory spilling.</summary>
public sealed record SpillRecoveryDecision(
    int RetryCapMib,
    bool PersistCap,
    bool OtherAppHoldingVram,
    bool LikelySlabEviction,
    double SpilledMib,
    string ToastMessage);

/// <summary>
/// GPU Assist planning (v6.7). Calibrated on an RTX 4070 SUPER (MiniCPM5-15B-A2.5B Q4_K, Qwen4 e6 Q3_K):
/// with the LM head kept on the CPU and outputs capped at 80, weight streaming needs about one expert tensor of the
/// largest layer for the compute buffer (cb = T + 0.19..0.20 MiB per ubatch token) plus ~1.3 T of transfer staging, so
/// VRAM ~ 2.3 T + 0.23 ub + 16 MiB (measured peaks: MiniCPM5 237/271/318/630 MiB at ub 128/256/512/2048, Qwen4
/// 275/309/367/492/719 MiB at ub 128..2048). Prefill per ubatch = transfer of all streamed weights + compute per token
/// (MiniCPM5 0.74 s + 0.25 ms/token, Qwen4 1.12 s + 0.64 ms/token on that card). Dense mode (all non-expert layers + KV on
/// the GPU): decode = routed experts on the CPU + ~0.74 ms of CPU/GPU hand-off per layer (MiniCPM5 23.1 / Qwen4 19.7 tok/s
/// at depth 0; 28.3 / 26.1 tok/s at 8K / 16K vs 16.9 / 13.7 on mnemo-kv Balanced, CPU).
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

    /// <summary>
    /// Qwen4's MAX alone may take 2.5 GB: its dense part is 2.4 GB, and with 2 GB the last 14 of its 41 layers stayed on the
    /// CPU (128K: 18.2 tok/s at 1.8 GB, all layers 24.9 at 2.35 GB). Every other preset and model keeps the 2 GB ceiling.
    /// </summary>
    public const int Qwen4MaxCapMib = 2560;

    /// <summary>v8.1.2: the KV scan in VRAM over its bandwidth-only estimate (see RunPlanCalculator.HybridKvScanCalib).</summary>
    public const double KvScanCalib = 2.5;

    /// <summary>
    /// Models with a built-in MTP block (Qwen4): OVERLOAD hybrid MAX only with at least this share of the MoE layers' experts in
    /// VRAM, and only up to OverloadHybridMaxCtxMtp. v8.1.3, Qwen4 Q3, RTX 4070 SUPER with 9.5 GB free (17 of 41 layers), Turbo:
    /// hybrid 40.5 tok/s at 2-8K / 44.6 at 15K vs dense 34.9 / 36.0 at 16K; 42.3 vs 32.8 at 30K of 32K. At 128K the hybrid
    /// (13 of 41 next to the q8_0/q4_0 cache) collapsed: 25.3 at 2-8K, 7.8 at 120K, while dense held 26.0 at 120K.
    /// </summary>
    public const double OverloadHybridMinFrac = 0.35;
    public const int OverloadHybridMaxCtxMtp = 32768;

    /// <summary>
    /// Usable VRAM ceiling in OVERLOAD mode: leaves ~8% (at least 896 MiB) of total VRAM for Windows/DWM (~11.0 GiB on 12 GB GPUs)
    /// and also respects live free VRAM (leaving ~6% / >=384 MiB breathing room so Vulkan allocations never overflow desktop usage
    /// and trigger Windows WDDM multi-GB slab eviction to Shared RAM).
    /// </summary>
    public static int OverloadMaxVramMib(int totalGpuMib, int freeGpuMib = 0)
    {
        int reserve = Math.Max(896, totalGpuMib / 12);
        int totalCeiling = Math.Max(512, (totalGpuMib - reserve) / 32 * 32);
        if (freeGpuMib > 0 && freeGpuMib < totalGpuMib)
        {
            // Leave ~6% of total (at least 640 MiB) of live free VRAM for Windows DWM/apps (v8.1: was 12.5% of free, plus an 8%
            // planning margin, both sized for the ReBAR spill that GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM now prevents).
            int liveCeiling = Math.Max(512, (freeGpuMib - OverloadFreeReserveMib(totalGpuMib)) / 32 * 32);
            return Math.Min(totalCeiling, liveCeiling);
        }
        return totalCeiling;
    }

    /// <summary>What an OVERLOAD plan leaves of the free VRAM.</summary>
    public static int OverloadFreeReserveMib(int totalGpuMib) => Math.Max(640, totalGpuMib / 16);

    /// <summary>v9.5.4: the free VRAM of a card that only the Windows desktop uses.</summary>
    public static int IdleFreeVramMib(int totalGpuMib) => totalGpuMib - Math.Max(512, totalGpuMib / 16);

    /// <summary>v9.5.4: other programs hold the card from this much on, over what the desktop takes (a browser stays under it).</summary>
    public const int VramHeldMinMib = 1024;

    /// <summary>
    /// Live free VRAM ceiling applied to both SAFE and OVERLOAD plans so we never knowingly exceed real free VRAM.
    /// </summary>
    public static int LiveFreeCeilingMib(int totalGpuMib, int freeGpuMib)
    {
        if (freeGpuMib <= 0 || freeGpuMib >= totalGpuMib) return totalGpuMib;
        int freeReserve = Math.Max(384, freeGpuMib / 16);
        return Math.Max(512, (freeGpuMib - freeReserve) / 32 * 32);
    }

    /// <summary>
    /// Computes an honest, non-destructive recovery plan when post-launch PDH counters show a WDDM Shared-RAM spill.
    /// Distinguishes (1) genuine game/3D-app VRAM pressure, (2) Windows WDDM 4 GiB Vulkan slab eviction on a slight
    /// overflow (where DedicatedMib collapses to ~4.7 GB even while 9+ GB was free!), and (3) a real WDDM per-process budget cap.
    /// </summary>
    public static SpillRecoveryDecision ComputeSpillRecovery(
        double dedicatedMib, double sharedMib, int estVramMib, int hostWeightsMib,
        int totalGpuMib, int liveFreeMib, bool fullscreenApp)
    {
        double spilled = Math.Max(0.0, sharedMib - hostWeightsMib);
        int dedCap = Math.Max(256, (int)(dedicatedMib - 128));
        int effFree = liveFreeMib > 0 ? Math.Min(totalGpuMib > 0 ? totalGpuMib : liveFreeMib, liveFreeMib) : totalGpuMib;

        // Only blame another app/game when a fullscreen 3D app is active OR real live free VRAM is genuinely low (<55%).
        bool otherAppHolding = fullscreenApp || (totalGpuMib > 0 && effFree > 0 && effFree < (int)(totalGpuMib * 0.55));

        // NVIDIA Vulkan maxMemoryAllocationSize is 4 GiB: overflowing free VRAM by even ~0.5 GiB makes WDDM evict an
        // entire 4 GiB weight slab to Shared RAM, dropping DedicatedMib far below actual free VRAM.
        bool likelySlabEviction = !otherAppHolding
            && totalGpuMib > 0
            && effFree >= (int)(totalGpuMib * 0.60)
            && dedicatedMib < effFree * 0.65
            && estVramMib > effFree - 1024;

        int retryCap;
        bool persistCap;
        string toast;
        if (otherAppHolding)
        {
            retryCap = dedCap;
            persistCap = false;
            toast = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"Another app/game is holding VRAM right now (~{effFree / 1024.0:0.0} GB free) — relaunching smaller for this session only.");
        }
        else if (likelySlabEviction)
        {
            int stepDown = Math.Min(effFree - 896, estVramMib - 1280);
            retryCap = Math.Max(dedCap, Math.Max(512, stepDown / 32 * 32));
            persistCap = false;
            toast = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"Plan exceeded live free VRAM (~{effFree / 1024.0:0.0} GB free; {spilled / 1024.0:0.0} GB spilled to RAM) — relaunching at ~{retryCap / 1024.0:0.0} GB to fit cleanly.");
        }
        else
        {
            retryCap = dedCap;
            persistCap = totalGpuMib <= 0 || dedCap >= (int)(totalGpuMib * 0.40);
            toast = effFree > 0
                ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"Windows WDDM gave the engine ~{dedicatedMib / 1024.0:0.0} GB of {effFree / 1024.0:0.0} GB free VRAM ({spilled / 1024.0:0.0} GB spilled to RAM) — relaunching with a plan that fits.")
                : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"Windows gave the engine only ~{dedCap / 1024.0:0.0} GB of VRAM ({spilled / 1024.0:0.0} GB spilled to RAM) — relaunching with a plan that fits.");
        }

        return new SpillRecoveryDecision(retryCap, persistCap, otherAppHolding, likelySlabEviction, spilled, toast);
    }

    /// <summary>
    /// Detects a stale VRAM spill cap left over from when a game or heavy 3D app was open:
    /// a cap under 40% of total VRAM while >=75% of VRAM is now free (Windows baseline WDDM per-process budget on an idle
    /// desktop is ~50-85%, never &lt;40%, so clearing this heals gaming-time caps without fighting WDDM).
    /// </summary>
    public static bool IsStaleGamingCap(int capMib, int totalMib, int freeMib) =>
        capMib > 0 && totalMib > 0 && capMib < (int)(totalMib * 0.40) && freeMib >= (int)(totalMib * 0.75);

    /// <summary>The ceiling of preset `index` for this model (uncapped up to ~92% VRAM in OVERLOAD).</summary>
    public static int PresetCap(GgufModelInfo info, int index, bool overload = false, int maxMib = 0)
    {
        int idx = Math.Clamp(index, 0, PresetCapMib.Length - 1);
        if (!overload)
            return idx == 3 && info.Arch == "qwen4exp" ? Qwen4MaxCapMib : PresetCapMib[idx];
        int ceiling = maxMib > 0 ? maxMib : HardCapMib;
        return idx switch
        {
            0 => PresetCapMib[0],
            1 => PresetCapMib[1],
            2 => Math.Min(4096, ceiling),
            _ => ceiling,
        };
    }

    /// <summary>The most GPU Assist takes for this model, on any card.</summary>
    public static int HardCap(GgufModelInfo info, bool overload = false, int totalGpuMib = 0) =>
        overload && totalGpuMib > 0
            ? OverloadMaxVramMib(totalGpuMib)
            : (info.Arch == "nanbeige" ? 4608 : (info.Arch == "qwen4exp" ? Qwen4MaxCapMib : HardCapMib));
    public const double SafetyFraction = 0.92;     // plan within 92% of the budget (sampled peaks can miss short spikes)
    // dense mode: two CPU<->GPU splits per layer (measured, Windows/Vulkan). 0.74 before v6.8.3, when the CPU split read its
    // three inputs from the GPU one synchronous round trip at a time; with one batched read a dense-mode token is 10.7 ms
    // (MiniCPM5, 28 layers) and 12.0 ms (Qwen4, 41 layers) shorter, i.e. 0.38 / 0.29 ms less per layer. 0.40 until v6.8.8;
    // the v6.8.8 engine measured MiniCPM5 all dense layers 39.5 / 39.7 tok/s at 8K / 32K (forecast 33.4 / 31.9 with 0.40,
    // 39.2 / 38.4 with 0.24) and Qwen4 32 of 41 blocks + MTP 27.7 at 8K (24.0 / 27.0).
    public const double HandoffMsPerLayer = 0.24;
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

    /// <summary>v9.6: layer by layer where the layers differ (sliding windows, blocks without a cache).</summary>
    public static double KvF16Mib(GgufModelInfo info, int ctx, int ubatch = 2048) => info.KvBytesF16(ctx, ubatch) / MiB;

    /// <summary>KV cache bytes for a llama.cpp cache type: "f16", "q8_0" (8.5 bits) or "q8_0/q4_0" (K 8.5 + V 4.5 bits).</summary>
    public static double KvMib(GgufModelInfo info, int ctx, string kvType, int ubatch = 2048) =>
        KvF16Mib(info, ctx, ubatch) * (kvType == "q8_0" ? 8.5 / 16.0 : kvType == "q8_0/q4_0" ? 6.5 / 16.0 : 1.0);

    /// <summary>
    /// Generate: dense weights + KV in VRAM. Compute = expert staging for prompt batches (2.3 T) + 80 MiB + 0.12 MiB per
    /// ubatch token + 0.002 MiB per context token + the F16 attention mask (ub x ctx). MiniCPM5 measured: 4K ub 2048 f16
    /// 1376 MiB (est 1383), 8K ub 1024 f16 1320 (1382), 128K ub 2048 q8_0/q4_0 3487 (3479).
    /// </summary>
    public static int DenseVramMib(GgufModelInfo info, int ctx, int ubatch, string kvType = "f16") =>
        (int)Math.Ceiling(DenseGpuMib(info) + KvMib(info, ctx, kvType, ubatch) * (kvType == "f16" ? F16KvPeakFactor : kvType == "q8_0" ? Q8KvPeakFactor : 1.0)
            + 2.3 * ExpertTensorMib(info) + 80.0
            + 0.12 * ubatch + 0.002 * Math.Max(512, ctx) + 1.4 * ubatch * (double)Math.Max(512, ctx) * 2.0 / MiB);

    /// <summary>
    /// An f16 KV cache in VRAM peaks well above its size: MiniCPM5 8K, f16 ub 1024 / 512 1573-1598 / 1555 MiB (estimate
    /// without this 1399 / 1330), q8_0 ub 1024 1415 (1294). Counted 1.66x, GENERATE takes q8_0 there (KLD 0.003, 39.5 vs
    /// 40.3 tok/s) instead of passing its ceiling. A q8_0 KV cache and large-ubatch 32K masks also peak above raw size
    /// (mneme-1 32K ub 1024 q8_0 2064 MiB and ub 2048 q8_0/q4_0 2058 MiB > 2048 vs ub 1024 q8_0/q4_0 1772 MiB): 1.20x on
    /// q8_0 plus 1.4x on the mask keeps mneme-1 32K MAX at q8_0/q4_0 ub 1024 (1772 MiB <= 2048).
    /// </summary>
    public const double F16KvPeakFactor = 1.66;
    public const double Q8KvPeakFactor = 1.20;

    /// <summary>The LM head (output.weight) in MiB; 0 when the model ties it to the token embeddings.</summary>
    public static double HeadMib(GgufModelInfo info) => info.OutputBytes / MiB;

    /// <summary>MTP / nextn blocks after the last block (Qwen4: blk.40): llama.cpp counts them as its last layers.</summary>
    public static int NextnLayers(GgufModelInfo info) => info.BlkNextnBytes > 0 ? 1 : 0;

    /// <summary>Non-expert weights of one block in VRAM (the LM head and the token embeddings not included).</summary>
    public static double LayerDenseMib(GgufModelInfo info) =>
        Math.Max(0.0, DenseGpuMib(info) - HeadMib(info)) / Math.Max(1, info.NLayer);

    /// <summary>
    /// Partial generate, for models whose whole dense part does not fit the preset (Qwen4: 1.8 GiB of attention, linear
    /// attention, hyper-connections and LM head): the LM head and the dense part + KV of the last `layers` blocks in VRAM,
    /// the first blocks entirely on the CPU. VRAM = the streaming budget at this ubatch (Vulkan context, expert staging,
    /// compute) + head + per block (dense weights + KV share) + mask. Measured, Qwen4 e6 Q3_K at 8K f16 ub 256:
    /// head only 739 MiB (est 736), the last 9 / 19 / 23 / 28 / 33 of 41 blocks 1080 / 1500 / 1664 / 1866 / 2067 MiB (est
    /// 1113 / 1510 / 1669 / 1868 / 2066); 28 blocks at ub 512 1924 (est 1932).
    /// </summary>
    public static int PartialDenseVramMib(GgufModelInfo info, int ctx, int ubatch, int layers) =>
        (int)Math.Ceiling(StreamVramMib(info, ubatch) + HeadMib(info)
            + (layers + NextnLayers(info)) * (LayerDenseMib(info) + KvMib(info, ctx, "f16") / Math.Max(1, info.NLayer))
            + 0.002 * Math.Max(512, ctx) + ubatch * (double)Math.Max(512, ctx) * 2.0 / MiB);

    /// <summary>Most blocks whose dense part fits `roomMib` in partial generate (0 when not even the head fits).</summary>
    public static int LargestPartialLayers(GgufModelInfo info, int ctx, int ubatch, double roomMib)
    {
        int n = 0;
        while (n + 1 < info.NLayer && PartialDenseVramMib(info, ctx, ubatch, n + 1) <= roomMib) n++;
        return PartialDenseVramMib(info, ctx, ubatch, n) <= roomMib ? n : 0;
    }

    /// <summary>
    /// Where partial generate with the KV cache in VRAM pays: from a quarter of the blocks, and only when the CPU path does not
    /// use mnemo-kv (it turns off when a layer's KV cache is offloaded, and stock CPU attention then costs more than the GPU
    /// blocks save: MiniCPM5 at 2.4K, 14.7 tok/s stock vs 22.3 mnemo-kv on the CPU); with mnemo-kv the KV-in-RAM plan keeps
    /// it. Measured Qwen4 e6 (8K, 2.4K prompt, -t 4): CPU 10.7 tok/s, head + the last 9 / 19 / 33 of 41 blocks 12.3 / 14.7 /
    /// 20.5, all blocks 32.6 (2.4 GiB); 32K, the last 18 blocks: 14.7 vs 11.4 on the CPU.
    /// </summary>
    public static bool PartialDenseAllowed(GgufModelInfo info, bool mnemoKv) => info.OutputBytes > 0 && !mnemoKv;

    /// <summary>
    /// When both fit, the KV cache stays in VRAM while it leaves at least this share of the blocks the KV-in-RAM plan would
    /// take. Qwen4 e6, ~1.9 GB: 8K, 26 blocks with KV 17.0 tok/s (prompt 650) vs 30 with KV in RAM 14.3 (prompt 440);
    /// 32K, 18 blocks with KV 14.7 vs 30 with KV in RAM (17.2 at 128K); CPU 9.8 / 11.4.
    /// </summary>
    public const double KvInVramMinBlockShare = 0.8;

    public static int MinPartialLayers(GgufModelInfo info) => Math.Max(4, (info.NLayer + 3) / 4);

    /// <summary>
    /// VRAM that Qwen4's built-in MTP (draft-mtp against the target model) adds where the LM head is on the GPU: the device
    /// copy of the hidden states it drafts from (n_batch 2048 x 8192 floats, 64 MiB), its compute buffer at ub 64 (9-12 MiB,
    /// its ops kept next to their weights) and its block's KV, and the target's last layer computed for every row of a
    /// prompt batch. Measured peaks over the same plan without MTP: GENERATE +216 / +157 MiB, MAX +168 / +176 at 8K / 128K.
    /// The streaming presets keep the head, and so the MTP context, on the CPU (LITE +1 MiB).
    /// </summary>
    public const int SelfMtpGpuMib = 224;

    /// <summary>
    /// Contexts where the CPU path uses mnemo-kv: the dense weights in VRAM (all of them, or the head and those of the last
    /// blocks), KV cache and attention in RAM (llama.cpp -nkvo), which keeps mnemo-kv on; VRAM does not depend on the
    /// context. The engine keeps Qwen4's linear-attention states with their GPU layer (LLAMA_RS_OFFLOAD=1) and runs its QSA
    /// indexer next to its cache in RAM (kv_in_ram.patch). Measured at 128K (20% RAM / 80% NVMe tier, 2.4K prompt):
    /// MiniCPM5 all weights 23.5 tok/s at 1054 MiB vs 18.3 on the CPU (prompt 411 vs 128); Qwen4 head + last 30 blocks
    /// 17.2 tok/s at 1953 MiB vs 11.4 (prompt 455 vs 79).
    /// </summary>
    public static bool KvInRamDenseAllowed(GgufModelInfo info, bool mnemoKv) => mnemoKv || info.Arch is "qwen4exp" or "qwen3next";

    /// <summary>
    /// VRAM that Qwen4's built-in MTP adds when the KV cache is in RAM (-nkvo): MTP's own KV cache stays in RAM too, so VRAM
    /// holds only h_nextn (64.0 MiB) + MTP compute buffer at ub 64 (8.5 MiB) + margin (measured 72.6 MiB via -lv 4).
    /// </summary>
    public const int SelfMtpKvInRamGpuMib = 96;

    /// <summary>Linear-attention / recurrent state of one GPU block, kept with it (Qwen4/Qwen3-Next: ~2 MiB/layer).</summary>
    public static double RecurrentStateMib(GgufModelInfo info) => info.Arch is "qwen4exp" or "qwen3next" ? 2.0 : 0.0;

    /// <summary>
    /// KV-in-RAM plan: the streaming budget at this ubatch + all dense weights (layers 0), or the head + the dense weights and
    /// recurrent state of the last `layers` blocks + 40 MiB. Calibrated at 128K: MiniCPM5 all, ub 512, 1054 MiB (est 1076);
    /// Qwen4 last 30, ub 512, 1953 MiB (est 1970), 1843 at 8K. Above 128K a reserve of 0.9 MiB per 1K tokens of context for
    /// the buffers that still grow with it (Qwen4 +110 MiB from 8K to 128K).
    /// </summary>
    public static int KvInRamDenseVramMib(GgufModelInfo info, int ubatch, int layers = 0, int ctx = 131072)
    {
        // v6.8.8 engine: Qwen4's indexer pooling runs next to its cache in RAM, its prompt batches no longer reserve GPU room
        // for it (128K: GENERATE 15 blocks 1412 -> 1310 MiB, MAX 27 blocks 1845 -> 1743)
        double longCtx = 0.0009 * Math.Max(0, ctx - 131072) - (info.Arch == "qwen4exp" ? Qwen4PoolingMib : 0.0);
        return layers <= 0
            ? (int)Math.Ceiling(StreamVramMib(info, ubatch) + DenseGpuMib(info) + info.NLayer * RecurrentStateMib(info) + longCtx)
            : (int)Math.Ceiling(StreamVramMib(info, ubatch) + HeadMib(info) + 40.0 + longCtx
                + (layers + NextnLayers(info)) * (LayerDenseMib(info) + RecurrentStateMib(info)));
    }

    /// <summary>
    /// Native Vulkan GPU sparse attention (mnemo-kv C4 v5.2, LLAMA_MNEMO_KV_GPU=1): keeps a fixed K8V4 page cache +
    /// Q8 Quest index in VRAM and runs Quest + paged attention on the GPU in the same split as dense weights.
    /// Supports both MoE (MiniCPM5 / mneme-1: 28L 2KV, ~245 MiB @ 128K -> 27-31 tok/s) and looped/dense GQA models
    /// (Nanbeige4.3-3B: 44L 8KV, ~686/978 MiB -> 66-98 tok/s @ 32K-128K, 51 tok/s on 4 GB GPUs!).
    /// </summary>
    public static bool KvGpuSparseAllowed(GgufModelInfo info, bool mnemoKv, int ctx, bool engineKvGpu, bool kvGpuModeOk) =>
        engineKvGpu && kvGpuModeOk && mnemoKv && info.HeadDim == 128 && ctx <= 131072 &&
        ((info.Arch == "minicpm5_moe" && info.NKvHeads == 2) ||
         (info.Arch == "nanbeige" && info.NKvHeads == 8));

    /// <summary>VRAM added by C4 GPU sparse attention: VramStore + Q8 Quest index + scratch.</summary>
    public static int KvGpuSparseVramMib(GgufModelInfo info, int ctx, int slots = 0)
    {
        if (info.Arch == "nanbeige" && info.NKvHeads == 8)
        {
            int effSlots = slots > 0 ? slots : 256;
            double vramStoreMib = info.EffectiveAttnLayers * effSlots * 52.0 / 1024.0;
            double questMib = 390.0 * Math.Max(512, ctx) / 131072.0;
            return (int)Math.Ceiling(vramStoreMib + questMib + 16.0);
        }
        return 192 + (int)Math.Ceiling(60.0 * Math.Max(512, ctx) / 131072.0);
    }

    /// <summary>KV cache type of the blocks whose KV goes to VRAM in the three-tier layout (KLD 0.003 vs f16 on MiniCPM5).</summary>
    public const string KvSplitType = "q8_0";

    /// <summary>
    /// Three-tier KV (v6.8.8, engine LLAMA_KV_GPU_LAYERS + LLAMA_MNEMO_KV_SPLIT): with all dense weights in VRAM and mnemo-kv
    /// serving the KV cache from RAM / NVMe (-nkvo), the KV cache of the last N blocks stays in VRAM. Every layer keeps
    /// computing on the GPU (placing the KV with -ngl N instead moved the first layers' small ops to the CPU: -20%).
    /// mnemo-kv paths only, not Qwen4 (its attention layers hold 256 MiB of KV each at 128K, and MAX fills its room with
    /// dense blocks).
    /// </summary>
    public static bool KvSplitAllowed(GgufModelInfo info, bool mnemoKv, bool engineSplit) =>
        engineSplit && mnemoKv && info.Arch != "qwen4exp" && info.NLayer > 1;

    /// <summary>
    /// VRAM of N blocks' KV cache (q8_0) and of their GPU attention (the f16 mask, ub x ctx, twice, + 20 MiB). MiniCPM5
    /// ub 512, over the KV-in-RAM plan: 32K N 9 / 27 +186 / +531 MiB (this: +214 / +535); 128K N 3 / 9 / 12 +450 / +742 /
    /// +946 (this: +480 / +886 / +1089).
    /// </summary>
    public static int KvSplitVramMib(GgufModelInfo info, int ctx, int ubatch, int layers) => layers <= 0 ? 0 :
        (int)Math.Ceiling(layers * KvMib(info, ctx, KvSplitType) / Math.Max(1, info.NLayer)
            + 2.0 * ubatch * (double)Math.Max(512, ctx) * 2.0 / MiB + KvSplitComputeMib);

    public const double KvSplitComputeMib = 20.0;

    /// <summary>Most blocks whose KV cache fits `roomMib` next to the KV-in-RAM plan (at most all but one).</summary>
    public static int LargestKvSplitLayers(GgufModelInfo info, int ctx, int ubatch, double roomMib)
    {
        int n = 0;
        while (n + 1 < info.NLayer && KvSplitVramMib(info, ctx, ubatch, n + 1) <= roomMib) n++;
        return n;
    }

    /// <summary>
    /// Generation of the three-tier layout relative to the KV-in-RAM plan: 1 + c x (share of the blocks whose KV is in VRAM).
    /// MiniCPM5: 32K 9 / 18 / 27 of 28 blocks 1.10 / 1.18 / 1.24, 128K 3 / 9 / 12 1.06 / 1.09 / 1.13 (this: 1.08 / 1.17 /
    /// 1.25, 1.03 / 1.08 / 1.11).
    /// </summary>
    public static double KvSplitGain(GgufModelInfo info, int layers) =>
        1.0 + KvSplitGainFull * Math.Clamp(layers / (double)Math.Max(1, info.NLayer), 0.0, 1.0);
    public const double KvSplitGainFull = 0.26;

    /// <summary>The three-tier layout pays only from this many blocks with their KV in VRAM.</summary>
    public const int KvSplitMinLayers = 2;

    public const double Qwen4PoolingMib = 96.0;

    /// <summary>Most blocks whose dense part fits `roomMib` with the KV cache in RAM (0 when not even the head fits).</summary>
    public static int LargestKvInRamLayers(GgufModelInfo info, int ubatch, double roomMib, int ctx = 131072)
    {
        int n = 0;
        while (n + 1 < info.NLayer && KvInRamDenseVramMib(info, ubatch, n + 1, ctx) <= roomMib) n++;
        return n;
    }

    /// <summary>
    /// Generation of the KV-in-RAM plan relative to the CPU path at the same context: 1 + c x (dense share of the bytes read
    /// per token) x (share of the blocks on the GPU), c = 0.55, or 0.75 for Qwen4 (its linear-attention layers are costly on
    /// the CPU). Measured: MiniCPM5 all blocks, 128K, 1.28 (this: 1.27); Qwen4 17 / 30 of 41 at 8K 1.24 / 1.47, 30 at 128K
    /// 1.50 (this: 1.24 / 1.44).
    /// </summary>
    public static double KvInRamGain(GgufModelInfo info, double gpuBlockFrac)
    {
        double denseShare = Math.Clamp(DenseGpuMib(info) * MiB / Math.Max(1.0, info.ActiveBytesPerTok), 0.0, 1.0);
        // v6.8.8 engine: Qwen4 gains more per block the more blocks are on the GPU (its index pooling no longer crosses over):
        // head + 11 / 36 of 41 blocks 1.12-1.20 / 1.70 over the CPU path (both with MTP), so the block share counts as f^1.5
        double c = info.Arch == "qwen4exp" ? 1.09 : 0.55;
        return 1.0 + c * denseShare * Math.Pow(Math.Clamp(gpuBlockFrac, 0.0, 1.0), 1.5);
    }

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
        // v9.5.2: mneme-1 Q4 with every layer in VRAM reads a 6K-token prompt at 7172 tok/s with engine 1.0.5 (forecast 4695)
        if (gpuExpertFrac >= 0.999 && info.Arch == "minicpm5_moe") computeSPerTok *= 0.65;
        return ubatch / (transferS + computeSPerTok * ubatch);
    }

    /// <summary>
    /// v9.5.3: the same for a plan the engine runs without the expert cache. NemoChonk's experts left in RAM are computed on the
    /// CPU for a prompt too (its pinned host buffer is off, see EngineRunPlan.CpuExpertsNoHost): 88-99 tok/s measured, 260 forecast.
    /// </summary>
    public static double EstimateLayerPrefillTps(GgufModelInfo info, int ubatch, double tflops, double gpuExpertFrac)
    {
        double tps = EstimateResidentPrefillTps(info, ubatch, tflops, gpuExpertFrac);
        return info.Arch == "nemochonk" && gpuExpertFrac < 0.999 ? Math.Min(tps, 95.0 / Math.Max(0.05, 1.0 - gpuExpertFrac) / PinnedHostPrefillUplift) : tps;
    }

    /// <summary>
    /// The four CFG presets for this model and context, all under the 2 GiB ceiling: 0 lite (ub 256 streaming), 1 prompt
    /// (fastest streaming ubatch that fits 768 MiB), 2 generate (attention, router, shared expert and KV resident, f16 KV when
    /// it fits 1.5 GiB, else q8_0), 3 max (the same in 2 GiB with q8_0 or q8_0/q4_0 KV and a larger ubatch: longer contexts).
    /// Routed experts stay in RAM: under 2 GiB a layer of them (~270 MiB) buys a few percent, the dense part ~40% (step28).
    /// KV quality vs f16 (MiniCPM5, 8K): q8_0 KLD 0.003, q8_0/q4_0 0.021; decode speed unchanged. When the whole dense part
    /// does not fit (Qwen4: 2.4 GiB), generate and max hold the LM head and the dense part of as many last blocks as fit
    /// (v6.8.4; Qwen4 e6 at 8K: 14 / 26 of 41 blocks, 13.6 / 17.1 tok/s vs 10.7 on the CPU).
    /// </summary>
    public static GpuPlan Plan(GgufModelInfo info, GpuInfo? gpu, bool enabled, int preset, int ctxSize, int prefillThreads,
        bool vulkanEngineFound, bool mnemoKv = false, int capMib = 0, bool selfMtp = false, bool engineKvSplit = false,
        bool engineKvGpu = false, bool kvGpuModeOk = true, bool overload = false, bool allowHybrid = true,
        bool engineMec = false, bool mecRamOk = false, bool fastKv = false, Func<GpuPresetInfo, double>? decodeTps = null,
        double hostBwGbs = 30.5, int draftMib = 0, bool mtpOnPart = false)
    {
        if (!vulkanEngineFound) return GpuPlan.Locked("ENGINE WITHOUT VULKAN");
        if (gpu == null) return GpuPlan.Locked("NO VULKAN GPU");
        if (gpu.IsIntegrated) return GpuPlan.Locked("INTEGRATED GPU", gpu);
        if (info.Arch == "nanbeige")
        {
            return PlanNanbeige(info, gpu, enabled, ctxSize, prefillThreads, capMib, mnemoKv, engineKvGpu, kvGpuModeOk, overload);
        }
        if (!info.IsMoe) return PlanDenseModel(info, gpu, enabled, preset, ctxSize, prefillThreads, capMib, overload, hostBwGbs, draftMib > 0 ? draftMib : selfMtp ? ModelMtpMib(info, ctxSize) : 0, draftMib > 0 || mtpOnPart);

        int minMib = (int)Math.Ceiling(StreamVramMib(info, 128) / SafetyFraction / 32.0) * 32;
        // 16GB SAFE leaves >=1 GiB (or 25% of a small card) and respects the 2–2.5 GB ceiling;
        // OVERLOAD lifts the artificial ceiling up to ~92% of GPU VRAM while still respecting live free VRAM.
        int maxMib = overload
            ? Math.Max(minMib, OverloadMaxVramMib(gpu.TotalMib, gpu.FreeMib))
            : Math.Min(HardCap(info), Math.Max(minMib,
                Math.Min((gpu.TotalMib - Math.Max(1024, gpu.TotalMib / 4)) / 32 * 32, LiveFreeCeilingMib(gpu.TotalMib, gpu.FreeMib))));
        if (gpu.TotalMib < minMib + 256) return GpuPlan.Locked("NOT ENOUGH VRAM", gpu);
        // what Windows really gave the engine on this PC (Vulkan and DXGI can report far more than a process gets)
        if (capMib > 0) maxMib = Math.Max(minMib, Math.Min(maxMib, capMib));
        // v8.1: OVERLOAD plans right up to its live-free ceiling (which already keeps a reserve); the extra 8% was a guard
        // against the ReBAR spill, now fixed at the root (GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM). The estimates run ~100-300 MiB
        // above what the engine really allocates (mneme-1 Q3 26 layers: 7399 planned, 7274-7354 measured), and a spill that
        // still happens is caught and relaunched by the VRAM guard.
        double Room(int i) => Math.Min(PresetCap(info, i, overload, maxMib), maxMib) * (overload ? 1.0 : SafetyFraction);

        double tflops = EstimateTflops(gpu.Name, gpu.TotalMib);
        double cpuTps = EstimateCpuPrefillTps(info, prefillThreads);
        int moeLayers = MoeLayersOf(info);
        string Need(int mib) => $"NEEDS ~{Math.Ceiling(mib / SafetyFraction / 1024.0 * 10) / 10:0.0} GB";

        var presets = new List<GpuPresetInfo>(4);
        // the streaming presets keep the LM head on the CPU: in VRAM it bought MiniCPM5 +6% generation at ub 256 (489 MiB)
        // and +2% at ub 1024, where it took 399 MiB with its prompt-batch buffers, so it is not worth a preset's room
        int ubLite = StreamVramMib(info, 256) <= Room(0) ? 256 : 128;
        int vLite = StreamVramMib(info, ubLite);
        presets.Add(new(0, "lite", "stream", ubLite, vLite, 0, vLite <= Room(0), vLite <= Room(0) ? "" : Need(vLite)));

        // mnemo-kv attention stays on the CPU and peaks at ub 1024 (v4.3 tiles); the llama.cpp path keeps gaining up to 2048
        int ubPrompt = mnemoKv ? 1024 : 2048;
        while (ubPrompt > ubLite && StreamVramMib(info, ubPrompt) > Room(1)) ubPrompt /= 2;
        int vPrompt = StreamVramMib(info, ubPrompt);
        bool promptOk = vPrompt <= Room(1) && ubPrompt > ubLite;
        presets.Add(new(1, "prompt", "stream", ubPrompt, vPrompt, 0, promptOk, promptOk ? "" : Need(StreamVramMib(info, mnemoKv ? 1024 : 2048))));

        // generate: lossless f16 KV first, q8_0 (KLD 0.003 on MiniCPM5) when f16 does not fit; then all dense weights with the
        // KV cache and attention in RAM (mnemo-kv paths and Qwen4), whose VRAM does not grow with the context; then the head +
        // the dense part of the last blocks, with their f16 KV in VRAM (the CPU blocks keep theirs in RAM, where quantized KV
        // is slow) while that keeps most of the blocks, else with the KV cache in RAM
        bool kvInRamOk = KvInRamDenseAllowed(info, mnemoKv);
        int mtpMib = selfMtp ? SelfMtpGpuMib : 0;   // the resident presets keep the LM head, and the MTP context, on the GPU
        bool splitOk = KvSplitAllowed(info, mnemoKv, engineKvSplit);
        GpuPresetInfo? Resident(int index, string key, int ctx, (string Kv, int Ub)[] order, int partialUb, int[] kvInRamUbs)
        {
            // with the built-in MTP when it fits next to enough layers, else the same preset without it (GENERATE's 1.5 GB holds
            // too few of Qwen4's blocks next to it: 8K, MTP on the last 14 blocks 1572 MiB)
            return ResidentWith(index, key, ctx, order, partialUb, kvInRamUbs, mtpMib)
                ?? (mtpMib > 0 ? ResidentWith(index, key, ctx, order, partialUb, kvInRamUbs, 0) is { } p0 ? p0 with { MtpOff = true } : null : null);
        }
        GpuPresetInfo? ResidentWith(int index, string key, int ctx, (string Kv, int Ub)[] order, int partialUb, int[] kvInRamUbs, int mtp)
        {
            foreach (var (kv, ub) in order)
            {
                int v = DenseVramMib(info, ctx, ub, kv) + mtp;
                if (v <= Room(index)) return new(index, key, "dense", ub, v, 0, true, "", KvType: kv, HeadOnGpu: true);
            }
            if (kvInRamOk)
            {
                int mtpRam = mtp > 0 && mnemoKv ? SelfMtpKvInRamGpuMib : mtp;
                foreach (int ub in kvInRamUbs)
                {
                    int v = KvInRamDenseVramMib(info, ub, 0, ctx) + mtpRam;
                    if (v <= Room(index))
                    {
                        int gpuSparseMib = KvGpuSparseAllowed(info, mnemoKv, ctx, engineKvGpu, kvGpuModeOk)
                            ? KvGpuSparseVramMib(info, ctx) : 0;
                        if (gpuSparseMib > 0 && v + gpuSparseMib <= Room(index))
                        {
                            return new(index, key, "dense", ub, v + gpuSparseMib, 0, true, "", HeadOnGpu: true,
                                KvOnGpu: false, KvType: "k8v4", KvGpuLayers: 0, KvGpuSparse: true);
                        }
                        int split = splitOk ? LargestKvSplitLayers(info, ctx, ub, Room(index) - v) : 0;
                        if (split < KvSplitMinLayers) split = 0;
                        return new(index, key, "dense", ub, v + KvSplitVramMib(info, ctx, ub, split), 0, true, "", HeadOnGpu: true,
                            KvOnGpu: false, KvType: split > 0 ? KvSplitType : "f16", KvGpuLayers: split);
                    }
                }
            }
            int min = MinPartialLayers(info);
            int lv = PartialDenseAllowed(info, mnemoKv) ? LargestPartialLayers(info, ctx, partialUb, Room(index) - mtp) : 0;
            int lr = kvInRamOk && info.OutputBytes > 0 ? LargestKvInRamLayers(info, partialUb, Room(index) - mtp, ctx) : 0;
            if (lv >= min && lv >= KvInVramMinBlockShare * lr)
            {
                return new(index, key, "dense", partialUb, PartialDenseVramMib(info, ctx, partialUb, lv) + mtp, 0, true, "",
                    KvType: "f16", DenseLayers: lv, HeadOnGpu: true);
            }
            if (lr >= min)
            {
                return new(index, key, "dense", partialUb, KvInRamDenseVramMib(info, partialUb, lr, ctx) + mtp, 0, true, "",
                    DenseLayers: lr, HeadOnGpu: true, KvOnGpu: false);
            }
            return null;
        }
        // partial at ub 512: 58 MiB (1.5 blocks) more than ub 256 for +59% prompt speed (Qwen4, the last 28 blocks: 707 vs
        // 446 tok/s prompt, 18.6 vs 18.4 generation, 1924 vs 1866 MiB)
        var genOrder = new[] { ("f16", 1024), ("f16", 512), ("q8_0", 1024), ("q8_0", 512) };
        var maxOrder = new[] { ("q8_0", 2048), ("q8_0", 1024), ("q8_0/q4_0", 2048), ("q8_0/q4_0", 1024), ("q8_0", 512), ("q8_0/q4_0", 512) };
        GpuPresetInfo ResidentOrLocked(int index, string key, (string Kv, int Ub)[] order, int[] kvInRamUbs)
        {
            var p = Resident(index, key, ctxSize, order, 512, kvInRamUbs);
            if (p != null) return p;
            // locked: say what would unlock it (a shorter context) instead of how much a full-size plan would need, which read
            // as if GPU Assist wanted 4 GB; the button shows the preset's own ceiling
            int fitsAt = new[] { 65536, 32768, 16384, 8192, 4096 }.FirstOrDefault(c => c < ctxSize && Resident(index, key, c, order, 512, kvInRamUbs) != null);
            int cap = (int)Math.Min(PresetCap(info, index, overload, maxMib), maxMib);
            return new(index, key, "dense", order.Last().Ub, cap, 0, false,
                fitsAt > 0 ? $"CONTEXT ≤{fitsAt / 1024}K" : $"NOT IN {cap / 1024.0:0.#} GB");
        }
        GpuPresetInfo? TryOverloadHybridMax()
        {
            if (!overload || !allowHybrid || !info.IsMoe || moeLayers <= 0) return null;
            double room = Room(3);
            double layerMib = Math.Max(1.0, ExpertLayerMib(info));
            // v8.1: no extra token_embd budget when 100% of MoE layers fit: llama.cpp keeps the input embeddings on the CPU
            // anyway (measured: mneme-1 Q3 all layers 7475 MiB vs 26 layers 7354), so the whole model fits sooner; it matters:
            // mneme-1 Q4 all in VRAM 161-166 tok/s vs 92 with 4 expert layers on the CPU.
            var cands = new List<GpuPresetInfo>();
            foreach (var (kv, ub) in maxOrder)
            {
                int denseV = DenseVramMib(info, ctxSize, ub, kv) + mtpMib;
                double spare = room - denseV;
                if (spare < layerMib) continue;
                int layers = Math.Min(moeLayers, (int)Math.Floor(spare / layerMib));
                if (layers < 1) continue;
                int totalV = (int)Math.Ceiling(denseV + layers * layerMib);
                cands.Add(new(3, "max", "hybrid", ub, totalV, layers, true, "", KvType: kv, HeadOnGpu: true, KvOnGpu: true));
            }
            // v9.2.3: Exact takes the most precise KV cache that fits (q8_0 before q8_0/q4_0), then the most expert layers, then
            // the larger batch; Fast the fastest at this context, which a smaller cache is only by the layers it frees. Before, the
            // most layers won and the KV type followed: a few MiB more VRAM swapped q8_0/q4_0 for q8_0 at the same 27 layers of
            // mneme-1 Q4 at 32K (8.8 -> 9.0 GB), and the forecast, which then charged the cache by its bytes, fell 123.7 -> 115.4.
            return fastKv && decodeTps != null ? PickFastest(cands, decodeTps) : PickPrecise(cands);
        }
        GpuPresetInfo? TryOverloadMec()
        {
            if (!overload || !engineMec || !mecRamOk || !info.IsMoe || moeLayers <= 0 || info.RoutedBytes <= 0) return null;
            double room = Room(3);
            double routedMib = info.RoutedBytes / MiB;
            var kvOrder = ctxSize <= 32768 ? new[] { "f16", "q8_0" } : new[] { "q8_0", "q8_0/q4_0" };
            // v9.0: a bigger prompt batch reads every expert over PCIe once per batch, so it reads a prompt 2.2-2.3x faster
            // for a smaller cache. Qwen4 UD-Q4_K_XL, no MTP: 16K ub 512 / 2048 (6336 / 6000 MiB of banks) prompt 326 / 746
            // tok/s, generation 54.9 / 51.8 in 2K-token turns (47.7 / 47.8 on ten short prompts); 128K at 120K ub 512 / 2048
            // (4640 / 3700 MiB) prompt 336 / 736, generation 41.3 / 38.0. The largest batch that keeps MecUbKeep of the banks.
            int ubWanted = ctxSize <= 32768 ? 2048 : MecLongCtxUbatch;
            // v9.5.1: the smaller minimum only where no plan reaches the usual one
            double[] minBanks = info.Arch == "nemochonk"
                ? new[] { MecMinFraction * routedMib, MecMinBanksMib(info), MecTinyBanksMib }   // v9.5.2
                : new[] { MecMinFraction * routedMib, MecMinBanksMib(info) };
            GpuPresetInfo? MecWith(string kv, double minMib, int mtp)
            {
                double CacheAt(int ub) => Math.Floor((room - MecDenseVramMib(info, ctxSize, ub, kv, mtp)) / 32.0) * 32.0;
                double base512 = CacheAt(512);
                if (base512 < minMib) return null;
                int ubChosen = 512;
                foreach (int ub in new[] { 2048, 1024 })
                {
                    if (ub > ubWanted) continue;
                    if (CacheAt(ub) >= MecUbKeep * Math.Min(base512, routedMib)) { ubChosen = ub; break; }
                }
                // v9.5.2: the tiny banks are there for the prompt, so they come with a batch that streams it well
                if (minMib == MecTinyBanksMib) ubChosen = Math.Max(ubChosen, 1024);
                double cache = Math.Min(Math.Max(minMib == MecTinyBanksMib ? base512 : 0.0, CacheAt(ubChosen)), Math.Ceiling(routedMib / 32.0) * 32.0);
                int denseV = MecDenseVramMib(info, ctxSize, ubChosen, kv, mtp);
                return new(3, "max", "mec", ubChosen, (int)Math.Ceiling(denseV + cache), 0, true, "", KvType: kv, HeadOnGpu: true,
                    KvOnGpu: true, MtpOff: mtp == 0 && mtpMib > 0, CacheMib: (int)cache);
            }
            var with = MecPick(mtpMib);
            if (mtpMib > 0 && (with == null || !MecDraftPays(info, with.CacheMib, tflops))) return MecPick(0) ?? with;
            return with;
            GpuPresetInfo? MecPick(int mtp)
            {
            if (fastKv && decodeTps != null)
            {
                // v9.2.3 Fast: every KV type the cache can sit next to, the fastest at this context (a smaller KV leaves more banks)
                var fastOrder = ctxSize <= 32768 ? new[] { "f16", "q8_0", "q8_0/q4_0" } : new[] { "q8_0", "q8_0/q4_0" };
                foreach (double min in minBanks)
                {
                    var cands = fastOrder.Select(kv => MecWith(kv, min, mtp)).Where(x => x != null).Select(x => x!).ToList();
                    if (cands.Count > 0) return PickFastest(cands, decodeTps);
                }
                return null;
            }
            foreach (double min in minBanks)
            {
                foreach (string kv in kvOrder)
                {
                    var p = MecWith(kv, min, mtp);
                    if (p != null) return p;
                }
            }
            return null;
            }
        }
        var gen = ResidentOrLocked(2, "gen", genOrder, new[] { 512 });   // KV in RAM: ub 1024 measured no faster (418 vs 411)
        presets.Add(gen);
        var hybridMax = TryOverloadHybridMax();
        // v8.1.2/v8.1.3: hybrid routes every expert exactly (no tail-skip), and a built-in MTP draft is verified against the
        // experts left on the CPU too. Qwen4 gained from it up to 32K (17 of 41 layers: +16-29% over dense) but collapsed at
        // 128K (7.8 tok/s at 120K); with too few layers, or above 32K, such a model gets the dense MAX (GENERATE when that
        // does not fit). mneme-1 / MiniCPM5 (no MTP) keep the hybrid at every context (20-27 of 27 layers: 88-158 tok/s).
        if (hybridMax != null && info.MtpLayers > 0
            && (ctxSize > OverloadHybridMaxCtxMtp || hybridMax.ExpertLayers < moeLayers * OverloadHybridMinFrac))
        {
            hybridMax = null;
        }
        // v9.0: the expert cache replaces MAX whenever not every expert layer fits in VRAM (with every layer the hybrid needs no
        // PCIe and stays faster: mneme-1 Q3 158 tok/s). Qwen4 UD-Q4_K_XL, 16K, 6.5 GB of banks: 53.0 tok/s, 55.0 with MTP
        // (v8.1.3 hybrid 17/41 layers on the smaller Q3 E6: 40.5); UD-Q3_K_XL 6.8 GB: 62.3.
        var mecMax = TryOverloadMec();
        if (mecMax != null && (hybridMax == null || hybridMax.ExpertLayers < moeLayers))
        {
            hybridMax = mecMax;
        }
        presets.Add(hybridMax ?? ResidentOrLocked(3, "max", maxOrder, new[] { 512 }));

        int want = Math.Clamp(preset, 0, 3);
        var chosen = presets.Take(want + 1).LastOrDefault(x => x.Available) ?? presets.FirstOrDefault(x => x.Available);
        if (chosen == null) return GpuPlan.Locked("NOT ENOUGH VRAM", gpu) with { Presets = presets, MoeLayers = moeLayers, CapMib = capMib };

        double gpuTps = PinnedHostPrefillUplift * (chosen.Mode == "stream"
            ? EstimateStreamPrefillTps(info, chosen.Ubatch, tflops)
            : chosen.Mode == "mec" ? EstimateMecPrefillTps(info, chosen.Ubatch, tflops, chosen.CacheMib)
            : EstimateLayerPrefillTps(info, chosen.Ubatch, tflops, chosen.ExpertLayers / (double)Math.Max(1, moeLayers)));
        int genNeed = DenseVramMib(info, ctxSize, 512, "q8_0");

        return new GpuPlan(true, "", gpu.Name, gpu.Index, gpu.TotalMib, enabled, enabled ? chosen.Mode : "off", chosen.VramMib, minMib, maxMib,
            (int)Math.Ceiling(genNeed / SafetyFraction / 32.0) * 32, chosen.Ubatch, chosen.VramMib, Math.Round(gpuTps, 0), Math.Round(cpuTps, 0), 0.0,
            chosen.Index, chosen.ExpertLayers, moeLayers, presets, capMib, KvType: chosen.KvType,
            DenseLayers: chosen.DenseLayers, HeadOnGpu: chosen.HeadOnGpu, KvOnGpu: chosen.KvOnGpu, KvGpuLayers: chosen.KvGpuLayers,
            MtpOff: chosen.MtpOff, KvGpuSparse: chosen.KvGpuSparse, CacheMib: chosen.CacheMib);
    }

    /// <summary>v9.2.3: precision of a KV cache type, most precise first.</summary>
    public static int KvPrecisionRank(string kv) => kv switch { "f16" => 0, "q8_0" => 1, "q8_0/q4_0" => 2, _ => 3 };

    /// <summary>
    /// v9.2.3 Fast keeps the most precise candidate forecast within 3% of the fastest: a smaller KV cache must buy more than
    /// that (a layer, or banks) to be taken. Fast can lose at most these 3% when more VRAM brings a more precise candidate
    /// into the window.
    /// </summary>
    public const double FastKvTieFrac = 0.97;

    /// <summary>Exact: the most precise KV type among the candidates, then the most expert layers, then the larger batch.</summary>
    public static GpuPresetInfo? PickPrecise(IReadOnlyList<GpuPresetInfo> cands)
    {
        GpuPresetInfo? best = null;
        foreach (var c in cands)
        {
            if (best == null) { best = c; continue; }
            int r = KvPrecisionRank(c.KvType), rb = KvPrecisionRank(best.KvType);
            if (r < rb || (r == rb && (c.ExpertLayers > best.ExpertLayers
                || (c.ExpertLayers == best.ExpertLayers && c.Ubatch > best.Ubatch))))
            {
                best = c;
            }
        }
        return best;
    }

    /// <summary>
    /// Fast: the candidates forecast within FastKvTieFrac of the fastest, and among those the precise pick (the most precise
    /// KV type, then the most layers, then the larger batch).
    /// </summary>
    public static GpuPresetInfo? PickFastest(IReadOnlyList<GpuPresetInfo> cands, Func<GpuPresetInfo, double> decodeTps)
    {
        if (cands.Count == 0) return null;
        var scored = cands.Select(c => (C: c, Tps: decodeTps(c))).ToList();
        double top = scored.Max(x => x.Tps);
        return PickPrecise(scored.Where(x => x.Tps >= top * FastKvTieFrac).Select(x => x.C).ToList());
    }

    /// <summary>Plan of another (lower) preset of the same list, e.g. when the model does not fit in RAM for max.</summary>
    public static GpuPlan WithPreset(GpuPlan plan, GgufModelInfo info, int index, string lockMax)
    {
        if (plan.Presets == null || index < 0 || index >= plan.Presets.Count) return plan;
        var list = plan.Presets.Select(x => x.Index == 3 && lockMax != "" ? x with { Available = false, Lock = lockMax } : x).ToList();
        return Choose(plan, info, list, index);
    }

    /// <summary>The same plan with the presets in `mask` (bit = preset index) locked for `reason`, and the best one left chosen.</summary>
    public static GpuPlan WithLockedPresets(GpuPlan plan, GgufModelInfo info, int index, int mask, string reason)
    {
        if (plan.Presets == null || mask == 0) return plan;
        var list = plan.Presets.Select(x => (mask & (1 << x.Index)) != 0 ? x with { Available = false, Lock = reason } : x).ToList();
        return Choose(plan, info, list, Math.Clamp(index, 0, list.Count - 1));
    }

    private static GpuPlan Choose(GpuPlan plan, GgufModelInfo info, List<GpuPresetInfo> list, int index)
    {
        var p = list.Take(index + 1).LastOrDefault(x => x.Available);
        if (p == null) return plan with { Presets = list };
        double tflops = EstimateTflops(plan.DeviceName, plan.TotalMib);
        double gpuTps = PinnedHostPrefillUplift * (p.Mode == "stream"
            ? EstimateStreamPrefillTps(info, p.Ubatch, tflops)
            : p.Mode == "mec" ? EstimateMecPrefillTps(info, p.Ubatch, tflops, p.CacheMib)
            : EstimateLayerPrefillTps(info, p.Ubatch, tflops, p.ExpertLayers / (double)Math.Max(1, plan.MoeLayers)));
        return plan with
        {
            Presets = list, Preset = p.Index, Mode = plan.Enabled ? p.Mode : "off", Ubatch = p.Ubatch, EstVramMib = p.VramMib,
            BudgetMib = p.VramMib, GpuExpertLayers = p.ExpertLayers, EstPrefillTps = Math.Round(gpuTps, 0), KvType = p.KvType,
            DenseLayers = p.DenseLayers, HeadOnGpu = p.HeadOnGpu, KvOnGpu = p.KvOnGpu, KvGpuLayers = p.KvGpuLayers, MtpOff = p.MtpOff,
            KvGpuSparse = p.KvGpuSparse, CacheMib = p.CacheMib,
        };
    }

    /// <summary>
    /// Nanbeige4.3-3B (22x2 looped dense 3B + 5-layer DFlash2): all 22 physical layers fit in VRAM (token_embd kept on CPU,
    /// saving 399 MiB VRAM at 0% speed loss). At >=16K context, target's 44-layer KV uses mnemo-kv (-nkvo) with generalized
    /// C4 v5.2 Vulkan GPU Sparse Attention (per-layer HostStore slices up to 128K-256K) + DFlash2 CMR (LLAMA_DFLASH_MAX_KV=4096):
    /// Measured on RTX 4070 SUPER (Q4_K_M + DFlash2-Q4_K_M):
    ///   - 4K VRAM KV: 140.8 Lossless / 147.2 Balanced / 156.5 Turbo / 202.9 code-edit (+3,670 MiB VRAM)
    ///   - 32K C4 v5.2: 71.3 Lossless / 84.3 Balanced / 88.8-98.0 Turbo (+3,840-4,070 MiB VRAM)
    ///   - 128K C4 v5.2: 65.9 Lossless / 73.8 Balanced / 85.0 Turbo (+4,140 MiB VRAM; Compact-96: 81.6 tok/s in 3,803 MiB!)
    ///   - 4 GB GPU (no DFlash2, C4 v5.2 slots=128): 52.9 (4K) / 51.2 tok/s @ 32K (+2,647 MiB VRAM)
    /// </summary>
    private static GpuPlan PlanNanbeige(GgufModelInfo info, GpuInfo gpu, bool enabled, int ctxSize, int prefillThreads, int capMib,
        bool mnemoKv = false, bool engineKvGpu = false, bool kvGpuModeOk = true, bool overload = false)
    {
        if (gpu.TotalMib < 3800) return GpuPlan.Locked("NEEDS >= 4 GB VRAM", gpu);
        int effCap = capMib;
        int availMib = effCap > 0
            ? Math.Min(gpu.TotalMib, effCap)
            : (overload ? OverloadMaxVramMib(gpu.TotalMib, gpu.FreeMib) : Math.Min(gpu.TotalMib, LiveFreeCeilingMib(gpu.TotalMib, gpu.FreeMib)));
        if (availMib < 2500) return GpuPlan.Locked("VRAM CAP TOO LOW", gpu);

        double tflops = EstimateTflops(gpu.Name, gpu.TotalMib);
        double cpuTps = EstimateCpuPrefillTps(info, prefillThreads);
        bool fitsDflash2 = gpu.TotalMib >= 5500 && availMib >= 4400; // 6+ GB cards with >=4.3 GiB free/cap hold all 22 layers + DFlash2 + KV

        bool kvInVram = fitsDflash2 && ctxSize <= 8192;
        string kvType = kvInVram ? "q8_0" : "k8v4";
        int overloadKvVramMib = 0;
        if (overload && fitsDflash2 && ctxSize > 8192)
        {
            // OVERLOAD lifts the 4 GB cap: keep all 44 logical layers' KV in VRAM (q8_0 up to 32K, q8_0/q4_0 up to 64K on 12 GB)
            // for zero CPU/RAM round-trips; above VRAM capacity, use C4 v5.2 with 512 GPU hot-page slots!
            double room = availMib * SafetyFraction;
            int fullQ8 = (int)Math.Ceiling(3250.0 + KvMib(info, ctxSize, "q8_0") * 1.15 + 0.008 * ctxSize);
            int fullQ8Q4 = (int)Math.Ceiling(3250.0 + KvMib(info, ctxSize, "q8_0/q4_0") * 1.10 + 0.006 * ctxSize);
            if (fullQ8 <= room)
            {
                kvInVram = true;
                kvType = "q8_0";
                overloadKvVramMib = fullQ8;
            }
            else if (fullQ8Q4 <= room)
            {
                kvInVram = true;
                kvType = "q8_0/q4_0";
                overloadKvVramMib = fullQ8Q4;
            }
        }

        bool kvGpuSparse = !kvInVram && KvGpuSparseAllowed(info, mnemoKv, ctxSize, engineKvGpu, kvGpuModeOk);
        bool compactSlots = fitsDflash2 && !overload && availMib < 7000 && ctxSize >= 65536;
        bool overloadC4Boost = overload && fitsDflash2 && kvGpuSparse && gpu.TotalMib >= 8000;

        int estVramMib;
        if (!fitsDflash2)
        {
            // 4 GB card or tight ~3 GB VRAM cap (all 22 layers, token_embd=CPU, no DFlash2): 2,400-2,940 MiB VRAM (~51 t/s)
            estVramMib = kvGpuSparse ? (ctxSize <= 32768 ? 2650 : 2940) : 2400;
        }
        else if (kvInVram)
        {
            // 6+ GB card, 4K-8K VRAM KV (or 16K-64K+ in OVERLOAD) + DFlash2 + token_embd=CPU
            estVramMib = overloadKvVramMib > 0
                ? overloadKvVramMib
                : (ctxSize <= 4096 ? 3670 : 4160);
        }
        else if (kvGpuSparse)
        {
            // 6+ GB card, C4 v5.2 + DFlash2 CMR 4096 + token_embd=CPU (256 slots Safe / 512 slots OVERLOAD)
            estVramMib = overloadC4Boost
                ? (ctxSize <= 32768 ? 4530 : 4720)
                : (ctxSize <= 16384 ? 3780 : (ctxSize <= 32768 ? 3960 : (compactSlots ? 3810 : 4150)));
        }
        else
        {
            // Tight-RAM NVMe mnemo-kv fallback with DFlash2 CMR 4096 + token_embd=CPU
            estVramMib = ctxSize <= 16384 ? 3350 : (ctxSize <= 32768 ? 3450 : 3620);
        }

        double ppTps = kvInVram
            ? Math.Round((ctxSize <= 8192 ? 1648.0 : ctxSize <= 32768 ? 1180.0 : 860.0) * Math.Clamp(tflops / 35.5, 0.35, 1.8), 0)
            : Math.Round((ctxSize <= 4096 ? 320.0 : ctxSize <= 32768 ? 195.0 : 140.0) * Math.Clamp(tflops / 35.5, 0.65, 1.35), 0);

        var pMax = new GpuPresetInfo(3, "max", "dense", 512, estVramMib, 0, true, "",
            PromptTps: ppTps, DecodeTps: 0, KvType: kvType, DenseLayers: 0, HeadOnGpu: true,
            KvOnGpu: kvInVram, KvGpuLayers: 0, MtpOff: !fitsDflash2, KvGpuSparse: kvGpuSparse);
        var presets = new List<GpuPresetInfo>
        {
            new(0, "lite", "dense", 512, estVramMib, 0, false, "FULL GPU MODE"),
            new(1, "prompt", "dense", 512, estVramMib, 0, false, "FULL GPU MODE"),
            new(2, "gen", "dense", 512, estVramMib, 0, false, "FULL GPU MODE"),
            pMax,
        };
        return new GpuPlan(
            Available: true, LockReason: "", DeviceName: gpu.Name, DeviceIndex: gpu.Index, TotalMib: gpu.TotalMib,
            Enabled: enabled, Mode: enabled ? "dense" : "off", BudgetMib: estVramMib, MinMib: 2400,
            MaxMib: overload ? OverloadMaxVramMib(gpu.TotalMib) : 4608,
            DenseNeedMib: 2400, Ubatch: 512, EstVramMib: estVramMib, EstPrefillTps: ppTps, EstCpuPrefillTps: Math.Round(cpuTps, 0),
            DecodeTpsGpu: 0.0, Preset: 3, GpuExpertLayers: 0, MoeLayers: 0, Presets: presets, CapMib: effCap,
            HostWeightsMib: 0, KvType: kvType, DenseLayers: 0, HeadOnGpu: true, KvOnGpu: kvInVram, KvGpuLayers: 0,
            MtpOff: !fitsDflash2, KvGpuSparse: kvGpuSparse);
    }

    // ---- v9.6 models without experts --------------------------------------------------------------------------------
    // Until v9.5.5 they ran on the CPU alone ("MoE MODELS ONLY"). RTX 4070 SUPER, 16K, 2K-token prompts, CPU -> GPU:
    // gemma-4-12B UD-Q4_K_XL 3.9 -> 51.9 tok/s (prompt 43 -> 2477), every block in VRAM.

    /// <summary>What the card keeps of its memory bandwidth on a plain scan of weights and KV cache. gemma-4-12B (7.4 GB) in VRAM: 52.4 tok/s
    /// after a 2K prompt, 46.5 at 46K tokens.</summary>
    public const double DenseScanEff = 0.92;
    /// <summary>Kernels, norms and dispatch of one block beyond its weights, ms on an RTX 4070 SUPER.</summary>
    public const double DenseBlockOpsMs = 0.01;
    /// <summary>What a block left in RAM adds to a prompt beyond the copy of its weights: its attention on the CPU and the results read
    /// back, ms a token. gemma-4-12B at ub 512 with 0 / 9 / 23 / 48 blocks on the card: 238 / 297 / 427 / 2083 tok/s.</summary>
    public const double DenseCpuBlockPromptMs = 0.045;

    /// <summary>The output matrix in VRAM: its own, or a copy of the token embeddings in a model that ties the two.</summary>
    public static double ModelHeadMib(GgufModelInfo info) => (info.OutputBytes > 0 ? info.OutputBytes : info.TokEmbdBytes) / MiB;

    /// <summary>One block of a model without experts, MiB.</summary>
    public static double ModelBlockMib(GgufModelInfo info) =>
        Math.Max(0.0, info.DenseBytes - info.TokEmbdBytes - info.OutputBytes) / MiB / Math.Max(1, info.NLayer);

    /// <summary>
    /// Compute buffers of a model without experts: 160 MiB + 0.25 MiB per batch token at 3840 embedding columns + the attention
    /// mask. Measured with the KV cache taken off: gemma-4-12B 284 / 411 / 687 MiB at ub 512 / 1024 / 2048, Muse-Glimmer 1.5 30B
    /// (6656 columns) about 400 at 512.
    /// </summary>
    public static double ModelComputeMib(GgufModelInfo info, int ctx, int ubatch) =>
        160.0 + 0.25 * Math.Max(0.5, info.NEmbd / 3840.0) * ubatch + ubatch * (double)Math.Max(512, ctx) * 2.0 / MiB;

    /// <summary>VRAM of a model without experts with its last `blocks` blocks (and their KV cache) and its head on the GPU.</summary>
    public static int ModelVramMib(GgufModelInfo info, int ctx, int ubatch, string kvType, int blocks)
    {
        double share = Math.Clamp(blocks / (double)Math.Max(1, info.NLayer), 0.0, 1.0);
        return (int)Math.Ceiling(ModelHeadMib(info) + blocks * ModelBlockMib(info) + share * KvMib(info, ctx, kvType, ubatch)
            + ModelComputeMib(info, ctx, ubatch));
    }

    /// <summary>
    /// Decode ms of a model without experts: GPU blocks and the head at VRAM speed, CPU blocks at RAM speed, one hand-off, and the
    /// KV scan of `depth` tokens where it is kept.
    /// </summary>
    public static double EstimateModelDecodeMs(GgufModelInfo info, int blocks, double tflops, double hostBwGbs, int depth)
    {
        int n = Math.Max(1, info.NLayer);
        double share = Math.Clamp(blocks / (double)n, 0.0, 1.0);
        double memGbs = EstimateMemGbs(tflops) * DenseScanEff;
        double gb(double mib) => mib * MiB / 1e9;
        double gpuMs = gb((blocks > 0 ? ModelHeadMib(info) : 0.0) + blocks * ModelBlockMib(info)) / memGbs * 1000.0
            + DenseBlockOpsMs * blocks * Math.Clamp(35.5 / Math.Max(1.0, tflops), 1.0, 3.0);
        double cpuMib = (n - blocks) * ModelBlockMib(info) + (blocks > 0 ? 0.0 : ModelHeadMib(info));
        // next to blocks on the card the CPU's share runs in short bursts: 25-28 GB/s where a whole model on the CPU gets 33
        double cpuMs = gb(cpuMib) / Math.Max(1.0, hostBwGbs * (blocks > 0 ? 0.88 : 1.0)) * 1000.0 + (blocks > 0 && blocks < n ? 0.3 : 0.0);
        double kvMib = KvMib(info, depth, "f16");
        double kvMs = gb(kvMib * share) / memGbs * 1000.0 + gb(kvMib * (1.0 - share)) / Math.Max(1.0, hostBwGbs * 0.42) * 1000.0;
        return gpuMs + cpuMs + kvMs;
    }

    /// <summary>
    /// Prompt speed of a model without experts: the GPU computes every batch; the blocks kept in RAM are copied to it once per
    /// batch. gemma-4-12B in VRAM reads 2096 / 2361 / 2477 tok/s at ub 512 / 1024 / 2048.
    /// </summary>
    public static double EstimateModelPrefillTps(GgufModelInfo info, int blocks, int ubatch, double tflops)
    {
        double gib = (info.DenseBytes - info.TokEmbdBytes) / GiB;
        double computeS = gib / 6.2 / 2600.0 * (35.5 / Math.Max(0.5, tflops)) * ubatch + 0.035;
        double copyGib = Math.Max(0, info.NLayer - blocks) * ModelBlockMib(info) / 1024.0;
        double cpuS = Math.Max(0, info.NLayer - blocks) * DenseCpuBlockPromptMs / 1000.0 * ubatch;
        return ubatch / (computeS + copyGib / EstimateStreamGibs(tflops) + cpuS);
    }

    /// <summary>VRAM of a prompt whose weights the card only borrows, batch by batch (-ngl 0): gemma-4-12B 330 MiB at ub 512, 530 at 2048.</summary>
    public static int ModelStreamMib(GgufModelInfo info, int ubatch) => (int)Math.Ceiling(ModelComputeMib(info, 512, ubatch) + 48.0);

    /// <summary>
    /// v9.6: the plan of a model without experts. OVERLOAD puts every block in VRAM when they fit next to the KV cache, else the
    /// last blocks that do; the batch is the one with the shortest turn (2,000 prompt tokens and 256 generated by the
    /// forecasts). Safe keeps its 2 GB ceiling, which speeds up prompts most.
    /// </summary>
    private static GpuPlan PlanDenseModel(GgufModelInfo info, GpuInfo gpu, bool enabled, int preset, int ctxSize, int prefillThreads,
        int capMib, bool overload, double hostBwGbs, int extraMib, bool extraOnPart)
    {
        int minMib = 384;
        int maxMib = overload
            ? OverloadMaxVramMib(gpu.TotalMib, gpu.FreeMib)
            : Math.Min(HardCapMib, Math.Min((gpu.TotalMib - Math.Max(1024, gpu.TotalMib / 4)) / 32 * 32, LiveFreeCeilingMib(gpu.TotalMib, gpu.FreeMib)));
        if (capMib > 0) maxMib = Math.Min(maxMib, capMib);
        if (maxMib < minMib || info.NLayer <= 0) return GpuPlan.Locked("NOT ENOUGH VRAM", gpu);
        double tflops = EstimateTflops(gpu.Name, gpu.TotalMib);
        double cpuPp = EstimateCpuPrefillTps(info, prefillThreads);
        double Turn(int blocks, int ub) => 2000.0 / EstimateModelPrefillTps(info, blocks, ub, tflops)
            + 0.256 * EstimateModelDecodeMs(info, blocks, tflops, hostBwGbs, Math.Min(ctxSize, 4096));
        double Room(int i) => Math.Min(PresetCap(info, i, overload, maxMib), maxMib) * (overload ? 1.0 : SafetyFraction);

        GpuPresetInfo Make(int i, string key, int blocks, int ub, string kv) => new(i, key, "dense", ub, ModelVramMib(info, ctxSize, ub, kv, blocks), 0,
            true, "", PromptTps: Math.Round(EstimateModelPrefillTps(info, blocks, ub, tflops), 0), KvType: kv,
            DenseLayers: blocks >= info.NLayer ? 0 : blocks, HeadOnGpu: true);
        GpuPresetInfo? Whole(int i, string key, double room)
        {
            // every block: the most precise KV cache that fits, with the largest batch
            foreach (string kv in ctxSize <= 32768 ? new[] { "f16", "q8_0" } : new[] { "f16", "q8_0", "q8_0/q4_0" })
                foreach (int ub in new[] { 2048, 1024, 512 })
                    if (ModelVramMib(info, ctxSize, ub, kv, info.NLayer) <= room) return Make(i, key, info.NLayer, ub, kv);
            return null;
        }
        GpuPresetInfo Best(int i, string key, double full)
        {
            // what drafts (the model's own block, or a drafter next to it) sits on the card too. It gives way when the whole model only
            // fits without it, or when it would take most of a small budget from the blocks
            double room = full - extraMib;
            if (Whole(i, key, room) is { } all) return all with { VramMib = all.VramMib + extraMib };
            if (extraMib > 0 && Whole(i, key, full) is { } alone) return alone with { MtpOff = true };
            // the model's own draft block does not pay for the blocks it pushes off the card: the CPU checks three tokens in twice the time
            // of one. Qwen3.8-27B UD-Q3_K_XL: 43 blocks and the draft 6.3 tok/s, 49 blocks without it 7.7
            if (extraMib > 0 && (!extraOnPart || extraMib > 0.4 * full)) return Part(i, key, full) is var p0 && p0.Available ? p0 with { MtpOff = true } : p0;
            var part = Part(i, key, room);
            return part.Available ? part with { VramMib = part.VramMib + extraMib } : Part(i, key, full) is var p1 && p1.Available ? p1 with { MtpOff = true } : p1;
        }
        GpuPresetInfo Part(int i, string key, double room)
        {
            GpuPresetInfo? best = null;
            double bestTurn = double.MaxValue;
            foreach (int ub in new[] { 2048, 1024, 512, 256 })
            {
                int n = 0;
                while (n + 1 < info.NLayer && ModelVramMib(info, ctxSize, ub, "f16", n + 1) <= room) n++;
                if (n == 0) continue;
                double t = Turn(n, ub);
                if (t < bestTurn) (best, bestTurn) = (Make(i, key, n, ub, "f16"), t);
            }
            return best ?? new(i, key, "dense", 512, ModelVramMib(info, ctxSize, 256, "f16", 1), 0, false, $"NOT IN {room / 1024.0:0.#} GB");
        }
        // a small budget speeds up prompts: every weight stays in RAM and the card reads it there for each batch. gemma-4-12B: 43 -> 238-262
        // tok/s, with the CPU's own generation
        GpuPresetInfo Stream(int i, string key, int most)
        {
            double room = Room(i);
            foreach (int ub in new[] { 2048, 1024, 512, 256 })
                if (ub <= most && ModelStreamMib(info, ub) <= room)
                    return new(i, key, "stream", ub, ModelStreamMib(info, ub), 0, true, "", PromptTps: Math.Round(EstimateModelPrefillTps(info, 0, ub, tflops), 0));
            return new(i, key, "stream", 256, ModelStreamMib(info, 256), 0, false, $"NEEDS ~{ModelStreamMib(info, 256) / 1024.0:0.#} GB");
        }
        var presets = new List<GpuPresetInfo> { Stream(0, "lite", 512), Stream(1, "prompt", 2048), Best(2, "gen", Room(2)), Best(3, "max", Room(3)) };
        int want = Math.Clamp(preset, 0, 3);
        var chosen = presets.Take(want + 1).LastOrDefault(x => x.Available);
        if (chosen == null) return GpuPlan.Locked("NOT ENOUGH VRAM", gpu) with { Presets = presets, CapMib = capMib };
        return new GpuPlan(true, "", gpu.Name, gpu.Index, gpu.TotalMib, enabled, enabled ? chosen.Mode : "off", chosen.VramMib, minMib, maxMib,
            ModelVramMib(info, ctxSize, 512, "q8_0", info.NLayer), chosen.Ubatch, chosen.VramMib, chosen.PromptTps, Math.Round(cpuPp, 0), 0.0,
            chosen.Index, 0, 0, presets, capMib, KvType: chosen.KvType, DenseLayers: chosen.DenseLayers, HeadOnGpu: chosen.HeadOnGpu, KvOnGpu: true, MtpOff: chosen.MtpOff);
    }

    /// <summary>VRAM of a model's own draft block (MTP) next to its layers: the block, its KV cache and its compute buffers at
    /// ub 512. Qwen3.8-27B at 16K: 680 MiB.</summary>
    public static int ModelMtpMib(GgufModelInfo info, int ctx) =>
        (int)Math.Ceiling(info.BlkNextnBytes / MiB + ModelBlockMib(info) + KvMib(info, ctx, "f16") / Math.Max(1, info.NLayer) + ModelComputeMib(info, ctx, 512) + 100);

    /// <summary>VRAM of a DFlash2 drafter file with a q8_0 KV cache: Muse-Glimmer 1.5's 1.74 GiB one takes 2.6-2.7 GiB at 16K.</summary>
    public static int DrafterMib(long fileBytes, int nEmbd) => (int)Math.Ceiling(fileBytes / MiB + 900.0 * Math.Clamp(nEmbd / 6656.0, 0.4, 1.5));

    // ---- v9.0 expert cache (mnemo expert cache, engine LLAMA_MEC_*) --------------------------------------------------
    /// <summary>VRAM next to the dense part for the gather of missed experts (3 x n_ids x one expert matrix).</summary>
    public const int MecComputeMib = 192;
    /// <summary>A bigger prompt batch is taken while it keeps this share of the banks of ub 512.</summary>
    public const double MecUbKeep = 0.88;
    /// <summary>Largest prompt batch above 32K (the attention mask and the q8_0 attention buffers grow with batch x context).</summary>
    public const int MecLongCtxUbatch = 1024;

    /// <summary>
    /// v9.5: the prompt batch of the expert cache with an engine that lends the prompt's buffer to the banks between prompts
    /// (LLAMA_MEC_BORROW, engine 1.0.5): a larger batch no longer costs generation speed. A prompt reads the experts a batch
    /// selected once per batch, and most of them are selected by 2048 tokens already. RTX 4070 SUPER, 16K, ub 2048 -> 8192:
    /// NemoChonk 1020 -> 1450 tok/s, Qwen4 UD-Q4_K_XL 1915 -> 2510, Qwen3-30B-A3B 3450 -> 4310. Not above 32K, where the
    /// attention takes the time (Qwen4 at 123K tokens: ub 1024 1017 tok/s, 4096 999). 0: the plan's own batch, where too little
    /// VRAM is left for banks while a prompt runs, or most experts are in the banks and there is little to read
    /// (gpt-oss-20b with 70% of them there: ub 4096 no faster than 2048).
    /// </summary>
    public static int MecPromptBatch(GpuPlan plan, GgufModelInfo info, int ctx)
    {
        if (!plan.ExpertCache || ctx > 32768 || plan.CacheMib >= MecBatchMaxCached * info.RoutedBytes / MiB) return 0;
        foreach (int ub in MecBatches)
        {
            if (ub <= plan.Ubatch) break;
            double left = plan.CacheMib - MecBatchMibPerToken(info) * (ub - plan.Ubatch);
            double keep = left >= MecBatchFreeMib ? MecBatchMinBanks : 0.5;
            if (left >= Math.Max(MecBatchMinMib, keep * plan.CacheMib)) return ub;
        }
        return 0;
    }

    private static readonly int[] MecBatches = { 8192, 4096, 2048 };
    /// <summary>Above this share of the experts in the banks the plan's batch stays.</summary>
    public const double MecBatchMaxCached = 0.6;
    /// <summary>The share of the plan's banks that has to stay outside the prompt's buffer.</summary>
    public const double MecBatchMinBanks = 0.35;
    /// <summary>
    /// v9.5.2: with less than this outside the buffer, half of the banks have to stay there: the lent part is refilled after
    /// every prompt and is worth less than its own banks. Qwen4 UD-Q4_K_XL, 16K, no draft: under 4608 MiB ub 4096 -> 2048
    /// 33.9 -> 40.0 tok/s (prompt 1878 -> 1662), under 6144 ub 8192 -> 4096 51.7 -> 55.7 (2429 -> 2093).
    /// </summary>
    public const double MecBatchFreeMib = 1200.0;
    /// <summary>v9.5.1: and at least this much, or a plan under a small VRAM limit could pass it.</summary>
    public const double MecBatchMinMib = 360.0;
    /// <summary>The prompt's buffer per token of the batch, measured: 0.18-0.21 MiB (GLM-4.7-Flash, Qwen3, Qwen4), 0.31 granite, 0.37 NemoChonk.</summary>
    public static double MecBatchMibPerToken(GgufModelInfo info) => info.Arch.StartsWith("qwen", StringComparison.Ordinal) ? 0.22 : 0.37;

    /// <summary>
    /// VRAM of everything but the banks: the dense part, the MTP block, the gather buffer, and what a batch above 512 adds
    /// beyond <see cref="DenseVramMib"/> (measured, Qwen4 UD-Q4_K_XL: ub 2048 takes 264 MiB more than ub 512 at 16K f16,
    /// 1206 MiB more at 128K q8_0). v9.4.3: without the expert staging of the streaming plans that
    /// <see cref="DenseVramMib"/> counts (2.3 expert tensors): the cache copies a layer's experts for a prompt instead
    /// (<see cref="MecPromptCopyMib"/>), so the staging was counted twice and the estimate ran 400-760 MiB high (engine 1.0.4,
    /// what it holds before the banks: Qwen4 e6 Q3 64K q8_0/q4_0 ub 512 3288 MiB, estimate 3680 before, 3427 now; Qwen4
    /// UD-Q4_K_XL 16K f16 ub 1024 3669 (4352, 3961), ub 2048 3749 (4512, 4121)). Under a small VRAM limit the expert cache
    /// now fits where the plan picked whole layers, RTX 4070 SUPER, 16K, 3 short turns, 2 rounds: GLM-4.7-Flash under 6144
    /// MiB hybrid -> cache 25.4 -> 33.3 tok/s (an 8K-token prompt 729 -> 966 tok/s); Qwen4 UD-Q4_K_XL under 4608 dense ->
    /// cache 26.2 -> 33.8 (the 8K-token prompt 1481 -> 863); Qwen4 e6 Q3 64K under 4608 takes the more precise KV cache
    /// q8_0 instead of q8_0/q4_0, 49.6 -> 46.6.
    /// </summary>
    public static int MecDenseVramMib(GgufModelInfo info, int ctx, int ub, string kv, int mtpMib) =>
        DenseVramMib(info, ctx, ub, kv) - (int)Math.Floor(2.3 * ExpertTensorMib(info)) + mtpMib + MecComputeMib + MecPromptCopyMib(info)
        + (ub <= 512 ? 0 : (int)Math.Ceiling((kv == "f16" ? 0.25 : 1.3) * (ub - 512) * (double)Math.Max(512, ctx) * 2.0 / MiB));

    /// <summary>
    /// v9.0.1: a prompt batch of 128+ tokens copies each layer's experts to the device and multiplies there (engine
    /// LLAMA_MEC_PROMPT_COPY); the copies of about two expert tensors are alive at once. Qwen4 UD-Q4_K_XL ub 2048: +354-369 MiB
    /// (the planned 5984 MiB of banks then spilled, prompts 814 tok/s; 5600 MiB: 979-1014).
    /// </summary>
    public static int MecPromptCopyMib(GgufModelInfo info) => info.ExpertTensorsPerLayer == 3
        ? (int)Math.Ceiling(2.3 * info.RoutedBytes / MiB / Math.Max(1, info.MoeLayers) / 3.0)
        // v9.3.5: two expert tensors a block (NemoChonk's latent up / down): one of them alive at a time, +832 MiB measured at
        // ub 2048 for 816 MiB tensors (the three-tensor formula above counted 1252)
        : (int)Math.Ceiling(1.05 * (info.ExpertTensorsPerLayer - 1) / (double)info.ExpertTensorsPerLayer
            * info.RoutedBytes / MiB / Math.Max(1, info.MoeLayers));
    /// <summary>
    /// Prompt speed with the cache: the streaming estimate at ub 512 times what the model gains from the cache's own prompt path
    /// (<see cref="MecPromptGain"/>, measured with 6K-token prompts at ub 8192) and the share of it a smaller batch keeps:
    /// Qwen4 UD-Q4_K_XL 2494 tok/s at ub 8192, 1922-2093 at 4096, 1564-1662 at 2048; NemoChonk 1568, 1190, 940-990, and 647
    /// at 1024. With most experts in the banks the batch does not matter (gpt-oss-20b). RTX 4070 SUPER, engine 1.0.5.
    /// </summary>
    public static double EstimateMecPrefillTps(GgufModelInfo info, int ub, double tflops, double cacheMib = 0.0) =>
        EstimateResidentPrefillTps(info, 512, tflops, 0.0) * MecPromptGain(info)
        * (cacheMib >= MecBatchMaxCached * info.RoutedBytes / MiB ? 1.0
            : ub >= 8192 ? 1.0 : ub >= 4096 ? 0.78 : ub >= 2048 ? 0.62 : ub >= 1024 ? 0.48 : 0.25);

    public static double MecPromptGain(GgufModelInfo info) => info.Arch switch
    {
        "qwen3moe" => 9.4, "deepseek2" => 4.9, "granitehybrid" => 7.0, "gpt-oss" => 7.2, "qwen4exp" => 7.6, "nemochonk" => 12.2, "inkling2" or "inkling2_loop" => 2.6, _ => 7.0,
    };

    /// <summary>
    /// v9.5.2: whether the model's own draft block pays with these banks. A step with two drafted tokens reads the weights once
    /// for all three, but copies the missed experts of each: it pays while copying one token's misses takes less time than the
    /// rest of a step. Qwen4, 16K, with / without the draft: UD-Q4_K_XL under 4608 MiB of VRAM 34.9 / 40.0 tok/s, 5120 36.2 / 44.9,
    /// 6144 48.2 / 55.7 (off), 8192 77.9 / 66.9 (on); UD-Q3_K_XL under 4096 38.9 / 36.7 (off), 6144 69.5 / 60.7 (on). The answer
    /// is the same either way, and the draft's VRAM goes to the banks.
    /// </summary>
    public static bool MecDraftPays(GgufModelInfo info, double cacheMib, double tflops)
    {
        // a draft head in its own file (Qwen3.8-Flash-Next 125B) was measured to pay with 14% of the experts in the banks: 20.8 -> 26.2
        if (info.MtpShardPath != null) return true;
        var s = EstimateMecDecodeSplit(info, cacheMib, tflops, 512, "f16");
        return s.MissMs / MecMissWait(s.HitRate) < s.DenseMs + s.BankMs + s.OpsMs;
    }

    /// <summary>
    /// Below this share of the routed experts in the banks the cache does not pay against the dense plan. v9.1: 0.05 (was
    /// 0.08): Qwen3.8-Flash-Next UD-Q2_K_XL with 5000 MiB of banks over 35 GiB of pinned experts (f 0.14, 51% of the picks
    /// cached) 17.2 tok/s vs 11.7 dense; the forecast comparison with the plan without the cache still decides.
    /// </summary>
    public const double MecMinFraction = 0.05;

    /// <summary>
    /// v9.5.1: the smallest banks a plan is made with: <see cref="MecMinFraction"/> of the experts, or less when that is more than
    /// one token's picks in every layer. NemoChonk (10 of 512 experts) needs 892 MiB for those, 2% of its 44.6 GiB; at 5%
    /// (2285 MiB) a 7-8 GB limit gave it the dense plan. Under 7168 MiB, 16K, a chat with turns of 15 to 8,178 tokens: 31.1-32.7
    /// tok/s and 1,151-1,316 on the prompt with the cache, 22.7-23.1 and 94-99 with its experts on the CPU.
    /// </summary>
    public static double MecMinBanksMib(GgufModelInfo info)
    {
        double routedMib = info.RoutedBytes / MiB;
        return Math.Min(MecMinFraction * routedMib, routedMib * info.ActiveExpertShare);
    }

    /// <summary>
    /// v9.5.2, NemoChonk only: banks that hold only part of one token's picks, for a limit of about 6 GB. The rest of a token
    /// comes over PCIe, so generation is a little slower than with the experts on the CPU, but a prompt streams through the GPU
    /// instead of being computed on the CPU (its prompts are 6 times slower there, unlike Qwen4's).
    /// </summary>
    public const double MecTinyBanksMib = 256.0;

    /// <summary>
    /// Share of the experts selected per token found in the banks, by bank share f: 1 - exp(-c f^p). v9.5.2: fitted to the hit
    /// rates the engine counted over 16 chat replies a model (engine 1.0.5, RTX 4070 SUPER, 16K), measured / this:
    /// Qwen4 UD-Q4_K_XL 89.5 / 88.7% of the picks with 30% of the experts in the banks, UD-Q3_K_XL 93.3 / 93.4 (40%), Q3 E6 96.1 / 96.1
    /// (50%), gpt-oss-20b 98.6 / 98.6, Qwen3-30B-A3B 92.9 / 92.8, GLM-4.7-Flash 86.0 / 86.1, granite-4.0-h-small 77.7 / 77.6,
    /// NemoChonk (512 experts, the hottest core) 66.5 / 67.3 with 9%, 53.4 / 51.8 with 4.5%, 33.6 / 34.0 with 1.8%.
    /// v9.8.2, from the speed alone (chat replies of 256 tokens, engine 1.0.7): the recurrent hybrids spread their picks wider than the others.
    /// Nemotron 3.5 Lightning 30B-A3B UD-Q4_K_XL 50.7 tok/s / 50 and Bolt 74B-A9B 46.9 / 47 with granite's constant (67 and 52 with the
    /// default one), LFM2.5-24B-A2B UD-Q4_K_XL 114.5 / 117.
    /// </summary>
    public static double MecHitRate(GgufModelInfo info, double f)
    {
        if (f >= 0.999) return 1.0;
        var (c, p) = info.Arch switch
        {
            "qwen4exp" => (5.5, 0.76),
            "qwen3moe" => (5.5, 0.76),
            "gpt-oss" => (5.8, 0.76),
            "deepseek2" => (4.4, 0.76),
            "granitehybrid" or "nemotron_h_moe" => (2.85, 0.76),
            "lfm2moe" => (3.4, 0.76),
            "nemochonk" => (4.7, 0.60),
            _ => (4.4, 0.76),
        };
        return 1.0 - Math.Exp(-c * Math.Pow(Math.Max(0.0, f), p));
    }

    /// <summary>
    /// v9.5.2: what a layer of the model costs on the GPU beyond reading its weights (routing, norms, recurrent and attention
    /// kernels), ms on an RTX 4070 SUPER: what the measured replies leave after the weights, the banks and the misses.
    /// granite's Mamba layers and GLM's latent attention take the most. Inkling 2: a layer mixes the blocks before it and its activation
    /// is nine small kernels (v9.8, 2-Mini UD-Q3_K_XL, 48 passes a token: 49.4 tok/s, a 6.7K-token prompt at 1,058).
    /// </summary>
    public static double MecLayerMs(GgufModelInfo info) => info.Arch switch
    {
        "gpt-oss" => 0.052, "qwen3moe" => 0.081, "deepseek2" => 0.130, "granitehybrid" => 0.280, "qwen4exp" => 0.097, "nemochonk" => 0.085,
        "inkling2" or "inkling2_loop" => 0.21, _ => 0.09,
    };

    /// <summary>
    /// v9.5.2: the KV scan over the cost of reading a q8_0 cache of the context once. Plain attention pays twice (Qwen3-30B-A3B 108.7
    /// tok/s in a new chat, 93.3 after a 6K-token prompt; GLM-4.7-Flash 72.3, 65.0); gpt-oss's window and Qwen4's block
    /// selection read less (128.8 after 6K; Qwen4 UD-Q4_K_XL 75.8 at 123K).
    /// </summary>
    public static double MecKvCost(GgufModelInfo info) => info.Arch switch
    {
        "gpt-oss" => 0.3, "qwen4exp" => 0.75, "granitehybrid" => 1.0, "nemochonk" => 1.0, _ => 2.1,
    };

    /// <summary>Host-to-GPU rate of the gather of missed experts (wide contiguous reads; 4070 SUPER PCIe 4.0 x16: ~20 GiB/s).</summary>
    public static double MecPcieGibs(double tflops) => 1.7 * EstimateStreamGibs(tflops);

    /// <summary>
    /// Decode ms of the expert cache: the dense weights + the picks found in the banks, both at VRAM speed + the missed experts
    /// over PCIe + the KV scan + the other kernels of every layer. v9.5.2: fitted to the runs of 23 December 2026 (engine 1.0.5,
    /// RTX 4070 SUPER, 80 GB DDR4-3200, 16K, chat replies of 256 tokens), measured / this without a draft, tok/s: gpt-oss-20b
    /// 129.5 / 129, Qwen3-30B-A3B 108.7 / 109, GLM-4.7-Flash 72.3 / 72, granite-4.0-h-small 30.9 / 31, NemoChonk 42.5 / 43, under
    /// 8192, 7168, 6656 and 6144 MiB of VRAM 35.2 / 34, 30.0 / 29, 23.4 / 26, 19.8 / 20; Qwen4 UD-Q4_K_XL with its draft 95.1 / 98,
    /// UD-Q3_K_XL 108.6 / 108, without it under 5120 MiB 44.9 / 44.
    /// </summary>
    public static double EstimateMecDecodeMs(GgufModelInfo info, double cacheMib, double tflops, int ctxSize, string kvType,
        int cpuLayers = 0, double hostBwGbs = 0) =>
        EstimateMecDecodeSplit(info, cacheMib, tflops, ctxSize, kvType, cpuLayers, hostBwGbs).TotalMs;

    /// <summary>v9.1 Rig: where a token's time goes in the expert cache (the parts of <see cref="EstimateMecDecodeMs"/>).</summary>
    public sealed record MecDecodeSplit(double DenseMs, double BankMs, double MissMs, double KvMs, double OpsMs, double CpuMs, double HitRate)
    {
        public double TotalMs => DenseMs + BankMs + MissMs + KvMs + OpsMs + CpuMs;
    }

    public static MecDecodeSplit EstimateMecDecodeSplit(GgufModelInfo info, double cacheMib, double tflops, int ctxSize, string kvType,
        int cpuLayers = 0, double hostBwGbs = 0)
    {
        // v9.1: with the last layers' experts on the CPU (shared GPU memory full) the cache covers the rest
        int moe = MoeLayersOf(info);
        double gpuShare = Math.Clamp((moe - cpuLayers) / (double)Math.Max(1, moe), 0.0, 1.0);
        double routedAllMib = info.RoutedBytes / MiB;
        double routedMib = routedAllMib * gpuShare;
        double h = MecHitRate(info, Math.Clamp(cacheMib / Math.Max(1.0, routedMib), 0.0, 1.0));
        double perTokMib = routedMib * info.ActiveExpertShare;
        // the CPU layers: their experts at about half the RAM bandwidth, and a hand-off to the CPU and back per layer
        double cpuMs = 0.0;
        if (cpuLayers > 0)
        {
            double cpuTokMib = routedAllMib * (1.0 - gpuShare) * info.ActiveExpertShare;
            double bw = hostBwGbs > 0 ? hostBwGbs : 40.0;
            cpuMs = cpuTokMib / 1024.0 / (bw * 0.5 / 1.073741824) * 1000.0 + MecCpuLayerHandoffMs * cpuLayers;
        }
        double memGibs = EstimateMemGbs(tflops) / 1.073741824;
        double denseMs = DenseGpuMib(info) * info.LayerRuns / Math.Max(1, info.NLayer) / 1024.0 / memGibs * 1000.0;
        double bankMs = h * perTokMib / 1024.0 / memGibs * 1000.0;
        double missMs = MecMissWait(h) * (1.0 - h) * perTokMib / 1024.0 / MecPcieGibs(tflops) * 1000.0;
        // v9.2.3: at the q8_0 cost whatever the cache type (the type did not change decode speed where it was measured, see
        // RunPlanCalculator.PredictHybridGpuTps): a smaller cache pays only by the banks it frees
        double kvMs = MecKvCost(info) * KvMib(info, ctxSize, "q8_0") / 1024.0 / memGibs * 1000.0;
        double opsMs = MecLayerMs(info) * info.LayerRuns * Math.Clamp(35.5 / Math.Max(1.0, tflops), 1.0, 3.0);
        return new MecDecodeSplit(denseMs, bankMs, missMs, kvMs, opsMs, cpuMs, h);
    }

    /// <summary>
    /// The part of the copy time of the missed experts that a step waits for: engine 1.0.5 copies beside its matmuls, which hides
    /// more of it the fewer picks are missed (v9.5.2: 0.45 at 10% missed, 0.63 at 33%, 1.0 at 80%).
    /// </summary>
    public static double MecMissWait(double hitRate) => 0.35 + 0.85 * (1.0 - hitRate);

    /// <summary>v9.1 split expert cache: GPU to CPU and back for each layer whose experts stay on the CPU.</summary>
    public const double MecCpuLayerHandoffMs = 0.35;

    /// <summary>Dense-mode decode: routed experts stay on the CPU, every layer hands off to the GPU twice.</summary>
    public static double EstimateDenseDecodeMs(GgufModelInfo info, double routedMs, double ssdWaitMs, double tflops, int ctxSize,
        string kvType = "f16")
    {
        double denseGpuMs = DenseGpuMib(info) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;
        double kvGpuMs = KvScanCalib * KvMib(info, ctxSize, kvType) / 1024.0 / EstimateMemGbs(tflops) * 1000.0;   // the cache as stored
        return routedMs + ssdWaitMs + HandoffMsPerLayer * info.LayerRuns + denseGpuMs + kvGpuMs;
    }
}
