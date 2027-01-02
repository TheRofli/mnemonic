using System.Globalization;

namespace Mnemonic.App.Core;

public sealed record EngineRunPlan(
    GgufModelInfo Info,
    HardwareInfo Host,
    string BinaryServerPath,
    string BinaryCliPath,
    bool UseNoomp,
    int Threads,
    bool UseNr,
    double RamMinGib,
    double RamMaxGib,
    double RamTargetGib,
    double FixedBytesGib,
    double KvBytesGib,
    double StockKvBytesGib,
    int PoolMb,
    double CachePct,
    string Mode,
    bool BalancedSupported,
    int KActive,
    int K2Norm,
    string PrefetchMode,
    string? DraftPath,
    string DraftSpecType,
    int DraftNMax,
    double DraftPMin,
    int ContextSize,
    bool MnemoKvActive,
    bool MnemoKvSupported,
    double MnemoKvRamFraction,
    double EstimatedTokPerSec,
    double EstimatedDdr5TokPerSec,
    IReadOnlyDictionary<string, string> EnvVars,
    double EstimatedLosslessTokPerSec = 0.0,
    double EstimatedBalancedTokPerSec = 0.0,
    bool IsInstalled = true,
    double EstimatedTurboTokPerSec = 0.0,
    double EstimatedBaseTokPerSec = 0.0,
    double EstimatedKvPenaltyTokPerSec = 0.0,
    bool TurboSupported = true,
    double TurboMinRamGib = 0.0,
    GpuPlan? Gpu = null,
    bool SelfMtp = false,      // draft-mtp against the model's own MTP block (no -md): shares its embeddings and LM head
    int MtpUbatch = 0,         // physical batch of the MTP context (its compute buffer scales with it)
    bool Overload = false,     // v8.0 OVERLOAD: uncapped VRAM/RAM ceilings with all mnemonic optimizations active
    int MecCpuLayers = 0,      // v9.1 expert cache: the last N layers keep their experts on the CPU (shared GPU memory full)
    string BalancedKvType = "", // v9.2.3 OVERLOAD MAX: the KV cache type Fast runs with ("" = Fast is the tail-skip, or none)
    bool RamManual = false,       // v9.4.4: OVERLOAD's RAM was set by its slider (else the planner chose it)
    double RamSliderMaxGib = 0.0, // v9.4.4: the most RAM OVERLOAD's slider offers: the whole model, or all the RAM there is
    int PromptBatch = 0,          // v9.5 expert cache: the prompt batch, when the engine lends its buffer to the banks (0 = Gpu.Ubatch)
    // v9.5.3: the expert cache this PC would run with more free RAM (0 = it runs, or RAM is not what stops it): the free RAM
    // it needs, what is free now, its forecast, and the slider's value when the user asked for that much
    double CacheRamNeedGib = 0.0,
    double CacheRamFreeGib = 0.0,
    double CacheTokPerSec = 0.0,
    double CachePromptTps = 0.0,
    double RamAskedGib = 0.0,
    // v9.5.4 OVERLOAD: the card next to the other programs: what is free now, the most a plan may take of it, whether they hold a
    // good part of it, and what giving it back brings: the free VRAM it takes and the forecast, for the card alone (Vram...) and
    // together with the RAM of the expert cache (Free...). 0 = no faster plan that way.
    int VramFreeMib = 0,
    int VramLiveMaxMib = 0,
    bool VramHeld = false,
    int VramNeedMib = 0,
    double VramTokPerSec = 0.0,
    int FreeVramNeedMib = 0,
    double FreeTokPerSec = 0.0,
    bool Plain = false             // v9.6: RunPlanCalculator.PlainPlan: llama.cpp's own placement, none of mnemonic's caches
)
{
    /// <summary>"off" | "stream" (prompt weights streamed through a small VRAM budget) | "dense" (non-expert layers + KV on the GPU).</summary>
    public string GpuMode => Gpu?.Mode ?? "off";

    /// <summary>v9.3.2: the engine runs a second context next to the model's (its own MTP head, or a draft model).</summary>
    public bool HasDraftContext => SelfMtp || !string.IsNullOrEmpty(DraftPath);

    /// <summary>
    /// v9.3.2: GPU IdleBoost may switch this engine's GPU work off and on. Not for the expert cache (OVERLOAD keeps the model
    /// on the GPU on purpose, and a switch only rebuilt its buffers), and not with a draft context: engine 1.0.0 shares the
    /// scheduler with it and a switch aborts the engine (GGML_ASSERT in llama_context::sched_reserve).
    /// </summary>
    public bool GpuIdleBoostApplies => GpuMode is "stream" or "dense" or "hybrid" && !HasDraftContext;

    /// <summary>
    /// v9.3.5: routed experts the plan keeps in RAM for the CPU (GiB): every expert in dense mode, the earlier layers'
    /// in the layer hybrid; 0 for the expert cache (its few CPU layers) and for the NVMe pool, whose experts are not loaded.
    /// </summary>
    public double CpuExpertGib
    {
        get
        {
            if (!Info.IsMoe || PoolMb > 0 || Gpu == null) return 0.0;
            double routed = Info.RoutedBytes / (1024.0 * 1024 * 1024);
            if (GpuMode == "dense") return routed;
            if (GpuMode == "hybrid" && Gpu.MoeLayers > 0 && Gpu.GpuExpertLayers < Gpu.MoeLayers)
                return routed * (Gpu.MoeLayers - Gpu.GpuExpertLayers) / Gpu.MoeLayers;
            return 0.0;
        }
    }

    /// <summary>
    /// v9.3.5: --no-host when the experts kept for the CPU do not fit the shared GPU memory. Engine 1.0 (llama.cpp
    /// llama-model-loader) puts weights overridden to the CPU into the GPU's pinned host buffer first when the model is not
    /// memory-mapped (-lm dio); Windows gives that buffer about half the RAM, and past it the experts were read at a crawl:
    /// NemoChonk UD-Q4_K_XL, 26 of 28 expert layers (45.4 GiB) in Vulkan_Host 1.52 tok/s, with --no-host (CPU_REPACK) 19.2.
    /// 8.8 GiB of CPU layers next to the expert cache stayed fast there (25.1 vs 26.2 tok/s) and their prompts gain from it
    /// (468 vs 246 tok/s at 5K), so smaller sets keep the host buffer: Qwen4 UD-Q4_K_XL GENERATE (20.4 GiB) 24.0 vs 22.4
    /// tok/s, 6K-token prompts 603-653 vs 234 tok/s.
    /// </summary>
    public bool CpuExpertsNoHost => CpuExpertGib > Host.TotalRamGib * 0.5 - RunPlanCalculator.MecSplitHeapMarginGib;

    /// <summary>The LM head on the GPU device (GGML_VK_VISIBLE_DEVICES leaves the planned card as Vulkan0).</summary>
    public const string HeadOnGpuPattern = @"^output\.weight=Vulkan0";

    /// <summary>
    /// -ngl: 0 off / stream, 99 dense, partial dense: llama.cpp offloads its last ngl - 1 layers (the slot left is the
    /// output layer, kept on the CPU while ngl &lt;= n_layer), and it counts an MTP / nextn block after the last one as a layer.
    /// </summary>
    public string GpuLayersArg => GpuMode == "fit" ? "auto" : Gpu is not { ResidentLayers: true } ? "0"
        : Gpu.PartialDense ? (Gpu.DenseLayers + (Info.IsMoe ? GpuPlanner.NextnLayers(Info) : 0) + 1).ToString(CultureInfo.InvariantCulture) : "99";

    /// <summary>
    /// GPU Assist generate / max under the 2 GiB ceiling: the KV cache in VRAM as q8_0 (MiniCPM5 KLD 0.003 vs f16, same
    /// decode speed) or q8_0 K + q4_0 V (KLD 0.021) when f16 does not fit; Vulkan flash attention reads both.
    /// </summary>
    private void AddKvCacheType(List<string> args)
    {
        string kv = Gpu?.KvType ?? "f16";
        if (kv == "f16") return;
        string k = kv.Split('/')[0];
        string v = kv.Contains('/') ? kv.Split('/')[1] : k;
        args.Add("-ctk");
        args.Add(k);
        args.Add("-ctv");
        args.Add(v);
    }

    /// <summary>
    /// -ot pattern that keeps the routed experts of layers 0 .. nLayer-gpuLayers-1 in RAM (the rest go to VRAM), and those of
    /// MTP / nextn layers after the last block, which are not planned into VRAM.
    /// </summary>
    public static string HybridCpuExpertsPattern(GgufModelInfo info, int gpuLayers)
    {
        if (!info.MoeInterleaved) return HybridCpuExpertsPattern(info.NLayer, gpuLayers);
        // v9.3.5: every expert block but the last gpuLayers (NemoChonk: blocks 38 and 39 hold no experts, so "the last two
        // blocks in VRAM" put none there), and the blocks after the trunk as below
        var moe = info.TrunkMoeIds;
        int cpu = Math.Max(1, moe.Count - Math.Max(0, gpuLayers));
        var ids = moe.Take(cpu).Concat(Enumerable.Range(Math.Max(0, info.NLayer - info.MtpLayers), 4));
        return @"^blk\.(" + string.Join("|", ids) + @")\..*_exps=CPU";
    }

    public static string HybridCpuExpertsPattern(int nLayer, int gpuLayers)
    {
        int cpuLayers = Math.Max(1, nLayer - Math.Max(0, gpuLayers));
        var ids = Enumerable.Range(0, cpuLayers).Concat(Enumerable.Range(Math.Max(cpuLayers, nLayer), 4));
        return @"^blk\.(" + string.Join("|", ids) + @")\..*_exps=CPU";
    }

    public IReadOnlyList<string> BuildServerArgs(string hostBind, int port)
    {
        var args = BuildBaseArgs();
        args.Add("-np");
        args.Add("1");
        args.Add("--no-webui");
        args.Add("--host");
        args.Add(hostBind);
        args.Add("--port");
        args.Add(port.ToString());
        AddPromptCacheArgs(args);
        return args;
    }

    /// <summary>
    /// persistent prompt cache. llama-server keeps recently used prompt states in RAM (--cache-ram) and writes long
    /// ones through to NVMe (--cache-disk), so agent harnesses resume their 15-25K-token system prompts in ~0.3-3 s instead of
    /// 4-5 minutes, also after a restart (measured: 16K prefix 229 s -> 2.9 s, bit-exact). The directory is keyed by model file
    /// and KV format so a state is never restored into an incompatible configuration.
    /// </summary>
    public string PromptCacheDir
    {
        get
        {
            string modelDir = System.IO.Path.GetDirectoryName(Info.Path) ?? ".";
            string kv = EnvVars.TryGetValue("LLAMA_MNEMO_KV_QUANT", out var q) ? q : "f16";
            string had = EnvVars.TryGetValue("LLAMA_MNEMO_KV_HADAMARD", out var h) && h == "1" ? "_had" : "";
            string stem = System.IO.Path.GetFileNameWithoutExtension(Info.Path);
            // Cached states hold K/V computed under this mode's expert tail-skip and sparse-attention settings (earlier layers'
            // attention feeds later layers' K/V). A Turbo state must never be restored into a Lossless session, so every
            // math-affecting env var is part of the key; operational ones (slab dir, prefetch, threads) are not.
            var keyVars = EnvVars
                .Where(e => (e.Key.StartsWith("LLAMA_MNEMO_KV", StringComparison.Ordinal) && e.Key != "LLAMA_MNEMO_KV_DIR"
                             && e.Key != RunPlanCalculator.DecodeThreadsVar
                             && e.Key != RunPlanCalculator.GpuSparseKvVar
                             && e.Key != "LLAMA_MNEMO_KV_GPU_SLOTS")
                         || e.Key.StartsWith("LLAMA_MOE_TAIL", StringComparison.Ordinal)
                         || e.Key.StartsWith("LLAMA_MOE_NORM", StringComparison.Ordinal)
                         || e.Key.StartsWith("LLAMA_MOE_AMAX", StringComparison.Ordinal))
                .OrderBy(e => e.Key, StringComparer.Ordinal)
                // v6.9 renamed the variables (LLAMA_MNEMO_KV_*); the key keeps the old names so v6.8 prompt caches stay valid
                .Select(e => e.Key.Replace("LLAMA_MNEMO_KV", RunPlanCalculator.LegacyKvEnvPrefix, StringComparison.Ordinal) + "=" + e.Value);
            string tag = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
                System.Text.Encoding.UTF8.GetBytes(Mode + "|" + string.Join(";", keyVars))))[..8].ToLowerInvariant();
            return System.IO.Path.Combine(modelDir, "_prompt_cache", $"{stem}_{(MnemoKvActive ? "mkv" : "llama")}_{kv}{had}_{Mode}_{tag}");
        }
    }

    private void AddPromptCacheArgs(List<string> args)
    {
        // Older engines reject unknown flags and would fail to start: only enable when the binary knows --cache-disk.
        if (!EngineCapabilities.SupportsCacheDisk(BinaryServerPath))
            return;
        // RAM tier: ~1/16 of physical RAM (1 GiB on a 16 GB PC), capped at 4 GiB; the NVMe tier holds the rest.
        int ramMib = (int)Math.Clamp(Host.TotalRamGib * 1024.0 / 16.0, 512.0, 4096.0);
        int diskGb = (int)Math.Clamp(Host.ModelsDriveFreeGib * 0.10, 2.0, 32.0);
        args.Add("--cache-ram");
        args.Add(ramMib.ToString());
        args.Add("--cache-disk");
        args.Add(PromptCacheDir);
        args.Add("--cache-disk-gb");
        args.Add(diskGb.ToString());
        args.Add("--cache-disk-min-new");
        args.Add("2048");
    }

    public IReadOnlyList<string> BuildBenchArgs(string prompt, int nGen)
    {
        var args = BuildBaseArgs();
        args.Add("--temp");
        args.Add("0");
        args.Add("--seed");
        args.Add("42");
        args.Add("-n");
        args.Add(nGen.ToString());
        args.Add("--single-turn");
        args.Add("--simple-io");
        args.Add("--show-timings");
        args.Add("-p");
        args.Add(prompt);
        return args;
    }

    /// <summary>Batch (prefill) threads: all logical CPUs of the affinity mask the engine is started with.</summary>
    public int PrefillThreads
    {
        get
        {
            nint mask = HardwareProbe.ComputeBackgroundAffinityMask(Host.PhysicalCores, Host.LogicalCores, Threads);
            // v8.1: without a mask, one batch thread per physical core. Speculative verification (MTP, DFlash2, n-gram drafts)
            // runs on -tb too, and on SMT siblings it lost ~30% (5800XT: Qwen4 GENERATE 22.8 tok/s at -tb 16 vs 32.3 at -tb 8,
            // CPU 11.1 vs 14.8; mneme-1 GENERATE prompts 1494 vs 2826 tok/s)
            // A dense model's CPU prompt (compute-bound) still gains from SMT: Nanbeige4.3-3B 61.5 tok/s at -tb 16 vs 52.1 at 8,
            // decode with DFlash2 equal (13.6 / 13.6).
            // v9.6: with the card reading the prompts, -tb only checks drafts in the blocks left to the CPU: one thread per core
            int unmasked = Info.IsMoe || (GpuMode != "off" && Info.Arch != "nanbeige") ? Host.PhysicalCores : Host.LogicalCores;
            int avail = mask == 0 ? Math.Max(2, unmasked) : System.Numerics.BitOperations.PopCount(unchecked((ulong)mask));
            return Math.Max(Threads, avail);
        }
    }

    private List<string> BuildBaseArgs()
    {
        var args = new List<string>
        {
            "-m", Info.Path,
            "-ngl", GpuLayersArg,
            "-t", Threads.ToString(),
            // prefill profile (MiniCPM5): prefill is compute-bound and the user is waiting for the first token anyway,
            // so batches use every hardware thread the engine may run on: -tb 8 vs 6 = +20% pp; SMT -tb 16 vs 8 = +4..9% on the
            // llama.cpp FA path and +23..26% on the mnemo-kv path (fill / 8K depth). The engine runs under the zero-lag affinity
            // mask (EngineManager), so the count is the mask's logical CPUs, never more (oversubscribed batch threads stall).
            "-tb", PrefillThreads.ToString(),
            "-c", ContextSize.ToString(),
            // llama.cpp FA path: ub 2048 >= 512 (+4..6% Full-RAM, +19% SSD); mnemo-kv attention path: ub 512 > 2048 in
            // Full RAM (113.8 vs 97.7 tok/s @0, 51.8 vs 48.9 @8K) and in SSD mode (90.9 vs 81.4 @0, 60.1 vs 55.2 fill, 45.4 vs 43.4
            // @8K): its intra-ubatch causal block is O(ub^2) scalar work. ub 256 halves expert reuse per prefill pass.
            "-ub", PromptBatch > 0 ? PromptBatch.ToString(CultureInfo.InvariantCulture)
                : GpuMode != "off" && Gpu != null ? Gpu.Ubatch.ToString() : (MnemoKvActive ? "512" : "2048"),
            "-b", Math.Max(2048, PromptBatch).ToString(CultureInfo.InvariantCulture),
            "--prio", "-1",
        };
        if (GpuMode == "dense")
        {
            if (Info.IsMoe)
            {
                // every non-expert tensor (attention, router, shared expert, LM head) and the KV cache on the GPU, routed experts
                // stay in RAM / on the NVMe pool and keep their CPU kernels. Partial: -ngl places the last blocks (+ their KV),
                // the head goes by name (anchored: an unanchored "output\.weight" also matches every blk.N.attn_output.weight)
                args.Add("-ot");
                args.Add(Gpu!.PartialDense ? "exps=CPU," + HeadOnGpuPattern : "exps=CPU");
            }
            else if (Info.Arch == "nanbeige")
            {
                // Keep token_embd (399 MiB) on CPU: 0% speed loss, saves 399 MiB VRAM on both 4 GB and 6+ GB cards
                args.Add("-ot");
                args.Add(@"^token_embd\.weight=CPU");
            }
            if (Gpu!.KvOnGpu)
            {
                AddKvCacheType(args);
            }
            else
            {
                // long contexts: KV cache and attention stay in RAM, where mnemo-kv serves them (it turns itself off when a
                // layer's KV is offloaded); VRAM then holds the weights alone, whatever the context
                args.Add("-nkvo");
                if (Gpu.KvGpuLayers > 0)
                {
                    // three-tier KV: the KV cache of the last KvGpuLayers blocks stays in VRAM all the same (q8_0, flash
                    // attention on the GPU; LLAMA_KV_GPU_LAYERS), mnemo-kv serves the others from RAM / NVMe
                    AddKvCacheType(args);
                    args.Add("-fa");
                    args.Add("on");
                }
            }
        }
        else if (GpuMode == "hybrid" && Gpu != null)
        {
            // max: routed experts of the last GpuExpertLayers MoE layers in VRAM, the earlier ones in plain RAM (not
            // --n-cpu-moe, which pins them as Vulkan host memory: Qwen4 tg 25.0 vs 29.6 tok/s with ordinary RAM).
            // When GpuExpertLayers == MoeLayers (100% of MoE fits in VRAM in OVERLOAD), omit -ot but keep -ctk/-ctv!
            if (Gpu.GpuExpertLayers < Gpu.MoeLayers)
            {
                args.Add("-ot");
                args.Add(HybridCpuExpertsPattern(Info, Gpu.GpuExpertLayers));
            }
            AddKvCacheType(args);
        }
        else if (GpuMode == "mec" && Gpu != null)
        {
            // v9.0 expert cache: every routed expert in pinned RAM that the GPU reads over PCIe (the Vulkan0_Sysmem buffer type),
            // the hottest of every layer copied into VRAM banks by the engine (LLAMA_MEC_MIB), the rest of the model and the KV
            // cache in VRAM. Exact: the output does not depend on what the banks hold.
            args.Add("-ot");
            args.Add(MecCpuLayers > 0
                ? RunPlanCalculator.MecCpuLayersPattern(Info, MecCpuLayers) + "," + RunPlanCalculator.MecExpertsPattern
                : RunPlanCalculator.MecExpertsPattern);
            AddKvCacheType(args);
        }
        if (!MnemoKvActive)
        {
            args.Add("-fa");
            args.Add("on");
            // KV ablation: llama.cpp quantized KV is the slowest CPU path (q8_0/q8_0: pp 27.8 vs 75.7 tok/s, tg 6.6 vs 8.5 @13.8K)
            // and not more accurate than mnemo-kv dense K8V8, so the non-mnemo fallback keeps F16 KV.
        }
        if (UseNoomp)
        {
            // --poll 0 eliminates busy-spin DWM stutter AND is faster on Direct I/O MoE!
            args.Add("--poll");
            args.Add("0");
        }
        if (CpuExpertsNoHost)
        {
            args.Add("--no-host");
        }
        if (UseNr)
        {
            args.Add("-nr");
        }
        if (Plain)
        {
            // a model larger than the RAM stays memory-mapped, as llama.cpp loads it
            if (Info.TotalBytes / 1073741824.0 < Host.AvailRamGib - 2.0) { args.Add("-lm"); args.Add("dio"); }
        }
        else if (PoolMb <= 0)
        {
            args.Add("-lm");
            args.Add("dio");
            args.Add("--moe-ssd-mb");
            args.Add("0");
        }
        else
        {
            args.Add("--moe-ssd-mb");
            args.Add(PoolMb.ToString());
            args.Add("--moe-ssd-stats");
            if (PrefetchMode == "off")
            {
                args.Add("--moe-ssd-prefetch");
                args.Add("0");
            }
            else if (PrefetchMode == "on")
            {
                args.Add("--moe-ssd-prefetch");
                args.Add("1");
            }
        }
        if (!string.IsNullOrWhiteSpace(DraftPath))
        {
            args.Add("-md");
            args.Add(DraftPath);
            bool gpuDflash2 = DraftSpecType == "draft-dflash2" && GpuMode == "dense" && Gpu is { Enabled: true, MtpOff: false };
            if (DraftSpecType == "draft-mtp" && RunPlanCalculator.IsAssistant(Info, DraftPath))
            {
                // v9.6: Gemma 4's assistant reads the model's own KV cache and sits on the card beside it
                args.Add("-ngld");
                args.Add("99");
                args.Add("-fit");
                args.Add("off");
            }
            else if (gpuDflash2)
            {
                // Nanbeige4.3-3B GPU mode: keep the tiny 5-layer DFlash2 drafter + bounded Q8_0 KV (LLAMA_DFLASH_MAX_KV=4096 ->
                // ~100 MiB VRAM at 32K-128K, zero acceptance drop) on GPU while target's 44-layer KV runs in mnemo-kv C4 v5.2.
                args.Add("-ngld");
                args.Add("99");
                args.Add("-ctkd");
                args.Add("q8_0");
                args.Add("-ctvd");
                args.Add("q8_0");
                args.Add("-fit");
                args.Add("off");
            }
            else
            {
                // the draft model stays in RAM and on the CPU (counted in the RAM plan), outside GPU Assist's budget: llama.cpp's
                // default for it is -ngld auto, which on the Vulkan engine put Qwen4's 1.1 GB MTP draft in VRAM (LITE 1748 MiB
                // instead of <= 384), and with -ngld 0 alone its context still kept a ~330 MiB Vulkan buffer to stream its
                // prompt batches (668 MiB); no device at all for the draft keeps GPU Assist within its ceiling
                args.Add("-devd");
                args.Add("none");
                args.Add("-ngld");
                args.Add("0");
                args.Add("-td");
                args.Add(Threads.ToString());
            }
            bool chainNgram = gpuDflash2 && EngineCapabilities.HasAsciiFlag(BinaryServerPath, "ngram-mod");
            args.Add("--spec-type");
            args.Add(chainNgram ? "ngram-mod," + DraftSpecType : DraftSpecType);
            if (chainNgram)
            {
                // Free +23..+44% lossless code-edit speedup (202.9 tok/s @ 4K) with zero overhead on free-form text
                args.Add("--spec-ngram-mod-n-max");
                args.Add("15");
            }
            args.Add("--spec-draft-n-max");
            args.Add(DraftNMax.ToString());
            args.Add("--spec-draft-p-min");
            args.Add(DraftPMin.ToString("F1", CultureInfo.InvariantCulture));
        }
        else if (SelfMtp)
        {
            // Qwen4's own MTP block (blk.40) drafts one token per step against the target model: no separate draft file, and
            // in GPU Assist it uses the LM head and MTP block weights already in VRAM (8K MAX: 24.3 vs 19.3 tok/s without MTP,
            // 20.8 with the separate draft on the CPU)
            if (!string.IsNullOrEmpty(Info.MtpShardPath))
            {
                // v9.1: Qwen3.8-Flash-Next's MTP block ships as a "shared" sidecar (blk.48 only): appended to the model as an
                // extra shard with the block count one higher, it drafts against the model itself like Qwen4's built-in block
                args.Add("--shard");
                args.Add(Info.MtpShardPath);
                args.Add("--override-kv");
                args.Add(string.Create(CultureInfo.InvariantCulture,
                    $"{Info.Arch}.block_count=int:{Info.NLayer},{Info.Arch}.nextn_predict_layers=int:{Info.MtpLayers}"));
            }
            args.Add("--spec-type");
            args.Add("draft-mtp");
            args.Add("--spec-draft-n-max");
            // v9.0: 2 with the expert cache (DraftNMax), 1 elsewhere
            args.Add(Math.Max(1, DraftNMax).ToString(CultureInfo.InvariantCulture));
            args.Add("--spec-draft-p-min");
            args.Add("0.0");
            if (MtpUbatch > 0)
            {
                args.Add("--spec-draft-n-ubatch");
                args.Add(MtpUbatch.ToString(CultureInfo.InvariantCulture));
            }
        }
        else if (!Plain && EngineCapabilities.HasAsciiFlag(BinaryServerPath, "ngram-mod"))
        {
            // n-gram speculation benchmark (MiniCPM5, greedy, bit-identical output): agent-style file rewrite with draft-free n-gram
            // speculation: Full-RAM 16.6 -> 37.9 tok/s (2.28x), SSD mode (4.6 GB expert pool) 13.9 -> 28.9 tok/s (2.08x);
            // free-form answers unchanged (Full-RAM 23.7 vs 23.5, SSD 18.6 vs 18.5) because no draft is ever proposed.
            // Cap n-max at 16 so repetitive reasoning cannot chain 64-token speculative bursts across CPU fallback.
            args.Add("--spec-type");
            args.Add("ngram-mod");
            args.Add("--spec-ngram-mod-n-max");
            args.Add("16");
        }
        // v6.1 uses per-token Dynamic Tail-Skip (BALANCED) and Cache-Aware Cold Tail-Skip (TURBO) via env vars
        // on the exact same Q4 model (preserving full k_train when tokens need high expert diversity).
        return args;
    }
}

public static class RunPlanCalculator
{
    public const int MnemoKvAutoThreshold = 16384;

    /// <summary>
    /// v9.2.3: in OVERLOAD's MAX (the layer hybrid and the expert cache) Exact runs the most precise KV cache that fits and Fast
    /// the fastest at the chosen context, with exact expert routing in both. Fast is offered there only when it runs another KV
    /// type than Exact and forecasts faster (GpuPlanner.FastKvTieFrac decides when a smaller KV is worth it); else the plan is
    /// Exact's, as before.
    /// </summary>
    public static EngineRunPlan Compute(
        GgufModelInfo info,
        HardwareInfo host,
        double ramTargetGib,
        string mode,
        int ctxSize,
        string? draftPath,
        string engineDir,
        int? threadsOverride = null,
        bool mnemoKvEnabled = true,
        double mnemoKvRamFrac = 0.20,
        string? mnemoKvDir = null,
        bool isInstalled = true,
        GpuInfo? gpu = null,
        bool gpuEnabled = false,
        int gpuPreset = 1,
        int gpuCapMib = 0,
        bool presetForecasts = true,
        int lockedPresets = 0,   // presets (bit = index) whose partial generate was found no faster than the CPU path
        bool overload = false,
        string? secondaryModelsDir = null,
        bool allowExpertCache = true,
        PlanOverrides? tune = null)   // v9.6: what this PC measured to be faster (RecipeStore)
    {
        if (tune is { Fit: true })
            return PlainPlan(Compute(info, host, ramTargetGib, mode, ctxSize, null, engineDir, threadsOverride, false, mnemoKvRamFrac, mnemoKvDir,
                isInstalled, gpu, gpuEnabled, gpuPreset, gpuCapMib, presetForecasts, lockedPresets, overload, secondaryModelsDir, false), engineDir, tune.Threads);
        var made = ComputeModes(info, host, ramTargetGib, mode, ctxSize, draftPath, engineDir, threadsOverride, mnemoKvEnabled,
            mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled, gpuPreset, gpuCapMib, presetForecasts, lockedPresets, overload,
            secondaryModelsDir, allowExpertCache, tune);
        if (!overload || gpu == null || gpu.IsIntegrated || gpu.TotalMib <= 0) return made;
        int freeMib = gpu.FreeMib > 0 ? Math.Min(gpu.FreeMib, gpu.TotalMib) : gpu.TotalMib;
        int idleMib = GpuPlanner.IdleFreeVramMib(gpu.TotalMib);
        bool vramShort = freeMib < idleMib - GpuPlanner.VramHeldMinMib;
        made = made with { VramFreeMib = freeMib, VramLiveMaxMib = GpuPlanner.OverloadMaxVramMib(gpu.TotalMib, gpu.FreeMib), VramHeld = vramShort };
        if (!gpuEnabled) return made;
        // v9.5.3 / v9.5.4: the plan fell back only because other programs hold the RAM the expert cache pins, or the VRAM: say
        // what it would take and give. NemoChonk 95B on 80 GB with 44.4 GB free (WSL held 14) ran a layer hybrid at 18 tok/s
        // where the cache does 37; with 8 of the card's 12 GB held it ran on the CPU at 5, and nothing on the screen said why.
        double need = info.IsMoe && allowExpertCache ? MecRamNeedGib(info, host) : double.PositiveInfinity;
        bool ramShort = host.AvailRamGib < need && need <= host.TotalRamGib - MecRamSystemGib;
        if (!ramShort && !vramShort) return made;
        EngineRunPlan With(bool ram, bool vram) => ComputeModes(info, ram ? host with { AvailRamGib = need + 0.01 } : host,
            ram ? 0.0 : ramTargetGib, mode, ctxSize, draftPath, engineDir, threadsOverride, mnemoKvEnabled, mnemoKvRamFrac, mnemoKvDir,
            isInstalled, vram ? gpu with { FreeMib = idleMib } : gpu, gpuEnabled, gpuPreset, gpuCapMib, false, lockedPresets, overload,
            secondaryModelsDir, allowExpertCache, tune);
        double now = made.EstimatedTokPerSec;
        var byRam = ramShort ? With(true, false) : null;
        if (byRam != null && (byRam.GpuMode != "mec" || byRam.EstimatedTokPerSec <= now)) byRam = null;
        var byVram = vramShort ? With(false, true) : null;
        if (byVram != null && byVram.EstimatedTokPerSec <= now * WorthFreeing) byVram = null;
        var byBoth = ramShort && vramShort ? With(true, true) : null;
        if (byBoth != null && (byBoth.GpuMode != "mec" || byBoth.EstimatedTokPerSec <= WorthFreeing
            * Math.Max(now, Math.Max(byRam?.EstimatedTokPerSec ?? 0.0, byVram?.EstimatedTokPerSec ?? 0.0)))) byBoth = null;
        if ((byRam ?? byBoth) is { } cache)
        {
            made = made with
            {
                CacheRamNeedGib = Math.Round(need, 1),
                CacheRamFreeGib = Math.Round(host.AvailRamGib, 1),
                CacheTokPerSec = cache.EstimatedTokPerSec,
                CachePromptTps = cache.Gpu?.EstPrefillTps ?? 0.0,
                RamAskedGib = ramTargetGib > made.RamSliderMaxGib + 0.05 ? Math.Round(need, 1) : 0.0,
            };
        }
        int NeedMib(EngineRunPlan? p) => p?.Gpu is not { } g ? 0
            : Math.Min(idleMib, (g.EstVramMib + 31) / 32 * 32 + GpuPlanner.OverloadFreeReserveMib(gpu.TotalMib));
        return made with
        {
            VramNeedMib = NeedMib(byVram),
            VramTokPerSec = byVram?.EstimatedTokPerSec ?? 0.0,
            FreeVramNeedMib = NeedMib(byBoth),
            FreeTokPerSec = byBoth?.EstimatedTokPerSec ?? 0.0,
        };
    }

    /// <summary>
    /// v9.6: the plan of a model that does not start, or runs slower, with mnemonic's own placement: llama.cpp puts as much of it on the
    /// card as fits into the memory that is free right then (-fit), the rest on the CPU, with no expert cache, SSD pool, mnemo-kv or
    /// draft model. In Safe, whose VRAM budget -fit does not know, and without a card: the CPU alone.
    /// </summary>
    public static EngineRunPlan PlainPlan(EngineRunPlan p, string engineDir, int threads = 0)
    {
        string vulkan = ResolveAnyVulkanServer(engineDir);
        bool gpu = p.Overload && p.Gpu is { Available: true, TotalMib: >= 3800 } && p.Gpu.DeviceIndex >= 0 && File.Exists(vulkan);
        string[] keep = { "LLAMA_SPLIT_PATH_MAP", "LLAMA_MOE_KQ256", StreamKOffVar, ShaderCacheVar };
        var env = p.EnvVars.Where(e => !e.Key.StartsWith("LLAMA_", StringComparison.Ordinal) || keep.Contains(e.Key)).ToDictionary(e => e.Key, e => e.Value, StringComparer.Ordinal);
        if (gpu)
        {
            env["GGML_VK_VISIBLE_DEVICES"] = p.Gpu!.DeviceIndex.ToString(CultureInfo.InvariantCulture);
            env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] = "1";
        }
        double modelMib = p.Info.TotalBytes / 1048576.0 + p.Info.KvBytesF16(p.ContextSize, 512) / 1048576.0;
        int room = p.Gpu == null ? 0 : (p.VramFreeMib > 0 ? p.VramFreeMib : p.Gpu.TotalMib) - 1024;
        var g = p.Gpu == null ? null : p.Gpu with
        {
            Mode = gpu ? "fit" : "off", Enabled = gpu, Ubatch = 512, EstVramMib = gpu ? (int)Math.Min(Math.Max(0, room), modelMib + 300) : 0, GpuExpertLayers = 0,
            DenseLayers = 0, HeadOnGpu = false, KvOnGpu = true, KvGpuLayers = 0, KvGpuSparse = false, KvType = "f16", CacheMib = 0, MtpOff = true,
            HostWeightsMib = 0,
        };
        bool noomp = p.UseNoomp;
        return p with
        {
            Plain = true,
            BinaryServerPath = gpu ? vulkan : ResolveBinary(engineDir, $"llama-server-{(noomp ? "noomp" : "clang")}.exe", noomp),
            Gpu = g, EnvVars = env, PoolMb = 0, CachePct = 100.0, MnemoKvActive = false, DraftPath = null, SelfMtp = false, DraftNMax = 0, MtpUbatch = 0,
            MecCpuLayers = 0, PromptBatch = 0, Mode = "lossless", BalancedKvType = "",
            // llama.cpp's own threads: one per core
            Threads = threads > 0 ? threads : Math.Max(2, p.Host.PhysicalCores),
        };
    }

    /// <summary>v9.5.4: a program is worth closing for at least this much more speed.</summary>
    public const double WorthFreeing = 1.05;

    /// <summary>v9.5.3: what Windows and its services keep of the RAM with every program closed, GiB.</summary>
    public const double MecRamSystemGib = 3.0;

    private static EngineRunPlan ComputeModes(
        GgufModelInfo info,
        HardwareInfo host,
        double ramTargetGib,
        string mode,
        int ctxSize,
        string? draftPath,
        string engineDir,
        int? threadsOverride,
        bool mnemoKvEnabled,
        double mnemoKvRamFrac,
        string? mnemoKvDir,
        bool isInstalled,
        GpuInfo? gpu,
        bool gpuEnabled,
        int gpuPreset,
        int gpuCapMib,
        bool presetForecasts,
        int lockedPresets,
        bool overload,
        string? secondaryModelsDir,
        bool allowExpertCache,
        PlanOverrides? tune)
    {
        string want = AppSettings.ValidateMode(mode);
        bool wantFast = want != "lossless";
        var plan = ComputeCore(info, host, ramTargetGib, want, ctxSize, draftPath, engineDir, threadsOverride, mnemoKvEnabled,
            mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled, gpuPreset, gpuCapMib, presetForecasts, lockedPresets, overload,
            secondaryModelsDir, allowExpertCache, fastKv: wantFast, tune: tune);
        if (!overload || plan.GpuMode is not ("hybrid" or "mec")) return plan;
        var alt = ComputeCore(info, host, ramTargetGib, wantFast ? "lossless" : "balanced", ctxSize, draftPath, engineDir,
            threadsOverride, mnemoKvEnabled, mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled, gpuPreset, gpuCapMib,
            presetForecasts && wantFast, lockedPresets, overload, secondaryModelsDir, allowExpertCache, fastKv: !wantFast, tune: tune);
        var exact = wantFast ? alt : plan;
        var fast = wantFast ? plan : alt;
        bool fastPays = fast.GpuMode is "hybrid" or "mec" && exact.Gpu != null && fast.Gpu != null
            && fast.Gpu.KvType != exact.Gpu.KvType
            && fast.EstimatedTokPerSec > exact.EstimatedTokPerSec;
        if (!fastPays)
        {
            return exact.Mode == "lossless" ? exact : exact with { Mode = "lossless", BalancedSupported = false, TurboSupported = false };
        }
        var active = wantFast ? fast : exact;
        return active with
        {
            Mode = wantFast ? "balanced" : "lossless",
            BalancedSupported = true,
            TurboSupported = false,
            EstimatedLosslessTokPerSec = exact.EstimatedTokPerSec,
            EstimatedBalancedTokPerSec = fast.EstimatedTokPerSec,
            EstimatedTurboTokPerSec = fast.EstimatedTokPerSec,
            BalancedKvType = fast.Gpu!.KvType,
        };
    }

    private static EngineRunPlan ComputeCore(
        GgufModelInfo info,
        HardwareInfo host,
        double ramTargetGib,
        string mode,
        int ctxSize,
        string? draftPath,
        string engineDir,
        int? threadsOverride = null,
        bool mnemoKvEnabled = true,
        double mnemoKvRamFrac = 0.20,
        string? mnemoKvDir = null,
        bool isInstalled = true,
        GpuInfo? gpu = null,
        bool gpuEnabled = false,
        int gpuPreset = 1,
        int gpuCapMib = 0,
        bool presetForecasts = true,
        int lockedPresets = 0,   // presets (bit = index) whose partial generate was found no faster than the CPU path
        bool overload = false,
        string? secondaryModelsDir = null,
        bool allowExpertCache = true,
        bool fastKv = false,
        PlanOverrides? tune = null)
    {
        mode = AppSettings.ValidateMode(mode);
        ctxSize = AppSettings.ValidateContextSize(ctxSize);
        mnemoKvRamFrac = AppSettings.ValidateMnemoKvRamFraction(mnemoKvRamFrac);

        bool balancedSupported = info.SupportsBalanced;
        if (!balancedSupported)
        {
            mode = "lossless";
        }

        bool mnemoKvSupported = info.SupportsMnemoKv;
        // v6.2.0: Non-QSA models use Pure-RAM K8V4 at 4K-8K (zero NVMe slab, ~2.3-3.4 ms/tok, ~2x faster than stock Q8_0!),
        // and switch automatically to the user's NVMe tier (20/80 or 35/65) at >=16K.
        bool mnemoKvPureRamShort = mnemoKvEnabled && mnemoKvSupported && ctxSize < MnemoKvAutoThreshold && info.Arch != "qwen4exp";
        bool mnemoKvActive = mnemoKvEnabled && mnemoKvSupported && (ctxSize >= MnemoKvAutoThreshold || mnemoKvPureRamShort);
        double effectiveKvRamFrac = mnemoKvPureRamShort ? 1.00 : mnemoKvRamFrac;

        // v6.7 GPU Assist (Vulkan): plan it before the RAM budget, because dense mode moves the non-expert weights and the KV
        // cache into VRAM (stock F16 KV + flash attention on the GPU, so mnemo-kv, a CPU kernel, is off in that mode).
        bool preferNoompEarly = info.Arch is "flint" or "minicpm5_moe" || (info.IsNarrowExperts && (info.DenseBytes < 1300L * 1024 * 1024));
        string vulkanSrv = ResolveVulkanServer(engineDir, preferNoompEarly);
        // v9.2.3: Fast ranks OVERLOAD MAX's KV choices by the decode forecasts below (the layer hybrid's and the expert cache's)
        Func<GpuPresetInfo, double>? rankTps = fastKv && gpu != null ? MaxDecodeRanker(info, host, gpu, ctxSize, draftPath) : null;
        // v9.6: the model's own draft block: by rule (Qwen4, where it was measured) or because this PC measured that it pays
        bool mtpAsked = tune?.Draft switch { null => MtpByDefault(info) && (info.IsMoe || draftPath == null), "mtp" => MtpAvailable(info), _ => false };
        if (tune?.Draft is "ngram" or "mtp") draftPath = null;
        var gpuPlan = GpuPlanner.Plan(info, gpu, gpuEnabled, gpuPreset, ctxSize, Math.Max(2, host.LogicalCores / 2), File.Exists(vulkanSrv),
            mnemoKvActive, gpuCapMib, selfMtp: mtpAsked, draftMib: GpuDrafterMib(info, draftPath, ctxSize), mtpOnPart: tune?.Draft == "mtp",
            engineKvSplit: File.Exists(vulkanSrv) && EngineCapabilities.HasAsciiFlag(vulkanSrv, "LLAMA_KV_GPU_LAYERS"),
            engineKvGpu: File.Exists(vulkanSrv) && EngineCapabilities.HasAsciiFlag(vulkanSrv, GpuSparseKvVar),
            kvGpuModeOk: mode != "lossless" || info.Arch == "nanbeige",
            overload: overload, allowHybrid: true,
            engineMec: allowExpertCache && File.Exists(vulkanSrv) && EngineCapabilities.HasAsciiFlag(vulkanSrv, MecVar),
            mecRamOk: MecRamOk(info, host), fastKv: fastKv, decodeTps: rankTps, hostBwGbs: HostBandwidthGbs(host, MeasuredRig));
        gpuPlan = GpuPlanner.WithLockedPresets(gpuPlan, info, gpuPreset, lockedPresets, PartialDenseNoGainLock);
        // the chosen resident preset had no room for the built-in MTP next to its layers: it runs without it
        bool mtpOffByGpu = gpuPlan.Enabled && gpuPlan.ResidentLayers && gpuPlan.MtpOff;
        if (gpuPlan.KvInVram)
        {
            mnemoKvActive = false;
        }
        else if (gpuPlan.Mode == "stream" && mnemoKvActive && gpuPlan.Ubatch > 1024)
        {
            // mnemo-kv attention runs on the CPU between the streamed matmuls. With the v4.3 prompt tiles ub 1024 is best:
            // MiniCPM5 prompt 132 / 210 / 292 / 366 / 360 tok/s at ub 128 / 256 / 512 / 1024 / 2048 (RTX 4070 SUPER)
            gpuPlan = gpuPlan with { Ubatch = 1024, EstVramMib = GpuPlanner.StreamVramMib(info, 1024) };
        }

        // v6.3.1 (Step 24): On LFM2.5 (lfm2moe) at >=32K, DSpark uses dense KV outside mnemo-kv and drags decode
        // from 9.22 down to 5.2 tok/s (+77% speedup & -400 MiB RAM by disabling DSpark at >=32K!).
        string? resolvedDraft = !string.IsNullOrWhiteSpace(draftPath) ? draftPath : null;
        if (resolvedDraft != null && info.Arch == "lfm2moe" && ctxSize >= 32768)
        {
            resolvedDraft = null;
        }
        // Nanbeige4.3-3B on 4 GB GPUs (gpuPlan.MtpOff = true): drop DFlash2 so all 22 physical layers fit in ~2.4 GiB VRAM.
        if (resolvedDraft != null && info.Arch == "nanbeige" && gpuPlan.Enabled && gpuPlan.MtpOff)
        {
            resolvedDraft = null;
        }
        // v6.8.8: Qwen4 carries its own MTP block (nextn_predict_layers): draft-mtp against the target model needs no
        // separate 1.1 GB draft (its own copy of the embeddings and LM head) and runs where the model's layers run
        // v9.1: a sidecar MTP head (Qwen3.8-Flash-Next) runs with the expert cache only, where it was measured (Q2, 16K, 3.6 GB
        // banks: 26.2 tok/s with it, 20.8 without); the SSD-pool and dense plans run the model without it
        bool selfMtp = mtpAsked && !mtpOffByGpu && (info.MtpShardPath == null || gpuPlan.ExpertCache);
        if (selfMtp && tune?.Draft == null && !SelfMtpSupported(info))
        {
            // v9.6: measured where the draft block runs on the card with the layers it checks: every block of a model without experts
            // that is there, or every expert in VRAM or in the expert cache. Elsewhere the tuner finds out.
            selfMtp = gpuPlan.Enabled && (info.IsMoe ? gpuPlan.ExpertCache || (gpuPlan.Mode == "hybrid" && gpuPlan.GpuExpertLayers >= gpuPlan.MoeLayers)
                : gpuPlan.ResidentLayers && overload);
        }
        bool assistant = IsAssistant(info, resolvedDraft);
        if (resolvedDraft != null && info.Arch != "nanbeige" && (!info.IsMoe || assistant) && (!gpuPlan.Enabled || !gpuPlan.ResidentLayers || gpuPlan.MtpOff
            || (info.IsMoe && !gpuPlan.ExpertCache && gpuPlan.Mode != "hybrid")))
        {
            // v9.6: a drafter of a model without experts, and Gemma 4's assistant, work on the card, next to the model
            resolvedDraft = null;
            assistant = false;
        }
        if (SelfMtpSupported(info))
        {
            // the file carries its MTP block: the separate draft is never needed (nor loaded), with or without MTP in this plan
            resolvedDraft = null;
        }
        bool qwenMtp = info.Arch == "qwen4exp" && (selfMtp || resolvedDraft != null);
        string draftType = selfMtp ? "draft-mtp" : "";
        // v9.0: with the expert cache a 2-token MTP draft verifies cheaply (the misses of 3 tokens share one gather): Qwen4
        // UD-Q4_K_XL 16K 56.0 / 57.6 / 56.9 tok/s at n 1 / 2 / 3, UD-Q3_K_XL 65.7 -> 71.6 at n 1 -> 2
        // v9.6: Qwen3.6-35B-A3B UD-Q3_K_XL in the cache 91 -> 126 / 124 / 116 tok/s at n 1 / 2 / 3, and one token drafts text better (125
        // against 119)
        int draftN = selfMtp ? (tune is { DraftN: > 0 } ? tune.DraftN : gpuPlan.ExpertCache ? (qwenMtp ? 2 : 1) : gpuPlan.PartialDense && !info.IsMoe ? 2 : 1) : 0;
        double draftP = 0.0;
        long draftBytes = 0;

        if (resolvedDraft != null)
        {
            bool isDflash2 = info.Arch == "nanbeige" ||
                             resolvedDraft.Contains("dflash", StringComparison.OrdinalIgnoreCase);
            draftType = assistant ? "draft-mtp" : isDflash2 ? "draft-dflash2"
                : (info.Arch == "qwen4exp" ? "draft-mtp"
                : (info.Arch is "lfm2moe" or "deepseek41" || resolvedDraft.Contains("dspark", StringComparison.OrdinalIgnoreCase)
                    ? "draft-dspark" : "draft-simple"));
            (draftN, draftP) = draftType == "draft-dflash2"
                ? (info.Arch != "nanbeige" ? (tune is { DraftN: > 0 } ? tune.DraftN : DrafterTokens(resolvedDraft), 0.0)
                    : gpuPlan.Enabled && gpuPlan.ResidentLayers ? (7, 0.0) : (5, 0.0)) // Measured: n=7 GPU (141 t/s), n=5 CPU (12.4 vs 10.4 t/s)
                // gemma-4-12B 52 -> 79 / 99 / 103 / 59 tok/s at n 1 / 2 / 3 / 4, gemma-4-26B-A4B in the expert cache 85 -> 107 / 117 / 105 at 1 / 2 / 3,
                // gemma-4-12B with half of its blocks in RAM 7.1 -> 16.7 at 4
                : (draftType == "draft-mtp" ? (assistant ? (tune is { DraftN: > 0 } ? tune.DraftN : info.IsMoe ? 2 : gpuPlan.PartialDense ? 4 : 3) : 1, 0.0) : (4, 0.5));
            if (gpuPlan.PartialDense && !info.IsMoe && info.Arch != "nanbeige") draftP = DraftGate;
            if (File.Exists(resolvedDraft))
            {
                draftBytes = new FileInfo(resolvedDraft).Length;
            }
            else
            {
                draftBytes = draftType == "draft-dflash2" ? 514L * 1024 * 1024
                    : (draftType == "draft-mtp" ? 860L * 1024 * 1024 : 200L * 1024 * 1024);
            }
        }

        long residentDense = info.DenseBytes + (resolvedDraft != null ? 0L : info.BlkNextnBytes);
        // blocks whose dense part (and KV) stays on the CPU: none in dense / hybrid mode, the first ones in partial dense
        int cpuDenseBlocks = gpuPlan.PartialDense ? Math.Max(0, info.NLayer - gpuPlan.DenseLayers) : 0;
        if (gpuPlan.ResidentLayers)
        {
            // those weights live in VRAM now (for Nanbeige GPU mode, llama-server still keeps ~2.0 GiB host/Vulkan staging WS)
            if (info.Arch == "nanbeige")
            {
                residentDense = (long)(info.DenseBytes * 0.72);
            }
            else if (!info.IsMoe)
            {
                // v9.6: a model without experts: the head and the GPU blocks leave the RAM, the input embeddings stay there
                residentDense = info.TokEmbdBytes + (long)(cpuDenseBlocks * GpuPlanner.ModelBlockMib(info) * 1024 * 1024);
            }
            else
            {
                residentDense -= gpuPlan.PartialDense
                    ? (long)((GpuPlanner.HeadMib(info) + gpuPlan.DenseLayers * GpuPlanner.LayerDenseMib(info)) * 1024 * 1024)
                    : (long)(GpuPlanner.DenseGpuMib(info) * 1024 * 1024);
            }
        }
        int kvMaxRamPages = effectiveKvRamFrac < 0.999 ? 256 : 0;
        long stockKvBytes = info.ComputeKvBytes(ctxSize, useMnemoKv: false, effectiveKvRamFrac, maxRamPages: 0);
        long kvBytes = gpuPlan.KvInVram
            ? stockKvBytes * cpuDenseBlocks / Math.Max(1, info.NLayer) // in VRAM, except that of the CPU blocks
            : info.ComputeKvBytes(ctxSize, useMnemoKv: mnemoKvActive, effectiveKvRamFrac, maxRamPages: kvMaxRamPages);
        long extraCtx = qwenMtp
            ? 520L * 1024 * 1024
            : (resolvedDraft != null ? 200L * 1024 * 1024 : 0L);
        // Honest Windows Working Set overhead: Vulkan driver + SPIR-V shader cache + staging (~520 MiB) and
        // long-context QuestIndex / server context tables (~64 MiB per 32K ctx) live in llama-server RAM.
        long vulkanHostOverhead = gpuPlan.Mode != "off" ? 520L * 1024 * 1024 : 0L;
        long longCtxOverhead = (mnemoKvActive && ctxSize >= 32768)
            ? Math.Min(512L, ctxSize / 32768L * 64L) * 1024L * 1024L
            : 0L;
        long computeOverhead = 320L * 1024 * 1024 + extraCtx + vulkanHostOverhead + longCtxOverhead;
        long fixedBytes = residentDense + draftBytes + kvBytes + computeOverhead;

        double ramMinGib = 0, ramMaxGib = 0, targetGib = 0, fixedGibRaw = 0, turboMinRamGib = 0, cachePct = 100.0, ramSliderMaxGib = 0;
        bool turboSupported = false;
        int poolMb = 0;
        for (int pass = 0; pass < 2; pass++)
        {
            // GPU Assist max: routed experts of the last layers live in VRAM, so RAM only has to hold the rest
            long gpuRoutedBytes = gpuPlan.Mode == "hybrid"
                ? (gpuPlan.GpuExpertLayers >= gpuPlan.MoeLayers
                    ? info.RoutedBytes
                    : Math.Min(info.RoutedBytes, (long)(gpuPlan.GpuExpertLayers * GpuPlanner.ExpertLayerMib(info) * 1024 * 1024)))
                : 0L;
            long routedRamBytes = info.RoutedBytes - gpuRoutedBytes;
            ramMinGib = info.IsMoe && routedRamBytes > 0
                ? Math.Round((fixedBytes + 750.0 * 1024 * 1024) / (1024.0 * 1024 * 1024), 2)
                : Math.Round(fixedBytes / (1024.0 * 1024 * 1024), 2);
            // v9.0: the per-layer embedding / engram tables (Qwen4 10.7 GiB, Qwen3.8-Flash-Next 26.8 GiB) are read into RAM with
            // the rest of the model when nothing streams from the SSD (-lm dio); with an SSD pool they stay mapped and load lazily.
            // A whole-model plan needs them too: Qwen3.8 OVERLOAD planned 51.9 GB and paged at 0.45 tok/s on 80 GB, and every
            // expert-cache run committed 12.6 GB next to the pinned Qwen4 experts.
            long lazyFullRamBytes = info.IsMoe ? info.LazyBytes : 0L;
            // v9.1: the split expert cache (shared GPU memory full) reads Qwen3.8's 26.8 GiB engram row by row: commit 57.8 GiB
            // with 42.9 GiB of experts (MecRamOk counts the same share)
            if (gpuPlan.Mode == "mec" && MecPastSharedMemory(info, host))
            {
                lazyFullRamBytes = (long)(lazyFullRamBytes * 0.45);
            }
            ramMaxGib = Math.Round((fixedBytes + routedRamBytes + lazyFullRamBytes) / (1024.0 * 1024 * 1024), 2);
            if (ramMaxGib < ramMinGib) ramMaxGib = ramMinGib;

            // OVERLOAD auto-allocates RAM unless its slider set it (v9.4.4, ramTargetGib > 0): all free RAM minus an OS/app
            // reserve, so VRAM relaunches or model switches never starve RAM into NVMe SSD streaming and kill the GPU layers.
            if (overload)
            {
                // v8.1: OVERLOAD is never below Safe: the reserve is the one Safe uses for a whole-model fit (max(1.25 GiB, 8% of
                // RAM)), not 2-4 GiB, which on a 16 GB laptop left mneme-1 Q3 at 7.0 of its 7.5 GiB and streamed experts.
                double osReserveGib = Math.Clamp(host.TotalRamGib * 0.08, 1.25, 3.0);
                double autoBudgetGib = Math.Max(ramMinGib, host.AvailRamGib - osReserveGib);
                double safeGib = HardwareProbe.ComputeRecommendedRamGib(host.TotalRamGib, host.AvailRamGib, ramMinGib, ramMaxGib);
                // v9.4.4: the slider reaches the whole model, or all the RAM but the OS reserve on a smaller PC. The planner's
                // own choice follows the RAM that is free right now, so it moved with every program the user had open.
                ramSliderMaxGib = Math.Round(Math.Max(ramMinGib, Math.Min(ramMaxGib, host.TotalRamGib - osReserveGib)), 2);
                targetGib = ramTargetGib > 0.0
                    ? Math.Round(Math.Clamp(ramTargetGib, ramMinGib, ramSliderMaxGib), 2)
                    : Math.Round(Math.Clamp(Math.Max(autoBudgetGib, safeGib), ramMinGib, ramMaxGib), 2);
            }
            else
            {
                targetGib = ramTargetGib <= 0.0
                    ? HardwareProbe.ComputeRecommendedRamGib(host.TotalRamGib, host.AvailRamGib, ramMinGib, ramMaxGib)
                    : Math.Round(Math.Clamp(ramTargetGib, ramMinGib, ramMaxGib), 2);
            }

            // v6.5.4: Turbo (Cache-Aware Cold Tail-Skip) requires a real hot RAM expert pool (otherwise 80-90% of experts
            // stay cold on SSD and speeds drop to ~7-8 tok/s, confusing users). Lock Turbo below the per-model floor!
            fixedGibRaw = fixedBytes / (1024.0 * 1024 * 1024);
            turboMinRamGib = info.IsMoe
                ? Math.Round(Math.Min(ramMaxGib, info.Arch == "minicpm5_moe" ? 4.5 : fixedGibRaw + 2.5), 1)
                : ramMinGib;
            turboSupported = balancedSupported && (!info.IsMoe || targetGib + 0.05 >= turboMinRamGib);
            if (mode == "turbo" && !turboSupported)
            {
                mode = balancedSupported ? "balanced" : "lossless";
            }

            poolMb = 0;
            cachePct = 100.0;
            if (info.IsMoe && routedRamBytes > 0)
            {
                long availPoolBytes = (long)(targetGib * 1024.0 * 1024 * 1024) - fixedBytes;
                if (availPoolBytes < (long)(routedRamBytes * 0.96) + lazyFullRamBytes)
                {
                    poolMb = (int)Math.Max(750L, availPoolBytes / (1024L * 1024L));
                    cachePct = Math.Min(100.0, 100.0 * (poolMb * 1024.0 * 1024.0) / Math.Max(1.0, routedRamBytes));
                }
            }
            if (poolMb > 0 && (gpuPlan.Mode == "hybrid" || gpuPlan.Mode == "mec") && pass == 0)
            {
                if (overload)
                {
                    // In OVERLOAD, degrade MAX gracefully to uncapped dense / dense+C4 when routed experts stream from NVMe
                    // instead of locking MAX down to GENERATE.
                    bool baseMnemoKv = mnemoKvEnabled && mnemoKvSupported && (ctxSize >= MnemoKvAutoThreshold || mnemoKvPureRamShort);
                    gpuPlan = GpuPlanner.Plan(info, gpu, gpuEnabled, gpuPreset, ctxSize, Math.Max(2, host.LogicalCores / 2), File.Exists(vulkanSrv),
                        baseMnemoKv, gpuCapMib, selfMtp: mtpAsked,
                        engineKvSplit: File.Exists(vulkanSrv) && EngineCapabilities.HasAsciiFlag(vulkanSrv, "LLAMA_KV_GPU_LAYERS"),
                        engineKvGpu: File.Exists(vulkanSrv) && EngineCapabilities.HasAsciiFlag(vulkanSrv, GpuSparseKvVar),
                        kvGpuModeOk: mode != "lossless" || info.Arch == "nanbeige",
                        overload: true, allowHybrid: false, fastKv: fastKv, decodeTps: rankTps);
                    gpuPlan = GpuPlanner.WithLockedPresets(gpuPlan, info, gpuPreset, lockedPresets, PartialDenseNoGainLock);
                    mnemoKvActive = gpuPlan.KvInVram ? false : baseMnemoKv;
                    kvBytes = gpuPlan.KvInVram
                        ? stockKvBytes * cpuDenseBlocks / Math.Max(1, info.NLayer)
                        : info.ComputeKvBytes(ctxSize, useMnemoKv: mnemoKvActive, effectiveKvRamFrac, maxRamPages: kvMaxRamPages);
                    fixedBytes = residentDense + draftBytes + kvBytes + computeOverhead;
                }
                else
                {
                    // the NVMe expert pool and VRAM-resident experts are not combined: max needs the rest of the model in RAM
                    gpuPlan = GpuPlanner.WithPreset(gpuPlan, info, 2, "MODEL NOT IN RAM");
                }
                continue;
            }
            break;
        }

        // Hybrid VRAM mode runs exact GPU routing (0% loss AND faster than tail-skip on Vulkan MUL_MAT_ID):
        // lock Balanced/Turbo so the UI never shows identical redundant modes.
        if (gpuPlan.Mode is "hybrid" or "mec")
        {
            // v9.2.3: no tail-skip here; Fast is the fastest KV cache instead, and Compute offers it when it pays
            balancedSupported = false;
            turboSupported = false;
            mode = fastKv ? "balanced" : "lossless";
        }

        // v7.0.0: keep the whole mnemo-kv cache in RAM whenever it fits without starving the expert pool:
        // - Full RAM (poolMb == 0): when host has headroom (target + extra <= avail - 1.5 GiB).
        // - SSD mode (poolMb > 0, Balanced/Turbo K8V4): when full K8V4 KV <= 35% of the RAM budget and leaves >= 2.5 GiB for
        //   routed experts; expert pool shrinks by the extra KV bytes so total RAM stays identical (MiniCPM5 6 GiB @ 128K:
        //   pool 4730 -> 2990 MiB, 11.1 -> 13.6+ tok/s, zero KV NVMe wait).
        double kvRamFracRun = effectiveKvRamFrac;
        if (mnemoKvActive && effectiveKvRamFrac < 0.999 && poolMb == 0 && (info.IsMoe || info.Arch == "nanbeige"))
        {
            long kvAll = info.ComputeKvBytes(ctxSize, useMnemoKv: true, 1.0, maxRamPages: 0);
            double extraGib = Math.Max(0L, kvAll - kvBytes) / (1024.0 * 1024 * 1024);
            if (targetGib + extraGib <= host.AvailRamGib - 1.5)
            {
                kvRamFracRun = 1.0;
                kvBytes = Math.Max(kvBytes, kvAll);
                fixedBytes += (long)(extraGib * 1024 * 1024 * 1024);
                ramMinGib = Math.Round(ramMinGib + extraGib, 2);
                ramMaxGib = Math.Round(ramMaxGib + extraGib, 2);
                targetGib = Math.Round(targetGib + extraGib, 2);
                if (overload) ramSliderMaxGib = Math.Round(ramSliderMaxGib + extraGib, 2);
            }
        }
        else if (mnemoKvActive && effectiveKvRamFrac < 0.999 && poolMb > 0 && info.IsMoe && mode != "lossless")
        {
            long kvAll = info.ComputeKvBytes(ctxSize, useMnemoKv: true, 1.0, maxRamPages: 0);
            long extraBytes = Math.Max(0L, kvAll - kvBytes);
            long targetBytes = (long)(targetGib * 1024.0 * 1024 * 1024);
            int extraMb = (int)((extraBytes + (1024L * 1024 - 1)) / (1024L * 1024));
            int newPoolMb = poolMb - extraMb;
            long gpuRoutedBytes2 = gpuPlan.Mode == "hybrid"
                ? Math.Min(info.RoutedBytes, (long)(gpuPlan.GpuExpertLayers * GpuPlanner.ExpertLayerMib(info) * 1024 * 1024)) : 0L;
            long routedRamBytes2 = Math.Max(1L, info.RoutedBytes - gpuRoutedBytes2);
            if (kvAll <= (long)(targetBytes * 0.35) && newPoolMb >= 2500)
            {
                kvRamFracRun = 1.0;
                kvBytes = Math.Max(kvBytes, kvAll);
                fixedBytes += extraBytes;
                poolMb = newPoolMb;
                cachePct = Math.Min(100.0, 100.0 * (poolMb * 1024.0 * 1024.0) / routedRamBytes2);
            }
        }
        // C4 GPU sparse attention requires pure-RAM K8V4 mnemo-kv; if KV stayed on NVMe, disable C4 cleanly
        bool kvGpuSparseActive = gpuPlan.Enabled && gpuPlan.KvGpuSparse && mnemoKvActive && kvRamFracRun >= 0.999 &&
            (mode != "lossless" || info.Arch == "nanbeige");
        if (gpuPlan.KvGpuSparse && !kvGpuSparseActive)
        {
            int fallbackVram = info.Arch == "nanbeige"
                ? (gpuPlan.MtpOff ? 2400 : (ctxSize <= 16384 ? 3350 : (ctxSize <= 32768 ? 3450 : 3620)))
                : gpuPlan.EstVramMib;
            gpuPlan = gpuPlan with { KvGpuSparse = false, EstVramMib = fallbackVram, BudgetMib = fallbackVram };
        }
        if (gpuPlan.ResidentLayers)
        {
            long gpuRouted = gpuPlan.Mode == "hybrid"
                ? Math.Min(info.RoutedBytes, (long)(gpuPlan.GpuExpertLayers * GpuPlanner.ExpertLayerMib(info) * 1024 * 1024)) : 0L;
            bool allInVram = gpuPlan.Mode == "hybrid" && gpuPlan.GpuExpertLayers >= gpuPlan.MoeLayers;
            // Include host KV store (e.g. mnemo-kv C4 HostStore) in HostWeightsMib so Windows Shared GPU memory counters
            // never mistake legitimate host-mapped KV pages for a VRAM spill!
            long hostKvMib = !gpuPlan.KvOnGpu && mnemoKvActive ? kvBytes / (1024L * 1024L) : 0L;
            if (!info.IsMoe && info.Arch != "nanbeige")
            {
                gpuPlan = gpuPlan with { HostWeightsMib = (int)(info.TokEmbdBytes / (1024.0 * 1024) + cpuDenseBlocks * GpuPlanner.ModelBlockMib(info)) };
            }
            else gpuPlan = gpuPlan with
            {
                HostWeightsMib = (int)((info.RoutedBytes - gpuRouted + (allInVram ? 0.0 : info.DenseBytes * 0.15)) / (1024.0 * 1024)
                    + cpuDenseBlocks * GpuPlanner.LayerDenseMib(info) + hostKvMib),
            };
        }

        // Golden Rule #3: narrow <=512-row experts (MiniCPM5/mneme-1, Flint v1.1) win with noomp + -nr even with Q6_K protected dense
        bool preferNoomp = info.Arch is "flint" or "minicpm5_moe" || (info.IsNarrowExperts && (info.DenseBytes < 1300L * 1024 * 1024));
        bool useNr = preferNoomp;
        bool narrowThreadCap = preferNoomp && info.Arch != "flint";
        if (threadsOverride is not > 0 && tune is { Threads: > 0 }) threadsOverride = tune.Threads;
        int threads = threadsOverride is > 0
            ? Math.Clamp(threadsOverride.Value, 1, Math.Max(1, host.LogicalCores - 1))
            : (info.Arch == "nanbeige" && gpuPlan.Mode == "off"
                ? Math.Clamp(host.PhysicalCores >= 6 ? 5 : host.PhysicalCores, 2, 6) // Measured: -t 5 + DFlash2 n=5 = 12.4 t/s (+36% vs -t 4)
                // v9.6: unpacking 2- and 3-bit weights keeps four cores busy before the memory is: Qwen3.8-27B UD-Q3_K_XL with 20 of its 65
                // blocks in RAM 229 ms a step at -t 4, 166 at 8. In 4 bits four threads do (gemma-4-12B 141 ms, 149 at 8)
                : !info.IsMoe && info.BlockBits is > 0 and < LowBitWeights && (cpuDenseBlocks > 0 || !gpuPlan.ResidentLayers)
                    ? Math.Clamp(host.PhysicalCores, 2, 8)
                : HardwareProbe.ComputeRecommendedThreads(host.PhysicalCores, narrowThreadCap));

        string suffix = preferNoomp ? "noomp" : "clang";
        string srvBin = gpuPlan.Mode != "off" ? vulkanSrv : ResolveBinary(engineDir, $"llama-server-{suffix}.exe", preferNoomp);
        string cliBin = gpuPlan.Mode != "off" && File.Exists(ResolveVulkanCli(engineDir, preferNoomp))
            ? ResolveVulkanCli(engineDir, preferNoomp)
            : ResolveBinary(engineDir, $"llama-cli-{suffix}.exe", preferNoomp);

        var env = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["CUDA_VISIBLE_DEVICES"] = "",
            ["LLAMA_MOE_KQ256"] = "1", // v6.5: Bit-exact AVX2 multi-token Q4_K/Q3_K fusion (nt=2..8)
        };
        if (gpuPlan.Mode != "off" && gpuPlan.EstVramMib >= LargeVramPlanMib)
        {
            // v8.1: the root cause of the "WDDM spill". With Resizable BAR on, ggml-vulkan puts every weight buffer in
            // host-visible VRAM (DEVICE_LOCAL | HOST_VISIBLE); Windows treats those CPU-visible allocations as evictable and
            // moved 2.4 GB of mneme-1 Q3's 7.4 GB to shared memory (5.4 GB dedicated, 47 tok/s). Plain device-local VRAM:
            // 7.3 GB dedicated, 0.5 GB shared (the pinned host weights), 127-135 tok/s. Without ReBAR this changes nothing.
            // Small plans keep host-visible VRAM: it never spilled there and Qwen4 GENERATE (2.3 GB, experts on the CPU, a
            // GPU<->CPU hand-off every layer) ran 31.1 tok/s with it vs 26.8 without (mneme-1 GENERATE 39.3 vs 41.3).
            env["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"] = "1";
        }
        if (!preferNoomp)
        {
            env["KMP_BLOCKTIME"] = "1";
        }
        if (gpuPlan.Mode != "off")
        {
            env["GGML_VK_VISIBLE_DEVICES"] = gpuPlan.DeviceIndex.ToString(CultureInfo.InvariantCulture);
            // v9.4.1: no Stream-K matmuls (the engine uses them only with cooperative matrix 2, i.e. on NVIDIA). On an RTX 4070
            // SUPER with them the GPU's memory in use sometimes jumped by ~800 MiB during an ~8K-token prompt, with no
            // allocation of the engine's own: 10 of 49 runs (mneme-1, GLM-4.7-Flash, Qwen4 e6 Q3), 0 of 51 without; turning
            // off only the q4_K ones or only those wider than 256 columns still left jumps. Prompt and generation speed the
            // same on 10 models (engine 1.0.4). With MTP the rounding can change the text after a long prompt, and with it
            // how many drafts are accepted: the speed after one given prompt moved 8% either way, as on any other change.
            env[StreamKOffVar] = "1";
            if (EngineCapabilities.HasAsciiFlag(srvBin, ShaderCacheVar))
            {
                // v9.3.6 (engine 1.0.2): the engine keeps the Vulkan shaders it compiles on disk. GLM-4.7-Flash on an RTX 4070
                // SUPER compiled 58 pipelines in 1.6 s at every start, in 0.1 s from the cache: the model loaded in 10.3 s
                // instead of 12.8 s. The folder is made when the engine starts.
                env[ShaderCacheVar] = ShaderCacheDir;
            }
        }
        if (gpuPlan.Mode == "dense" && !gpuPlan.KvOnGpu)
        {
            // KV cache in RAM (-nkvo): linear-attention states (Qwen4) stay with their GPU layer instead of following the KV
            // cache to RAM, where every GPU layer handed off to the CPU and back for its state update (128K, 30 GPU layers:
            // 7.0 -> 8.0 tok/s, then 17.2 with the QSA indexer kept in RAM by the same engine patch)
            env["LLAMA_RS_OFFLOAD"] = "1";
            if (kvGpuSparseActive)
            {
                env[GpuSparseKvVar] = "1";
                if (info.Arch == "nanbeige")
                {
                    if (gpuPlan.MtpOff)
                    {
                        // 4 GB card: 128 slots fits all 22 layers + C4 v5.2 in ~2.58 GiB VRAM (51.2 tok/s @ 32K)
                        env["LLAMA_MNEMO_KV_GPU_SLOTS"] = "128";
                    }
                    else if (overload && gpuPlan.TotalMib >= 8000)
                    {
                        // OVERLOAD on >=8 GB GPU @ 128K+: double C4 GPU hot-page cache to 512 slots (~4.7 GiB VRAM)
                        env["LLAMA_MNEMO_KV_GPU_SLOTS"] = "512";
                    }
                    else if (gpuPlan.TotalMib < 7000 && ctxSize >= 65536)
                    {
                        // 6 GB card @ 128K: Compact-96 keeps full DFlash2 + C4 v5.2 in 3.71 GiB VRAM (81.6 tok/s!)
                        env["LLAMA_MNEMO_KV_GPU_SLOTS"] = "96";
                    }
                }
            }
            else if (gpuPlan.KvGpuLayers > 0)
            {
                env["LLAMA_KV_GPU_LAYERS"] = gpuPlan.KvGpuLayers.ToString(CultureInfo.InvariantCulture);
                env["LLAMA_MNEMO_KV_SPLIT"] = "1";
            }
        }
        if (info.Arch == "nanbeige" && resolvedDraft != null && ctxSize >= 16384)
        {
            // v7.2 DFlash2 bounded sliding+sink KV (sink=64, max=4096): saves ~632 MiB VRAM at 128K with 0 acceptance loss
            env["LLAMA_DFLASH_MAX_KV"] = "4096";
        }
        if (!string.IsNullOrWhiteSpace(secondaryModelsDir))
        {
            // Phase 0 Dual-NVMe Role-Split hook (DEEPSEEK_V41_FLASH_PLAN.md): pass primary;secondary dirs to split loader
            string primaryDir = !string.IsNullOrWhiteSpace(mnemoKvDir)
                ? mnemoKvDir.Trim()
                : (Path.GetDirectoryName(info.Path) ?? ".");
            env["LLAMA_SPLIT_PATH_MAP"] = $"{primaryDir};{secondaryModelsDir.Trim()}";
            // v8.1 dual-drive reads: when the second drive holds a byte-identical copy of the model files (same folder name,
            // same file names and sizes) and experts stream from SSD, the engine reads half of the expert slices from it
            string? mirror = poolMb > 0 ? FindMirrorDir(info, secondaryModelsDir.Trim()) : null;
            if (mirror != null)
            {
                env["LLAMA_MOE_SSD_MIRROR_DIR"] = mirror;
                env["LLAMA_MOE_SSD_MIRROR_FRAC"] = "0.50";
                // two drives: 12 slices in flight keeps 6 per drive, as with one drive. Qwen4 Q3, 16 GB plan, 10 turns each:
                // single drive 8.5 tok/s (slowest turn 5.6), mirror 9.4 (7.8), mirror + QD 12 9.6 (9.1)
                env["LLAMA_MOE_SSD_SLICE_QD"] = "12";
            }
        }
        if (EngineCapabilities.HasAsciiFlag(srvBin, "LLAMA_N_OUTPUTS_MAX"))
        {
            // a batch needs at most n_draft + 1 = 65 rows of logits (ngram-mod drafts <= 64), not n_batch: the worst-case reserve
            // then sizes the LM head and logits for 80 rows. Measured (ub 512): CPU compute buffer MiniCPM5 276 -> 137 MiB,
            // Qwen4 516 -> 111 MiB; in GPU Assist it also keeps them out of VRAM (Qwen4 ub 512: 1097 -> 367 MiB peak).
            env["LLAMA_N_OUTPUTS_MAX"] = "80";
        }
        int promptBatch = 0;
        if (gpuPlan.ExpertCache)
        {
            // v9.1.1: an engine that cuts the banks to the device memory it finds free after its compute buffers (less a
            // headroom, LLAMA_MEC_RESERVE_MIB) is asked for more than the plan: it takes what fits on this PC right now.
            // Qwen4 UD-Q4_K_XL + MTP, 16K: asked 7200, cut to 6473 MiB, 73.5 tok/s vs 66.7-68.3 with the planned 5600
            int mecAsk = gpuPlan.CacheMib;
            if (gpuPlan.CapMib > 0 && EngineCapabilities.HasAsciiFlag(srvBin, MecCapVar))
            {
                // v9.3.8 (engine 1.0.4): under a VRAM ceiling the engine gets the ceiling itself. It measures what it holds
                // before the banks (the free VRAM when the model started to load less the free VRAM then) and fits the banks
                // under the ceiling with a reserve for what comes after them. The plan's estimate of the rest ran 400-800 MiB
                // high, and the 448 MiB margin came on top: Qwen4 e6 Q3, 64K, slider 4608 MiB, banks 480 -> 1236 MiB;
                // Qwen4 UD-Q4_K_XL, 16K, 8192 MiB: 3232 -> 4212 MiB
                env[MecCapVar] = gpuPlan.CapMib.ToString(CultureInfo.InvariantCulture);
                env[MecCapReserveVar] = MecCapReserveMib.ToString(CultureInfo.InvariantCulture);
                // v9.4.2: every routed expert, as without a ceiling since v9.4.0; the engine stops at the ceiling. The plan's
                // banks + 1024 MiB held some models below it. RTX 4070 SUPER, 16K, 3 short turns, 2 interleaved rounds:
                // GLM-4.7-Flash UD-Q4_K_XL under 8192 MiB 39.6 -> 43.2 tok/s (after an 8K-token prompt 28.2 -> 30.2);
                // gpt-oss-20b under 6144 37.3 -> 38.4, under 8192 55.7 -> 57.6; Qwen3-30B-A3B under 8192 and Qwen4 were cut
                // at the ceiling already. With 8K-token prompts the engine peaked 422-521 MiB under the ceiling
                int routedMib = (int)Math.Ceiling(info.RoutedBytes / (1024.0 * 1024.0));
                mecAsk = Math.Max(mecAsk, routedMib);
            }
            else if (gpuPlan.CapMib > 0)
            {
                // v9.3.2: under a VRAM ceiling (the OVERLOAD slider, or what Windows gave the engine last time) the banks stay
                // inside it: the compute buffers grow ~450 MiB past the plan with the first long prompt. Qwen4 e6 Q3, 64K,
                // slider 4608 MiB: asked plan + 1 GiB, the engine held 5176 MiB loaded and 6046 MiB after a 5K prompt
                mecAsk = Math.Max(Math.Min(gpuPlan.CacheMib, 256), gpuPlan.CacheMib - MecCapMarginMib);
            }
            else if (EngineCapabilities.HasAsciiFlag(srvBin, MecGuardVar))
            {
                // v9.4.0: all routed experts; the engine takes what fits (the free VRAM after its compute buffers less 1100
                // MiB and the prompt copy). The plan's banks + 1024 MiB held some models well below that, RTX 4070 SUPER, 16K,
                // 3 short turns, median of 2 interleaved rounds: GLM-4.7-Flash UD-Q4_K_XL banks 6048 -> 7411 MiB, 54.0 -> 61.0
                // tok/s (after an 8K-token prompt 33.8 -> 37.2); gpt-oss-20b 7200 -> 7923, 93.6 -> 98.1 (after 8K 55.4 -> 68.6,
                // the prompt 1168 -> 2169 tok/s); Qwen3-30B-A3B UD-Q4_K_XL 6752 -> 7278, 78.4 -> 83.0. Qwen4, granite-4.0-h-small
                // and NemoChonk were cut at the free VRAM already. GPU peaks 10.4-11.2 GB of 12 with 8K-token prompts
                int routedMib = (int)Math.Ceiling(info.RoutedBytes / (1024.0 * 1024.0));
                mecAsk = Math.Max(mecAsk, routedMib);
            }
            env[MecVar] = mecAsk.ToString(CultureInfo.InvariantCulture);
            promptBatch = EngineCapabilities.HasAsciiFlag(srvBin, MecBorrowVar) ? GpuPlanner.MecPromptBatch(gpuPlan, info, ctxSize) : 0;
            // v9.5.2: the prompt forecast of the batch the engine really runs with
            if (promptBatch > 0) gpuPlan = gpuPlan with { EstPrefillTps = Math.Round(gpuPlan.EstPrefillTps
                * GpuPlanner.EstimateMecPrefillTps(info, promptBatch, 35.5, gpuPlan.CacheMib) / GpuPlanner.EstimateMecPrefillTps(info, gpuPlan.Ubatch, 35.5, gpuPlan.CacheMib), 0) };
            // the prompt's buffer in one allocation: the banks take its free part in one piece (ggml splits it at 1 GiB otherwise)
            if (promptBatch > 0) env[VkBlockVar] = MecVkBlockBytes.ToString(CultureInfo.InvariantCulture);
            if (gpuPlan.CapMib > 0)
            {
                if (env.ContainsKey(MecCapReserveVar))
                    env[MecCapReserveVar] = MecReserveMib(MecCapReserveMib, promptBatch, false).ToString(CultureInfo.InvariantCulture);
            }
            else if (EngineCapabilities.HasAsciiFlag(srvBin, MecBorrowVar))
            {
                env[MecGuardVar] = (MecReserveMib(MecGuardReserveMib, promptBatch, selfMtp) + (assistant ? GpuDrafterMib(info, resolvedDraft, ctxSize) : 0)).ToString(CultureInfo.InvariantCulture);
            }
            // the banks start from the model's learned profile (written next to the model by the engine every 64 x 8 tokens),
            // else from the bundled SSD profile of the same experts; the dynamic cache then follows the chat on its own
            string? modelDir = Path.GetDirectoryName(info.Path);
            string stem = Path.GetFileNameWithoutExtension(info.Path);
            string? learned = !string.IsNullOrWhiteSpace(modelDir) ? Path.Combine(modelDir, stem + ".mec.prof") : null;
            string? ssdLearned = !string.IsNullOrWhiteSpace(modelDir) ? Path.Combine(modelDir, stem + ".prof") : null;
            string? start = learned != null && File.Exists(learned) ? learned
                : ssdLearned != null && File.Exists(ssdLearned) ? ssdLearned
                : BundledProfile(engineDir, info, stem, mec: true);
            if (start != null) env["LLAMA_MEC_PROF"] = start;
            if (learned != null && isInstalled) env["LLAMA_MEC_PROF_OUT"] = learned;
            // v9.3.6 (engine 1.0.2): a prompt of 9-127 tokens runs in ubatches of 8 that read the banks, instead of reading every
            // expert it selects in system memory. 8 short chat turns: prompt Qwen4 UD-Q4_K_XL + MTP 43.7 -> 75.3 tok/s,
            // gpt-oss-20b 58.6 -> 138, GLM-4.7-Flash 34.9 -> 70.6 (the engine's warmup builds every batch width); generation
            // 65.3 -> 66.1, 87.3 -> 85.6, 49.8 -> 49.7
            if (EngineCapabilities.HasAsciiFlag(srvBin, MecSplitVar))
                env[MecSplitVar] = MecSplitTokens.ToString(CultureInfo.InvariantCulture);
        }

        // v6.5: Hot-expert .prof pre-pinning + automatic per-model learning on SSD streaming mode
        if (poolMb > 0 && isInstalled && !string.IsNullOrWhiteSpace(info.Path))
        {
            string? modelDir = Path.GetDirectoryName(info.Path);
            string stem = Path.GetFileNameWithoutExtension(info.Path);
            string? localProf = !string.IsNullOrWhiteSpace(modelDir) ? Path.Combine(modelDir, stem + ".prof") : null;
            string? bundledProf = BundledProfile(engineDir, info, stem);
            if (localProf != null && File.Exists(localProf))
            {
                env["LLAMA_MOE_SSD_PROFILE"] = localProf;
            }
            else
            {
                if (bundledProf != null) env["LLAMA_MOE_SSD_PROFILE"] = bundledProf;
                if (localProf != null) env["LLAMA_MOE_SSD_DUMP_PROFILE"] = localProf;
            }
        }

        string prefetchMode = "auto";
        if (selfMtp && !qwenMtp)
        {
            env["LLAMA_MTP_OP_OFFLOAD"] = "0";
        }
        if (qwenMtp)
        {
            prefetchMode = "off";
            if (selfMtp)
            {
                // the built-in MTP context keeps its ops where their weights are: with op offload its own scheduler reserved
                // another set of expert staging and compute buffers in VRAM (286 MiB at ub 64, ~0.5 GB at ub 512)
                env["LLAMA_MTP_OP_OFFLOAD"] = "0";
            }
        }
        else if (info.Arch == "lfm2moe" && resolvedDraft != null)
        {
            prefetchMode = "on";
            env["LLAMA_MOE_SSD_PF_1L"] = "1";
            env["LLAMA_MOE_SSD_PF_K"] = "4";
            env["LLAMA_MOE_SSD_PF_MAX"] = "2";
            env["LLAMA_MOE_SSD_BG_QD"] = "6";
        }
        else if (info.Arch == "deepseek41")
        {
            // hc_mult=4 residual rotation makes Naive1L inaccurate: keep prefetch off for zero read amplification
            prefetchMode = "off";
        }
        else if (info.Arch == "flint")
        {
            // v6.3: AMAX_SKIP (+7.8% decode / +9.7% prefill, KLD=0.0000) + Naive1L (+11.4% SSD, bit-exact)
            env["LLAMA_MOE_AMAX_SKIP"] = "1";
            prefetchMode = "on";
            env["LLAMA_MOE_SSD_PF_1L"] = "1";
            env["LLAMA_MOE_SSD_PF_K"] = "4";
            env["LLAMA_MOE_SSD_PF_MAX"] = "2";
        }

        int kActive = info.KTrain;
        int k2Norm = 0;
        // GPU Assist max keeps routed experts in VRAM: their GPU kernels need exact routing (no tail-skip ids), and exact routing
        // measured faster there anyway (MiniCPM5 tg 47.5 exact vs 38.9 tail-skip, Qwen4 25.0 vs 19.9, 4070 SUPER)
        if ((mode == "balanced" || mode == "turbo") && balancedSupported && info.IsMoe && gpuPlan.Mode is not ("hybrid" or "mec"))
        {
            kActive = Math.Max(4, (int)Math.Round(info.KTrain * 0.75));
            k2Norm = info.KTrain;
            env["LLAMA_MOE_NORM_K2"] = k2Norm.ToString();

            if (mode == "balanced")
            {
                if (info.Arch == "qwen4exp")
                {
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.88";
                    env["LLAMA_MOE_TAIL_MIN_K"] = "4";
                }
                else if (info.Arch == "flint")
                {
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.88";
                    env["LLAMA_MOE_TAIL_MIN_K"] = "4";
                }
                else if (info.KTrain >= 12)
                {
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.85";
                    env["LLAMA_MOE_TAIL_MIN_K"] = "8";
                }
                else
                {
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.88";
                    env["LLAMA_MOE_TAIL_MIN_K"] = Math.Max(4, info.KTrain / 2).ToString();
                }
            }
            else // "turbo" — Cache-Aware Cold Tail-Skip on the EXACT SAME Q4 model!
            {
                if (info.Arch == "qwen4exp")
                {
                    if (poolMb > 0)
                    {
                        // v6.3 Verified SSD Turbo-3%: 10.0 tok/s on Q4 inside 7.84 GiB RAM (8.92 tok/s @ 32K), ΔPPL +2.85%
                        env["LLAMA_MOE_TAIL_TOPP"] = "0.84";
                        env["LLAMA_MOE_TAIL_MIN_K"] = "4";
                        env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.68";
                        env["LLAMA_MOE_TAIL_COLD_MIN_K"] = "4";
                    }
                    else
                    {
                        // Full-RAM keeps gentler hot-set pruning to preserve high MTP draft acceptance
                        env["LLAMA_MOE_TAIL_TOPP"] = "0.90";
                        env["LLAMA_MOE_TAIL_MIN_K"] = "5";
                        env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.72";
                        env["LLAMA_MOE_TAIL_COLD_MIN_K"] = "4";
                    }
                }
                else if (info.Arch == "flint")
                {
                    // v6.3 Flint v1.1 Turbo Q4: 9.4 tok/s @ 8.5 GiB SSD, 8.8 tok/s @ 32K (100% RULER)
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.84";
                    env["LLAMA_MOE_TAIL_MIN_K"] = "4";
                    env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.68";
                    env["LLAMA_MOE_TAIL_COLD_MIN_K"] = "3";
                }
                else if (info.KTrain >= 12)
                {
                    bool isQ3Ssd = poolMb > 0 && !string.IsNullOrWhiteSpace(info.Path)
                        && Path.GetFileName(info.Path).Contains("q3", StringComparison.OrdinalIgnoreCase);
                    if (isQ3Ssd)
                    {
                        // Q3_K + tight SSD streaming guard: keep >=10/16 experts and gentler cold threshold (0.82)
                        // so Q3 quantization noise and cold expert pruning never stack into logit collapse.
                        env["LLAMA_MOE_TAIL_TOPP"] = "0.88";
                        env["LLAMA_MOE_TAIL_MIN_K"] = "10";
                        env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.82";
                        env["LLAMA_MOE_TAIL_COLD_MIN_K"] = "10";
                    }
                    else
                    {
                        // Safety invariant: keep cold_min_k >= 8 on MiniCPM5 (k_train=16) to preserve clean KLD
                        env["LLAMA_MOE_TAIL_TOPP"] = "0.85";
                        env["LLAMA_MOE_TAIL_MIN_K"] = "8";
                        env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.78";
                        env["LLAMA_MOE_TAIL_COLD_MIN_K"] = "8";
                    }
                }
                else
                {
                    int minK = Math.Max(4, info.KTrain / 2);
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.88";
                    env["LLAMA_MOE_TAIL_MIN_K"] = minK.ToString();
                    env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.75";
                    env["LLAMA_MOE_TAIL_COLD_MIN_K"] = minK.ToString();
                }
            }
        }
        else if ((mode == "balanced" || mode == "turbo") && info.Arch == "nanbeige" && resolvedDraft != null)
        {
            // v7.2 Speculative Cascades (ICLR 2025): controlled deferral for Balanced / Turbo on Nanbeige4.3-3B + DFlash2.
            // Lossless leaves LLAMA_SPEC_CASCADE_GAP unset (0.0 = 100% bit-exact, 8/8 unit-test pass).
            if (mode == "balanced")
            {
                env["LLAMA_SPEC_CASCADE_GAP"] = "0.35";
                env["LLAMA_SPEC_CASCADE_PMIN"] = "0.20";
            }
            else // "turbo"
            {
                env["LLAMA_SPEC_CASCADE_GAP"] = "0.90";
                env["LLAMA_SPEC_CASCADE_PMIN"] = "0.10";
            }
        }

        if (mnemoKvActive)
        {
            // mnemo-kv v4.1: Per-Head Min-Cosine Guard + Per-Head Anchor Protection + Focused-Head Twilight Coverage Auto-Expansion
            // + Cache-Aware LRU Headroom (Step 24: -34%..-52% deep KLD, +16..+29pp multi-sample RULER, McNemar p=0.0005..0.0034)
            env["LLAMA_MNEMO_KV"] = "1";
            // KV ablation vs F32 gold (16K depth): K8V8 dense KLD 0.033 ~= F16 floor 0.028 at the same speed as K8V4 (13.5 tok/s),
            // while V4 doubles the error (K8V4 0.055, +Hadamard 0.050). Lossless -> K8V8; Balanced/Turbo (and QAT-KV Nanbeige) -> K8V4.
            env["LLAMA_MNEMO_KV_QUANT"] = (mode == "lossless" && info.Arch != "nanbeige") ? "q8_0" : "k8v4";
            env["LLAMA_MNEMO_KV_ALPHA"] = "0.25";
            env["LLAMA_MNEMO_KV_RAM_FRAC"] = kvRamFracRun.ToString("F2", CultureInfo.InvariantCulture);
            // v6.9.1 (mnemo-kv 5.1): a decode step's page scoring and attention run on mnemo-kv's own pool, one thread per
            // physical core, while the graph keeps its few threads for the experts (MiniCPM5 32K, attention 15.5 -> 7.4 ms)
            env[DecodeThreadsVar] = Math.Clamp(host.PhysicalCores, 2, 16).ToString(CultureInfo.InvariantCulture);
            // v6.8.2: flat page scan at every context. The two-level (8-page superblock) index, active from 1024 pages
            // (>= 32K), dropped pages that mattered: MiniCPM5 at 128K, KLD vs dense 0.378 -> 0.119 with the flat scan,
            // perplexity gap +45% -> +8%, same CPU attention time (step29 recheck, 495 teacher-forced tokens).
            env["LLAMA_MNEMO_KV_HIER"] = "0";
            if (info.Arch != "qwen4exp")
            {
                // v6.5: Orthogonal Walsh-Hadamard KV rotation (-7.5% overall / -11.7% natural 16K K8V4 KLD, ~0 ms overhead)
                env["LLAMA_MNEMO_KV_HADAMARD"] = "1";
            }

            bool pureRamLosslessDense = mode == "lossless" && effectiveKvRamFrac >= 0.999 && ctxSize <= 32768 && info.Arch != "qwen4exp" && info.Arch != "nanbeige";
            if (info.Arch == "nanbeige")
            {
                // Nanbeige4.3-3B (44 logical layers, 48Q/8KV, QAT-trained quantized KV): C4 v5.2 GPU sparse / CPU K8V4
                // with 8-token DFlash2 verify. Lower reuse_cos in Balanced/Turbo matches DFlash2's 4-8 token jumps!
                env["LLAMA_MNEMO_KV_BUDGET"] = "0.125";
                env["LLAMA_MNEMO_KV_DENSE_THRESH"] = "2048";
                env["LLAMA_MNEMO_KV_MIN_BUDGET"] = "0.04";
                env["LLAMA_MNEMO_KV_COV_TARGET"] = "0.90";
                if (mode == "turbo")
                {
                    env["LLAMA_MNEMO_KV_STEP_REUSE"] = "6";
                    env["LLAMA_MNEMO_KV_REUSE_COS"] = "0.55";
                    env["LLAMA_MNEMO_KV_REUSE_MIN_COS"] = "0.40";
                    env["LLAMA_MNEMO_KV_MAX_PAGES"] = "48";
                    env["LLAMA_MNEMO_KV_MIN_PAGES"] = "24";
                    env["LLAMA_MNEMO_KV_ADAPTIVE_TOPP"] = "0.75";
                    env["LLAMA_MNEMO_KV_EXPAND_MAX"] = "72";
                }
                else if (mode == "balanced")
                {
                    env["LLAMA_MNEMO_KV_STEP_REUSE"] = "4";
                    env["LLAMA_MNEMO_KV_REUSE_COS"] = "0.70";
                    env["LLAMA_MNEMO_KV_REUSE_MIN_COS"] = "0.55";
                    env["LLAMA_MNEMO_KV_MAX_PAGES"] = "56";
                    env["LLAMA_MNEMO_KV_MIN_PAGES"] = "24";
                    env["LLAMA_MNEMO_KV_ADAPTIVE_TOPP"] = "0.80";
                    env["LLAMA_MNEMO_KV_EXPAND_MAX"] = "96";
                }
                else // lossless
                {
                    env["LLAMA_MNEMO_KV_STEP_REUSE"] = "4";
                    env["LLAMA_MNEMO_KV_REUSE_COS"] = "0.85";
                    env["LLAMA_MNEMO_KV_REUSE_MIN_COS"] = "0.65";
                    env["LLAMA_MNEMO_KV_MAX_PAGES"] = "64";
                    env["LLAMA_MNEMO_KV_MIN_PAGES"] = "24";
                    env["LLAMA_MNEMO_KV_ADAPTIVE_TOPP"] = "0.85";
                    env["LLAMA_MNEMO_KV_EXPAND_MAX"] = "112";
                }
            }
            else if (pureRamLosslessDense)
            {
                // Zero-sparsity Pure-RAM K8V4 at <=32K: 8.40 tok/s @ 16K / 5.84 tok/s @ 32K (2.52x Stock FP16), KLD=0.047-0.055!
                env["LLAMA_MNEMO_KV_BUDGET"] = "1.00";
                env["LLAMA_MNEMO_KV_DENSE_THRESH"] = "32768";
                env["LLAMA_MNEMO_KV_STEP_REUSE"] = "1";
                env["LLAMA_MNEMO_KV_REUSE_COS"] = "0.0";
                env["LLAMA_MNEMO_KV_REUSE_MIN_COS"] = "0.0";
                env["LLAMA_MNEMO_KV_MAX_PAGES"] = "0";
                env["LLAMA_MNEMO_KV_MIN_PAGES"] = "0";
                env["LLAMA_MNEMO_KV_COV_TARGET"] = "0.0";
                env["LLAMA_MNEMO_KV_EXPAND_MAX"] = "0";
            }
            else if (mode == "turbo")
            {
                // v4.1 Turbo: 11.78 tok/s @ 32K / 11.75 tok/s @ 128K (4.30x Stock FP16), +18.8pp 32K / +16.2pp 128K RULER vs v4.0
                env["LLAMA_MNEMO_KV_BUDGET"] = ctxSize < MnemoKvAutoThreshold ? "0.25" : "0.125";
                env["LLAMA_MNEMO_KV_DENSE_THRESH"] = "2048";
                env["LLAMA_MNEMO_KV_STEP_REUSE"] = "6";
                env["LLAMA_MNEMO_KV_REUSE_COS"] = "0.85";
                env["LLAMA_MNEMO_KV_REUSE_MIN_COS"] = "0.65";
                env["LLAMA_MNEMO_KV_MAX_PAGES"] = "64";
                env["LLAMA_MNEMO_KV_MIN_PAGES"] = "12";
                env["LLAMA_MNEMO_KV_ADAPTIVE_TOPP"] = "0.75";
                env["LLAMA_MNEMO_KV_MIN_BUDGET"] = "0.04";
                env["LLAMA_MNEMO_KV_COV_TARGET"] = "0.86";
                env["LLAMA_MNEMO_KV_EXPAND_MAX"] = "112";
            }
            else if (mode == "balanced")
            {
                // v4.1 Balanced: 10.75 tok/s @ 32K / 10.13 tok/s @ 128K (3.92x Stock FP16), 3x 128K MK-NIAH exact pairs vs v4.0
                env["LLAMA_MNEMO_KV_BUDGET"] = ctxSize < MnemoKvAutoThreshold ? "0.25" : "0.125";
                env["LLAMA_MNEMO_KV_DENSE_THRESH"] = "2048";
                env["LLAMA_MNEMO_KV_STEP_REUSE"] = "4";
                env["LLAMA_MNEMO_KV_REUSE_COS"] = "0.85";
                env["LLAMA_MNEMO_KV_REUSE_MIN_COS"] = "0.70";
                env["LLAMA_MNEMO_KV_MAX_PAGES"] = "96";
                env["LLAMA_MNEMO_KV_MIN_PAGES"] = "16";
                env["LLAMA_MNEMO_KV_ADAPTIVE_TOPP"] = "0.85";
                env["LLAMA_MNEMO_KV_MIN_BUDGET"] = "0.05";
                env["LLAMA_MNEMO_KV_COV_TARGET"] = "0.90";
                env["LLAMA_MNEMO_KV_EXPAND_MAX"] = "144";
                // v9.2 (mnemo-kv 6.0 mode D): past 32K the page caps grow with the context (3/32 of its pages, expansion
                // 1.5x, floor 1/6): at 128K 384 / 576 / 64 pages instead of 96 / 144 / 16. mneme-1 Q4_K at 128K, KLD vs
                // dense attention 0.147 -> 0.077, perplexity gap +9.6% -> +0.7%, decode step 122 -> 134 ms (step39)
                AddPageFrac(env, ctxSize, 96);
            }
            else
            {
                // v4.1 Agent-Safe (LOSSLESS on NVMe or >=64K): -52% KLD vs v4.0, 93.0% Top-1, 84.1% 32K RULER (p=0.0005), 7.8-11.7 tok/s
                env["LLAMA_MNEMO_KV_BUDGET"] = "0.25";
                env["LLAMA_MNEMO_KV_DENSE_THRESH"] = "2048";
                env["LLAMA_MNEMO_KV_STEP_REUSE"] = "1";
                env["LLAMA_MNEMO_KV_REUSE_COS"] = "0.0";
                env["LLAMA_MNEMO_KV_REUSE_MIN_COS"] = "0.0";
                env["LLAMA_MNEMO_KV_MAX_PAGES"] = "128";
                env["LLAMA_MNEMO_KV_MIN_PAGES"] = "24";
                env["LLAMA_MNEMO_KV_ADAPTIVE_TOPP"] = "0.0";
                env["LLAMA_MNEMO_KV_COV_TARGET"] = "0.92";
                env["LLAMA_MNEMO_KV_EXPAND_MAX"] = "192";
                AddPageFrac(env, ctxSize, 128); // v9.2 mode D: from 43K up the caps grow with the context (above)
            }

            if (kvRamFracRun < 0.999)
            {
                env["LLAMA_MNEMO_KV_MAX_RAM_PAGES"] = "256";
                if (!string.IsNullOrWhiteSpace(mnemoKvDir))
                {
                    env["LLAMA_MNEMO_KV_DIR"] = mnemoKvDir;
                }
            }
        }

        // Calibrated DDR4-3200 / DDR5-5600+ bandwidth + NVMe wait predictor (anchored to live Zen 3 v6.3 measurements)
        double hostBwGbs = HostBandwidthGbs(host, MeasuredRig);
        double turboBwGbs = host.DdrGeneration.Contains("DDR5", StringComparison.OrdinalIgnoreCase)
            ? Math.Max(hostBwGbs * 1.18, 66.0)
            : 56.0;

        double archEff = info.Arch switch
        {
            "minicpm5_moe" => 1.03, // Narrow 512-row -nr noomp achieves ~22.2 / 25.7 tok/s @ DDR4-3200
            "lfm2moe" => resolvedDraft != null ? 0.92 : 0.74, // Auto-E5 C2 + DSpark-Q4: 18.2 Full-RAM / 11.5 SSD
            "flint" => 0.95, // AMAX_SKIP + Naive1L -nr noomp -t 4: 12.8-13.4 Full-RAM / 8.6-9.4 SSD
            "qwen4exp" => 0.90 * (qwenMtp ? QwenMtpCpuGain : 1.0),
            _ => resolvedDraft != null ? 1.12 : 1.0,
        };

        // Effective average experts evaluated per token under Dynamic Tail-Skip (BALANCED) and Cache-Aware Cold Tail-Skip (TURBO)
        double kBalEff = balancedSupported
            ? (info.Arch == "qwen4exp" ? info.KTrain * 0.80
                : info.Arch == "flint" ? info.KTrain * 0.80
                : (info.KTrain >= 12 ? info.KTrain * 0.74 : info.KTrain * 0.78))
            : info.KTrain;
        double kTurboEff = balancedSupported
            ? (info.Arch == "qwen4exp" ? info.KTrain * 0.66
                : info.Arch == "flint" ? info.KTrain * 0.72
                : (info.KTrain >= 12 ? info.KTrain * 0.64 : info.KTrain * 0.68))
            : info.KTrain;
        double turboExtraEff = balancedSupported && info.Arch == "qwen4exp" ? 1.04 : 1.0;

        double kvMsLossless = EstimateKvOverheadMs(info, ctxSize, mnemoKvActive, kvRamFracRun, adaptiveScale: 1.0, hostBwGbs);
        double kvMsBalanced = EstimateKvOverheadMs(info, ctxSize, mnemoKvActive, kvRamFracRun, adaptiveScale: 0.88, hostBwGbs);
        double kvMsTurbo = EstimateKvOverheadMs(info, ctxSize, mnemoKvActive, kvRamFracRun, adaptiveScale: 0.78, hostBwGbs);

        var predLossless = PredictSpeed(
            info, poolMb, cachePct, info.KTrain, hostBwGbs, turboBwGbs, archEff, coldWaitScale: 1.0, kvOverheadMs: kvMsLossless);

        var predBalanced = balancedSupported
            ? PredictSpeed(info, poolMb, cachePct, kBalEff, hostBwGbs, turboBwGbs, archEff, coldWaitScale: 0.88, kvOverheadMs: kvMsBalanced)
            : predLossless;

        var predTurbo = balancedSupported
            ? PredictSpeed(info, poolMb, cachePct, kTurboEff, hostBwGbs, turboBwGbs, archEff * turboExtraEff, coldWaitScale: 0.50, kvOverheadMs: kvMsTurbo)
            : predLossless;

        if (info.Arch == "nanbeige")
        {
            // Calibrated to live RTX 4070 SUPER / Ryzen 7 5800XT DDR4-3200 measurements (Step 37, v7.2.0):
            //   GPU 4K VRAM KV (+DFlash2 + ngram-mod): 140.8 Lossless / 146.0 Balanced / 156.5 Turbo (up to 202.9 code-edit)
            //   GPU 32K C4 v5.2 (+CMR 4096): 68.0-71.3 Lossless / 79.0-84.3 Balanced / 88.8-98.0 Turbo
            //   GPU 128K C4 v5.2 (+CMR 4096): 63.0-65.9 Lossless / 71.0-73.8 Balanced / 81.5-85.0 Turbo
            //   4 GB GPU (no DFlash2, C4 v5.2 slots=128): 52.9 (4K) / 46.0-51.2 @ 32K (vs 31.3 NVMe fallback)
            //   Pure CPU -t 5 -lm dio (kq256 Q6_K + DFlash2 n=5 + Cascades): 20.6 Lossless / 21.1 Balanced / 22.6 Turbo @ 4K
            if (gpuPlan.ResidentLayers)
            {
                double tf = GpuPlanner.EstimateTflops(gpuPlan.DeviceName, gpuPlan.TotalMib);
                double gpuScale = Math.Clamp(tf / 35.5, 0.35, 1.8);
                // v8.1.2: x0.78 on the DFlash2 anchors (140.8/146.0/156.5 were code-edit chats with long accepted drafts; prose and
                // fresh code land lower: v8.1.1 bench, 2K prompts, 160 tokens, 112-116 tok/s Balanced at 4K)
                const double Df2Typical = 0.78;
                // the C4 sparse-KV plans (KV in RAM, 16K+) run slower already at short depth: 128K Turbo, 2-8K turns, 95.1 (GENERATE)
                // and 100.7 (OVERLOAD) tok/s against 156.5 on the 4K plan's anchor
                const double Df2SparseShort = 0.63;
                bool hasDf2 = resolvedDraft != null && !gpuPlan.MtpOff;
                static (double Base, double Net, double Pen, double Turbo) MakeGpuPred(double b, double n)
                {
                    double br = Math.Round(b, 1);
                    double nr = Math.Round(Math.Min(br, n), 1);
                    return (br, nr, Math.Max(0.0, Math.Round(br - nr, 1)), nr);
                }

                if (!hasDf2)
                {
                    double sBase = Math.Clamp(gpuScale, 0.45, 1.3);
                    double sNet = Math.Clamp(gpuScale, 0.45, 1.25);
                    double b = 52.9 * sBase;
                    if (ctxSize <= 8192)
                    {
                        predLossless = predBalanced = predTurbo = MakeGpuPred(b, b);
                    }
                    else if (kvGpuSparseActive)
                    {
                        double longDrop = ctxSize >= 65536 ? 0.90 : 1.0;
                        predLossless = MakeGpuPred(b, 46.0 * longDrop * sNet);
                        predBalanced = MakeGpuPred(b, 48.8 * longDrop * sNet);
                        predTurbo = MakeGpuPred(b, 51.2 * longDrop * sNet);
                    }
                    else
                    {
                        double nvme = 31.3 * sNet;
                        predLossless = predBalanced = predTurbo = MakeGpuPred(b, nvme);
                    }
                }
                else if (gpuPlan.KvOnGpu)
                {
                    double dropCtx = ctxSize <= 4096 ? 1.0
                        : (ctxSize <= 8192 ? 0.85
                        : (ctxSize <= 16384 ? 0.78
                        : (ctxSize <= 32768 ? 0.68
                        : (ctxSize <= 65536 ? 0.58 : 0.48))));
                    // v8.1.2: the long-context plans (OVERLOAD, full q8_0 KV in VRAM) run x0.88 of the 4K plan already at short
                    // depth: 32K Turbo measured 105.5 tok/s at 2-8K and 73.5 at 24K (the C4 sparse plan: 104.0 / 86.5, but its
                    // prompts ran at 136-237 tok/s against 2186-4419)
                    double longPlan = ctxSize > 4096 ? 0.88 : 1.0;
                    double s = gpuScale * Df2Typical * longPlan;
                    predLossless = MakeGpuPred(140.8 * s, 140.8 * dropCtx * s);
                    predBalanced = MakeGpuPred(146.0 * s, 146.0 * dropCtx * s);
                    predTurbo = MakeGpuPred(156.5 * s, 156.5 * dropCtx * s);
                }
                else if (kvGpuSparseActive)
                {
                    double sBase = Math.Clamp(gpuScale, 0.55, 1.45);
                    double sNet = Math.Clamp(gpuScale, 0.60, 1.35);
                    double ovBoost = (overload && gpuPlan.TotalMib >= 8000) ? 1.08 : 1.0;
                    bool is128k = ctxSize >= 65536;
                    bool is16k = ctxSize <= 16384;
                    double nL = (is128k ? 63.0 : (is16k ? 74.0 : 68.5)) * sNet * ovBoost;
                    double nB = (is128k ? 71.5 : (is16k ? 84.0 : 79.5)) * sNet * ovBoost;
                    double nT = (is128k ? 81.5 : (is16k ? 93.0 : 88.8)) * sNet * ovBoost;
                    predLossless = MakeGpuPred(140.8 * sBase * Df2SparseShort, nL);
                    predBalanced = MakeGpuPred(146.0 * sBase * Df2SparseShort, nB);
                    predTurbo = MakeGpuPred(156.5 * sBase * Df2SparseShort, nT);
                }
                else
                {
                    // Tight-RAM NVMe mnemo-kv fallback (20/80): GPU weights + CPU sparse KV over NVMe
                    double sBase = Math.Clamp(gpuScale, 0.65, 1.25);
                    double sNet = Math.Clamp(gpuScale, 0.70, 1.20);
                    double depthL = ctxSize <= 16384 ? 36.3 : 21.0;
                    predLossless = MakeGpuPred(77.9 * sBase, depthL * sNet);
                    predBalanced = MakeGpuPred(81.0 * sBase, depthL * 1.05 * sNet);
                    predTurbo = MakeGpuPred(86.0 * sBase, depthL * 1.12 * sNet);
                }
                var activeGpu = mode == "turbo" ? predTurbo : (mode == "balanced" ? predBalanced : predLossless);
                gpuPlan = gpuPlan with { DecodeTpsGpu = activeGpu.NetHostTps };
            }
            else
            {
                // Pure CPU (0 VRAM, -t 5 -lm dio, kq256 Q6_K + DFlash2 n=5 + Cascades)
                double cpuScale = hostBwGbs / 30.5;
                double ddr5Scale = turboBwGbs / Math.Max(1.0, hostBwGbs);
                // v8.1.2: x0.7 on the DFlash2 anchors (code-edit chats); 2K-prompt bench: 14.8 tok/s Balanced at 4K, 14.1 Turbo at
                // 2-8K depth on the 128K plan (x0.8 forecast 18.1)
                double baseL = (resolvedDraft != null ? 20.6 * 0.7 : 11.2) * cpuScale;
                double baseB = (resolvedDraft != null ? 21.1 * 0.7 : 11.2) * cpuScale;
                double baseT = (resolvedDraft != null ? 22.6 * 0.7 : 11.2) * cpuScale;
                double depthFactor = ctxSize <= 4096 ? 1.0 : (ctxSize <= 8192 ? 0.96 : (ctxSize <= 32768 ? 0.90 : 0.78));
                (double Base, double Net, double Pen, double Turbo) MakeCpuPred(double b)
                {
                    double br = Math.Round(b, 1);
                    double nr = Math.Round(b * depthFactor, 1);
                    double tr = Math.Round(nr * ddr5Scale, 1);
                    return (br, nr, Math.Max(0.0, Math.Round(br - nr, 1)), tr);
                }
                predLossless = MakeCpuPred(baseL);
                predBalanced = MakeCpuPred(baseB);
                predTurbo = MakeCpuPred(baseT);
            }
        }
        else if (!info.IsMoe && (gpuPlan.ResidentLayers || !mnemoKvActive))
        {
            // v9.6: a model without experts, on the card whole or in part, or on the CPU with llama.cpp's own attention
            double tf = gpuPlan.ResidentLayers ? GpuPlanner.EstimateTflops(gpuPlan.DeviceName, gpuPlan.TotalMib) : 1.0;
            int blocks = !gpuPlan.ResidentLayers ? 0 : gpuPlan.PartialDense ? gpuPlan.DenseLayers : info.NLayer;
            double draftGain = selfMtp ? SelfMtpGain(info.Arch) : assistant ? (gpuPlan.PartialDense ? AssistantPartGain : AssistantGain) : resolvedDraft != null ? (gpuPlan.PartialDense ? (info.BlockBits is > 0 and < LowBitWeights ? 1.0 : DrafterPartGain) : DrafterGain) : 1.0;
            double b = Math.Round(draftGain * 1000.0 / GpuPlanner.EstimateModelDecodeMs(info, blocks, tf, hostBwGbs, Math.Min(ctxSize, 2048)), 1);
            double n = Math.Round(draftGain * 1000.0 / GpuPlanner.EstimateModelDecodeMs(info, blocks, tf, hostBwGbs, ctxSize), 1);
            double t = Math.Round(draftGain * 1000.0 / GpuPlanner.EstimateModelDecodeMs(info, blocks, tf, Math.Max(turboBwGbs, hostBwGbs), ctxSize), 1);
            predLossless = predBalanced = predTurbo = (b, n, Math.Round(Math.Max(0.0, b - n), 1), t);
            if (gpuPlan.ResidentLayers) gpuPlan = gpuPlan with { DecodeTpsGpu = n };
        }
        else if (gpuPlan.ResidentLayers)
        {
            // GPU Assist dense mode: attention + KV on the GPU, so decode no longer slows down with context (RTX 4070 SUPER: MiniCPM5
            // 23.1 tok/s at 0, 28.3 at 8K, 26.1 at 16K, 26.2 at 32K)
            double tf = GpuPlanner.EstimateTflops(gpuPlan.DeviceName, gpuPlan.TotalMib);
            // MTP: the CPU predictions carry the CPU path's gain; GPU Assist gets its own (the built-in MTP step runs on the GPU)
            double mtpRescale = qwenMtp ? (selfMtp ? QwenMtpGpuGainSelf(ctxSize) : QwenMtpGpuGainDraft) / QwenMtpCpuGain : 1.0;
            double archEffGpu = archEff * mtpRescale;
            string kvT = gpuPlan.KvType;
            double dL = PredictDenseGpuTps(info, poolMb, cachePct, info.KTrain, hostBwGbs, archEffGpu, 1.0, tf, ctxSize, kvT);
            double dB = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kBalEff, hostBwGbs, archEffGpu, 0.88, tf, ctxSize, kvT) : dL;
            double dT = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kTurboEff, hostBwGbs, archEffGpu * turboExtraEff, 0.50, tf, ctxSize, kvT) : dL;
            if (gpuPlan.ExpertCache)
            {
                // v9.0 expert cache (GpuPlanner.EstimateMecDecodeMs) in a new chat (v9.5.2: 512 tokens, 8K before) and with the
                // context full; the built-in MTP draft (n=2) adds MecMtpGain
                double mtpG = assistant ? AssistantMecGain : !selfMtp ? 1.0 : qwenMtp ? MecMtpGain : SelfMtpGain(info.Arch);
                int mecCpu = Math.Max(0, MecCpuLayers(info, host));
                double msShort = GpuPlanner.EstimateMecDecodeMs(info, gpuPlan.CacheMib, tf, Math.Min(ctxSize, 512), kvT, mecCpu, hostBwGbs);
                double msFull = GpuPlanner.EstimateMecDecodeMs(info, gpuPlan.CacheMib, tf, ctxSize, kvT, mecCpu, hostBwGbs);
                double mb = Math.Round(1000.0 / msShort * mtpG, 1);
                double mn = Math.Round(Math.Min(mb, 1000.0 / msFull * mtpG), 1);
                predLossless = predBalanced = predTurbo = (mb, mn, Math.Round(Math.Max(0.0, mb - mn), 1), mn);
                gpuPlan = gpuPlan with { DecodeTpsGpu = mn };
            }
            else if (gpuPlan.Mode == "hybrid")
            {
                // Unified physical decode model for GPU hybrid (all MoE architectures): scales CPU routed + handoff by (1 - f),
                // keeps GPU dense + KV scan + Vulkan kernel floor honest (no hyperbolic blowup and real 0 -> ctxK KV drop!).
                double f = gpuPlan.GpuExpertLayers / (double)Math.Max(1, gpuPlan.MoeLayers);
                double baseArchEff = qwenMtp ? archEff / QwenMtpCpuGain : archEff;
                // v8.1: with expert layers left on the CPU, verifying the MTP draft re-reads their experts: Qwen4 Q3 23/41 layers in
                // VRAM 47 tok/s without MTP, 48 with it. The gain only holds when every expert layer is in VRAM.
                double mtpGpuGain = f < 0.999 ? 1.0 : qwenMtp ? (selfMtp ? QwenMtpGpuGainSelf(ctxSize) : QwenMtpGpuGainDraft) : selfMtp ? SelfMtpGain(info.Arch) : assistant ? AssistantMecGain : 1.0;
                var hyb = PredictHybridGpuTps(info, hostBwGbs, baseArchEff, mtpGpuGain, f, tf, ctxSize, kvT);
                predLossless = predBalanced = predTurbo = (hyb.BaseTps, hyb.NetTps, hyb.KvPenaltyTps, hyb.NetTps);
                gpuPlan = gpuPlan with { DecodeTpsGpu = hyb.NetTps };
            }
            else
            {
                // short-context speed next to the filled-context one (the UI shows "base -> filled")
                double bL = dL, bB = dB, bT = dT;
                if (!gpuPlan.KvOnGpu)
                {
                    if (gpuPlan.KvGpuSparse)
                    {
                        // Native Vulkan GPU sparse attention (C4): single-split GPU dense + Quest + paged K8V4 decode.
                        // v8.1.2 (v8.1.1 engines, mneme-1 Q3 GENERATE at 128K): 28.8 tok/s at 2-8K, 25.2 at 120K over 40.2 at 4K
                        // with the KV in VRAM: ~9.8 ms of sparse attention at short depth, ~14.8 ms at 120K. MiniCPM5 Q4 GENERATE at
                        // 32K measured 34.1 (v6.8.8), so the cost grows with the context size from a smaller base.
                        double x = Math.Clamp(ctxSize / 131072.0, 0.0, 1.0);
                        double sparseShortMs = 4.0 + 5.8 * x;
                        double sparseFilledMs = sparseShortMs + 5.0 * x;
                        double baseL = PredictDenseGpuTps(info, poolMb, cachePct, info.KTrain, hostBwGbs, archEffGpu, 1.0, tf, 4096, "q8_0");
                        double baseB = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kBalEff, hostBwGbs, archEffGpu, 0.88, tf, 4096, "q8_0") : baseL;
                        double baseT = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kTurboEff, hostBwGbs, archEffGpu * turboExtraEff, 0.50, tf, 4096, "q8_0") : baseL;
                        static double Add(double tps, double ms) => Math.Round(1000.0 / (1000.0 / Math.Max(1.0, tps) + ms), 1);
                        bL = Add(baseL, sparseShortMs); bB = Add(baseB, sparseShortMs); bT = Add(baseT, sparseShortMs);
                        dL = Add(baseL, sparseFilledMs); dB = Add(baseB, sparseFilledMs); dT = Add(baseT, sparseFilledMs);
                    }
                    else
                    {
                        // dense weights in VRAM (all, or the head and those of the last blocks), attention on the CPU: every GPU layer
                        // hands off twice more than in dense mode and the attention cost is the CPU path's, so it is scaled from the CPU
                        // path (128K: MiniCPM5 all blocks 1.28x, Qwen4 30 of 41 1.50x)
                        double g = GpuPlanner.KvInRamGain(info, gpuPlan.PartialDense ? gpuPlan.DenseLayers / (double)Math.Max(1, info.NLayer) : 1.0)
                            * GpuPlanner.KvSplitGain(info, gpuPlan.KvGpuLayers);
                        bL = Math.Round(predLossless.BaseHostTps * g * mtpRescale, 1);
                        bB = balancedSupported ? Math.Round(predBalanced.BaseHostTps * g * mtpRescale, 1) : bL;
                        bT = balancedSupported ? Math.Round(predTurbo.BaseHostTps * g * mtpRescale, 1) : bL;
                        // v8.1.2: the attention over the cache in RAM is the CPU path's own cost, added as is (Qwen4 Q3 at 128K:
                        // 29.4 tok/s at 2-8K, 21.1 at 120K; scaling it by the GPU gain had forecast 28.6)
                        static double KvMs((double BaseHostTps, double NetHostTps, double KvPenaltyHostTps, double NetTurboTps) p) =>
                            p.NetHostTps > 0 && p.BaseHostTps > 0 ? Math.Max(0.0, 1000.0 / p.NetHostTps - 1000.0 / p.BaseHostTps) : 0.0;
                        static double AddMs(double tps, double ms) => Math.Round(1000.0 / (1000.0 / Math.Max(1.0, tps) + ms), 1);
                        if (info.Arch == "qwen4exp")
                        {
                            dL = AddMs(bL, KvMs(predLossless));
                            dB = balancedSupported ? AddMs(bB, KvMs(predBalanced)) : dL;
                            dT = balancedSupported ? AddMs(bT, KvMs(predTurbo)) : dL;
                        }
                        else
                        {
                            // MiniCPM5 kept the CPU path's ratio (128K, 20/80 NVMe tier: 23.5 tok/s vs 18.3 on the CPU, v6.8.4)
                            dL = Math.Round(predLossless.NetHostTps * g * mtpRescale, 1);
                            dB = balancedSupported ? Math.Round(predBalanced.NetHostTps * g * mtpRescale, 1) : dL;
                            dT = balancedSupported ? Math.Round(predTurbo.NetHostTps * g * mtpRescale, 1) : dL;
                        }
                    }
                    // prompts: attention stays on the CPU between the resident matmuls (ub 512, 128K: MiniCPM5 411 vs 128 tok/s with
                    // mnemo-kv; Qwen4, whose sparse attention reads ~2K cells, 455 vs 79)
                    double cpuPp = gpuPlan.EstCpuPrefillTps * 0.97;
                    double ppGain = info.Arch == "qwen4exp" ? 5.5 : gpuPlan.Ubatch >= 1024 ? 3.3 : gpuPlan.Ubatch >= 512 ? 2.65 : 1.9;
                    gpuPlan = gpuPlan with { EstPrefillTps = Math.Round(Math.Min(gpuPlan.EstPrefillTps, cpuPp * ppGain), 0) };
                }
                else if (gpuPlan.PartialDense)
                {
                    // the CPU blocks run as without GPU Assist, the GPU ones as in dense mode
                    double f = gpuPlan.DenseLayers / (double)Math.Max(1, info.NLayer);
                    dL = PredictPartialDenseTps(predLossless.NetHostTps * mtpRescale, dL, f);
                    dB = balancedSupported ? PredictPartialDenseTps(predBalanced.NetHostTps * mtpRescale, dB, f) : dL;
                    dT = balancedSupported ? PredictPartialDenseTps(predTurbo.NetHostTps * mtpRescale, dT, f) : dL;
                    bL = dL; bB = dB; bT = dT;
                }
                else
                {
                    // whole dense part and the KV cache in VRAM: the short-context speed next to the filled-context one
                    int shortCtx = Math.Min(ctxSize, 8192);
                    bL = PredictDenseGpuTps(info, poolMb, cachePct, info.KTrain, hostBwGbs, archEffGpu, 1.0, tf, shortCtx, kvT);
                    bB = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kBalEff, hostBwGbs, archEffGpu, 0.88, tf, shortCtx, kvT) : bL;
                    bT = balancedSupported ? PredictDenseGpuTps(info, poolMb, cachePct, kTurboEff, hostBwGbs, archEffGpu * turboExtraEff, 0.50, tf, shortCtx, kvT) : bL;
                    if (info.Arch == "qwen4exp" && ctxSize > 8192)
                    {
                        // v8.1.2: Qwen4 OVERLOAD dense (q8_0 KV in VRAM, ub 2048) measured 32.8 tok/s at 30K and 26.0 at 120K against
                        // 37.6 / 30.4 from the model; its 4K GENERATE (f16 KV) matched (29.8 vs 31.2)
                        const double q = 0.87;
                        bL *= q; bB *= q; bT *= q; dL *= q; dB *= q; dT *= q;
                        bL = Math.Round(bL, 1); bB = Math.Round(bB, 1); bT = Math.Round(bT, 1);
                        dL = Math.Round(dL, 1); dB = Math.Round(dB, 1); dT = Math.Round(dT, 1);
                    }
                }
                static (double, double, double, double) Pred(double b, double n)
                {
                    double br = Math.Max(b, n);
                    return (br, n, Math.Round(Math.Max(0.0, br - n), 1), n);
                }
                predLossless = Pred(bL, dL);
                predBalanced = Pred(bB, dB);
                predTurbo = Pred(bT, dT);
                gpuPlan = gpuPlan with { DecodeTpsGpu = mode == "turbo" ? dT : (mode == "balanced" ? dB : dL) };
            }
        }
        else if (gpuPlan.Mode == "stream" && mnemoKvActive)
        {
            // mnemo-kv attention stays on the CPU between streamed matmuls. v4.3 prompt tiles, MiniCPM5 Balanced, 2K prompt:
            // CPU 109 tok/s; streamed x1.2 / x1.9 / x2.7 / x3.4 at ub 128 / 256 / 512 / 1024+
            double cpuMkv = gpuPlan.EstCpuPrefillTps * 0.97;
            double mkvGain = gpuPlan.Ubatch >= 1024 ? 3.3 : gpuPlan.Ubatch >= 512 ? 2.65 : gpuPlan.Ubatch >= 256 ? 1.9 : 1.2;
            gpuPlan = gpuPlan with { EstCpuPrefillTps = Math.Round(cpuMkv, 0), EstPrefillTps = Math.Round(Math.Min(gpuPlan.EstPrefillTps, cpuMkv * mkvGain), 0) };
        }

        if (gpuPlan.Mode != "off" && poolMb > 0)
        {
            // SSD mode: experts served from the NVMe pool are not streamed through the GPU, so prompts gain little
            // (MiniCPM5 measured 84 -> 96 tok/s, CPU vs streaming ub 512)
            double cpuSsd = gpuPlan.EstCpuPrefillTps * 0.76;
            gpuPlan = gpuPlan with { EstCpuPrefillTps = Math.Round(cpuSsd, 0), EstPrefillTps = Math.Round(Math.Min(gpuPlan.EstPrefillTps, cpuSsd * 1.15), 0) };
        }

        var activePred = mode == "turbo" ? predTurbo : (mode == "balanced" ? predBalanced : predLossless);

        var result = new EngineRunPlan(
            Info: info,
            Host: host,
            BinaryServerPath: srvBin,
            BinaryCliPath: cliBin,
            UseNoomp: preferNoomp,
            Threads: threads,
            UseNr: useNr,
            RamMinGib: ramMinGib,
            RamMaxGib: ramMaxGib,
            RamTargetGib: targetGib,
            FixedBytesGib: Math.Round(fixedBytes / (1024.0 * 1024 * 1024), 2),
            KvBytesGib: Math.Round(kvBytes / (1024.0 * 1024 * 1024), 2),
            StockKvBytesGib: Math.Round(stockKvBytes / (1024.0 * 1024 * 1024), 2),
            PoolMb: poolMb,
            CachePct: Math.Round(cachePct, 1),
            Mode: mode,
            BalancedSupported: balancedSupported,
            KActive: kActive,
            K2Norm: k2Norm,
            PrefetchMode: prefetchMode,
            DraftPath: resolvedDraft,
            DraftSpecType: draftType,
            DraftNMax: draftN,
            DraftPMin: draftP,
            ContextSize: ctxSize,
            MnemoKvActive: mnemoKvActive,
            MnemoKvSupported: mnemoKvSupported,
            MnemoKvRamFraction: kvRamFracRun,
            EstimatedTokPerSec: activePred.NetHostTps,
            EstimatedDdr5TokPerSec: activePred.NetTurboTps,
            EnvVars: env,
            EstimatedLosslessTokPerSec: predLossless.NetHostTps,
            EstimatedBalancedTokPerSec: predBalanced.NetHostTps,
            IsInstalled: isInstalled,
            EstimatedTurboTokPerSec: predTurbo.NetHostTps,
            EstimatedBaseTokPerSec: activePred.BaseHostTps,
            EstimatedKvPenaltyTokPerSec: activePred.KvPenaltyHostTps,
            TurboSupported: turboSupported,
            TurboMinRamGib: turboMinRamGib,
            Gpu: gpuPlan,
            SelfMtp: selfMtp,
            MtpUbatch: !selfMtp ? 0 : info.Arch == "qwen4exp" && !gpuPlan.ExpertCache ? QwenMtpUbatch : SelfMtpUbatch,
            Overload: overload,
            MecCpuLayers: gpuPlan.ExpertCache ? Math.Max(0, MecCpuLayers(info, host)) : 0,
            RamManual: overload && ramTargetGib > 0.0,
            RamSliderMaxGib: overload ? ramSliderMaxGib : ramMaxGib,
            PromptBatch: promptBatch
        );

        if (gpuPlan.ExpertCache && allowExpertCache)
        {
            // v9.0.1: the expert cache only where it beats the plan without it. A 4 GB laptop GPU (GTX 1650 Ti, 16 GB RAM)
            // got 1.1 GB of banks for mneme-1 Q3, forecast 19.3 tok/s against the layer hybrid's 27+.
            var noCache = ComputeCore(info, host, ramTargetGib, mode, ctxSize, draftPath, engineDir, threadsOverride, mnemoKvEnabled,
                mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled, gpuPreset, gpuCapMib, presetForecasts, lockedPresets,
                overload, secondaryModelsDir, allowExpertCache: false, fastKv: fastKv, tune: tune);
            // v9.5.2: NemoChonk's prompts run on the CPU without the cache (97 tok/s against 647 under a 6 GB limit): a slightly
            // slower reply is worth it (19.8 against 22.8 tok/s)
            double keep = info.Arch == "nemochonk" ? MecPromptKeepFrac : 1.0;
            if (noCache.EstimatedTokPerSec * keep > result.EstimatedTokPerSec)
            {
                return noCache;
            }
        }

        if (gpuPlan.PartialDense && gpuPlan.Enabled && resolvedDraft != null && !info.IsMoe && tune is null or { Draft: null })
        {
            // v9.8.1: a drafter's room on the card is blocks the CPU then computes. Where nearly the whole model fits without it, the
            // model alone is faster: Muse Glimmer 30B IQ3_XXS with 10.7 GB free, 51 of 52 blocks 33 tok/s, 35 and the drafter 5-7
            var alone = ComputeCore(info, host, ramTargetGib, mode, ctxSize, null, engineDir, threadsOverride, mnemoKvEnabled,
                mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled, gpuPreset, gpuCapMib, presetForecasts, lockedPresets,
                overload: overload, secondaryModelsDir: secondaryModelsDir, fastKv: fastKv, tune: tune);
            if (alone.EstimatedTokPerSec > result.EstimatedTokPerSec) return alone;
        }

        if (gpuPlan.PartialDense && gpuPlan.Enabled)
        {
            // a few GPU blocks (and, with the KV cache in VRAM, mnemo-kv off for the CPU blocks too) may not pay: keep partial
            // generate only where it beats the CPU path clearly
            var cpuPath = ComputeCore(info, host, ramTargetGib, mode, ctxSize, draftPath, engineDir, threadsOverride, mnemoKvEnabled,
                mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled: false, gpuPreset: gpuPreset, gpuCapMib: gpuCapMib,
                presetForecasts: false, overload: overload, secondaryModelsDir: secondaryModelsDir, fastKv: fastKv, tune: tune);
            if (result.EstimatedTokPerSec < cpuPath.EstimatedTokPerSec * PartialDenseMinGain)
            {
                // v9.0: a plan that keeps its preset although it is locked (the RAM pass picks GENERATE again for a model that does
                // not fit in RAM, e.g. Qwen3.8-Flash-Next 125B in Safe) recursed until the stack overflowed: take the CPU path
                if ((lockedPresets & (1 << gpuPlan.Preset)) != 0) return cpuPath;
                return ComputeCore(info, host, ramTargetGib, mode, ctxSize, draftPath, engineDir, threadsOverride, mnemoKvEnabled,
                    mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled, gpuPreset, gpuCapMib, presetForecasts,
                    lockedPresets | (1 << gpuPlan.Preset), overload: overload, secondaryModelsDir: secondaryModelsDir, fastKv: fastKv, tune: tune);
            }
        }

        if (presetForecasts && gpuPlan.Available && gpuPlan.Presets != null)
        {
            // prompt and generation speed of each CFG preset, so the user sees what each step buys
            var list = new List<GpuPresetInfo>(gpuPlan.Presets.Count);
            // the longest context at which a locked generate / max preset would be offered (fits and pays), as its lock text
            GpuPresetInfo WithContextHint(GpuPresetInfo locked)
            {
                if (locked.Index < 2) return locked;
                foreach (int c in new[] { 65536, 32768, 16384, 8192, 4096 })
                {
                    if (c >= ctxSize) continue;
                    var shorter = ComputeCore(info, host, ramTargetGib, mode, c, draftPath, engineDir, threadsOverride, mnemoKvEnabled,
                        mnemoKvRamFrac, mnemoKvDir, isInstalled, gpu, gpuEnabled: true, gpuPreset: locked.Index, gpuCapMib: gpuCapMib,
                        presetForecasts: false, overload: overload, secondaryModelsDir: secondaryModelsDir, fastKv: fastKv, tune: tune);
                    if (shorter.Gpu?.Preset == locked.Index) return locked with { Lock = $"CONTEXT ≤{c / 1024}K" };
                }
                return locked.Lock.StartsWith("CONTEXT", StringComparison.Ordinal)
                    ? locked with { Lock = $"NOT IN {locked.VramMib / 1024.0:0.#} GB" } : locked;
            }
            foreach (var pr in gpuPlan.Presets)
            {
                if (!pr.Available)
                {
                    list.Add(WithContextHint(pr));
                    continue;
                }
                var alt = gpuPlan.Enabled && pr.Index == gpuPlan.Preset
                    ? result
                    : ComputeCore(info, host, ramTargetGib, mode, ctxSize, draftPath, engineDir, threadsOverride, mnemoKvEnabled, mnemoKvRamFrac,
                        mnemoKvDir, isInstalled, gpu, gpuEnabled: true, gpuPreset: pr.Index, gpuCapMib: gpuCapMib, presetForecasts: false,
                        overload: overload, secondaryModelsDir: secondaryModelsDir, fastKv: fastKv, tune: tune);
                var g = alt.Gpu;
                if (g == null || g.Preset != pr.Index)
                {
                    var lockFrom = g?.Presets?.FirstOrDefault(x => x.Index == pr.Index);
                    list.Add(WithContextHint(pr with { Available = false, Lock = lockFrom?.Lock is { Length: > 0 } l ? l : "NOT AVAILABLE" }));
                    continue;
                }
                var resolvedPr = g.Presets?.FirstOrDefault(x => x.Index == pr.Index) ?? pr;
                list.Add(resolvedPr with { PromptTps = g.EstPrefillTps, DecodeTps = alt.EstimatedTokPerSec });
            }
            result = result with { Gpu = gpuPlan with { Presets = list } };
        }
        return result;
    }

    private static double EstimateKvOverheadMs(
        GgufModelInfo info,
        int ctxSize,
        bool mnemoKvActive,
        double mnemoKvRamFrac,
        double adaptiveScale,
        double hostBwGbs)
    {
        double bwRatio = Math.Clamp(30.5 / Math.Max(16.0, hostBwGbs), 0.35, 2.0);
        double kvBytesFp16 = info.KvBytesF16(ctxSize);
        double layerScale = info.EffectiveAttnLayers / 28.0;
        double ctxScale32k = ctxSize / 32768.0;

        if (!mnemoKvActive)
        {
            // Stock llama.cpp dense KV scan (f16 <= 8K, Q8_0 >= 16K; Qwen4 Native QSA caps active cells to ~2048)
            if (info.Arch == "qwen4exp")
            {
                double qsaStockMs = ctxSize <= 4096 ? 2.5 : (4.0 + 18.0 * ctxScale32k);
                return Math.Max(1.0, qsaStockMs * bwRatio);
            }
            double scanScale = ctxSize < MnemoKvAutoThreshold ? 1.0 : 0.54;
            double scanGib = (kvBytesFp16 * scanScale) / (1024.0 * 1024.0 * 1024.0);
            double computeMs = (scanGib / (hostBwGbs * 0.42)) * 1000.0;
            // Nonlinear cache-thrash & attention overhead at 16K-32K (matches MiniCPM5 stock 4K=11.9, 16K=5.7, 32K=3.1 tok/s)
            double densePenalty = 165.0 * Math.Pow(ctxScale32k, 1.15) * layerScale * bwRatio;
            return Math.Max(1.5, computeMs + densePenalty);
        }

        // mnemo-kv v4.0 K8V4 (2-level Hierarchical Quest + Constant-Budget Cap + HiSparse 256-page Cap + FreeKV StepReuse=6):
        // Calibrated directly to live DDR4-3200 measurements (step23):
        //   MiniCPM5 (-t 3): 4K~2.0ms, 32K=3.42ms (14.71 tok/s), 64K=4.11ms (15.07 tok/s), 128K=3.74ms (16.00 tok/s!)
        //   Flint v1.1 (14L+sinks, -t 4): 32K=2.18ms (8.79 tok/s), 64K~2.4ms, 128K~2.6ms, 256K~3.0ms
        //   Qwen4 QSA (10L, -t 4): 32K=3.52ms (8.92 tok/s), 128K~4.5ms
        //   LFM2.5 (10L, -t 4): 32K~1.6ms, 128K~2.2ms
        double ramFrac = Math.Clamp(mnemoKvRamFrac, 0.10, 1.0);
        double pages = Math.Max(16.0, ctxSize / 32.0);
        if (info.Arch == "qwen4exp")
        {
            // v8.1.2 (v8.1.1 engines): x4.5 on the whole context cost (attention, the MTP draft's own cache, the QSA indexer):
            // GENERATE (KV in RAM) lost 14.2 ms per token between 2-8K and 120K, where this model gave 3.6 ms; the engine's
            // counter put mnemo-kv attention itself at 3.4-3.6 ms there
            double qsaAttnMs = QwenQsaAttnCalib * (1.1 + 0.25 * Math.Log2(Math.Max(2.0, pages / 64.0)) + 0.00025 * pages) * bwRatio;
            double qsaNvmeMs = ramFrac >= 0.99
                ? 0.0
                : (1.0 - ramFrac) * (1.2 + 0.30 * Math.Log2(Math.Max(1.0, pages / 64.0)));
            double qsaModeScale = adaptiveScale <= 0.80 ? 0.88 : (adaptiveScale < 0.99 ? 0.94 : 1.0);
            return Math.Max(1.2, (qsaAttnMs + qsaNvmeMs) * qsaModeScale);
        }

        double budgetFrac = ctxSize < MnemoKvAutoThreshold ? 0.25 : 0.125;
        double maxPages = adaptiveScale <= 0.80 ? 64.0 : 96.0;
        double effBudgetPages = Math.Min(pages * budgetFrac, maxPages);
        double questIndexMs = (0.16 * Math.Log2(Math.Max(2.0, pages / 8.0)) + 0.00020 * pages) * layerScale * bwRatio;
        double attnComputeMs = (0.028 * effBudgetPages + 0.40) * layerScale * adaptiveScale * bwRatio;
        double nvmeWaitMs = ramFrac >= 0.99
            ? 0.0
            : (1.0 - ramFrac) * (0.40 + 0.18 * Math.Log2(Math.Max(1.0, pages / 64.0))) * Math.Max(0.45, layerScale) * adaptiveScale;
        // v8.1.2 (v8.1.1 engines): x3.2. mneme-1 Q3 on the CPU, 32K plan: 22.2 tok/s at 2-8K, 18.3 at 30K (the engine's own
        // counter: attn=5.1 ms/t there), ~11 ms per token of context cost where this model gave 3.4
        return Math.Max(1.0, MnemoKvCpuCalib * (questIndexMs + attnComputeMs) + nvmeWaitMs);
    }

    private static (double BaseHostTps, double NetHostTps, double KvPenaltyHostTps, double NetTurboTps) PredictSpeed(
        GgufModelInfo info,
        int poolMb,
        double cachePct,
        double kEval,
        double hostBwGbs,
        double turboBwGbs,
        double archEff,
        double coldWaitScale = 1.0,
        double kvOverheadMs = 0.0)
    {
        double effectiveActiveGib = Math.Max(0.35, info.ActiveBytesPerTok / (1024.0 * 1024 * 1024));
        if (info.KTrain > 0 && kEval < info.KTrain)
        {
            double routedActive = info.RoutedBytes * info.ActiveExpertShare;
            double saved = routedActive * (1.0 - kEval / info.KTrain);
            effectiveActiveGib = Math.Max(0.35, (info.ActiveBytesPerTok - saved) / (1024.0 * 1024 * 1024));
        }

        double computeMsHost = (effectiveActiveGib / (hostBwGbs * archEff)) * 1000.0;
        double computeMsTurbo = (effectiveActiveGib / (turboBwGbs * archEff)) * 1000.0;

        double ssdWaitMs = 0.0;
        if (poolMb > 0 && info.IsMoe)
        {
            double activeRoutedGib = (info.RoutedBytes * info.ActiveExpertShare * (kEval / Math.Max(1, info.KTrain))) / (1024.0 * 1024 * 1024);
            double frac = Math.Clamp(cachePct / 100.0, 0.02, 0.99);
            // Empirical hot-set Zipf law: 60% cache -> ~11 ms on MiniCPM5, 39% -> ~22 ms
            double missFactor = info.Arch switch
            {
                "qwen4exp" => 0.28,
                "flint" => 0.40,
                "lfm2moe" => 0.36,
                _ => 0.42,
            };
            double missRate = Math.Pow(1.0 - frac, 1.85) * missFactor * coldWaitScale;
            ssdWaitMs = (activeRoutedGib * missRate / 3.0) * 1000.0;
        }

        double baseMsHost = Math.Max(4.0, computeMsHost + ssdWaitMs);
        double baseHostTps = Math.Round(1000.0 / baseMsHost, 1);
        double netHostTps = Math.Round(1000.0 / Math.Max(4.0, baseMsHost + kvOverheadMs), 1);
        double kvPenaltyHostTps = Math.Round(Math.Max(0.0, baseHostTps - netHostTps), 1);
        double netTurboTps = Math.Round(1000.0 / Math.Max(3.5, computeMsTurbo + ssdWaitMs * 0.65 + kvOverheadMs * 0.60), 1);
        return (baseHostTps, netHostTps, kvPenaltyHostTps, netTurboTps);
    }

    /// <summary>
    /// v9.0 Analyze system: this machine's calibration (set by the app from rig.json; null in tests). Its measured RAM bandwidth
    /// replaces the DDR-speed guess when it belongs to this machine.
    /// </summary>
    public static RigCalibration? MeasuredRig { get; set; }

    /// <summary>What the calibrator measures on the reference PC (Ryzen 7 5800XT, DDR4-3200 dual channel) whose live runs the CPU
    /// anchors were fitted on, where the guess below says 30.5 GB/s; the best count is taken. v9.3.9: measured again the way
    /// v9.3.3 measures (the readers time themselves, median of 3) on the idle PC, 2026-12-21: 14.5 / 25.2 / 41.0 / 37.8 / 35.1
    /// GB/s with 1 / 2 / 4 / 8 / 16 threads, three rounds within 0.2 GB/s at 4 threads (42.0 from the older stopwatch).</summary>
    public const double RefMeasuredRamGbs = 41.0;

    /// <summary>
    /// RAM bandwidth for the CPU-path forecasts: the DDR-speed guess, scaled by what Analyze system measured on this machine
    /// against the reference PC (a 16 GB DDR4-2933 laptop measured 12 GB/s where the guess says 28).
    /// </summary>
    public static double HostBandwidthGbs(HardwareInfo host, RigCalibration? rig)
    {
        double est = EstimateBandwidthGbs(host.DdrGeneration, host.DdrSpeedMhz);
        if (rig == null || !string.Equals(rig.CpuName, host.CpuName, StringComparison.OrdinalIgnoreCase)
            || Math.Abs(rig.TotalRamGib - host.TotalRamGib) > 1.5)
        {
            return est;
        }
        double measured = RigStore.MeasuredRamGbs(rig);
        if (measured <= 0) return est;
        double refForThisDdr = RefMeasuredRamGbs * est / 30.5;
        return Math.Round(Math.Clamp(est * measured / Math.Max(1.0, refForThisDdr), est * 0.35, est * 1.3), 1);
    }

    private static double EstimateBandwidthGbs(string ddrGen, int mhz)
    {
        if (ddrGen.Contains("DDR5", StringComparison.OrdinalIgnoreCase))
        {
            double effMhz = mhz > 0 ? mhz : 5600;
            return Math.Clamp(56.0 * (effMhz / 5600.0), 42.0, 88.0);
        }
        double eff4 = mhz > 0 ? mhz : 3200;
        return Math.Clamp(30.5 * (eff4 / 3200.0), 18.0, 44.0);
    }

    /// <summary>The Vulkan build of the engine flavour (packaged: llama-server-{clang|noomp}-vulkan.exe).</summary>
    public static string ResolveVulkanServer(string engineDir, bool preferNoomp) =>
        ResolveVulkanBinary(engineDir, preferNoomp ? "llama-server-noomp-vulkan.exe" : "llama-server-clang-vulkan.exe",
            preferNoomp ? "build-mnemo-vulkan" : "build-mnemo-clang-vulkan", "llama-server.exe");

    public static string ResolveVulkanCli(string engineDir, bool preferNoomp) =>
        ResolveVulkanBinary(engineDir, preferNoomp ? "llama-cli-noomp-vulkan.exe" : "llama-cli-clang-vulkan.exe",
            preferNoomp ? "build-mnemo-vulkan" : "build-mnemo-clang-vulkan", "llama-cli.exe");

    /// <summary>Any Vulkan engine binary, for the GPU probe (the clang flavour first).</summary>
    public static string ResolveAnyVulkanServer(string engineDir)
    {
        string clang = ResolveVulkanServer(engineDir, preferNoomp: false);
        return File.Exists(clang) ? clang : ResolveVulkanServer(engineDir, preferNoomp: true);
    }

    private static string ResolveVulkanBinary(string engineDir, string packagedName, string buildFolder, string devExe)
    {
        string direct = Path.Combine(engineDir ?? "", packagedName);
        if (File.Exists(direct)) return direct;
        string devPath = Path.Combine(engineDir ?? "", buildFolder, "bin", devExe);
        return File.Exists(devPath) ? devPath : direct;
    }

    private static double PredictDenseGpuTps(GgufModelInfo info, int poolMb, double cachePct, double kEval, double hostBwGbs,
        double archEff, double coldWaitScale, double tflops, int ctxSize, string kvType = "f16")
    {
        double routedGib = (info.RoutedBytes * info.ActiveExpertShare * (kEval / Math.Max(1, info.KTrain))) / (1024.0 * 1024 * 1024);
        double routedMs = routedGib / (hostBwGbs * archEff) * 1000.0 * RoutedCpuCalib(info);
        double ssdWaitMs = 0.0;
        if (poolMb > 0 && info.IsMoe)
        {
            double frac = Math.Clamp(cachePct / 100.0, 0.02, 0.99);
            double missFactor = info.Arch switch { "qwen4exp" => 0.28, "flint" => 0.40, "lfm2moe" => 0.36, _ => 0.42 };
            ssdWaitMs = (routedGib * Math.Pow(1.0 - frac, 1.85) * missFactor * coldWaitScale / 3.0) * 1000.0;
        }
        double ms = GpuPlanner.EstimateDenseDecodeMs(info, routedMs, ssdWaitMs, tflops, ctxSize, kvType);
        return Math.Round(1000.0 / Math.Max(4.0, ms), 1);
    }

    /// <summary>
    /// v8.1.2: routed experts below ~4.2 bits per weight (Q3_K mixes) cost the CPU more than their bytes, the more the fewer
    /// bits: GENERATE (experts on the CPU, the rest on the GPU) ran 13-15% below the dense GPU model on them (v8.1.1 engines,
    /// RTX 4070 SUPER, 4K, 2K-token prompts, Turbo: mneme-1 Q3, 3.66 bpw, 40.2 tok/s vs 47.2 forecast; Qwen4 Q3, 3.44 bpw, 29.8
    /// vs 34.0), while MiniCPM5 Q4 matched (v6.8.8: 39.5 / 39.7). x(1 + 0.55 per bit below 4.2): 1.30 / 1.42.
    /// </summary>
    public const double Q3RoutedCpuCalibPerBit = 0.55;

    /// <summary>Bits per weight of the routed experts (from their bytes and shapes), 0 when unknown.</summary>
    public static double RoutedBitsPerWeight(GgufModelInfo info)
    {
        double w = (double)Math.Max(1, info.NLayer) * Math.Max(1, info.NExperts) * 3.0 * Math.Max(1, info.NEmbd) * Math.Max(1, info.FfnExpDim);
        return info.IsMoe && info.RoutedBytes > 0 && w > 1 ? info.RoutedBytes * 8.0 / w : 0.0;
    }

    private static double RoutedCpuCalib(GgufModelInfo info)
    {
        // NemoChonk's experts work in a 768-wide latent space: their shapes do not follow n_embd, so the bits are not known here
        if (info.Arch == "nemochonk") return 1.0;
        double bpw = RoutedBitsPerWeight(info);
        return bpw > 0 && bpw < 4.2 ? 1.0 + Q3RoutedCpuCalibPerBit * (4.2 - bpw) : 1.0;
    }

    /// <summary>
    /// v8.1.2: a KV cache in VRAM costs ~2.5x what VRAM bandwidth alone gives (Vulkan flash attention over q8_0/q4_0 cells):
    /// mneme-1 Q3 OVERLOAD hybrid at 128K, 108.8 tok/s at 2-8K vs 55.8 at 120K (forecast 77.2); Q4 88.1 vs 56.3 (61.3); Qwen4 Q3
    /// OVERLOAD dense (q8_0) 32.8 tok/s at 30K and 26.0 at 120K (forecast 40.8 / 36.7). Used by GpuPlanner.EstimateDenseDecodeMs too.
    /// </summary>
    public const double HybridKvScanCalib = GpuPlanner.KvScanCalib;

    /// <summary>v8.1.2: mnemo-kv context cost on the CPU over the v6.x model (see EstimateKvOverheadMs).</summary>
    public const double MnemoKvCpuCalib = 3.2;

    /// <summary>v8.1.2: Qwen4 mnemo-kv (QSA) context cost on the CPU over the v6.x model (see EstimateKvOverheadMs).</summary>
    public const double QwenQsaAttnCalib = 4.5;

    /// <summary>The pre-v6.9 prefix of the KV variables, kept in prompt-cache keys.</summary>
    public const string LegacyKvEnvPrefix = "LLAMA_MN" + "EME_KV";

    /// <summary>mnemo-kv's decode pool size: where it runs, not what it computes, so it is not part of a prompt cache key.</summary>
    public const string DecodeThreadsVar = "LLAMA_MNEMO_KV_DECODE_THREADS";

    /// <summary>mnemo-kv Vulkan GPU sparse attention flag: shares the exact K8V4 snapshot format with CPU, excluded from cache keys.</summary>
    public const string GpuSparseKvVar = "LLAMA_MNEMO_KV_GPU";

    /// <summary>v9.2 (mnemo-kv 6.0 mode D): the page caps grow with the context, as this share of its pages.</summary>
    public const string PageFracVar = "LLAMA_MNEMO_KV_PAGE_FRAC";
    public const string PageFracModeD = "0.09375"; // 3/32: 384 pages at 128K

    /// <summary>
    /// Mode D only where it lifts a cap: below that context the caps stay fixed and the prompt cache key (which holds every
    /// math-affecting mnemo-kv variable) stays as it was.
    /// </summary>
    private static void AddPageFrac(Dictionary<string, string> env, int ctxSize, int maxPages)
    {
        if (ctxSize / 32.0 * 3.0 / 32.0 > maxPages)
        {
            env[PageFracVar] = PageFracModeD;
        }
    }

    /// <summary>v9.0 expert cache: the engine variable (VRAM banks in MiB) and the routed experts' placement.</summary>
    public const string MecVar = "LLAMA_MEC_MIB";
    /// <summary>v9.1.1: the engine's VRAM guard for the banks (its presence in the binary says the engine cuts the banks).</summary>
    public const string MecGuardVar = "LLAMA_MEC_RESERVE_MIB";
    /// <summary>v9.1.1: what the plan asks beyond its own estimate when the engine guards the banks.</summary>
    public const int MecGuardExtraMib = 1024;
    /// <summary>v9.3.2: what the expert cache leaves of its plan under a VRAM ceiling, for the compute buffers' growth.</summary>
    public const int MecCapMarginMib = 448;
    /// <summary>v9.3.8: the engine's VRAM ceiling for all it holds; it fits the banks under it (engine 1.0.4).</summary>
    public const string MecCapVar = "LLAMA_MEC_CAP_MIB";
    /// <summary>The engine's room under the ceiling for what comes after the banks (it adds the prompt copy of an expert tensor).</summary>
    public const string MecCapReserveVar = "LLAMA_MEC_CAP_RESERVE_MIB";
    /// <summary>
    /// v9.4.1: 768 MiB (v9.3.9: 1152; the engine's default is 512). After the banks the engine holds its compute buffers
    /// reserved again, the MTP draft context and what the first prompt adds, 400-700 MiB. v9.3.9 also left room for a jump
    /// of ~830 MiB on long prompts (Qwen4 e6 Q3 64K 2 of 5 runs, GLM-4.7-Flash often): it came only with the engine's
    /// Stream-K shaders, now off (<see cref="StreamKOffVar"/>; 10 of 49 runs with an ~8K-token prompt with them, 0 of 51
    /// without). With Stream-K off and an ~8K-token prompt the engine peaked 341-367 MiB under the ceiling with 768 (Qwen4 e6
    /// Q3 64K under 4608, Qwen4 UD-Q4 16K under 6144, 7 runs each, 2 of them with an empty shader cache), 94-99 under it
    /// with 512.
    /// </summary>
    public const int MecCapReserveMib = 768;
    /// <summary>v9.4.1: the engine variable that turns off its Stream-K matmul shaders (see where it is set).</summary>
    public const string StreamKOffVar = "GGML_VK_DISABLE_STREAM_K";
    /// <summary>v9.3.6: the engine's folder for the Vulkan shaders it compiles (engine 1.0.2).</summary>
    public const string ShaderCacheVar = "GGML_VK_SHADER_CACHE";
    public static readonly string ShaderCacheDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "mnemonic", "shader-cache");
    /// <summary>v9.5: the engine keeps banks in the prompt's compute buffer while it generates (engine 1.0.5).</summary>
    public const string MecBorrowVar = "LLAMA_MEC_BORROW";
    public const string VkBlockVar = "GGML_VK_SUBALLOCATION_BLOCK_SIZE";
    /// <summary>The VRAM the engine leaves free after the banks by default.</summary>
    public const int MecGuardReserveMib = 1100;
    /// <summary>
    /// v9.5: what a large prompt batch and the model's own draft block take after the banks are placed. Past ~11.3 of 12 GB
    /// Windows moves buffers out of VRAM and a prompt runs at a third of its speed: Qwen4 UD-Q4_K_XL, 11K-token prompts one after
    /// another, 1918 / 930 / 759 tok/s at 1100 MiB. The scratch buffers take 320 MiB at ub 8192 (~80 at 2048), and with a draft
    /// block the driver took up to 700 MiB more for its shaders in the first minute (UD-Q3_K_XL, seven 11K-token prompts: 2790 falling
    /// to 932-1187 tok/s from the third on with 1500 and 1650 MiB, 2565-2929 with 1950; generation the same).
    /// </summary>
    public static int MecReserveMib(int reserve, int promptBatch, bool selfMtp) =>
        reserve + (promptBatch > 2048 ? (int)Math.Ceiling(280.0 * (promptBatch - 2048) / 6144.0) : 0) + (selfMtp ? MecMtpReserveMib : 0);
    public const int MecMtpReserveMib = 570;
    public const long MecVkBlockBytes = 4095L * 1024 * 1024;
    /// <summary>v9.3.6: the engine variable that runs short prompts in decode-sized ubatches on the banks (engine 1.0.2).</summary>
    public const string MecSplitVar = "LLAMA_MEC_SPLIT";
    /// <summary>v9.3.6: their ubatch; 4 and 16 (with a 16-token decode path) were slower on Qwen4.</summary>
    public const int MecSplitTokens = 8;
    public const string MecExpertsPattern = "exps=Vulkan0_Sysmem";
    // MTP n=2 over no draft with the expert cache (v9.1, 16K, 2K prompts, median of 3): Qwen4 UD-Q4_K_XL 51.5 -> 68.4 tok/s,
    // Qwen3.8-Flash-Next UD-Q2_K_XL with its shared head 20.8 -> 26.2 (v9.0: 1.09 from 53.0 -> 57.6 before the GDN fusion).
    // v9.5: Qwen4 UD-Q4_K_XL 82.3 -> 99.5, UD-Q3_K_XL 89.6 -> 104.1 (4 short prompts); 82.3 -> 95.1 and 66.9 -> 77.9 (under 8 GB)
    // over 16-24 longer replies
    public const double MecMtpGain = 1.16;
    /// <summary>v9.5.2: the cache stays while it keeps this share of the generation speed, for a model whose prompts need it.</summary>
    public const double MecPromptKeepFrac = 0.8;

    /// <summary>
    /// The expert cache pins every routed expert in RAM as GPU-visible host memory. Windows gives a process at most about half of
    /// the RAM as such shared GPU memory, and the experts plus the rest of the plan have to fit in free RAM next to the OS reserve.
    /// </summary>
    public static bool MecRamOk(GgufModelInfo info, HardwareInfo host) => host.AvailRamGib >= MecRamNeedGib(info, host);

    /// <summary>v9.5.3: the free RAM the expert cache needs for this model, GiB (infinite: this PC cannot pin its experts).</summary>
    public static double MecRamNeedGib(GgufModelInfo info, HardwareInfo host)
    {
        const double GiBd = 1024.0 * 1024 * 1024;
        double routedGib = info.RoutedBytes / GiBd;
        int cpuLayers = MecCpuLayers(info, host);
        if (cpuLayers < 0) return double.PositiveInfinity;
        // the PLE / engram tables (Qwen4: 10.7 GiB) are committed next to the pinned experts: commit measured 33.0 GB for
        // UD-Q4_K_XL (20.4 GiB experts) and 28.3 GB for UD-Q3_K_XL (15.5 GiB). Qwen3.8's 26.8 GiB engram is read row by row
        // (lazy): commit 57.8 GiB with 42.9 GiB of experts (35.1 pinned, 7.8 on the CPU), i.e. 14.9 GiB for all the rest.
        double lazyShare = MecPastSharedMemory(info, host) ? 0.45 : 1.0;
        double restGib = (info.DenseBytes * 0.15 + info.LazyBytes * lazyShare) / GiBd + 1.5;
        double reserveGib = Math.Clamp(host.TotalRamGib * 0.08, 1.25, 3.0);
        return routedGib + restGib + reserveGib;
    }

    /// <summary>
    /// v9.1: the expert cache for models whose experts do not fit the shared GPU memory (Windows gives about half the RAM,
    /// 39.96 GiB on 80 GB): the experts of the last layers stay on the CPU and are computed there (as dense mode does with every
    /// layer), the rest are pinned as usual. 0 = every layer pinned, -1 = too few layers would be left for the cache.
    /// Qwen3.8-Flash-Next UD-Q2_K_XL (42.9 GiB of experts): 39 of 48 layers pinned (35.1 GiB), 9 on the CPU: 16.9 tok/s at
    /// 16K vs 11.7 for the dense plan of UD-Q3_K_XL; all 48 pinned fails to allocate.
    /// v9.5: engine 1.0.5 takes what does not fit that half as cached host memory, which the driver gives past it: with 48 GB of
    /// RAM or more the experts are pinned up to <see cref="MecPinnedRamShare"/> of the RAM. NemoChonk 95B UD-Q4_K_XL (44.6 GiB of
    /// experts, 80 GB): all 28 expert layers pinned 34.6 tok/s, 22 pinned and 6 on the CPU 29.8.
    /// </summary>
    public static int MecCpuLayers(GgufModelInfo info, HardwareInfo host)
    {
        const double GiBd = 1024.0 * 1024 * 1024;
        double routedGib = info.RoutedBytes / GiBd;
        if (routedGib <= host.TotalRamGib * 0.5 - 0.25) return 0;
        if (host.TotalRamGib >= MecPinnedMinRamGib && routedGib <= host.TotalRamGib * MecPinnedRamShare - 0.25) return 0;
        int moe = GpuPlanner.MoeLayersOf(info);
        // layer sizes differ in dynamic quants (Qwen3.8 UD-Q2_K_XL 0.62-1.04 GiB): a few GiB of the heap stay unplanned
        double heapGib = host.TotalRamGib * 0.5 - MecSplitHeapMarginGib;
        double perLayer = routedGib / Math.Max(1, moe);
        int cpu = (int)Math.Ceiling((routedGib - heapGib) / Math.Max(1e-9, perLayer));
        return cpu > moe / 3 ? -1 : Math.Max(1, cpu);
    }

    public const double MecSplitHeapMarginGib = 3.5;
    /// <summary>v9.5: the share of the RAM that engine 1.0.5 pins for the GPU (measured: 44.6 of 80 GB), on PCs with this much RAM.</summary>
    public const double MecPinnedRamShare = 0.6;
    public const double MecPinnedMinRamGib = 46.0;

    /// <summary>The experts take more than Windows' shared GPU memory (half of the RAM): a big model, whose tables are read row by row.</summary>
    public static bool MecPastSharedMemory(GgufModelInfo info, HardwareInfo host) =>
        info.RoutedBytes / (1024.0 * 1024 * 1024) > host.TotalRamGib * 0.5 - 0.25;

    /// <summary>v9.1 Rig: the forecast parts of an expert-cache plan's token (null for other plans).</summary>
    public static GpuPlanner.MecDecodeSplit? MecSplitOf(EngineRunPlan plan)
    {
        if (plan.Gpu is not { ExpertCache: true } g) return null;
        double tf = GpuPlanner.EstimateTflops(g.DeviceName, g.TotalMib);
        double bw = HostBandwidthGbs(plan.Host, MeasuredRig);
        return GpuPlanner.EstimateMecDecodeSplit(plan.Info, g.CacheMib, tf, plan.ContextSize, g.KvType, plan.MecCpuLayers, bw);
    }

    /// <summary>
    /// -ot pattern of the expert tensors of the last <paramref name="cpuLayers"/> layers (kept on the CPU). v9.1.1: the MTP
    /// blocks' experts go to the CPU with them: the draft reads them for one or two tokens a step, mostly as misses over
    /// PCIe, and the pinned memory they leave goes unused. Qwen3.8-Flash-Next UD-Q2_K_XL + MTP head, 16K: 25.68 / 25.70
    /// tok/s with the head pinned, 26.38 / 26.41 with it on the CPU (two more trunk layers pinned instead: 25.84).
    /// </summary>
    public static string MecCpuLayersPattern(GgufModelInfo info, int cpuLayers)
    {
        if (info.MoeInterleaved)
        {
            // v9.3.5: the last cpuLayers expert blocks (NemoChonk: the last six blocks hold three of them, so the pattern over
            // blocks pinned 25 expert layers, 40.8 GiB, past the shared GPU memory) and the MTP blocks after the trunk
            var moe = info.TrunkMoeIds;
            var sel = moe.Skip(Math.Max(0, moe.Count - cpuLayers))
                .Concat(Enumerable.Range(Math.Max(0, info.NLayer - info.MtpLayers), Math.Max(0, info.MtpLayers)))
                .Select(i => i.ToString(CultureInfo.InvariantCulture));
            return $@"blk\.({string.Join("|", sel)})\.ffn_.*_exps=CPU";
        }
        int last = Math.Max(0, info.NLayer - info.MtpLayers - 1);
        int first = Math.Max(0, last - cpuLayers + 1);
        var ids = Enumerable.Range(first, last - first + 1)
            .Concat(Enumerable.Range(last + 1, Math.Max(0, info.MtpLayers)))
            .Select(i => i.ToString(CultureInfo.InvariantCulture));
        return $@"blk\.({string.Join("|", ids)})\.ffn_.*_exps=CPU";
    }

    /// <summary>The SSD hot-expert profile shipped with the engine for this model, or null.</summary>
    public static string? BundledProfile(string? engineDir, GgufModelInfo info, string stem, bool mec = false)
    {
        if (string.IsNullOrWhiteSpace(engineDir)) return null;
        if (mec)
        {
            // the expert cache's own start: what a Qwen4 chat kept hot (the same experts in every quant of the model);
            // v9.1: Qwen3.8-Flash-Next shares the architecture name, its own profile is told apart by its shape
            string[] mecNames = info.Arch switch { "qwen4exp" => new[] { "qwen4_mec.prof", "qwen38_mec.prof" }, _ => Array.Empty<string>() };
            foreach (string mecName in mecNames)
            {
                string mecCand = Path.Combine(engineDir, "profiles", mecName);
                if (ProfileFits(mecCand, info)) return mecCand;
            }
        }
        string? name = info.Arch switch
        {
            "minicpm5_moe" => "minicpm5_q4.prof",
            "qwen4exp" => stem.Contains("q3k", StringComparison.OrdinalIgnoreCase) ? "qwen4_e6_q3k.prof" : "qwen4_v2a.prof",
            _ => null,
        };
        if (name == null) return null;
        string cand = Path.Combine(engineDir, "profiles", name);
        return ProfileFits(cand, info) ? cand : null;
    }

    /// <summary>
    /// v9.0: a bundled profile is used only for a model of its own shape (header "MNEME_PROF_V1 &lt;layers&gt; &lt;experts&gt;"):
    /// Qwen3.8-Flash-Next shares Qwen4's architecture name with 48 layers of 512 experts, Qwen4's profiles have 41 x 256.
    /// </summary>
    public static bool ProfileFits(string path, GgufModelInfo info)
    {
        try
        {
            if (!File.Exists(path)) return false;
            using var r = new StreamReader(path);
            string[] h = (r.ReadLine() ?? "").Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (h.Length < 3 || !int.TryParse(h[1], out int layers) || !int.TryParse(h[2], out int experts)) return true;
            // the SSD pool's profiles leave out the MTP layer (Qwen4: 40 of 41), the expert cache's keep it
            return (layers == info.NLayer || layers == info.NLayer - info.MtpLayers)
                && (info.NExperts <= 0 || experts == info.NExperts);
        }
        catch (IOException) { return false; }
        catch (UnauthorizedAccessException) { return false; }
    }

    /// <summary>Qwen4 built-in MTP (draft-mtp against its own MTP block) when the file has one and the engine supports it.</summary>
    public static bool SelfMtpSupported(GgufModelInfo info) => info.Arch == "qwen4exp" && info.MtpLayers > 0;

    /// <summary>v9.6: the architectures whose own draft block (MTP) the engine has a graph for (src/models/*.cpp, engine 1.0.6).</summary>
    public static readonly HashSet<string> MtpArchs = new(StringComparer.Ordinal)
    {
        "bailingmoe3", "cohere2moe", "deepseek2", "deepseek32", "deepseek4", "glm-dsa", "glm4moe", "glm5-next", "hy_v3", "mellum", "mimo2",
        "nemochonk", "nemotron_h_moe", "qwen35", "qwen35moe", "qwen3next", "qwen4exp", "step35", "xing4_0",
    };

    /// <summary>v9.6: the model can draft for itself: its draft block is in the file, weights and all, and the engine runs it.</summary>
    public static bool MtpAvailable(GgufModelInfo info) =>
        SelfMtpSupported(info) || (info.MtpLayers > 0 && info.HasMtpTensors && info.MtpShardPath == null && MtpArchs.Contains(info.Arch));

    /// <summary>v8.1: GPU plans from this size up use plain device-local VRAM (GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM).</summary>
    public const int LargeVramPlanMib = 3072;

    /// <summary>
    /// The folder on the secondary drive that mirrors this model byte for byte: secondaryDir\&lt;model folder&gt;\ with every model
    /// file present at the same size (or secondaryDir itself if the files sit there directly), on a different drive. Else null.
    /// </summary>
    public static string? FindMirrorDir(GgufModelInfo info, string secondaryDir)
    {
        try
        {
            var files = info.SplitFiles.Count > 0 ? info.SplitFiles : new[] { info.Path };
            string? modelDir = Path.GetDirectoryName(info.Path);
            if (string.IsNullOrEmpty(modelDir) || !Directory.Exists(secondaryDir)) return null;
            string srcRoot = Path.GetPathRoot(Path.GetFullPath(modelDir)) ?? "";
            foreach (string cand in new[] { Path.Combine(secondaryDir, Path.GetFileName(modelDir)), secondaryDir })
            {
                if (!Directory.Exists(cand)) continue;
                if (string.Equals(Path.GetPathRoot(Path.GetFullPath(cand)), srcRoot, StringComparison.OrdinalIgnoreCase)) continue;
                if (string.Equals(Path.GetFullPath(cand).TrimEnd('\\'), Path.GetFullPath(modelDir).TrimEnd('\\'), StringComparison.OrdinalIgnoreCase)) continue;
                bool all = files.All(f =>
                {
                    var m = new FileInfo(Path.Combine(cand, Path.GetFileName(f)));
                    return m.Exists && File.Exists(f) && m.Length == new FileInfo(f).Length;
                });
                if (all) return Path.GetFullPath(cand);
            }
        }
        catch { }
        return null;
    }

    /// <summary>
    /// Qwen4 generation with MTP over the same layout without it (2.4K prompts, 160 new tokens, v6.8.8 engines). CPU path:
    /// 1.12 (built-in) / 1.15 (separate draft) at 8K, 1.13 / 1.14 at 128K; LITE 1.22 / 1.18. GPU Assist with the built-in
    /// MTP: GENERATE 1.28 / 1.17, MAX 1.26 / 1.19 at 8K / 128K; with the separate draft kept on the CPU 1.03-1.08.
    /// </summary>
    public const double QwenMtpCpuGain = 1.13;
    public const double QwenMtpGpuGainDraft = 1.05;

    /// <summary>GPU Assist gain of the built-in MTP: 1.27 up to 8K, 1.18 at 128K (log-linear in the context).</summary>
    public static double QwenMtpGpuGainSelf(int ctx) =>
        1.27 - 0.09 * Math.Clamp(Math.Log2(Math.Max(8192, ctx) / 8192.0) / 4.0, 0.0, 1.5);

    /// <summary>Physical batch of the built-in MTP context: at ub 512 its compute buffer took ~500 MiB of VRAM.</summary>
    public const int QwenMtpUbatch = 64;

    /// <summary>v9.6: the draft block reads the prompt too. Qwen3.6-35B-A3B, 2K tokens: 1663 tok/s in steps of 64, 2770 in steps of 512
    /// (2969 without it), 2805 in steps of 2048. Qwen4 e6 UD-Q3 with an 11K prompt: 1368 -> 3013. Safe's small budget keeps 64.</summary>
    public const int SelfMtpUbatch = 512;

    /// <summary>v9.6: below this many bits a weight the CPU blocks of a model without experts wait for the cores, not for the RAM.</summary>
    public const double LowBitWeights = 4.3;

    /// <summary>v9.6: architectures whose own draft block was measured to pay (the speed with it against without). The others get it
    /// from the tuner only.</summary>
    public static double SelfMtpGain(string arch) => arch switch { "qwen35moe" => 1.34, "qwen35" => 1.25, _ => 1.0 };

    /// <summary>v9.6: speed with a DFlash2 drafter on the card. Muse-Glimmer 1.5 30B, half on the card: text 4.4 -> 7.3 tok/s, code 4.6 -> 19.7.
    /// v9.8.1: that is at 4.8 bits, where the CPU blocks wait for the RAM and check several drafted tokens at the cost of one. Below
    /// <see cref="LowBitWeights"/> they wait for the cores, and every drafted token costs its full time: IQ3_XXS with 35 of 52 blocks on
    /// the card and the drafter 5.0-7.3 tok/s, half of the drafts accepted.</summary>
    public const double DrafterGain = 1.6, DrafterPartGain = 2.6;

    /// <summary>
    /// v9.6: where the CPU computes a part of the blocks, every drafted token costs it time, so a draft ends at the first token the drafter
    /// gives less than this probability. Muse-Glimmer 1.5 30B with 24 of 52 blocks on the card, DFlash drafts of 15, chat replies: 5.7 tok/s without
    /// it, 7.1 at 0.3, 8.9 at 0.5. On the card alone it gains nothing: Qwen4 132 -> 122, Qwen3.6 128 -> 126.
    /// </summary>
    public const double DraftGate = 0.5;

    /// <summary>v9.6: the plan uses the model's own draft block without being asked.</summary>
    public static bool MtpByDefault(GgufModelInfo info) => SelfMtpSupported(info) || (MtpAvailable(info) && SelfMtpGain(info.Arch) > 1.0);

    /// <summary>v9.6: the room a DFlash2 drafter beside a model without experts takes on the card (0: none, or the curated 3B, planned on its own).</summary>
    public static int GpuDrafterMib(GgufModelInfo info, string? draftPath, int ctx = 16384)
    {
        if (IsAssistant(info, draftPath)) return (int)(File.Exists(draftPath) ? new FileInfo(draftPath!).Length >> 20 : 450) + 120;
        if (info.IsMoe || info.Arch == "nanbeige" || string.IsNullOrWhiteSpace(draftPath)) return 0;
        long bytes = File.Exists(draftPath) ? new FileInfo(draftPath).Length : 1_800L << 20;
        return GpuPlanner.DrafterMib(bytes, info.NEmbd);
    }

    /// <summary>v9.6: Gemma 4's own small drafting model ("mtp-gemma-4-12b-it.gguf"), which shares the KV cache of the model it was made for.</summary>
    public static bool IsAssistant(GgufModelInfo info, string? draftPath) => info.Arch == "gemma4" && !string.IsNullOrWhiteSpace(draftPath)
        && Path.GetFileName(draftPath).StartsWith("mtp-", StringComparison.OrdinalIgnoreCase);

    /// <summary>Speed with the assistant: gemma-4-12B in VRAM 52.4 -> 102.7 tok/s, gemma-4-26B-A4B UD-Q3_K_XL in the expert cache
    /// 85.1 -> 117.1. gemma-4-12B with 27 of 48 blocks on the card: 27.4 chatting, 20 after a long text.</summary>
    public const double AssistantGain = 1.85, AssistantMecGain = 1.34, AssistantPartGain = 3.0;

    /// <summary>The tokens a DFlash2 drafter proposes at once: its block but for the first one.</summary>
    public static int DrafterTokens(string draftPath)
    {
        int block = LocalGgufs.DrafterBlock(draftPath);
        return block > 1 ? Math.Clamp(block - 1, 3, 15) : 7;
    }

    /// <summary>Partial generate is offered only when it forecasts at least this much more than the CPU path.</summary>
    public const double PartialDenseMinGain = 1.10;
    public const string PartialDenseNoGainLock = "CPU AS FAST";

    /// <summary>
    /// Partial dense: each block moved to the GPU saves 0.9 of its share of the CPU -> dense-mode difference. Qwen4 e6 at 8K
    /// (2.4K prompt, -t 4): CPU 10.7, all blocks 32.6 tok/s; head + the last 9 / 19 / 23 / 33 of 41 blocks measured
    /// 12.3 / 14.7 / 16.3 / 20.5, this gives 12.4 / 14.9 / 16.2 / 20.9.
    /// </summary>
    public static double PredictPartialDenseTps(double cpuTps, double denseTps, double gpuBlockFrac)
    {
        if (cpuTps <= 0 || denseTps <= cpuTps) return Math.Round(Math.Max(cpuTps, 0.0), 1);
        double msCpu = 1000.0 / cpuTps, msDense = 1000.0 / denseTps;
        return Math.Round(1000.0 / (msCpu - 0.9 * Math.Clamp(gpuBlockFrac, 0.0, 1.0) * (msCpu - msDense)), 1);
    }

    /// <summary>
    /// v9.2.3: decode forecast of an OVERLOAD MAX candidate at the full context, to rank Fast's KV choices: the layer hybrid by
    /// PredictHybridGpuTps, the expert cache by GpuPlanner.EstimateMecDecodeMs, with what Compute uses for them (RAM bandwidth,
    /// the architecture factor, the built-in MTP's gain when every expert layer is in VRAM).
    /// </summary>
    public static Func<GpuPresetInfo, double> MaxDecodeRanker(GgufModelInfo info, HardwareInfo host, GpuInfo gpu, int ctxSize,
        string? draftPath)
    {
        double bw = HostBandwidthGbs(host, MeasuredRig);
        double tf = GpuPlanner.EstimateTflops(gpu.Name, gpu.TotalMib);
        bool selfMtp = SelfMtpSupported(info);
        bool hasDraft = !selfMtp && !string.IsNullOrWhiteSpace(draftPath) && !(info.Arch == "lfm2moe" && ctxSize >= 32768);
        bool qwenMtp = info.Arch == "qwen4exp" && (selfMtp || hasDraft);
        double baseArchEff = info.Arch switch
        {
            "minicpm5_moe" => 1.03,
            "lfm2moe" => hasDraft ? 0.92 : 0.74,
            "flint" => 0.95,
            "qwen4exp" => 0.90,
            _ => hasDraft ? 1.12 : 1.0,
        };
        int mecCpu = Math.Max(0, MecCpuLayers(info, host));
        return p =>
        {
            if (p.Mode == "mec")
            {
                return 1000.0 / Math.Max(1e-3, GpuPlanner.EstimateMecDecodeMs(info, p.CacheMib, tf, ctxSize, p.KvType, mecCpu, bw));
            }
            double f = p.ExpertLayers / (double)Math.Max(1, GpuPlanner.MoeLayersOf(info));
            double gain = qwenMtp && f >= 0.999 ? (selfMtp ? QwenMtpGpuGainSelf(ctxSize) : QwenMtpGpuGainDraft) : 1.0;
            return PredictHybridGpuTps(info, bw, baseArchEff, gain, f, tf, ctxSize, p.KvType).NetTps;
        };
    }

    /// <summary>
    /// Unified first-principles decode model for GPU hybrid mode (identical across all MoE models):
    ///   - CPU routed-expert read + CPU↔GPU handoff scale linearly with (1 - f), the fraction of MoE layers left on CPU.
    ///   - GPU dense weights, GPU routed experts (f * activeRouted / 42% Vulkan MUL_MAT_ID bandwidth), Vulkan per-layer
    ///     dispatch floor (0.14 ms/layer), and GPU KV-cache scan (growing honestly with context) never shrink below hardware limits.
    /// Anchored to RTX 4070 SUPER measurements (MiniCPM5 Q4 14/27L @ 8K: ~46 predicted vs 50.8 measured; Qwen4 Q3 10/41L: ~32 vs 29.6).
    /// </summary>
    private static (double BaseTps, double NetTps, double KvPenaltyTps) PredictHybridGpuTps(
        GgufModelInfo info, double hostBwGbs, double baseArchEff, double mtpGpuGain, double gpuExpertFrac, double tflops, int ctxSize, string kvType)
    {
        double f = Math.Clamp(gpuExpertFrac, 0.0, 1.0);
        double memGbs = GpuPlanner.EstimateMemGbs(tflops);
        double activeRoutedGib = info.RoutedBytes * info.ActiveExpertShare / (1024.0 * 1024 * 1024);
        double cpuRoutedMs = (1.0 - f) * (activeRoutedGib / Math.Max(1.0, hostBwGbs * baseArchEff)) * 1000.0;
        double handoffMs = (1.0 - f) * GpuPlanner.HandoffMsPerLayer * info.LayerRuns;
        double denseGpuMs = GpuPlanner.DenseGpuMib(info) / 1024.0 / memGbs * 1000.0;
        // v8.1 recalibration after the ReBAR spill fix (device-local VRAM, RTX 4070 SUPER, 512-token prompt, no drafts):
        // mneme-1 Q3 all 27 layers 151-157 tok/s (model 157), Q4 all 161-166 (162), Q3 26/27 127 (138), Q4 23/27 92 (98),
        // Qwen4 Q3 23/41 47 (53). v8.0.8 used 0.42 / 0.14 ms, fitted to runs that had silently spilled to shared memory.
        double gpuRoutedMs = f * activeRoutedGib / (memGbs * 0.75) * 1000.0;
        // v9.5.2: with every expert layer in VRAM the fused kernels of engine 1.0.5 leave 0.052 ms a layer (16K, new chat: LFM2-8B-A1B
        // 325.6 tok/s, mneme-1 Q4 191.2; the 5 ms floor of the forecast capped the first at 200)
        bool allInVram = f >= 0.999;
        double kernelFloorMs = (allInVram ? 0.052 : 0.09) * info.LayerRuns;
        double minMs = allInVram ? 2.0 : 5.0;
        // v9.2.3: the scan costs the same whatever the cache type (the x2.5 was fitted on q8_0/q4_0 cells): mneme-1 Q4, all 27
        // layers, 30K of 32K filled, q8_0 131.0 tok/s and q8_0/q4_0 131.1 (two runs each), where the byte count forecast 115.4
        // and 123.7; MiniCPM5 at 8K decoded f16, q8_0 and q8_0/q4_0 equally fast. A smaller cache pays only by the layers it frees.
        double kvGpuMs = HybridKvScanCalib * GpuPlanner.KvMib(info, ctxSize, "q8_0/q4_0") / 1024.0 / memGbs * 1000.0;

        double gain = Math.Max(1.0, mtpGpuGain);
        double baseMs = Math.Max(minMs, (cpuRoutedMs + handoffMs + denseGpuMs + gpuRoutedMs + kernelFloorMs) / gain);
        double netMs = Math.Max(minMs, (cpuRoutedMs + handoffMs + denseGpuMs + gpuRoutedMs + kernelFloorMs + kvGpuMs) / gain);
        double baseTps = Math.Round(1000.0 / baseMs, 1);
        double netTps = Math.Round(1000.0 / netMs, 1);
        return (baseTps, netTps, Math.Round(Math.Max(0.0, baseTps - netTps), 1));
    }

    private static string ResolveBinary(string engineDir, string packagedName, bool preferNoomp)
    {
        string direct = Path.Combine(engineDir, packagedName);
        if (File.Exists(direct)) return direct;

        string buildFolder = preferNoomp ? "build-mnemo-noomp" : "build-mnemo-clang";
        string devExe = packagedName.StartsWith("llama-server", StringComparison.OrdinalIgnoreCase)
            ? "llama-server.exe" : "llama-cli.exe";
        string devPath = Path.Combine(engineDir, buildFolder, "bin", devExe);
        if (File.Exists(devPath)) return devPath;

        return direct;
    }
}

/// <summary>feature detection on the shipped engine binary (cheap byte scan, cached per path+mtime).</summary>
public static class EngineCapabilities
{
    private static readonly Dictionary<string, bool> Cache = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>v9.6: the engine's version as its build writes it ("mnemonic-engine 1.0.6"); its size and date for another build.</summary>
    public static string VersionOf(string exePath)
    {
        try
        {
            if (string.IsNullOrEmpty(exePath) || !File.Exists(exePath)) return "";
            var f = new FileInfo(exePath);
            string key = exePath + "|" + f.LastWriteTimeUtc.Ticks;
            lock (Versions) if (Versions.TryGetValue(key, out string? known)) return known;
            byte[] data = File.ReadAllBytes(exePath);
            int at = data.AsSpan().IndexOf("mnemonic-engine "u8);
            string v = at < 0 ? $"{f.Length}" : new string(System.Text.Encoding.ASCII.GetString(data, at, Math.Min(32, data.Length - at))
                .TakeWhile(c => c is >= ' ' and <= '~' and not '(').ToArray()).Trim();
            lock (Versions) Versions[key] = v;
            return v;
        }
        catch { return ""; }
    }
    private static readonly Dictionary<string, string> Versions = new(StringComparer.OrdinalIgnoreCase);

    public static bool SupportsCacheDisk(string serverExePath) => HasAsciiFlag(serverExePath, "--cache-disk-min-new");

    public static bool HasAsciiFlag(string exePath, string flag)
    {
        try
        {
            if (string.IsNullOrEmpty(exePath) || !File.Exists(exePath)) return false;
            string key = exePath + "|" + File.GetLastWriteTimeUtc(exePath).Ticks + "|" + flag;
            lock (Cache)
            {
                if (Cache.TryGetValue(key, out bool cached)) return cached;
            }
            byte[] needle = System.Text.Encoding.ASCII.GetBytes(flag);
            byte[] data = File.ReadAllBytes(exePath);
            bool found = data.AsSpan().IndexOf(needle) >= 0;
            lock (Cache) Cache[key] = found;
            return found;
        }
        catch
        {
            return false;
        }
    }
}
