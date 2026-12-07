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
    bool MnemeKvActive,
    bool MnemeKvSupported,
    double MnemeKvRamFraction,
    double EstimatedTokPerSec,
    double EstimatedDdr5TokPerSec,
    IReadOnlyDictionary<string, string> EnvVars,
    double EstimatedLosslessTokPerSec = 0.0,
    double EstimatedBalancedTokPerSec = 0.0,
    bool IsInstalled = true,
    double EstimatedTurboTokPerSec = 0.0,
    double EstimatedBaseTokPerSec = 0.0,
    double EstimatedKvPenaltyTokPerSec = 0.0
)
{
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
        return args;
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

    private List<string> BuildBaseArgs()
    {
        var args = new List<string>
        {
            "-m", Info.Path,
            "-ngl", "0",
            "-t", Threads.ToString(),
            "-tb", Threads.ToString(),
            "-c", ContextSize.ToString(),
            "-ub", ContextSize >= 16384 ? "512" : "256",
            "--prio", "-1",
        };
        if (!MnemeKvActive)
        {
            args.Add("-fa");
            args.Add("on");
            if (ContextSize >= 16384)
            {
                args.Add("-ctk");
                args.Add("q8_0");
                args.Add("-ctv");
                args.Add("q8_0");
            }
        }
        if (UseNoomp)
        {
            // --poll 0 eliminates busy-spin DWM stutter AND is faster on Direct I/O MoE!
            args.Add("--poll");
            args.Add("0");
        }
        if (UseNr)
        {
            args.Add("-nr");
        }
        if (PoolMb <= 0)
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
            args.Add("-td");
            args.Add(Threads.ToString());
            args.Add("--spec-type");
            args.Add(DraftSpecType);
            args.Add("--spec-draft-n-max");
            args.Add(DraftNMax.ToString());
            args.Add("--spec-draft-p-min");
            args.Add(DraftPMin.ToString("F1", CultureInfo.InvariantCulture));
        }
        // v6.1 uses per-token Dynamic Tail-Skip (BALANCED) and Cache-Aware Cold Tail-Skip (TURBO) via env vars
        // on the exact same Q4 model (preserving full k_train when tokens need high expert diversity).
        return args;
    }
}

public static class RunPlanCalculator
{
    public const int MnemeKvAutoThreshold = 16384;

    public static EngineRunPlan Compute(
        GgufModelInfo info,
        HardwareInfo host,
        double ramTargetGib,
        string mode,
        int ctxSize,
        string? draftPath,
        string engineDir,
        int? threadsOverride = null,
        bool mnemeKvEnabled = true,
        double mnemeKvRamFrac = 0.20,
        string? mnemeKvDir = null,
        bool isInstalled = true)
    {
        mode = AppSettings.ValidateMode(mode);
        ctxSize = AppSettings.ValidateContextSize(ctxSize);
        mnemeKvRamFrac = AppSettings.ValidateMnemeKvRamFraction(mnemeKvRamFrac);

        bool balancedSupported = info.SupportsBalanced;
        if (!balancedSupported)
        {
            mode = "lossless";
        }

        bool mnemeKvSupported = info.SupportsMnemeKv;
        // v6.2.0: Non-QSA models use Pure-RAM K8V4 at 4K-8K (zero NVMe slab, ~2.3-3.4 ms/tok, ~2x faster than stock Q8_0!),
        // and switch automatically to the user's NVMe tier (20/80 or 35/65) at >=16K.
        bool mnemeKvPureRamShort = mnemeKvEnabled && mnemeKvSupported && ctxSize < MnemeKvAutoThreshold && info.Arch != "qwen4exp";
        bool mnemeKvActive = mnemeKvEnabled && mnemeKvSupported && (ctxSize >= MnemeKvAutoThreshold || mnemeKvPureRamShort);
        double effectiveKvRamFrac = mnemeKvPureRamShort ? 1.00 : mnemeKvRamFrac;

        string? resolvedDraft = !string.IsNullOrWhiteSpace(draftPath) ? draftPath : null;
        string draftType = "";
        int draftN = 0;
        double draftP = 0.0;
        long draftBytes = 0;

        if (resolvedDraft != null)
        {
            draftType = info.Arch == "qwen4exp" ? "draft-mtp"
                : (info.Arch == "lfm2moe" ? "draft-dspark" : "draft-simple");
            (draftN, draftP) = draftType == "draft-mtp" ? (1, 0.0) : (4, 0.5);
            if (File.Exists(resolvedDraft))
            {
                draftBytes = new FileInfo(resolvedDraft).Length;
            }
            else
            {
                draftBytes = draftType == "draft-mtp" ? 860L * 1024 * 1024 : 200L * 1024 * 1024;
            }
        }

        long residentDense = info.DenseBytes + (resolvedDraft != null ? 0L : info.BlkNextnBytes);
        long stockKvBytes = info.ComputeKvBytes(ctxSize, useMnemeKv: false, effectiveKvRamFrac);
        long kvBytes = info.ComputeKvBytes(ctxSize, useMnemeKv: mnemeKvActive, effectiveKvRamFrac);
        long extraCtx = (info.Arch == "qwen4exp" && resolvedDraft != null)
            ? 520L * 1024 * 1024
            : (resolvedDraft != null ? 200L * 1024 * 1024 : 0L);
        long computeOverhead = 320L * 1024 * 1024 + extraCtx;
        long fixedBytes = residentDense + draftBytes + kvBytes + computeOverhead;

        double ramMinGib = info.IsMoe
            ? Math.Round((fixedBytes + 750.0 * 1024 * 1024) / (1024.0 * 1024 * 1024), 2)
            : Math.Round(fixedBytes / (1024.0 * 1024 * 1024), 2);
        double ramMaxGib = Math.Round((fixedBytes + info.RoutedBytes) / (1024.0 * 1024 * 1024), 2);
        if (ramMaxGib < ramMinGib) ramMaxGib = ramMinGib;

        double targetGib = ramTargetGib <= 0.0
            ? HardwareProbe.ComputeRecommendedRamGib(host.TotalRamGib, host.AvailRamGib, ramMinGib, ramMaxGib)
            : Math.Round(Math.Clamp(ramTargetGib, ramMinGib, ramMaxGib), 2);

        int poolMb = 0;
        double cachePct = 100.0;
        if (info.IsMoe)
        {
            long availPoolBytes = (long)(targetGib * 1024.0 * 1024 * 1024) - fixedBytes;
            if (availPoolBytes < (long)(info.RoutedBytes * 0.96))
            {
                poolMb = (int)Math.Max(750L, availPoolBytes / (1024L * 1024L));
                cachePct = Math.Min(100.0, 100.0 * (poolMb * 1024.0 * 1024.0) / Math.Max(1.0, info.RoutedBytes));
            }
        }

        // Golden Rule #3: narrow <=512-row experts with small dense (<1.2 GiB) win with noomp + -nr + -t 4
        bool preferNoomp = info.IsNarrowExperts && (info.DenseBytes < 1300L * 1024 * 1024);
        bool useNr = preferNoomp;
        int threads = threadsOverride is > 0
            ? Math.Clamp(threadsOverride.Value, 1, Math.Max(1, host.LogicalCores - 1))
            : HardwareProbe.ComputeRecommendedThreads(host.PhysicalCores, preferNoomp);

        string suffix = preferNoomp ? "noomp" : "clang";
        string srvBin = ResolveBinary(engineDir, $"llama-server-{suffix}.exe", preferNoomp);
        string cliBin = ResolveBinary(engineDir, $"llama-cli-{suffix}.exe", preferNoomp);

        var env = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["CUDA_VISIBLE_DEVICES"] = "",
        };
        if (!preferNoomp)
        {
            env["KMP_BLOCKTIME"] = "1";
        }

        string prefetchMode = "auto";
        if (info.Arch == "qwen4exp" && resolvedDraft != null)
        {
            prefetchMode = "off";
        }
        else if (info.Arch == "lfm2moe" && resolvedDraft != null)
        {
            prefetchMode = "on";
            env["LLAMA_MOE_SSD_PF_1L"] = "1";
            env["LLAMA_MOE_SSD_PF_K"] = "4";
            env["LLAMA_MOE_SSD_PF_MAX"] = "2";
            env["LLAMA_MOE_SSD_BG_QD"] = "6";
        }

        int kActive = info.KTrain;
        int k2Norm = 0;
        if ((mode == "balanced" || mode == "turbo") && balancedSupported)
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
                    // Verified Turbo-A: 9.4-9.5 tok/s on Q4 inside 7.84 GiB RAM, cold-cache ΔPPL only +0.96%!
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.90";
                    env["LLAMA_MOE_TAIL_MIN_K"] = "5";
                    env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.72";
                    env["LLAMA_MOE_TAIL_COLD_MIN_K"] = "4";
                }
                else if (info.KTrain >= 12)
                {
                    // Safety invariant: keep cold_min_k >= 8 on MiniCPM5 (k_train=16) to preserve clean KLD
                    env["LLAMA_MOE_TAIL_TOPP"] = "0.85";
                    env["LLAMA_MOE_TAIL_MIN_K"] = "8";
                    env["LLAMA_MOE_TAIL_COLD_TOPP"] = "0.78";
                    env["LLAMA_MOE_TAIL_COLD_MIN_K"] = "8";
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

        if (mnemeKvActive)
        {
            env["LLAMA_MNEME_KV"] = "1";
            env["LLAMA_MNEME_KV_QUANT"] = "k8v4";
            env["LLAMA_MNEME_KV_ALPHA"] = "0.25";
            env["LLAMA_MNEME_KV_RAM_FRAC"] = effectiveKvRamFrac.ToString("F2", CultureInfo.InvariantCulture);
            env["LLAMA_MNEME_KV_BUDGET"] = ctxSize < MnemeKvAutoThreshold ? "0.25" : "0.125";
            env["LLAMA_MNEME_KV_DENSE_THRESH"] = "2048";
            env["LLAMA_MNEME_KV_STEP_REUSE"] = "4";
            if (mode == "turbo")
            {
                env["LLAMA_MNEME_KV_ADAPTIVE_TOPP"] = "0.75";
                env["LLAMA_MNEME_KV_MIN_BUDGET"] = "0.04";
            }
            else if (mode == "balanced")
            {
                env["LLAMA_MNEME_KV_ADAPTIVE_TOPP"] = "0.85";
                env["LLAMA_MNEME_KV_MIN_BUDGET"] = "0.05";
            }
            if (effectiveKvRamFrac < 0.999 && !string.IsNullOrWhiteSpace(mnemeKvDir))
            {
                env["LLAMA_MNEME_KV_DIR"] = mnemeKvDir;
            }
        }

        // Calibrated DDR4-3200 / DDR5-5600+ bandwidth + NVMe wait predictor (anchored to live Zen 3 measurements)
        double hostBwGbs = EstimateBandwidthGbs(host.DdrGeneration, host.DdrSpeedMhz);
        double turboBwGbs = host.DdrGeneration.Contains("DDR5", StringComparison.OrdinalIgnoreCase)
            ? Math.Max(hostBwGbs * 1.18, 66.0)
            : 56.0;

        double archEff = info.Arch switch
        {
            "minicpm5_moe" => 1.03, // Narrow 512-row -nr noomp achieves ~22.2 / 25.7 tok/s @ DDR4-3200
            "lfm2moe" => resolvedDraft != null ? 1.08 : 0.85,
            "qwen4exp" => resolvedDraft != null ? 1.16 : 0.90,
            _ => resolvedDraft != null ? 1.12 : 1.0,
        };

        // Effective average experts evaluated per token under Dynamic Tail-Skip (BALANCED) and Cache-Aware Cold Tail-Skip (TURBO)
        double kBalEff = balancedSupported
            ? (info.Arch == "qwen4exp" ? info.KTrain * 0.80 : (info.KTrain >= 12 ? info.KTrain * 0.74 : info.KTrain * 0.78))
            : info.KTrain;
        double kTurboEff = balancedSupported
            ? (info.Arch == "qwen4exp" ? info.KTrain * 0.70 : (info.KTrain >= 12 ? info.KTrain * 0.64 : info.KTrain * 0.68))
            : info.KTrain;
        double turboExtraEff = balancedSupported && info.Arch == "qwen4exp" ? 1.03 : 1.0;

        double kvMsLossless = EstimateKvOverheadMs(info, ctxSize, mnemeKvActive, effectiveKvRamFrac, adaptiveScale: 1.0, hostBwGbs);
        double kvMsBalanced = EstimateKvOverheadMs(info, ctxSize, mnemeKvActive, effectiveKvRamFrac, adaptiveScale: 0.88, hostBwGbs);
        double kvMsTurbo = EstimateKvOverheadMs(info, ctxSize, mnemeKvActive, effectiveKvRamFrac, adaptiveScale: 0.78, hostBwGbs);

        var predLossless = PredictSpeed(
            info, poolMb, cachePct, info.KTrain, hostBwGbs, turboBwGbs, archEff, coldWaitScale: 1.0, kvOverheadMs: kvMsLossless);

        var predBalanced = balancedSupported
            ? PredictSpeed(info, poolMb, cachePct, kBalEff, hostBwGbs, turboBwGbs, archEff, coldWaitScale: 0.88, kvOverheadMs: kvMsBalanced)
            : predLossless;

        var predTurbo = balancedSupported
            ? PredictSpeed(info, poolMb, cachePct, kTurboEff, hostBwGbs, turboBwGbs, archEff * turboExtraEff, coldWaitScale: 0.56, kvOverheadMs: kvMsTurbo)
            : predLossless;

        var activePred = mode == "turbo" ? predTurbo : (mode == "balanced" ? predBalanced : predLossless);

        return new EngineRunPlan(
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
            MnemeKvActive: mnemeKvActive,
            MnemeKvSupported: mnemeKvSupported,
            MnemeKvRamFraction: effectiveKvRamFrac,
            EstimatedTokPerSec: activePred.NetHostTps,
            EstimatedDdr5TokPerSec: activePred.NetTurboTps,
            EnvVars: env,
            EstimatedLosslessTokPerSec: predLossless.NetHostTps,
            EstimatedBalancedTokPerSec: predBalanced.NetHostTps,
            IsInstalled: isInstalled,
            EstimatedTurboTokPerSec: predTurbo.NetHostTps,
            EstimatedBaseTokPerSec: activePred.BaseHostTps,
            EstimatedKvPenaltyTokPerSec: activePred.KvPenaltyHostTps
        );
    }

    private static double EstimateKvOverheadMs(
        GgufModelInfo info,
        int ctxSize,
        bool mnemeKvActive,
        double mnemeKvRamFrac,
        double adaptiveScale,
        double hostBwGbs)
    {
        double bwRatio = Math.Clamp(30.5 / Math.Max(16.0, hostBwGbs), 0.35, 2.0);
        double kvBytesPerTokFp16 = 2.0 * info.EffectiveAttnLayers * Math.Max(1, info.NKvHeads) * Math.Max(64, info.HeadDim) * 2.0;
        double layerScale = info.EffectiveAttnLayers / 28.0;
        double ctxScale32k = ctxSize / 32768.0;

        if (!mnemeKvActive)
        {
            // Stock llama.cpp dense KV scan (f16 <= 8K, Q8_0 >= 16K; Qwen4 Native QSA caps active cells to ~2048)
            if (info.Arch == "qwen4exp")
            {
                double qsaStockMs = ctxSize <= 4096 ? 2.5 : (4.0 + 18.0 * ctxScale32k);
                return Math.Max(1.0, qsaStockMs * bwRatio);
            }
            double scanScale = ctxSize < MnemeKvAutoThreshold ? 1.0 : 0.54;
            double scanGib = (ctxSize * kvBytesPerTokFp16 * scanScale) / (1024.0 * 1024.0 * 1024.0);
            double computeMs = (scanGib / (hostBwGbs * 0.42)) * 1000.0;
            // Nonlinear cache-thrash & attention overhead at 16K-32K (matches MiniCPM5 stock 4K=11.9, 16K=5.7, 32K=3.1 tok/s)
            double densePenalty = 165.0 * Math.Pow(ctxScale32k, 1.15) * layerScale * bwRatio;
            return Math.Max(1.5, computeMs + densePenalty);
        }

        // mneme-kv v3.0 K8V4 (Offset-Binary Q7 + Cooperative ggml-MT + LServe StepReuse=4):
        // Calibrated directly to live DDR4-3200 measurements (step22):
        //   MiniCPM5 (-t 3): 4K=2.3-3.4ms, 16K=8.0-9.3ms (14.5-17.0 tok/s), 32K=12.7-17.6ms (14.1-17.8 tok/s)
        //   Qwen4 QSA (-t 4): 16K=9.3ms (9.1 tok/s), 32K=16.4ms (7.5 tok/s)
        double ramFrac = Math.Clamp(mnemeKvRamFrac, 0.10, 1.0);
        if (info.Arch == "qwen4exp")
        {
            double qsaAttnMs = (9.2 * Math.Pow(Math.Max(0.125, ctxScale32k), 0.90) + 0.4) * bwRatio;
            double qsaNvmeMs = ramFrac >= 0.99 ? 0.0 : (1.0 - ramFrac) * 9.0 * Math.Pow(Math.Max(0.125, ctxScale32k), 0.70);
            double qsaModeScale = adaptiveScale < 0.99 ? 0.94 : 1.0;
            return Math.Max(2.0, (qsaAttnMs + qsaNvmeMs) * qsaModeScale);
        }

        double questComputeMs = (13.0 * Math.Pow(Math.Max(0.125, ctxScale32k), 0.72) + 0.6) * layerScale * adaptiveScale * bwRatio;
        double nvmeWaitMs = ramFrac >= 0.99
            ? 0.0
            : (1.0 - ramFrac) * 3.6 * Math.Pow(Math.Max(0.125, ctxScale32k), 0.65) * Math.Max(0.45, layerScale) * adaptiveScale;
        return Math.Max(1.5, questComputeMs + nvmeWaitMs);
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
            double routedActive = info.RoutedBytes * ((double)info.KTrain / Math.Max(1, info.NExperts));
            double saved = routedActive * (1.0 - kEval / info.KTrain);
            effectiveActiveGib = Math.Max(0.35, (info.ActiveBytesPerTok - saved) / (1024.0 * 1024 * 1024));
        }

        double computeMsHost = (effectiveActiveGib / (hostBwGbs * archEff)) * 1000.0;
        double computeMsTurbo = (effectiveActiveGib / (turboBwGbs * archEff)) * 1000.0;

        double ssdWaitMs = 0.0;
        if (poolMb > 0 && info.IsMoe)
        {
            double activeRoutedGib = (info.RoutedBytes * (kEval / Math.Max(1, info.NExperts))) / (1024.0 * 1024 * 1024);
            double frac = Math.Clamp(cachePct / 100.0, 0.02, 0.99);
            // Empirical hot-set Zipf law: 60% cache -> ~11 ms on MiniCPM5, 39% -> ~22 ms
            double missFactor = info.Arch == "qwen4exp" ? 0.28 : 0.42;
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
