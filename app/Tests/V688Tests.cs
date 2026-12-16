using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v6.8.8: Qwen4 drafts with its own MTP block (no separate draft file), its MAX preset may take 2.5 GB, and the forecasts
/// count the MTP gain where the MTP step actually runs.
/// </summary>
public sealed class V688Tests
{
    private static readonly HardwareInfo Ryzen5600Ram80 =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false);

    /// <summary>Qwen4 e6 Q3_K as GgufInspector reads it: block_count 41, blk.40 is the MTP block (nextn_predict_layers 1).</summary>
    private static GgufModelInfo Qwen4E6(int mtpLayers = 1) => new(
        Path: @"D:\models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf",
        SplitFiles: new[] { @"D:\models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf", @"D:\models\qwen4\qwen4_e6_q3k-00002-of-00002.gguf" },
        Arch: "qwen4exp", Name: "Qwen4-35B-A3B", NLayer: 41, NEmbd: 2048,
        NExperts: 256, KTrain: 8, FfnExpDim: 512, NKvHeads: 2, HeadDim: 256,
        TotalBytes: 28_010_274_304L, RoutedBytes: 14_187_233_280L, DenseBytes: 2_302_782_976L,
        LazyBytes: 11_520_258_048L, BlkNextnBytes: 0, ActiveBytesPerTok: 2_396_499_456L,
        HasRouterBias: false, HasAttnNorm: true, KvQ84kBytes: 67_108_864L,
        NAttnLayers: 10, MaxContext: 1048576, MoeLayers: 41, OutputBytes: 417_177_600L, MtpLayers: mtpLayers);

    private static GgufModelInfo MiniCpm5() => new(
        Path: @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
        SplitFiles: new[] { @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" },
        Arch: "minicpm5_moe", Name: "MiniCPM5-15B-A2.5B", NLayer: 28, NEmbd: 2048,
        NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 2, HeadDim: 128,
        TotalBytes: 8_548_434_816L, RoutedBytes: 7_644_119_040L, DenseBytes: 904_315_776L,
        LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_450_000_000L,
        HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L,
        NAttnLayers: 28, MaxContext: 524288, MoeLayers: 27, OutputBytes: 219_340_800L);

    private const string Draft = @"D:\models\qwen4\mtp-Qwen4-35B-A3B-Q4_0.gguf";

    private static string ArgAfter(IReadOnlyList<string> args, string flag)
    {
        int i = args.ToList().IndexOf(flag);
        Assert.True(i >= 0 && i + 1 < args.Count, $"missing {flag}");
        return args[i + 1];
    }

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v688_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-noomp-vulkan.exe", "llama-server-clang-vulkan.exe", "llama-server-noomp.exe", "llama-server-clang.exe" })
            File.WriteAllText(Path.Combine(dir, n), "fake engine LLAMA_N_OUTPUTS_MAX --cache-disk-min-new ngram-mod");
        return dir;
    }

    private static EngineRunPlan Plan(GgufModelInfo m, int ctx, int? preset, string? draft, string dir) => preset == null
        ? RunPlanCalculator.Compute(m, Ryzen5600Ram80, 40.0, "balanced", ctx, draft, dir)
        : RunPlanCalculator.Compute(m, Ryzen5600Ram80, 40.0, "balanced", ctx, draft, dir, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: preset.Value);

    [Fact]
    public void Qwen4DraftsWithItsOwnMtpBlock()
    {
        string dir = FakeEngineDir();
        try
        {
            foreach (int ctx in new[] { 8192, 131072 })
            foreach (int? preset in new int?[] { null, 0, 1, 2, 3 })
            {
                // the separate draft file is no longer needed (or used) when the model carries its MTP block
                foreach (string? draft in new[] { null, Draft })
                {
                    var plan = Plan(Qwen4E6(), ctx, preset, draft, dir);
                    // GENERATE's 1.5 GB holds too few blocks next to the MTP context: it runs without it
                    Assert.Equal(!(plan.Gpu?.MtpOff ?? false), plan.SelfMtp);
                    if (!plan.SelfMtp) { Assert.Equal(2, preset); Assert.DoesNotContain("draft-mtp", plan.BuildServerArgs("127.0.0.1", 11435)); Assert.Null(plan.DraftPath); continue; }
                    Assert.Null(plan.DraftPath);
                    var args = plan.BuildServerArgs("127.0.0.1", 11435);
                    Assert.DoesNotContain("-md", args);
                    Assert.DoesNotContain("-devd", args);
                    Assert.Equal("draft-mtp", ArgAfter(args, "--spec-type"));
                    Assert.Equal("1", ArgAfter(args, "--spec-draft-n-max"));
                    Assert.Equal(RunPlanCalculator.QwenMtpUbatch.ToString(), ArgAfter(args, "--spec-draft-n-ubatch"));
                    Assert.Equal("0", plan.EnvVars["LLAMA_MTP_OP_OFFLOAD"]);
                    if (preset != null)
                    {
                        // GENERATE without the MTP (no room next to its blocks) is no faster than the CPU path with it: locked
                        if (preset == 2 && plan.Gpu!.Preset != 2) { Assert.Equal(RunPlanCalculator.PartialDenseNoGainLock, plan.Gpu.Presets![2].Lock); continue; }
                        Assert.Equal(preset, plan.Gpu!.Preset);
                        Assert.True(plan.Gpu.EstVramMib <= GpuPlanner.PresetCap(Qwen4E6(), preset.Value) * GpuPlanner.SafetyFraction,
                            $"{ctx} {preset}: {plan.Gpu.EstVramMib} MiB");
                    }
                }
            }
            // a file without the MTP block keeps the separate draft, in RAM
            var old = Plan(Qwen4E6(mtpLayers: 0), 8192, 3, Draft, dir);
            Assert.False(old.SelfMtp);
            Assert.Equal(Draft, old.DraftPath);
            Assert.Contains("-md", old.BuildServerArgs("127.0.0.1", 11435));
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void OnlyQwen4MaxMayTakeTwoAndAHalfGigabytes()
    {
        var q = Qwen4E6();
        var m = MiniCpm5();
        Assert.Equal(2560, GpuPlanner.HardCap(q));
        Assert.Equal(2048, GpuPlanner.HardCap(m));
        Assert.Equal(new[] { 384, 768, 1536, 2560 }, Enumerable.Range(0, 4).Select(i => GpuPlanner.PresetCap(q, i)).ToArray());
        Assert.Equal(new[] { 384, 768, 1536, 2048 }, Enumerable.Range(0, 4).Select(i => GpuPlanner.PresetCap(m, i)).ToArray());
        foreach (int ctx in new[] { 8192, 32768, 131072 })
        {
            var gq = GpuPlanner.Plan(q, Rtx4070S, true, 3, ctx, 8, true, mnemoKv: ctx > 8192, selfMtp: true);
            var pq = gq.Presets!;
            Assert.All(pq, x => Assert.True(x.Available, $"{ctx} {x.Key}"));
            Assert.False(pq[3].MtpOff, $"{ctx}");   // MAX holds the MTP context next to its blocks
            for (int i = 0; i < 4; i++)
                Assert.True(pq[i].VramMib <= GpuPlanner.PresetCap(q, i) * GpuPlanner.SafetyFraction, $"{ctx} {pq[i].Key} {pq[i].VramMib}");
            // the extra half gigabyte goes to more blocks on the GPU (2 GB kept 27 of 41 at 128K)
            Assert.True(pq[3].VramMib > GpuPlanner.HardCapMib * GpuPlanner.SafetyFraction, $"{ctx} max {pq[3].VramMib}");
            Assert.True(pq[3].DenseLayers == 0 || pq[3].DenseLayers >= 30, $"{ctx} max {pq[3].DenseLayers} blocks");
            Assert.True(gq.MaxMib <= 2560);

            var gm = GpuPlanner.Plan(m, Rtx4070S, true, 3, ctx, 8, true, mnemoKv: ctx > 8192);
            Assert.True(gm.Presets![3].VramMib <= GpuPlanner.HardCapMib * GpuPlanner.SafetyFraction, $"{ctx} MiniCPM5 max");
            Assert.True(gm.MaxMib <= GpuPlanner.HardCapMib);
        }
    }

    [Fact]
    public void MiniCpm5KeepsTheKvOfItsLastLayersInVramAtLongContexts()
    {
        string dir = FakeEngineDir();
        string old = FakeEngineDir();
        try
        {
            // the v6.8.8 engine serves a KV cache split between VRAM (last blocks) and mnemo-kv (the others)
            foreach (var n in new[] { "llama-server-noomp-vulkan.exe", "llama-server-clang-vulkan.exe" })
                File.WriteAllText(Path.Combine(dir, n), "fake engine LLAMA_N_OUTPUTS_MAX --cache-disk-min-new ngram-mod LLAMA_MNEMO_KV_SPLIT LLAMA_KV_GPU_LAYERS");
            var m = MiniCpm5();
            foreach (int ctx in new[] { 32768, 131072 })
            {
                var cpu = Plan(m, ctx, null, null, dir);
                foreach (int preset in new[] { 2, 3 })
                {
                    var plan = Plan(m, ctx, preset, null, dir);
                    var g = plan.Gpu!;
                    Assert.Equal("dense", plan.GpuMode);
                    Assert.True(g.EstVramMib <= GpuPlanner.PresetCap(m, preset) * GpuPlanner.SafetyFraction, $"{ctx} {preset}: {g.EstVramMib}");
                    var args = plan.BuildServerArgs("127.0.0.1", 11435);
                    if (g.KvOnGpu) { Assert.Equal(0, g.KvGpuLayers); continue; }   // 32K MAX: the whole KV cache (q8_0) fits
                    Assert.True(plan.MnemoKvActive);
                    if (g.KvGpuLayers == 0) { Assert.True(ctx == 131072 && preset == 2, $"{ctx} {preset}"); continue; }   // no room left at 128K
                    Assert.InRange(g.KvGpuLayers, GpuPlanner.KvSplitMinLayers, m.NLayer - 1);
                    // every layer computes on the GPU; only the last blocks' KV cache is placed in VRAM
                    Assert.Equal("99", ArgAfter(args, "-ngl"));
                    Assert.Equal("exps=CPU", ArgAfter(args, "-ot"));
                    Assert.Contains("-nkvo", args);
                    Assert.Equal(GpuPlanner.KvSplitType, ArgAfter(args, "-ctk"));
                    Assert.Equal("on", ArgAfter(args, "-fa"));
                    Assert.Equal(g.KvGpuLayers.ToString(), plan.EnvVars["LLAMA_KV_GPU_LAYERS"]);
                    Assert.Equal("1", plan.EnvVars["LLAMA_MNEMO_KV_SPLIT"]);
                    Assert.True(plan.EstimatedTokPerSec > cpu.EstimatedTokPerSec * 1.2, $"{ctx} {preset}");

                    // an engine without it keeps the whole KV cache in RAM
                    var o = Plan(m, ctx, preset, null, old);
                    Assert.Equal(0, o.Gpu!.KvGpuLayers);
                    Assert.Contains("-nkvo", o.BuildServerArgs("127.0.0.1", 11435));
                    Assert.False(o.EnvVars.ContainsKey("LLAMA_MNEMO_KV_SPLIT") || o.EnvVars.ContainsKey("LLAMA_KV_GPU_LAYERS"));
                    Assert.True(plan.EstimatedTokPerSec > o.EstimatedTokPerSec, $"{ctx} {preset}");
                    Assert.True(g.EstVramMib > o.Gpu.EstVramMib);
                }
            }
            // more room, more blocks: MAX keeps the KV of more blocks in VRAM than GENERATE at 128K
            Assert.True(Plan(m, 131072, 3, null, dir).Gpu!.KvGpuLayers > Plan(m, 131072, 2, null, dir).Gpu!.KvGpuLayers);
            // Qwen4 keeps its KV cache in RAM (256 MiB per attention layer at 128K)
            Assert.Equal(0, Plan(Qwen4E6(), 131072, 3, null, dir).Gpu!.KvGpuLayers);
        }
        finally { Directory.Delete(dir, true); Directory.Delete(old, true); }
    }

    [Fact]
    public void Qwen4DownloadsNoSeparateMtpDraft()
    {
        // the model file carries its MTP block (blk.40 + nextn tensors, nextn_predict_layers = 1), used since v6.8.8
        var spec = ModelCatalog.FindSpec("qwen4")!;
        Assert.DoesNotContain(spec.Files, f => f.Role == "draft" || f.FileName.StartsWith("mtp-", StringComparison.OrdinalIgnoreCase));
        Assert.InRange(spec.DownloadGib, spec.Files.Sum(f => f.ExpectedBytes) / 1073741824.0 - 0.05, spec.Files.Sum(f => f.ExpectedBytes) / 1073741824.0 + 0.05);
        foreach (bool e5 in new[] { true, false })
        {
            var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, e5);
            Assert.Null(draft);
            Assert.True(RunPlanCalculator.SelfMtpSupported(info));
        }
    }

    [Fact]
    public void ForecastsFollowTheV688Measurements()
    {
        // v6.8.9 calibration: measured with the app's v6.8.8 plans on a Ryzen 7 5800XT + RTX 4070 SUPER (srv_v688_matrix)
        var host = new HardwareInfo("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
        string dir = FakeEngineDir();
        try
        {
            foreach (var n in new[] { "llama-server-noomp-vulkan.exe", "llama-server-clang-vulkan.exe" })
                File.WriteAllText(Path.Combine(dir, n), "fake engine LLAMA_N_OUTPUTS_MAX --cache-disk-min-new ngram-mod LLAMA_MNEMO_KV_SPLIT LLAMA_KV_GPU_LAYERS");
            EngineRunPlan P(GgufModelInfo m, double ram, int ctx, int preset) =>
                RunPlanCalculator.Compute(m, host, ram, "balanced", ctx, null, dir, mnemoKvRamFrac: 0.20, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: preset);
            var m = MiniCpm5();
            var q = Qwen4E6();
            // CFG showed MiniCPM5's GENERATE above MAX at 32K (32.9 vs 31.9) while MAX measured 39.7 and GENERATE 34.1
            Assert.True(P(m, 20.0, 32768, 3).EstimatedTokPerSec > P(m, 20.0, 32768, 2).EstimatedTokPerSec);
            foreach (var (model, ram, ctx, preset, measured) in new (GgufModelInfo, double, int, int, double)[]
            {
                // v8.1.2: Qwen4 at 128K re-measured with v8.1.1 engines (Turbo, KV in RAM, 120K filled): 21.1 tok/s, its mnemo-kv
                // attention on the CPU costing ~14 ms per token there (v6.8.8 had 24.9 for this plan)
                (m, 20.0, 8192, 2, 39.5), (m, 20.0, 32768, 3, 39.7), (q, 40.0, 8192, 3, 27.7), (q, 40.0, 131072, 3, 21.1),
            })
            {
                double est = P(model, ram, ctx, preset).EstimatedTokPerSec;
                Assert.InRange(est, measured * 0.85, measured * 1.15);
            }
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void TheMtpGainDependsOnWhereTheMtpStepRuns()
    {
        string dir = FakeEngineDir();
        try
        {
            foreach (int ctx in new[] { 8192, 131072 })
            {
                var cpuNo = Plan(Qwen4E6(mtpLayers: 0), ctx, null, null, dir);
                var cpuSelf = Plan(Qwen4E6(), ctx, null, null, dir);
                // measured on the CPU path: 1.12 at 8K, 1.14 at 128K
                Assert.InRange(cpuSelf.EstimatedTokPerSec / cpuNo.EstimatedTokPerSec, 1.08, 1.18);
                foreach (int preset in new[] { 3 })
                {
                    var gNo = Plan(Qwen4E6(mtpLayers: 0), ctx, preset, null, dir);
                    var gSelf = Plan(Qwen4E6(), ctx, preset, null, dir);
                    var gDraft = Plan(Qwen4E6(mtpLayers: 0), ctx, preset, Draft, dir);
                    // the built-in MTP step runs on the GPU with the layers it drafts for; the separate draft stays on the CPU
                    Assert.True(gSelf.EstimatedTokPerSec > gDraft.EstimatedTokPerSec, $"{ctx} {preset}");
                    Assert.True(gDraft.EstimatedTokPerSec >= gNo.EstimatedTokPerSec * 0.97, $"{ctx} {preset}");
                    // and GPU Assist with the built-in MTP stays ahead of the CPU path with it (the planner's CPU AS FAST gate)
                    Assert.True(gSelf.EstimatedTokPerSec > cpuSelf.EstimatedTokPerSec * 1.15, $"{ctx} {preset}: {gSelf.EstimatedTokPerSec} vs {cpuSelf.EstimatedTokPerSec}");
                }
            }
        }
        finally { Directory.Delete(dir, true); }
    }
}
