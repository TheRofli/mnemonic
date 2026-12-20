using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v6.7 GPU Assist: device probe parsing, VRAM planning, launch arguments, GPU IdleBoost decisions.</summary>
public sealed class V67GpuTests
{
    private static readonly HardwareInfo Ryzen5600 =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 10.5, 34, "DDR4", 3200, @"D:\", 120.0, false);

    private static GgufModelInfo MiniCpm5() => new(
        Path: @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
        SplitFiles: new[] { @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" },
        Arch: "minicpm5_moe", Name: "MiniCPM5-15B-A2.5B", NLayer: 28, NEmbd: 2048,
        NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 2, HeadDim: 128,
        TotalBytes: 8_560_000_000L, RoutedBytes: 7_660_000_000L, DenseBytes: 880_000_000L,
        LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_450_000_000L,
        HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L,
        NAttnLayers: 28, MaxContext: 524288);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false);
    private static readonly GpuInfo Gtx1650 = new(0, "NVIDIA GeForce GTX 1650", 4096, 3800, false);

    private static string ArgAfter(IReadOnlyList<string> args, string flag)
    {
        int i = args.ToList().IndexOf(flag);
        Assert.True(i >= 0 && i + 1 < args.Count, $"missing {flag}");
        return args[i + 1];
    }

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v67_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-noomp-vulkan.exe", "llama-server-clang-vulkan.exe", "llama-server-noomp.exe", "llama-server-clang.exe" })
            File.WriteAllText(Path.Combine(dir, n), "fake engine LLAMA_N_OUTPUTS_MAX --cache-disk-min-new ngram-mod");
        return dir;
    }

    [Fact]
    public void ListDevicesOutputIsParsedAndTheDiscreteCardIsPicked()
    {
        string output = "Available devices:\r\n  Vulkan0: Intel(R) UHD Graphics 770 (8064 MiB, 7900 MiB free)\r\n" +
                        "  Vulkan1: NVIDIA GeForce RTX 4070 SUPER (11997 MiB, 11229 MiB free)\r\n";
        var devs = GpuProbe.ParseListDevices(output);
        Assert.Equal(2, devs.Count);
        Assert.True(devs[0].IsIntegrated);
        Assert.False(devs[1].IsIntegrated);
        var best = GpuProbe.PickBest(devs);
        Assert.NotNull(best);
        Assert.Equal(1, best!.Index);
        Assert.Equal(11997, best.TotalMib);
        Assert.Null(GpuProbe.PickBest(GpuProbe.ParseListDevices("Available devices:\n")));
        Assert.True(GpuProbe.IsIntegratedName("AMD Radeon(TM) Graphics"));
        Assert.False(GpuProbe.IsIntegratedName("AMD Radeon RX 6600"));
    }

    [Fact]
    public void LockedWithoutVulkanEngineGpuOrDiscreteCard()
    {
        var info = MiniCpm5();
        Assert.Equal("ENGINE WITHOUT VULKAN", GpuPlanner.Plan(info, Rtx4070S, true, 1, 4096, 8, false).LockReason);
        Assert.Equal("NO VULKAN GPU", GpuPlanner.Plan(info, null, true, 1, 4096, 8, true).LockReason);
        var igpu = new GpuInfo(0, "Intel(R) UHD Graphics 770", 8064, 7900, true);
        var locked = GpuPlanner.Plan(info, igpu, true, 1, 4096, 8, true);
        Assert.False(locked.Available);
        Assert.Equal("INTEGRATED GPU", locked.LockReason);
        Assert.Equal("off", locked.Mode);
    }

    [Fact]
    public void FourPresetsStayUnderTheTwoGigabyteCeiling()
    {
        var info = MiniCpm5();
        var g = GpuPlanner.Plan(info, Rtx4070S, true, 3, 4096, 8, true);
        var p = g.Presets!;
        Assert.Equal(4, p.Count);
        Assert.Equal(new[] { "lite", "prompt", "gen", "max" }, p.Select(x => x.Key).ToArray());
        Assert.Equal(new[] { "stream", "stream", "dense", "dense" }, p.Select(x => x.Mode).ToArray());
        Assert.All(p, x => Assert.True(x.Available, x.Key));
        Assert.All(p, x => Assert.Equal(0, x.ExpertLayers)); // routed experts stay in RAM
        for (int i = 0; i < 4; i++)
            Assert.True(p[i].VramMib <= GpuPlanner.PresetCapMib[i] * GpuPlanner.SafetyFraction, $"{p[i].Key} {p[i].VramMib} MiB");
        for (int i = 1; i < 4; i++) Assert.True(p[i].VramMib > p[i - 1].VramMib, $"preset {i} not larger");
        Assert.Equal(256, p[0].Ubatch);
        Assert.Equal("f16", p[2].KvType);                  // 4K: lossless KV fits in 1.5 GB
        Assert.True(g.MaxMib <= GpuPlanner.HardCapMib);    // a 12 GB card still gets at most 2 GB
        Assert.Equal("dense", g.Mode);
        // calibration points: MiniCPM5 measured 237 / 318 / 630 MiB at ub 128 / 512 / 2048, the estimate stays above them
        Assert.True(GpuPlanner.StreamVramMib(info, 128) >= 237);
        Assert.True(GpuPlanner.StreamVramMib(info, 512) >= 318);
        Assert.True(GpuPlanner.StreamVramMib(info, 2048) >= 630);
        // generate measured 1376 MiB at 4K ub 2048 f16 and 3487 MiB at 128K ub 2048 q8_0/q4_0 (step28)
        Assert.InRange(GpuPlanner.DenseVramMib(info, 4096, 2048, "f16"), 1300, 1500);
        Assert.InRange(GpuPlanner.DenseVramMib(info, 131072, 2048, "q8_0/q4_0"), 3300, 3700);
    }

    [Fact]
    public void LongContextsCompressTheKvOrLockGeneration()
    {
        var info = MiniCpm5();
        var g32 = GpuPlanner.Plan(info, Rtx4070S, true, 3, 32768, 8, true);
        Assert.False(g32.Presets![2].Available);            // 32K: generate does not fit 1.5 GB
        Assert.True(g32.Presets[3].Available);              // max fits 2 GB with compressed KV
        Assert.NotEqual("f16", g32.Presets[3].KvType);
        Assert.Equal(g32.Presets[3].KvType, g32.KvType);
        var g128 = GpuPlanner.Plan(info, Rtx4070S, true, 3, 131072, 8, true);
        Assert.False(g128.Presets![3].Available);           // 128K without mnemo-kv: the KV cache does not fit 2 GB
        Assert.Equal("CONTEXT ≤32K", g128.Presets[3].Lock);  // what unlocks it, not what a plan that does not fit would need
        Assert.True(g128.Presets[3].VramMib <= GpuPlanner.HardCapMib);
        Assert.Equal("stream", g128.Mode);                   // falls back to prompt streaming
        // a 4 GB card gets the same presets; a 2 GB card only the streaming ones
        Assert.True(GpuPlanner.Plan(info, Gtx1650, true, 2, 4096, 8, true).Presets![2].Available);
        var small = new GpuInfo(0, "NVIDIA GeForce GTX 1050", 2048, 1900, false);
        var g2 = GpuPlanner.Plan(info, small, true, 3, 4096, 8, true);
        Assert.True(g2.Presets![1].Available);
        Assert.False(g2.Presets[2].Available);
        // a measured cap below the ceiling shrinks the presets
        var capped = GpuPlanner.Plan(info, Rtx4070S, true, 3, 4096, 8, true, capMib: 1200);
        Assert.True(capped.EstVramMib <= 1200 * GpuPlanner.SafetyFraction);
    }

    [Fact]
    public void LitePresetKeepsMnemoKvAndItsUbatchOnTheVulkanEngine()
    {
        string dir = FakeEngineDir();
        try
        {
            var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "balanced", 4096, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 0);
            Assert.Equal("stream", plan.GpuMode);
            Assert.True(plan.MnemoKvActive);
            Assert.EndsWith("-vulkan.exe", plan.BinaryServerPath);
            var args = plan.BuildServerArgs("127.0.0.1", 11435);
            Assert.Equal("0", ArgAfter(args, "-ngl"));
            Assert.Equal("256", ArgAfter(args, "-ub"));
            Assert.Equal("0", plan.EnvVars["GGML_VK_VISIBLE_DEVICES"]);
            Assert.Equal("80", plan.EnvVars["LLAMA_N_OUTPUTS_MAX"]);
            Assert.DoesNotContain("-ot", args);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void PromptPresetWithMnemoKvStreamsAtUb1024AndScalesThePromptEstimate()
    {
        string dir = FakeEngineDir();
        try
        {
            // v4.3 prompt tiles: ub 1024 is the best streamed ubatch with mnemo-kv (366 vs 292 / 360 tok/s at ub 512 / 2048)
            var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "balanced", 4096, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 1);
            Assert.Equal("stream", plan.GpuMode);
            Assert.True(plan.MnemoKvActive);
            Assert.Equal("1024", ArgAfter(plan.BuildServerArgs("127.0.0.1", 11435), "-ub"));
            Assert.Equal(GpuPlanner.StreamVramMib(MiniCpm5(), 1024), plan.Gpu!.EstVramMib);
            double ratio = plan.Gpu!.EstPrefillTps / plan.Gpu.EstCpuPrefillTps;
            Assert.InRange(ratio, 3.0, 3.4);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void GenerationPresetMovesDenseLayersAndKvToTheGpu()
    {
        string dir = FakeEngineDir();
        try
        {
            var cpu = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 16384, null, dir);
            var dense = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 16384, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 2);
            Assert.Equal("dense", dense.GpuMode);
            Assert.False(dense.MnemoKvActive); // stock F16 KV + flash attention on the GPU
            var args = dense.BuildServerArgs("127.0.0.1", 11435);
            Assert.Equal("99", ArgAfter(args, "-ngl"));
            Assert.Equal("exps=CPU", ArgAfter(args, "-ot"));
            Assert.Equal("on", ArgAfter(args, "-fa"));
            Assert.Equal("q8_0", ArgAfter(args, "-ctk"));  // 16K f16 KV does not fit 1.5 GB: q8_0 (KLD 0.003)
            Assert.Equal("q8_0", ArgAfter(args, "-ctv"));
            Assert.True(dense.Gpu!.EstVramMib <= 1536);
            Assert.True(dense.FixedBytesGib < cpu.FixedBytesGib); // dense weights + KV left RAM
            Assert.True(dense.Gpu!.DecodeTpsGpu > 15.0);
            // the GPU decode estimate at 16K beats the CPU path (measured 26.1 vs 13.7 tok/s with mnemo-kv Balanced)
            Assert.True(dense.EstimatedTokPerSec > cpu.EstimatedTokPerSec);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void MaxPresetUsesCompressedKvUnderTwoGigabytes()
    {
        string dir = FakeEngineDir();
        try
        {
            var max = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "balanced", 32768, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.Equal("dense", max.GpuMode);
            Assert.True(max.Gpu!.EstVramMib <= GpuPlanner.HardCapMib);
            var args = max.BuildServerArgs("127.0.0.1", 11435);
            Assert.Equal("exps=CPU", ArgAfter(args, "-ot"));
            Assert.Equal("q8_0", ArgAfter(args, "-ctk"));
            Assert.False(max.MnemoKvActive);
            var p = max.Gpu.Presets!;
            Assert.True(p[3].DecodeTps > p[1].DecodeTps, $"decode {p[1].DecodeTps} {p[3].DecodeTps}");
            Assert.True(p[1].PromptTps > p[0].PromptTps && p[0].PromptTps > 0);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void SsdModePromptsGainLittle()
    {
        string dir = FakeEngineDir();
        try
        {
            var stream = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 3.0, "lossless", 4096, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 1);
            Assert.True(stream.PoolMb > 0);
            Assert.Equal("stream", stream.GpuMode);
            Assert.True(stream.Gpu!.PrefillSpeedup <= 1.2, $"SSD-mode prompt speedup {stream.Gpu.PrefillSpeedup}");
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void HybridPatternKeepsTheFirstLayersInRam()
    {
        Assert.Equal(@"^blk\.(0|1|2|5|6|7|8)\..*_exps=CPU", EngineRunPlan.HybridCpuExpertsPattern(5, 2));
        Assert.Equal(@"^blk\.(0|28|29|30|31)\..*_exps=CPU", EngineRunPlan.HybridCpuExpertsPattern(28, 27));
        var re = new System.Text.RegularExpressions.Regex(EngineRunPlan.HybridCpuExpertsPattern(28, 14).Split('=')[0]);
        Assert.Matches(re, "blk.13.ffn_up_exps.weight");
        Assert.DoesNotMatch(re, "blk.14.ffn_up_exps.weight");
        Assert.DoesNotMatch(re, "blk.1.attn_q.weight");
        Assert.DoesNotMatch(re, "blk.130.ffn_up_exps.weight");
        Assert.Matches(re, "blk.28.ffn_up_exps.weight"); // an MTP layer after the last block stays in RAM
    }

    [Fact]
    public void VramSpillIsDetectedFromSharedUsage()
    {
        Assert.False(GpuMemoryProbe.Spilled(null, 4671, 4456));
        // live llama-server, MiniCPM5 (RTX 4070 SUPER): shared usage includes the weights left in RAM (pinned host memory)
        Assert.False(GpuMemoryProbe.Spilled((1376, 7530), 1701, 7431));  // generation: everything fit
        Assert.False(GpuMemoryProbe.Spilled((4384, 4562), 4671, 4456));  // max, 11 expert layers: fit
        Assert.True(GpuMemoryProbe.Spilled((5975, 2991), 8181, 938));    // max, 24 layers: 6.0 of 8.2 GB got VRAM
    }

    [Fact]
    public void GpuOffKeepsTheCpuEngineAndArguments()
    {
        string dir = FakeEngineDir();
        try
        {
            var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 4096, null, dir,
                gpu: Rtx4070S, gpuEnabled: false, gpuPreset: 3);
            Assert.Equal("off", plan.GpuMode);
            Assert.True(plan.Gpu!.Available); // available, just not enabled: the CFG toggle is not locked
            Assert.DoesNotContain("-vulkan", plan.BinaryServerPath);
            Assert.False(plan.EnvVars.ContainsKey("GGML_VK_VISIBLE_DEVICES"));
            Assert.Equal("0", ArgAfter(plan.BuildServerArgs("127.0.0.1", 11435), "-ngl"));
            Assert.All(plan.Gpu.Presets!, x => Assert.True(x.PromptTps > 0, x.Key)); // forecasts shown before enabling
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void GpuIdleBoostGivesTheGpuBackWhileTheUserWorksOrPlays()
    {
        Assert.True(GpuIdleBoost.ShouldUseGpu(gpuIdleBoost: false, fullscreenApp: true, foregroundIsThisApp: false, idleMs: 0));
        Assert.False(GpuIdleBoost.ShouldUseGpu(true, fullscreenApp: true, foregroundIsThisApp: true, idleMs: 60_000));
        Assert.False(GpuIdleBoost.ShouldUseGpu(true, false, false, 1_000));
        Assert.True(GpuIdleBoost.ShouldUseGpu(true, false, false, IdleBoost.IdleThresholdMs));
        Assert.True(GpuIdleBoost.ShouldUseGpu(true, false, foregroundIsThisApp: true, idleMs: 0)); // chatting in mnemonic
        Assert.True(GpuIdleBoost.IsFullscreenState(3));
        Assert.False(GpuIdleBoost.IsFullscreenState(5));
    }

    [Fact]
    public void GpuSettingsDefaultOffAndPersist()
    {
        var s = new AppSettings();
        Assert.False(s.GpuEnabled);
        Assert.True(s.GpuIdleBoost);
        Assert.Equal(1, s.GpuPreset);
        Assert.Equal(1, AppSettings.ValidateGpuPreset(9));
        Assert.Equal(3, AppSettings.ValidateGpuPreset(3));
        s.GpuVramCapMib = 4900;
        s.GpuVramCapUtc = DateTime.UtcNow.AddHours(-2);
        s.GpuVramCapVersion = AppSettings.AppVersion; // v9.3.4: a cap learned by another version is measured again
        Assert.Equal(4900, s.ActiveGpuVramCapMib(DateTime.UtcNow));
        Assert.Equal(0, s.ActiveGpuVramCapMib(DateTime.UtcNow.AddDays(2))); // re-measured after a day
        string path = Path.Combine(Path.GetTempPath(), "mnemo_v67_settings_" + Guid.NewGuid().ToString("N") + ".json");
        try
        {
            s.GpuEnabled = true;
            s.GpuPreset = 3;
            s.GpuIdleBoost = false;
            s.Save(path);
            var back = AppSettings.Load(path);
            Assert.True(back.GpuEnabled);
            Assert.Equal(3, back.GpuPreset);
            Assert.Equal(4900, back.GpuVramCapMib);
            Assert.False(back.GpuIdleBoost);
        }
        finally { File.Delete(path); }
    }
}
