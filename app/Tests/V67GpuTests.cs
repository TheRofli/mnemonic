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
        Assert.Equal("ENGINE WITHOUT VULKAN", GpuPlanner.Plan(info, Rtx4070S, true, 512, 4096, 8, false).LockReason);
        Assert.Equal("NO VULKAN GPU", GpuPlanner.Plan(info, null, true, 512, 4096, 8, true).LockReason);
        var igpu = new GpuInfo(0, "Intel(R) UHD Graphics 770", 8064, 7900, true);
        var locked = GpuPlanner.Plan(info, igpu, true, 512, 4096, 8, true);
        Assert.False(locked.Available);
        Assert.Equal("INTEGRATED GPU", locked.LockReason);
        Assert.Equal("off", locked.Mode);
    }

    [Fact]
    public void HalfGigabyteStreamsWithTheLargestUbatchThatFits()
    {
        var info = MiniCpm5();
        var g = GpuPlanner.Plan(info, Gtx1650, true, 512, 4096, 8, true);
        Assert.True(g.Available);
        Assert.Equal("stream", g.Mode);
        Assert.Equal(512, g.BudgetMib);
        Assert.True(g.EstVramMib <= 512 * GpuPlanner.SafetyFraction);
        Assert.Equal(1024, g.Ubatch); // measured peak ~416 MiB at ub 1024 on MiniCPM5 (RTX 4070 SUPER)
        Assert.True(g.MinMib <= 300, $"min budget {g.MinMib}");
        Assert.True(g.EstPrefillTps > g.EstCpuPrefillTps);
        // calibration points: MiniCPM5 measured 237 / 318 / 630 MiB at ub 128 / 512 / 2048, the estimate stays above them
        Assert.True(GpuPlanner.StreamVramMib(info, 128) >= 237);
        Assert.True(GpuPlanner.StreamVramMib(info, 512) >= 318);
        Assert.True(GpuPlanner.StreamVramMib(info, 2048) >= 630);
    }

    [Fact]
    public void StreamPlanKeepsMnemeKvAndItsUbatchOnTheVulkanEngine()
    {
        string dir = FakeEngineDir();
        try
        {
            var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "balanced", 4096, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuVramMb: 512);
            Assert.Equal("stream", plan.GpuMode);
            Assert.True(plan.MnemeKvActive);
            Assert.EndsWith("-vulkan.exe", plan.BinaryServerPath);
            var args = plan.BuildServerArgs("127.0.0.1", 11435);
            Assert.Equal("0", ArgAfter(args, "-ngl"));
            Assert.Equal(GpuPlanner.LargestUbatchWithin(MiniCpm5(), 512).ToString(), ArgAfter(args, "-ub"));
            Assert.Equal("0", plan.EnvVars["GGML_VK_VISIBLE_DEVICES"]);
            Assert.Equal("80", plan.EnvVars["LLAMA_N_OUTPUTS_MAX"]);
            Assert.DoesNotContain("-ot", args);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void MnemeKvStreamCapsUbatchAt1024AndScalesThePromptEstimate()
    {
        string dir = FakeEngineDir();
        try
        {
            // v4.3 prompt tiles: ub 1024 is the best streamed ubatch with mneme-kv (366 vs 292 / 360 tok/s at ub 512 / 2048)
            var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "balanced", 4096, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuVramMb: 1024);
            Assert.Equal("stream", plan.GpuMode);
            Assert.True(plan.MnemeKvActive);
            Assert.True(GpuPlanner.LargestUbatchWithin(MiniCpm5(), 1024) > 1024);
            Assert.Equal("1024", ArgAfter(plan.BuildServerArgs("127.0.0.1", 11435), "-ub"));
            Assert.Equal(GpuPlanner.StreamVramMib(MiniCpm5(), 1024), plan.Gpu!.EstVramMib);
            double ratio = plan.Gpu!.EstPrefillTps / plan.Gpu.EstCpuPrefillTps;
            Assert.InRange(ratio, 3.0, 3.4);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void LargeBudgetMovesDenseLayersAndKvToTheGpu()
    {
        string dir = FakeEngineDir();
        try
        {
            var cpu = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 16384, null, dir);
            var dense = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 16384, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuVramMb: 4096);
            Assert.Equal("dense", dense.GpuMode);
            Assert.False(dense.MnemeKvActive); // stock F16 KV + flash attention on the GPU
            var args = dense.BuildServerArgs("127.0.0.1", 11435);
            Assert.Equal("99", ArgAfter(args, "-ngl"));
            Assert.Equal("exps=CPU", ArgAfter(args, "-ot"));
            Assert.Equal("on", ArgAfter(args, "-fa"));
            Assert.True(dense.FixedBytesGib < cpu.FixedBytesGib); // dense weights + KV left RAM
            Assert.True(dense.Gpu!.DecodeTpsGpu > 15.0);
            // the GPU decode estimate at 16K beats the CPU path (measured 26.1 vs 13.7 tok/s with mneme-kv Balanced)
            Assert.True(dense.EstimatedTokPerSec > cpu.EstimatedTokPerSec);
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void GpuOffKeepsTheCpuEngineAndArguments()
    {
        string dir = FakeEngineDir();
        try
        {
            var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 4096, null, dir,
                gpu: Rtx4070S, gpuEnabled: false, gpuVramMb: 1024);
            Assert.Equal("off", plan.GpuMode);
            Assert.True(plan.Gpu!.Available); // available, just not enabled: the CFG toggle is not locked
            Assert.DoesNotContain("-vulkan", plan.BinaryServerPath);
            Assert.False(plan.EnvVars.ContainsKey("GGML_VK_VISIBLE_DEVICES"));
            Assert.Equal("0", ArgAfter(plan.BuildServerArgs("127.0.0.1", 11435), "-ngl"));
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
        Assert.Equal(0, s.GpuVramMb);
        Assert.Equal(0, AppSettings.ValidateGpuVramMb(-5));
        Assert.Equal(128, AppSettings.ValidateGpuVramMb(10));
        string path = Path.Combine(Path.GetTempPath(), "mnemo_v67_settings_" + Guid.NewGuid().ToString("N") + ".json");
        try
        {
            s.GpuEnabled = true;
            s.GpuVramMb = 768;
            s.GpuIdleBoost = false;
            s.Save(path);
            var back = AppSettings.Load(path);
            Assert.True(back.GpuEnabled);
            Assert.Equal(768, back.GpuVramMb);
            Assert.False(back.GpuIdleBoost);
        }
        finally { File.Delete(path); }
    }
}
