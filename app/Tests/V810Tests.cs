using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v8.1.0: the engine gets the CPU it needs (threads by core count, no core mask below 12 cores, no EcoQoS), Safe keeps a
/// model that fits whole in RAM, OVERLOAD is never below Safe, GPU plans use plain device-local VRAM (no ReBAR spill), and
/// the model's own recommended sampling is read from GGUF.
/// </summary>
public sealed class V810Tests
{
    // Maxim's laptop: i5-10400H 4C/8T, 16 GB DDR4-2933, ~9 GB available
    private static readonly HardwareInfo Laptop = new("Intel Core i5-10400H", 4, 8, 15.8, 9.0, 43, "DDR4", 2933, @"C:\", 60.0, false);
    private static readonly HardwareInfo Dev = new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 79.9, 60.0, 25, "DDR4", 3200, @"D:\", 250.0, false);
    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 9300, false);

    private static GgufModelInfo Mneme1Q3() => new(
        Path: @"D:\models\mneme1\mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf",
        SplitFiles: new[] { @"D:\models\mneme1\mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf" },
        Arch: "minicpm5_moe", Name: "mneme-1 Preview", NLayer: 28, NEmbd: 2048,
        NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 2, HeadDim: 128,
        TotalBytes: 7_700_000_000L, RoutedBytes: 6_442_450_944L, DenseBytes: 1_256_277_000L,
        LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_675_000_000L,
        HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L,
        NAttnLayers: 28, MaxContext: 524288, MoeLayers: 27, OutputBytes: 219_340_800L,
        SamplingTemp: 1.0, SamplingTopP: 0.95);

    [Theory]
    [InlineData(2, 2)]
    [InlineData(4, 4)]
    [InlineData(6, 4)]
    [InlineData(8, 4)]
    [InlineData(12, 5)]
    [InlineData(16, 6)]
    public void Threads_UseEveryCoreOnSmallCpus_AndSaturateAtFourOnDesktops(int physical, int expected)
    {
        Assert.Equal(expected, HardwareProbe.ComputeRecommendedThreads(physical, narrowExperts: true));
        Assert.Equal(expected, HardwareProbe.ComputeRecommendedThreads(physical, narrowExperts: false));
    }

    [Fact]
    public void AffinityMask_OnlyOnTwelveCoresAndUp()
    {
        Assert.Equal((nint)0, HardwareProbe.ComputeBackgroundAffinityMask(4, 8, 4));
        Assert.Equal((nint)0, HardwareProbe.ComputeBackgroundAffinityMask(8, 16, 4));
        Assert.Equal((nint)0, HardwareProbe.ComputeBackgroundAffinityMask(6, 12, 4));
        Assert.NotEqual((nint)0, HardwareProbe.ComputeBackgroundAffinityMask(16, 32, 6));
    }

    [Fact]
    public void SafeRam_KeepsAWholeModelInRam_WhenItFitsWithRoomToSpare()
    {
        // mneme-1 Q3 on the laptop: 7.5 GiB of 9.0 available -> whole model (v8.0.8: 6.8 GiB and 12% of experts from SSD)
        Assert.Equal(7.5, HardwareProbe.ComputeRecommendedRamGib(15.8, 9.0, 2.3, 7.5));
        Assert.True(HardwareProbe.FitsWholeInRam(15.8, 9.0, 7.5));
        // a busy laptop (7 GiB available): back to the old headroom rule
        Assert.False(HardwareProbe.FitsWholeInRam(15.8, 7.0, 7.5));
        Assert.Equal(4.8, HardwareProbe.ComputeRecommendedRamGib(15.8, 7.0, 2.3, 7.5));
        // Qwen4 Q3 (16.2 GiB) never "fits" a 16 GB laptop
        Assert.False(HardwareProbe.FitsWholeInRam(15.8, 9.0, 16.2));
    }

    [Fact]
    public void Overload_OnACpuOnlyLaptop_IsNeverBelowSafe()
    {
        var info = Mneme1Q3();
        var safe = RunPlanCalculator.Compute(info, Laptop, 0.0, "lossless", 4096, null, @"C:\engine");
        var ov = RunPlanCalculator.Compute(info, Laptop, 0.0, "lossless", 4096, null, @"C:\engine", overload: true);
        Assert.True(ov.RamTargetGib >= safe.RamTargetGib - 0.01, $"overload {ov.RamTargetGib} < safe {safe.RamTargetGib}");
        Assert.Equal(0, safe.PoolMb);   // whole model in RAM: no SSD expert pool
        Assert.Equal(4, safe.Threads);  // all four cores of the i5-10400H
    }

    [Fact]
    public void LargeGpuPlans_UseDeviceLocalVram_SmallOnesKeepReBar()
    {
        var info = Mneme1Q3();
        var big = RunPlanCalculator.Compute(info, Dev, 0.0, "lossless", 4096, null, @"C:\engine", gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
        var gen = RunPlanCalculator.Compute(info, Dev, 0.0, "lossless", 4096, null, @"C:\engine", gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
        var cpu = RunPlanCalculator.Compute(info, Dev, 0.0, "lossless", 4096, null, @"C:\engine");
        if (big.Gpu is { Enabled: true } && big.Gpu.EstVramMib >= RunPlanCalculator.LargeVramPlanMib)
        {
            Assert.Equal("1", big.EnvVars["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"]);
        }
        if (gen.Gpu is { Enabled: true } && gen.Gpu.EstVramMib < RunPlanCalculator.LargeVramPlanMib)
        {
            Assert.False(gen.EnvVars.ContainsKey("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"));
        }
        Assert.False(cpu.EnvVars.ContainsKey("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"));
    }

    [Fact]
    public void MirrorDir_IsOnlyAnIdenticalCopyOnAnotherDrive()
    {
        string root = Path.Combine(Path.GetTempPath(), "mn_mirror_" + Guid.NewGuid().ToString("N"));
        string a = Path.Combine(root, "models", "mneme1"), b = Path.Combine(root, "second", "mneme1");
        Directory.CreateDirectory(a); Directory.CreateDirectory(b);
        try
        {
            string fa = Path.Combine(a, "m.gguf");
            File.WriteAllBytes(fa, new byte[4096]);
            File.WriteAllBytes(Path.Combine(b, "m.gguf"), new byte[4096]);
            var info = Mneme1Q3() with { Path = fa, SplitFiles = new[] { fa } };
            // same drive as the model: a copy there would not add a second drive's bandwidth
            Assert.Null(RunPlanCalculator.FindMirrorDir(info, Path.Combine(root, "second")));
            Assert.Null(RunPlanCalculator.FindMirrorDir(info, Path.Combine(root, "missing")));
        }
        finally { Directory.Delete(root, true); }
    }

    [Fact]
    public void RigCalibrator_GuessesChannelsFromLocators()
    {
        var two = new[]
        {
            new MemoryModuleInfo("ChannelA-DIMM0", "BANK 0", 8, 3200, 2933, "x"),
            new MemoryModuleInfo("ChannelB-DIMM0", "BANK 2", 8, 3200, 2933, "x"),
        };
        var one = new[] { new MemoryModuleInfo("ChannelA-DIMM0", "BANK 0", 16, 3200, 2933, "x") };
        Assert.Equal(2, RigCalibrator.GuessChannels(two));
        Assert.Equal(1, RigCalibrator.GuessChannels(one));
        Assert.Equal(0, RigCalibrator.GuessChannels(Array.Empty<MemoryModuleInfo>()));
    }
}
