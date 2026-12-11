using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v6.9.1: when the whole model sits in RAM and the full mnemo-kv cache fits too, the cache stays in RAM.</summary>
public sealed class V691Tests
{
    private static readonly HardwareInfo Host =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);

    [Theory]
    [InlineData(32768)]
    [InlineData(131072)]
    public void FullRamPlanKeepsTheWholeKvCacheInRam(int ctx)
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        var full = RunPlanCalculator.Compute(info, Host, 20.0, "balanced", ctx, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.True(full.MnemoKvActive);
        Assert.Equal("1.00", full.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
        Assert.False(full.EnvVars.ContainsKey("LLAMA_MNEMO_KV_MAX_RAM_PAGES"));
        Assert.False(full.EnvVars.ContainsKey("LLAMA_MNEMO_KV_DIR"));
        // the page selection itself is unchanged: only where the cache lives
        Assert.Equal("0.90", full.EnvVars["LLAMA_MNEMO_KV_COV_TARGET"]);

        // weights streamed from the SSD: the RAM budget goes to experts, the cold KV pages stay on disk
        var ssd = RunPlanCalculator.Compute(info, Host, 6.0, "balanced", ctx, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.True(ssd.MnemoKvActive);
        Assert.Equal("0.20", ssd.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
        Assert.Equal("256", ssd.EnvVars["LLAMA_MNEMO_KV_MAX_RAM_PAGES"]);
        Assert.True(full.RamTargetGib >= ssd.RamTargetGib);
    }

    [Fact]
    public void DecodePoolHasOneThreadPerCoreAndStaysOutOfTheCacheKey()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        info = info with { Path = @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" };
        var plan = RunPlanCalculator.Compute(info, Host, 20.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.Equal("8", plan.EnvVars[RunPlanCalculator.DecodeThreadsVar]);

        var six = new HardwareInfo("AMD Ryzen 5 5600 6-Core", 6, 12, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
        var plan6 = RunPlanCalculator.Compute(info, six, 20.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.Equal("6", plan6.EnvVars[RunPlanCalculator.DecodeThreadsVar]);

        // same computation on both hosts: the prompt cache key does not depend on the pool size
        Assert.Equal(Path.GetFileName(plan.PromptCacheDir), Path.GetFileName(plan6.PromptCacheDir));
    }

    [Fact]
    public void KvStaysOnDiskWhenTheHostHasNoRoomForIt()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        var small = new HardwareInfo("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 11.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
        var plan = RunPlanCalculator.Compute(info, small, 9.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        if (!plan.MnemoKvActive) return;
        Assert.NotEqual("1.00", plan.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
    }
}
