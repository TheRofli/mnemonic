using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.2: mnemo-kv 6.0 mode D (the page caps grow with the context in the Balanced and Lossless plans).
/// </summary>
public sealed class V920Tests
{
    private readonly ITestOutputHelper _out;
    public V920Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);

    private static EngineRunPlan Plan(string mode, int ctx)
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        info = info with { Path = @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" };
        return RunPlanCalculator.Compute(info, Host, 6.0, mode, ctx, null, @"D:\engine", mnemoKvEnabled: true);
    }

    [Theory]
    [InlineData("balanced", 32768, false)]
    [InlineData("balanced", 65536, true)]
    [InlineData("balanced", 131072, true)]
    [InlineData("lossless", 40960, false)]
    [InlineData("lossless", 65536, true)]
    [InlineData("lossless", 131072, true)]
    [InlineData("turbo", 131072, false)]
    public void ModeD_LiftsThePageCapsOnlyWhereTheContextOutgrowsThem(string mode, int ctx, bool expected)
    {
        var p = Plan(mode, ctx);
        if (!p.MnemoKvActive) return;
        bool has = p.EnvVars.TryGetValue(RunPlanCalculator.PageFracVar, out var v);
        _out.WriteLine($"{mode} {ctx / 1024}K: frac {(has ? v : "-")} max {p.EnvVars.GetValueOrDefault("LLAMA_MNEMO_KV_MAX_PAGES")}");
        Assert.Equal(expected, has);
        if (has)
        {
            Assert.Equal(RunPlanCalculator.PageFracModeD, v);
            // 3/32 of the context's pages lifts the fixed cap
            int cap = int.Parse(p.EnvVars["LLAMA_MNEMO_KV_MAX_PAGES"]);
            Assert.True(ctx / 32 * 3 / 32 > cap);
        }
    }

    [Fact]
    public void ModeD_KeepsThePromptCacheKeyOfShortContexts()
    {
        // the key holds every math-affecting mnemo-kv variable; mode D adds one only where it changes the math
        var a = Plan("balanced", 32768);
        var b = Plan("balanced", 131072);
        Assert.DoesNotContain(RunPlanCalculator.PageFracVar, a.EnvVars.Keys);
        Assert.Contains(RunPlanCalculator.PageFracVar, b.EnvVars.Keys);
    }
}
