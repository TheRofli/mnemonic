using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.1.1: an engine that guards its expert-cache banks (LLAMA_MEC_RESERVE_MIB) is asked for more than the plan's own
/// estimate; the Control ring's short names; the pixel light field.
/// </summary>
public sealed class V911Tests
{
    private readonly ITestOutputHelper _out;
    public V911Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir(bool guard)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v911_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new LLAMA_MEC_MIB"
            + (guard ? " LLAMA_MEC_RESERVE_MIB" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(GgufModelInfo info, string eng, int ctx = 16384) =>
        RunPlanCalculator.Compute(info, Host80G, 0.0, "turbo", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);

    [Fact]
    public void GuardedEngine_IsAskedForMoreBanksThanThePlan()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, quant: "q4");
        var plain = Plan(info, FakeEngineDir(guard: false));
        var guarded = Plan(info, FakeEngineDir(guard: true));
        Assert.True(plain.Gpu?.ExpertCache == true && guarded.Gpu?.ExpertCache == true);
        int cache = guarded.Gpu!.CacheMib;
        int routed = (int)Math.Ceiling(info.RoutedBytes / (1024.0 * 1024.0));
        _out.WriteLine($"plan {cache} MiB, asked plain {plain.EnvVars[RunPlanCalculator.MecVar]} guarded {guarded.EnvVars[RunPlanCalculator.MecVar]}");
        Assert.Equal(plain.Gpu!.CacheMib, cache);
        Assert.Equal(cache.ToString(), plain.EnvVars[RunPlanCalculator.MecVar]);
        Assert.Equal(Math.Min(cache + RunPlanCalculator.MecGuardExtraMib, routed).ToString(), guarded.EnvVars[RunPlanCalculator.MecVar]);
        // the forecast stays the plan's own: the engine may find less room on another PC
        Assert.Equal(plain.EstimatedTokPerSec, guarded.EstimatedTokPerSec);
    }

    private static string WwwRoot()
    {
        // the sources first (app/wwwroot), then a copy next to the test binaries
        for (var cur = new DirectoryInfo(AppContext.BaseDirectory); cur != null; cur = cur.Parent)
        {
            string src = Path.Combine(cur.FullName, "app", "wwwroot");
            if (File.Exists(Path.Combine(src, "index.html"))) return src;
            string own = Path.Combine(cur.FullName, "wwwroot");
            if (File.Exists(Path.Combine(own, "index.html")) && File.Exists(Path.Combine(cur.FullName, "Mnemonic.App.csproj"))) return own;
        }
        return Path.Combine(AppContext.BaseDirectory, "wwwroot");
    }

    [Fact]
    public void Ring_ShowsShortSideNamesAndSpacesByTheirWidths()
    {
        string root = WwwRoot();
        if (!Directory.Exists(root)) return;
        string app = File.ReadAllText(Path.Combine(root, "app.js"));
        string css = File.ReadAllText(Path.Combine(root, "styles.css"));
        Assert.Contains("function discShortName", app);
        Assert.Contains("measureText", app);
        Assert.Contains("dn-short", css);
        Assert.Contains("html.stage .disc-item:not(.is-center) .disc-name .dn-full { display: none; }", css);
    }

    [Fact]
    public void LightField_IsDitheredAndLoaded()
    {
        string root = WwwRoot();
        if (!Directory.Exists(root)) return;
        string js = File.ReadAllText(Path.Combine(root, "dither.js"));
        Assert.Contains("BAYER", js);
        Assert.DoesNotContain("innerHTML", js);
        Assert.Contains("dither.js", File.ReadAllText(Path.Combine(root, "index.html")));
    }

    [Fact]
    public void Catalog_SubtitlesCarryNoSpeeds()
    {
        foreach (var spec in ModelCatalog.CuratedModels)
        {
            Assert.DoesNotContain("tok/s", spec.Subtitle);
            Assert.DoesNotContain("150+", spec.Subtitle);
        }
    }
}
