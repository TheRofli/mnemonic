using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.4.4: OVERLOAD has its own RAM slider and an SSD slider tied to it; until one moves, the planner chooses as before.
/// </summary>
public sealed class V944Tests
{
    private readonly ITestOutputHelper _out;
    public V944Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v944_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(double ram)
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        return RunPlanCalculator.Compute(q, Host80G, ram, "lossless", 16384, null, FakeEngineDir(), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, overload: true);
    }

    [Fact]
    public void WithoutASetting_ThePlannerChooses()
    {
        var p = Plan(0.0);
        _out.WriteLine($"auto {p.RamTargetGib} of {p.RamMinGib}..{p.RamMaxGib}, slider to {p.RamSliderMaxGib}");
        Assert.False(p.RamManual);
        Assert.True(p.RamSliderMaxGib >= p.RamMinGib && p.RamSliderMaxGib <= p.RamMaxGib);
        Assert.True(p.RamSliderMaxGib <= Host80G.TotalRamGib);
    }

    [Fact]
    public void TheRamSlider_SetsOverloadsRam_AndTheRestComesFromTheSsd()
    {
        var auto = Plan(0.0);
        double want = Math.Round((auto.RamMinGib + auto.RamMaxGib) / 2.0, 1);
        var p = Plan(want);
        _out.WriteLine($"asked {want}, got {p.RamTargetGib}, pool {p.PoolMb} MiB, {p.CachePct}% of the experts in RAM");
        Assert.True(p.RamManual);
        Assert.Equal(want, p.RamTargetGib, 2);
        Assert.True(p.PoolMb > 0);
        Assert.True(p.CachePct < 100.0);
    }

    [Fact]
    public void TheRamSlider_StaysInsideTheModelsRange()
    {
        var low = Plan(0.5);
        var high = Plan(10_000.0);
        Assert.Equal(low.RamMinGib, low.RamTargetGib, 2);
        Assert.Equal(high.RamSliderMaxGib, high.RamTargetGib, 2);
    }

    [Fact]
    public void TheDeck_HasTheRamSsdAndVramSliders_AndAnAutoButton()
    {
        string root = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string www = Path.Combine(root, "wwwroot");
        string js = File.ReadAllText(Path.Combine(www, "app.js"));
        string vram = File.ReadAllText(Path.Combine(www, "vram.js"));
        string css = File.ReadAllText(Path.Combine(www, "styles.css"));
        string bridge = File.ReadAllText(Path.Combine(root, "Tray", "BridgeController.cs"));
        Assert.Contains("set_overload_ram", js);
        Assert.Contains("SSD for the model", vram);
        Assert.Contains("set_overload_auto", vram);
        Assert.Contains("\"ctx ram\" \"ssd vram\"", css);
        Assert.Contains("case \"set_overload_ram\":", bridge);
        Assert.Contains("case \"set_overload_auto\":", bridge);
    }
}
