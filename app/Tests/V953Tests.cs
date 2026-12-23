using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.5.3: when other programs hold the RAM the expert cache needs, the plan says how much is missing and what it would give
/// (NemoChonk 95B on 80 GB with 44.4 GB free ran a layer hybrid at 18 tok/s and nothing on the screen said why).
/// </summary>
public sealed class V953Tests
{
    private readonly ITestOutputHelper _out;
    public V953Tests(ITestOutputHelper output) => _out = output;

    private static HardwareInfo Host(double total, double avail) =>
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, total, avail, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v953_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB LLAMA_MEC_BORROW";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(HardwareInfo host, double ramTarget = 0.0, int ctx = 131072, bool overload = true) =>
        RunPlanCalculator.Compute(V935Tests.NemoChonk(), host, ramTarget, "lossless", ctx, null, FakeEngineDir(), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 12282, 11100, false),
            gpuEnabled: true, gpuPreset: 3, overload: overload);

    [Fact]
    public void WithTooLittleFreeRam_ThePlanSaysWhatIsMissing_AndWhatItWouldGive()
    {
        var p = Plan(Host(79.9, 44.4));
        _out.WriteLine($"{p.GpuMode} {p.EstimatedTokPerSec} tok/s, prompt {p.Gpu?.EstPrefillTps}; cache needs {p.CacheRamNeedGib} of {p.CacheRamFreeGib}: {p.CacheTokPerSec}, prompt {p.CachePromptTps}");
        Assert.NotEqual("mec", p.GpuMode);
        Assert.InRange(p.CacheRamNeedGib, 48.0, 52.0);
        Assert.Equal(44.4, p.CacheRamFreeGib, 1);
        Assert.True(p.CacheTokPerSec > 1.5 * p.EstimatedTokPerSec);
        Assert.Equal(0.0, p.RamAskedGib);
        Assert.InRange(p.Gpu!.EstPrefillTps, 60.0, 130.0);   // 88-99 measured with the experts on the CPU

        // the forecast it promises is the plan it gets
        var free = Plan(Host(79.9, p.CacheRamNeedGib + 0.1));
        Assert.Equal("mec", free.GpuMode);
        Assert.Equal(p.CacheTokPerSec, free.EstimatedTokPerSec, 1);
        Assert.Equal(0.0, free.CacheRamNeedGib);
    }

    [Fact]
    public void TheSliderInTheMissingPart_KeepsTheWish_AndTheWholeModelsPlan()
    {
        var auto = Plan(Host(79.9, 44.4));
        var asked = Plan(Host(79.9, 44.4), ramTarget: auto.CacheRamNeedGib);
        Assert.Equal(auto.CacheRamNeedGib, asked.RamAskedGib);
        Assert.Equal(asked.RamSliderMaxGib, asked.RamTargetGib, 2);
        Assert.Equal(auto.GpuMode, asked.GpuMode);
        Assert.Equal("mec", Plan(Host(79.9, 58.0), ramTarget: auto.CacheRamNeedGib).GpuMode);
    }

    [Fact]
    public void NoPromise_WhereRamIsNotTheReason()
    {
        Assert.Equal(0.0, Plan(Host(79.9, 44.4), overload: false).CacheRamNeedGib);
        Assert.Equal(0.0, Plan(Host(48.0, 40.0)).CacheRamNeedGib);   // 45 GB of experts never fit this PC
    }

    [Theory]
    [InlineData(false, true, 49.9, 44.4, 58.0, true)]    // a program closed: the cache fits now
    [InlineData(false, true, 49.9, 44.4, 46.0, true)]    // closer: the missing part changed
    [InlineData(false, true, 49.9, 44.4, 44.6, false)]
    [InlineData(true, false, 49.9, 58.0, 45.0, true)]    // a program opened: it no longer fits
    [InlineData(true, false, 49.9, 58.0, 49.6, false)]   // at the edge: no flapping
    [InlineData(false, false, 49.9, 44.4, 58.0, false)]  // the cache is not waiting for RAM
    public void ANewReadingOfTheRam_MakesANewPlanOnlyWhenItMatters(bool runs, bool waits, double need, double before, double now, bool expected) =>
        Assert.Equal(expected, BridgeController.RamPlanChanges(runs, waits, need, before, now));

    [Fact]
    public void ThePage_DrawsTheMissingPart_AndAsksForTheRam()
    {
        string app = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string js = File.ReadAllText(Path.Combine(app, "wwwroot", "app.js"));
        Assert.Contains("id=\"sl-short\"", File.ReadAllText(Path.Combine(app, "wwwroot", "index.html")));
        Assert.Contains("1.5px dashed var(--red)", File.ReadAllText(Path.Combine(app, "wwwroot", "styles.css")));
        Assert.Contains("cmd: \"check_ram\"", js);
        Assert.Contains("GB more RAM for ~", js);
        Assert.Contains("case \"check_ram\":", File.ReadAllText(Path.Combine(app, "Tray", "BridgeController.cs")));
        Assert.Contains("si-cache-line", File.ReadAllText(Path.Combine(app, "wwwroot", "stage.js")));
    }
}
