using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.5.4: when other programs hold the card, OVERLOAD keeps its VRAM slider, shows what they hold, and says what giving it back
/// brings (NemoChonk 95B with 3.7 of 12 GB free ran on the CPU at 5 tok/s and the page only said "GPU not used").
/// </summary>
public sealed class V954Tests
{
    private const int Card = 12282;
    private readonly ITestOutputHelper _out;
    public V954Tests(ITestOutputHelper output) => _out = output;

    private static HardwareInfo Host(double avail) => new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 79.9, avail, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v954_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB LLAMA_MEC_BORROW";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(int freeMib, double availRam, bool overload = true, int cap = 0) =>
        RunPlanCalculator.Compute(V935Tests.NemoChonk(), Host(availRam), 0.0, "lossless", 65536, null, FakeEngineDir(), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", Card, freeMib, false),
            gpuEnabled: true, gpuPreset: 3, gpuCapMib: cap, overload: overload);

    private void Show(string name, EngineRunPlan p) => _out.WriteLine($"{name}: {p.GpuMode} {p.EstimatedTokPerSec} tok/s, held {p.VramHeld}, free {p.VramFreeMib}, may take {p.VramLiveMaxMib}; "
        + $"card alone {p.VramTokPerSec} ({p.VramNeedMib} MiB), RAM {p.CacheTokPerSec} ({p.CacheRamNeedGib} GB), both {p.FreeTokPerSec} ({p.FreeVramNeedMib} MiB); RAM planned {p.RamTargetGib}");

    [Fact]
    public void WithTheCardHeld_ThePlanSaysWhatGivingItBackBrings()
    {
        var p = Plan(3764, 58.0);
        Show("card held", p);
        Assert.True(p.VramHeld);
        Assert.False(p.Gpu!.Available);              // too little for this model: the CPU runs it
        Assert.Equal(Card, p.Gpu.TotalMib);          // the page still knows the card
        Assert.Equal(3764, p.VramFreeMib);
        Assert.True(p.VramTokPerSec > 3 * p.EstimatedTokPerSec);
        Assert.Equal(0.0, p.FreeTokPerSec);          // the RAM is there
        Assert.Equal(0.0, p.CacheRamNeedGib);

        // the forecast it promises is the plan it gets with that much free
        var free = Plan(p.VramNeedMib, 58.0);
        Show("card free", free);
        Assert.Equal("mec", free.GpuMode);
        Assert.InRange(free.EstimatedTokPerSec, 0.98 * p.VramTokPerSec, 1.02 * p.VramTokPerSec);
        Assert.False(free.VramHeld);
    }

    [Fact]
    public void WithTheCardAndTheRamHeld_BothPartsAreTold()
    {
        var p = Plan(3764, 41.5);
        Show("both held", p);
        Assert.True(p.VramTokPerSec > p.EstimatedTokPerSec);                 // the card alone: the dense plan
        Assert.True(p.FreeTokPerSec > 1.5 * p.VramTokPerSec);                // with the RAM: the expert cache
        Assert.True(p.VramNeedMib < p.FreeVramNeedMib);
        Assert.Equal(p.FreeTokPerSec, p.CacheTokPerSec);                     // the RAM alone brings nothing here
        Assert.InRange(p.CacheRamNeedGib, 48.0, 52.0);

        var card = Plan(p.VramNeedMib, 41.5);
        Show("card given back", card);
        Assert.InRange(card.EstimatedTokPerSec, 0.98 * p.VramTokPerSec, 1.02 * p.VramTokPerSec);
        var both = Plan(p.FreeVramNeedMib, p.CacheRamNeedGib + 0.1);
        Assert.InRange(both.EstimatedTokPerSec, 0.98 * p.FreeTokPerSec, 1.02 * p.FreeTokPerSec);
    }

    [Fact]
    public void ADesktopAndABrowser_DoNotCountAsHolding()
    {
        foreach (int free in new[] { 11515, 11100, 10600 })
        {
            var p = Plan(free, 58.0);
            Assert.False(p.VramHeld);
            Assert.Equal(0.0, p.VramTokPerSec);
            Assert.Equal("mec", p.GpuMode);
        }
        Assert.False(Plan(3764, 58.0, overload: false).VramHeld);   // Safe has its own 2 GB
    }

    [Fact]
    public void TheUsersOwnCeiling_IsKeptInThePromise()
    {
        var whole = Plan(3764, 58.0);
        var capped = Plan(3764, 58.0, cap: 8192);
        Show("own ceiling", capped);
        Assert.True(capped.VramTokPerSec < whole.VramTokPerSec);
        Assert.True(capped.VramNeedMib < whole.VramNeedMib);
    }

    [Theory]
    [InlineData(3764, 11400, true)]     // the render ended
    [InlineData(11400, 3764, true)]     // it began
    [InlineData(3764, 3900, false)]
    [InlineData(3764, 4200, true)]
    [InlineData(11600, 12200, false)]   // above an idle desktop the plan is the same
    public void ANewReadingOfTheCard_MakesANewPlanOnlyWhenItMatters(int before, int now, bool expected) =>
        Assert.Equal(expected, BridgeController.VramPlanChanges(Card, before, now));

    [Fact]
    public void ThePage_KeepsTheSlider_AndDrawsWhatIsHeld()
    {
        string app = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string www = Path.Combine(app, "wwwroot");
        string vram = File.ReadAllText(Path.Combine(www, "vram.js")), stage = File.ReadAllText(Path.Combine(www, "stage.js"));
        Assert.Contains("|| !!st.plan.vramHeld", vram);
        Assert.Contains("GB more VRAM for ~", vram);
        Assert.Contains("ov-range-held", File.ReadAllText(Path.Combine(www, "styles.css")));
        Assert.Contains("si-lane-busy", stage);
        Assert.Contains("missingMemory", stage);
    }

    [Fact]
    public void ThePageGetsTheNumbersItDraws()
    {
        var serialize = typeof(BridgeController).GetMethod("SerializePlan", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
        var p = Plan(3764, 41.5);
        using var held = System.Text.Json.JsonDocument.Parse(System.Text.Json.JsonSerializer.Serialize(serialize.Invoke(null, new object?[] { p, null })));
        var j = held.RootElement;
        Assert.True(j.GetProperty("vramHeld").GetBoolean());
        Assert.Equal(3764, j.GetProperty("vramFreeMib").GetInt32());
        Assert.Equal(p.VramLiveMaxMib, j.GetProperty("vramLiveMaxMib").GetInt32());
        Assert.Equal(p.VramNeedMib, j.GetProperty("vramNeedMib").GetInt32());
        Assert.Equal(p.VramTokPerSec, j.GetProperty("vramTokPerSec").GetDouble());
        Assert.Equal(p.FreeVramNeedMib, j.GetProperty("freeVramNeedMib").GetInt32());
        Assert.Equal(p.FreeTokPerSec, j.GetProperty("freeTokPerSec").GetDouble());
        Assert.Equal(Card, j.GetProperty("gpu").GetProperty("totalMib").GetInt32());

        var cache = Plan(11515, 58.0);
        using var free = System.Text.Json.JsonDocument.Parse(System.Text.Json.JsonSerializer.Serialize(serialize.Invoke(null, new object?[] { cache, null })));
        Assert.Equal(cache.Gpu!.CacheMib, free.RootElement.GetProperty("gpu").GetProperty("cacheMib").GetInt32());
        Assert.True(cache.Gpu.CacheMib > 1000);
    }
}
