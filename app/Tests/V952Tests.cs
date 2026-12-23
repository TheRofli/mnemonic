using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.5.2: the expert cache for NemoChonk under a 6 GB limit, no draft block on small banks, and a forecast fitted to the
/// speeds measured with engine 1.0.5.
/// </summary>
public sealed class V952Tests
{
    private readonly ITestOutputHelper _out;
    public V952Tests(ITestOutputHelper output) => _out = output;

    private const long MiB = 1024L * 1024;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v952_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB LLAMA_MEC_BORROW";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static GgufModelInfo Qwen4() =>
        ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4").Item1;

    private static EngineRunPlan Plan(GgufModelInfo info, int capMib = 0, int ctx = 16384) =>
        RunPlanCalculator.Compute(info, Host80G, 0.0, "lossless", ctx, null, FakeEngineDir(), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 12282, 11100, false),
            gpuEnabled: true, gpuPreset: 3, gpuCapMib: capMib, overload: true);

    [Fact]
    public void NemoChonk_Under6Gb_TakesTheExpertCacheForItsPrompts()
    {
        var p = Plan(V935Tests.NemoChonk(), 6144);
        _out.WriteLine($"{p.GpuMode} cache {p.Gpu?.CacheMib} ub {p.Gpu?.Ubatch} est {p.EstimatedTokPerSec} prompt {p.Gpu?.EstPrefillTps}");
        Assert.Equal("mec", p.GpuMode);
        Assert.InRange(p.Gpu!.CacheMib, GpuPlanner.MecTinyBanksMib, GpuPlanner.MecMinBanksMib(p.Info));
        Assert.Equal(1024, p.Gpu.Ubatch);
        Assert.InRange(p.EstimatedTokPerSec, 17.0, 23.0);   // measured 19.8
        Assert.NotEqual("mec", Plan(V935Tests.NemoChonk(), 5120).GpuMode);
    }

    [Fact]
    public void SmallBanks_RunWithoutTheDraftBlock()
    {
        bool lastOn = false;
        foreach (int cap in new[] { 4608, 5120, 6144, 8192, 0 })
        {
            var p = Plan(Qwen4(), cap);
            var args = p.BuildServerArgs("127.0.0.1", 1).ToList();
            _out.WriteLine($"cap {cap}: {p.GpuMode} cache {p.Gpu!.CacheMib} mtp {p.SelfMtp} batch {p.PromptBatch} est {p.EstimatedBaseTokPerSec} -> {p.EstimatedTokPerSec}");
            if (p.GpuMode != "mec") continue;
            Assert.Equal(p.SelfMtp, args.Contains("draft-mtp"));
            Assert.Equal(!p.SelfMtp, p.Gpu.MtpOff);
            Assert.True(p.SelfMtp || !lastOn, "more VRAM took the draft away again");
            lastOn = p.SelfMtp;
        }
        Assert.True(lastOn);
        Assert.False(Plan(Qwen4(), 5120).SelfMtp);
    }

    /// <summary>Engine 1.0.5 on an RTX 4070 SUPER, 23 December 2026: 16 chat replies of 256 tokens a model, tokens per second.</summary>
    [Theory]
    [InlineData("gpt-oss", 24, 24, 32, 4, 9707, 1555, 6496, 129.5)]
    [InlineData("qwen3moe", 48, 48, 128, 8, 15888, 831, 6016, 108.7)]
    [InlineData("deepseek2", 47, 46, 64, 4, 15168, 1302, 5280, 72.3)]
    [InlineData("granitehybrid", 40, 40, 72, 10, 14904, 2533, 6400, 30.9)]
    [InlineData("nemochonk", 40, 28, 512, 10, 45696, 4416, 4160, 42.5)]
    [InlineData("nemochonk", 40, 28, 512, 10, 45696, 4416, 2048, 35.2)]
    [InlineData("nemochonk", 40, 28, 512, 10, 45696, 4416, 1184, 30.0)]
    [InlineData("nemochonk", 40, 28, 512, 10, 45696, 4416, 800, 23.4)]
    [InlineData("nemochonk", 40, 28, 512, 10, 45696, 4416, 256, 19.8)]
    public void TheForecast_MatchesTheMeasuredSpeeds(string arch, int layers, int moe, int nexp, int k, int routedMib, int denseMib, int cacheMib, double measured)
    {
        var info = Qwen4() with
        {
            Arch = arch, NLayer = layers, MoeLayers = moe, NExperts = nexp, KTrain = k, RoutedBytes = routedMib * MiB, MtpLayers = 0,
        };
        // the dense weights of the preview differ from the file's: put the measured file's in their place
        double tf = GpuPlanner.EstimateTflops("NVIDIA GeForce RTX 4070 SUPER", 12282);
        var s = GpuPlanner.EstimateMecDecodeSplit(info, cacheMib, tf, 512, "f16");
        double dense = denseMib / 1024.0 / (GpuPlanner.EstimateMemGbs(tf) / 1.073741824) * 1000.0;
        double tps = 1000.0 / (s.TotalMs - s.DenseMs - s.KvMs + dense);
        _out.WriteLine($"{arch} {cacheMib} MiB: forecast {tps:F1}, measured {measured}, hits {s.HitRate:P0}");
        Assert.InRange(tps, measured * 0.88, measured * 1.12);
    }

    [Fact]
    public void TheForecast_StartsFromANewChat_AndFallsAsTheContextFills()
    {
        var p = Plan(Qwen4());
        Assert.True(p.EstimatedBaseTokPerSec > p.EstimatedTokPerSec);
        double at128 = Plan(Qwen4(), ctx: 131072).EstimatedTokPerSec;
        Assert.True(at128 < p.EstimatedTokPerSec);
    }
}
