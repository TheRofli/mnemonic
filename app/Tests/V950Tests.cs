using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.5: the expert cache reads a prompt in batches of up to 8192 tokens when the engine lends the prompt's buffer to the
/// banks (LLAMA_MEC_BORROW, engine 1.0.5).
/// </summary>
public sealed class V950Tests
{
    private readonly ITestOutputHelper _out;
    public V950Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static string FakeEngineDir(bool borrow)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v950_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB" + (borrow ? " LLAMA_MEC_BORROW" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(bool borrow, int ctx = 16384, int vramMib = 12282, int capMib = 0, bool overload = true)
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        var gpu = new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", vramMib, vramMib - 800, false);
        return RunPlanCalculator.Compute(q, Host80G, 0.0, "lossless", ctx, null, FakeEngineDir(borrow), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: gpu, gpuEnabled: true, gpuPreset: 3, gpuCapMib: capMib, overload: overload);
    }

    private static string Arg(EngineRunPlan p, string name)
    {
        var a = p.BuildServerArgs("127.0.0.1", 11435).ToList();
        return a[a.IndexOf(name) + 1];
    }

    [Fact]
    public void WithBorrowedBanks_APromptIsReadInLargeBatches()
    {
        var p = Plan(true);
        _out.WriteLine($"{p.GpuMode} cache {p.Gpu!.CacheMib} MiB, plan ub {p.Gpu.Ubatch}, prompt batch {p.PromptBatch}");
        Assert.Equal("mec", p.GpuMode);
        Assert.Equal(8192, p.PromptBatch);
        Assert.Equal("8192", Arg(p, "-ub"));
        Assert.Equal("8192", Arg(p, "-b"));
        Assert.Equal((4095L * 1024 * 1024).ToString(), p.EnvVars["GGML_VK_SUBALLOCATION_BLOCK_SIZE"]);
    }

    [Fact]
    public void WithoutThem_TheBatchStays()
    {
        var p = Plan(false);
        Assert.Equal("mec", p.GpuMode);
        Assert.Equal(0, p.PromptBatch);
        Assert.Equal(p.Gpu!.Ubatch.ToString(), Arg(p, "-ub"));
        Assert.Equal("2048", Arg(p, "-b"));
        Assert.False(p.EnvVars.ContainsKey("GGML_VK_SUBALLOCATION_BLOCK_SIZE"));
    }

    [Fact]
    public void AboveA32KContext_TheBatchStays()
    {
        var p = Plan(true, ctx: 131072);
        Assert.Equal(0, p.PromptBatch);
    }

    [Theory]
    [InlineData(5120)]
    [InlineData(6144)]
    [InlineData(8192)]
    [InlineData(10240)]
    public void UnderAVramLimit_TheBanksKeepTheirShare(int cap)
    {
        var p = Plan(true, capMib: cap);
        _out.WriteLine($"cap {cap}: {p.GpuMode} cache {p.Gpu?.CacheMib} MiB, plan ub {p.Gpu?.Ubatch}, prompt batch {p.PromptBatch}");
        if (p.PromptBatch == 0) return;
        double left = p.Gpu!.CacheMib - GpuPlanner.MecBatchMibPerToken(p.Info) * (p.PromptBatch - p.Gpu.Ubatch);
        Assert.True(left >= GpuPlanner.MecBatchMinBanks * p.Gpu.CacheMib);
    }

    [Fact]
    public void AModelsOwnDraftBlock_GetsRoomBesideTheBanks()
    {
        var p = Plan(true);
        Assert.True(p.SelfMtp);
        Assert.Equal((1100 + 280 + RunPlanCalculator.MecMtpReserveMib).ToString(), p.EnvVars["LLAMA_MEC_RESERVE_MIB"]);
    }

    /// <summary>v9.5.1: banks for one token's picks in every layer are enough where no plan reaches 5% of the experts.</summary>
    [Fact]
    public void ASmallVramLimit_StillGetsTheExpertCache()
    {
        var full = Plan(true);
        double routedMib = full.Info.RoutedBytes / 1048576.0;
        double min = GpuPlanner.MecMinBanksMib(full.Info);
        Assert.Equal(routedMib * full.Info.KTrain / full.Info.NExperts, min, 1);
        Assert.True(min < GpuPlanner.MecMinFraction * routedMib);
        int below = 0;
        for (int cap = 3584; cap <= 8192; cap += 128)
        {
            var p = Plan(true, capMib: cap);
            if (p.GpuMode != "mec") continue;
            Assert.True(p.Gpu!.CacheMib >= Math.Floor(min / 32.0) * 32.0);
            if (p.Gpu.CacheMib < GpuPlanner.MecMinFraction * routedMib - 32.0) below++;
            if (p.PromptBatch > 0)
                Assert.True(p.Gpu.CacheMib - GpuPlanner.MecBatchMibPerToken(p.Info) * (p.PromptBatch - p.Gpu.Ubatch) >= GpuPlanner.MecBatchMinMib);
        }
        _out.WriteLine($"minimum {min:F0} MiB, plans below 5%: {below}");
        Assert.True(below > 0);
    }
}
