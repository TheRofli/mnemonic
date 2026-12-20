using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.3.8: under a VRAM ceiling (the OVERLOAD slider, or what Windows gave the engine last time) engine 1.0.4 gets the ceiling
/// and fits the expert cache's banks under it from what it measures it holds; before, the app asked the plan's banks less
/// 448 MiB, and the plan's estimate of the rest already ran 400-800 MiB high.
/// </summary>
public sealed class V938Tests
{
    private readonly ITestOutputHelper _out;
    public V938Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir(bool cap)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v938_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE"
            + (cap ? " LLAMA_MEC_CAP_MIB" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static GgufModelInfo Qwen4()
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        return q;
    }

    private static EngineRunPlan Plan(string eng, int ctx, int cap) =>
        RunPlanCalculator.Compute(Qwen4(), Host80G, 0.0, "lossless", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, gpuCapMib: cap, overload: true);

    [Fact]
    public void UnderACeiling_TheEngineGetsTheCeiling_AndIsAskedForMoreBanks()
    {
        var p = Plan(FakeEngineDir(cap: true), 16384, 8192);
        _out.WriteLine($"{p.GpuMode} cache {p.Gpu?.CacheMib} {string.Join(";", p.EnvVars.Select(kv => kv.Key + "=" + kv.Value))}");
        Assert.Equal("mec", p.GpuMode);
        Assert.Equal("8192", p.EnvVars[RunPlanCalculator.MecCapVar]);
        // v9.3.9: room for what comes after the banks, the ~830 MiB a long prompt's layer copy sometimes adds included
        Assert.Equal("1152", p.EnvVars[RunPlanCalculator.MecCapReserveVar]);
        int ask = int.Parse(p.EnvVars[RunPlanCalculator.MecVar]);
        // the plan's banks and more: the engine cuts them to what fits under the ceiling
        Assert.True(ask > p.Gpu!.CacheMib, $"ask {ask} vs plan {p.Gpu.CacheMib}");
    }

    [Fact]
    public void UnderACeiling_AnOlderEngine_KeepsTheMargin()
    {
        var p = Plan(FakeEngineDir(cap: false), 16384, 8192);
        Assert.Equal("mec", p.GpuMode);
        Assert.False(p.EnvVars.ContainsKey(RunPlanCalculator.MecCapVar));
        Assert.False(p.EnvVars.ContainsKey(RunPlanCalculator.MecCapReserveVar));
        Assert.Equal(p.Gpu!.CacheMib - RunPlanCalculator.MecCapMarginMib, int.Parse(p.EnvVars[RunPlanCalculator.MecVar]));
    }

    [Fact]
    public void WithoutACeiling_NoCeilingIsPassed()
    {
        var p = Plan(FakeEngineDir(cap: true), 16384, 0);
        Assert.Equal("mec", p.GpuMode);
        Assert.False(p.EnvVars.ContainsKey(RunPlanCalculator.MecCapVar));
    }
}
