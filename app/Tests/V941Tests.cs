using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v9.4.1: GPU runs turn off the engine's Stream-K matmul shaders; on an RTX 4070 SUPER they made long prompts slower
/// (up to 2x) and took up to ~0.8 GB more VRAM. CPU runs pass nothing.
/// </summary>
public sealed class V941Tests
{
    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v941_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(string spec, bool gpu)
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec(spec)!, assumeE5: true, quant: "q4");
        return RunPlanCalculator.Compute(q, Host80G, 0.0, "lossless", 16384, null, FakeEngineDir(), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: gpu, gpuPreset: 3, gpuCapMib: 0, overload: false);
    }

    [Theory]
    [InlineData("qwen4")]
    [InlineData("mneme1")]
    public void GpuRuns_TurnStreamKOff(string spec)
    {
        var p = Plan(spec, gpu: true);
        Assert.NotEqual("off", p.GpuMode);
        Assert.Equal("1", p.EnvVars[RunPlanCalculator.StreamKOffVar]);
    }

    [Fact]
    public void CpuRuns_PassNothing()
    {
        var p = Plan("qwen4", gpu: false);
        Assert.False(p.EnvVars.ContainsKey(RunPlanCalculator.StreamKOffVar));
    }
}
