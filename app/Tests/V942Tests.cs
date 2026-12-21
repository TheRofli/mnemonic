using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v9.4.2: under a VRAM ceiling the app asks engine 1.0.4 for every routed expert, as without one since v9.4.0; the engine
/// fits the banks under the ceiling itself. Before, the plan's banks + 1024 MiB held some models below the ceiling.
/// </summary>
public sealed class V942Tests
{
    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir(bool cap)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v942_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE" + (cap ? " LLAMA_MEC_CAP_MIB" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static (GgufModelInfo, EngineRunPlan) Plan(bool cap, int capMib)
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        var p = RunPlanCalculator.Compute(q, Host80G, 0.0, "lossless", 16384, null, FakeEngineDir(cap), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, gpuCapMib: capMib, overload: true);
        return (q, p);
    }

    [Fact]
    public void UnderACeiling_TheEngineIsAskedForEveryExpert()
    {
        var (q, p) = Plan(cap: true, capMib: 8192);
        Assert.Equal("mec", p.GpuMode);
        Assert.Equal("8192", p.EnvVars[RunPlanCalculator.MecCapVar]);
        int routedMib = (int)Math.Ceiling(q.RoutedBytes / (1024.0 * 1024.0));
        Assert.Equal(routedMib, int.Parse(p.EnvVars[RunPlanCalculator.MecVar]));
    }
}
