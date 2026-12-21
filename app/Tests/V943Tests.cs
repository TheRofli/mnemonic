using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.4.3: the expert cache's VRAM estimate no longer counts the streaming plans' expert staging next to its own prompt
/// copy, so under a small VRAM limit it fits where the plan picked whole layers.
/// </summary>
public sealed class V943Tests
{
    private readonly ITestOutputHelper _out;
    public V943Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v943_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    [Fact]
    public void TheEstimate_LeavesOutTheStreamingStaging()
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        int staged = GpuPlanner.DenseVramMib(q, 16384, 1024, "f16") + GpuPlanner.MecComputeMib + GpuPlanner.MecPromptCopyMib(q);
        int est = GpuPlanner.MecDenseVramMib(q, 16384, 1024, "f16", 0);
        int batch = (int)Math.Ceiling(0.25 * (1024 - 512) * 16384.0 * 2.0 / (1024.0 * 1024.0));
        Assert.Equal(staged + batch - (int)Math.Floor(2.3 * GpuPlanner.ExpertTensorMib(q)), est);
    }

    [Fact]
    public void UnderA4608Limit_Qwen4Q4_RunsTheExpertCache()
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        var p = RunPlanCalculator.Compute(q, Host80G, 0.0, "lossless", 16384, null, FakeEngineDir(), mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, gpuCapMib: 4608, overload: true);
        _out.WriteLine($"{p.GpuMode} cache {p.Gpu?.CacheMib} ub {p.Gpu?.Ubatch} kv {p.Gpu?.KvType}");
        Assert.Equal("mec", p.GpuMode);
    }
}
