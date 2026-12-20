using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.3.6: engine 1.0.2 runs a short prompt (9-127 tokens) in ubatches of 8 that read the expert cache's banks; before, such a
/// prompt read every expert it selected in system memory, and a one-line chat turn waited 1-2 s for its first token.
/// </summary>
public sealed class V936Tests
{
    private readonly ITestOutputHelper _out;
    public V936Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir(bool mec, bool split, bool shaderCache = false)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v936_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + (mec ? " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB" : "")
            + (split ? " LLAMA_MEC_SPLIT LLAMA_MEC_SPLIT_MAX" : "")
            + (shaderCache ? " GGML_VK_SHADER_CACHE" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static GgufModelInfo Qwen4()
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        return q;
    }

    private static EngineRunPlan Plan(GgufModelInfo info, string eng, int ctx) =>
        RunPlanCalculator.Compute(info, Host80G, 0.0, "lossless", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);

    [Fact]
    public void ExpertCache_SplitsShortPrompts_WhenTheEngineHasTheSplit()
    {
        foreach (var info in new[] { Qwen4(), V935Tests.NemoChonk() })
        {
            var p = Plan(info, FakeEngineDir(mec: true, split: true), 16384);
            _out.WriteLine($"{info.Arch}: {p.GpuMode} {string.Join(";", p.EnvVars.Select(kv => kv.Key + "=" + kv.Value))}");
            Assert.Equal("mec", p.GpuMode);
            Assert.Equal("8", p.EnvVars[RunPlanCalculator.MecSplitVar]);
            // the bound stays the engine's own (its layer copy from 128 tokens on)
            Assert.False(p.EnvVars.ContainsKey("LLAMA_MEC_SPLIT_MAX"));
        }
    }

    [Fact]
    public void ExpertCache_OnAnOlderEngine_LeavesTheSplitOut()
    {
        var p = Plan(Qwen4(), FakeEngineDir(mec: true, split: false), 16384);
        Assert.Equal("mec", p.GpuMode);
        Assert.False(p.EnvVars.ContainsKey(RunPlanCalculator.MecSplitVar));
    }

    [Fact]
    public void GpuPlans_KeepTheEnginesShadersInTheAppDataFolder()
    {
        string dir = RunPlanCalculator.ShaderCacheDir;
        Assert.EndsWith(Path.Combine("mnemonic", "shader-cache"), dir);
        foreach (bool mec in new[] { true, false })
        {
            var p = Plan(Qwen4(), FakeEngineDir(mec, split: mec, shaderCache: true), 16384);
            Assert.NotEqual("off", p.GpuMode);
            Assert.Equal(dir, p.EnvVars[RunPlanCalculator.ShaderCacheVar]);
        }
        // an engine without the cache, and CPU-only plans, get no folder
        var old = Plan(Qwen4(), FakeEngineDir(mec: true, split: true), 16384);
        Assert.False(old.EnvVars.ContainsKey(RunPlanCalculator.ShaderCacheVar));
        var cpu = RunPlanCalculator.Compute(Qwen4(), Host80G, 0.0, "lossless", 16384, null,
            FakeEngineDir(mec: true, split: true, shaderCache: true), mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: false, gpuPreset: 3);
        Assert.Equal("off", cpu.GpuMode);
        Assert.False(cpu.EnvVars.ContainsKey(RunPlanCalculator.ShaderCacheVar));
    }

    [Fact]
    public void PlansWithoutTheExpertCache_LeaveTheSplitOut()
    {
        // no expert cache in the engine: the layer hybrid, whose prompts have no banks to read
        var p = Plan(Qwen4(), FakeEngineDir(mec: false, split: true), 16384);
        _out.WriteLine(p.GpuMode);
        Assert.NotEqual("mec", p.GpuMode);
        Assert.False(p.EnvVars.ContainsKey(RunPlanCalculator.MecSplitVar));
    }
}
