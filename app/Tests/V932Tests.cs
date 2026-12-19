using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.3.2: the VRAM slider holds under OVERLOAD's expert cache (the engine was asked for the plan's banks plus 1 GiB, and
/// held 5.2-6.0 GB with the slider at 4.5 GB), and GPU IdleBoost stays off where a flip would hit the engine's shared
/// scheduler (the expert cache, a draft or MTP context).
/// </summary>
public sealed class V932Tests
{
    private readonly ITestOutputHelper _out;
    public V932Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 10900, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v932_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new LLAMA_MEC_MIB " +
                       RunPlanCalculator.MecGuardVar + " /mnemo/gpu /mnemo/exit";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(string eng, int capMib, int ctx = 65536)
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q3");
        return RunPlanCalculator.Compute(info, Host80G, 0.0, "lossless", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, gpuCapMib: capMib, overload: true);
    }

    [Fact]
    public void ExpertCache_UnderTheSlider_AsksTheEngineForLessThanThePlan()
    {
        string eng = FakeEngineDir();
        int mecPlans = 0;
        foreach (int cap in new[] { 7168, 5120, 4608 })
        {
            var p = Plan(eng, cap);
            _out.WriteLine($"cap {cap}: mode {p.GpuMode} cache {p.Gpu?.CacheMib} est {p.Gpu?.EstVramMib} env {(p.EnvVars.TryGetValue(RunPlanCalculator.MecVar, out var v) ? v : "-")}");
            if (p.GpuMode != "mec") continue;
            mecPlans++;
            int ask = int.Parse(p.EnvVars[RunPlanCalculator.MecVar]);
            Assert.True(ask <= p.Gpu!.CacheMib, $"cap {cap}: asked {ask} for a plan of {p.Gpu.CacheMib}");
            Assert.Equal(Math.Max(Math.Min(p.Gpu.CacheMib, 256), p.Gpu.CacheMib - RunPlanCalculator.MecCapMarginMib), ask);
            Assert.True(p.Gpu.EstVramMib <= cap, $"cap {cap}: plan {p.Gpu.EstVramMib}");
            Assert.False(p.GpuIdleBoostApplies);
        }
        Assert.True(mecPlans >= 2, $"only {mecPlans} expert-cache plans");
    }

    [Fact]
    public void ExpertCache_WithoutASlider_KeepsItsHeadroom()
    {
        var p = Plan(FakeEngineDir(), 0);
        _out.WriteLine($"mode {p.GpuMode} cache {p.Gpu?.CacheMib} env {(p.EnvVars.TryGetValue(RunPlanCalculator.MecVar, out var v) ? v : "-")}");
        Assert.Equal("mec", p.GpuMode);
        Assert.True(int.Parse(p.EnvVars[RunPlanCalculator.MecVar]) >= p.Gpu!.CacheMib);
        Assert.False(p.GpuIdleBoostApplies);
    }

    [Fact]
    public void GpuIdleBoost_OnlyWithoutASharedScheduler()
    {
        var p = Plan(FakeEngineDir(), 0) with { SelfMtp = false, DraftPath = null };
        EngineRunPlan As(string mode) => p with { Gpu = p.Gpu! with { Mode = mode } };
        Assert.True(As("stream").GpuIdleBoostApplies);
        Assert.True(As("dense").GpuIdleBoostApplies);
        Assert.True(As("hybrid").GpuIdleBoostApplies);
        Assert.False(As("mec").GpuIdleBoostApplies);
        Assert.False((p with { Gpu = null }).GpuIdleBoostApplies);
        Assert.False((As("dense") with { SelfMtp = true }).GpuIdleBoostApplies);
        Assert.False((As("stream") with { DraftPath = @"D:\m\draft.gguf" }).GpuIdleBoostApplies);
    }
}
