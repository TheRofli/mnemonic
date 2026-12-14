using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v7.0.0: KV-in-RAM for Full-RAM and Balanced/Turbo SSD budgets, decode pool, Qwen4 MAX all-layers, and C4 Vulkan GPU sparse attention.</summary>
public sealed class V691Tests
{
    private static readonly HardwareInfo Host =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false);

    [Theory]
    [InlineData(32768)]
    [InlineData(131072)]
    public void FullRamAndHealthySsdPlansKeepTheWholeKvCacheInRam(int ctx)
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        var full = RunPlanCalculator.Compute(info, Host, 20.0, "balanced", ctx, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.True(full.MnemoKvActive);
        Assert.Equal("1.00", full.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
        Assert.False(full.EnvVars.ContainsKey("LLAMA_MNEMO_KV_MAX_RAM_PAGES"));
        Assert.False(full.EnvVars.ContainsKey("LLAMA_MNEMO_KV_DIR"));
        Assert.Equal("0.90", full.EnvVars["LLAMA_MNEMO_KV_COV_TARGET"]);

        // 6 GB Balanced SSD budget: full K8V4 KV fits <=35% of budget while leaving >=2.5 GiB for routed experts
        var ssd = RunPlanCalculator.Compute(info, Host, 6.0, "balanced", ctx, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.True(ssd.MnemoKvActive);
        Assert.True(ssd.PoolMb >= 2500);
        Assert.Equal("1.00", ssd.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
        Assert.False(ssd.EnvVars.ContainsKey("LLAMA_MNEMO_KV_MAX_RAM_PAGES"));
        Assert.Equal(6.0, ssd.RamTargetGib, 2);
        Assert.True(full.RamTargetGib >= ssd.RamTargetGib);

        // Tight 4.0 GB SSD budget at 128K: keeps 20/80 NVMe KV so the expert pool is not starved
        var tight = RunPlanCalculator.Compute(info, Host, 4.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.True(tight.MnemoKvActive);
        Assert.Equal("0.20", tight.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
        Assert.Equal("256", tight.EnvVars["LLAMA_MNEMO_KV_MAX_RAM_PAGES"]);
    }

    [Fact]
    public void C4VulkanSparseAttentionRunsAt128KUnderCeilingAndStaysOutOfCacheKey()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_c4_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var n in new[] { "llama-server-noomp-vulkan.exe", "llama-server-clang-vulkan.exe", "llama-server-noomp.exe", "llama-server-clang.exe" })
                File.WriteAllText(Path.Combine(dir, n), "fake engine LLAMA_N_OUTPUTS_MAX --cache-disk-min-new ngram-mod LLAMA_MNEMO_KV_SPLIT LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU");

            var (mini, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
            mini = mini with { Path = @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" };

            var cpu = RunPlanCalculator.Compute(mini, Host, 20.0, "balanced", 131072, null, dir, mnemoKvEnabled: true);
            var gen = RunPlanCalculator.Compute(mini, Host, 20.0, "balanced", 131072, null, dir, mnemoKvEnabled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 2);
            var max = RunPlanCalculator.Compute(mini, Host, 20.0, "balanced", 131072, null, dir, mnemoKvEnabled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            var lite = RunPlanCalculator.Compute(mini, Host, 20.0, "balanced", 131072, null, dir, mnemoKvEnabled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 0);

            foreach (var p in new[] { gen, max })
            {
                Assert.True(p.MnemoKvActive);
                Assert.True(p.Gpu!.KvGpuSparse);
                Assert.Equal(0, p.Gpu.KvGpuLayers);
                Assert.Equal("1", p.EnvVars[RunPlanCalculator.GpuSparseKvVar]);
                Assert.False(p.EnvVars.ContainsKey("LLAMA_MNEMO_KV_SPLIT"));
                Assert.True(p.Gpu.EstVramMib <= GpuPlanner.PresetCap(mini, p.Gpu.Preset) * GpuPlanner.SafetyFraction);
                Assert.Equal(Path.GetFileName(cpu.PromptCacheDir), Path.GetFileName(p.PromptCacheDir));
            }
            // Streaming presets (LITE/PROMPT) never enable C4 GPU sparse KV
            Assert.False(lite.Gpu!.KvGpuSparse);
            Assert.False(lite.EnvVars.ContainsKey(RunPlanCalculator.GpuSparseKvVar));

            // Qwen4 E6 Q3_K MAX at 32K and 128K fits all 41 dense layers (-ngl 99) under its 2.5 GB ceiling
            var qwen = new GgufModelInfo(
                Path: @"D:\models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf",
                SplitFiles: new[] { @"D:\models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf", @"D:\models\qwen4\qwen4_e6_q3k-00002-of-00002.gguf" },
                Arch: "qwen4exp", Name: "Qwen4-35B-A3B", NLayer: 41, NEmbd: 2048,
                NExperts: 256, KTrain: 8, FfnExpDim: 512, NKvHeads: 2, HeadDim: 256,
                TotalBytes: 28_010_274_304L, RoutedBytes: 14_187_233_280L, DenseBytes: 2_302_782_976L,
                LazyBytes: 11_520_258_048L, BlkNextnBytes: 0, ActiveBytesPerTok: 2_396_499_456L,
                HasRouterBias: false, HasAttnNorm: true, KvQ84kBytes: 67_108_864L,
                NAttnLayers: 10, MaxContext: 1048576, MoeLayers: 41, OutputBytes: 417_177_600L, MtpLayers: 1);
            foreach (int ctx in new[] { 32768, 131072 })
            {
                var qmax = RunPlanCalculator.Compute(qwen, Host, 40.0, "balanced", ctx, null, dir, mnemoKvEnabled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
                Assert.Equal("dense", qmax.GpuMode);
                Assert.Equal(0, qmax.Gpu!.DenseLayers);
                Assert.Equal("99", qmax.GpuLayersArg);
                Assert.True(qmax.Gpu.EstVramMib <= GpuPlanner.PresetCap(qwen, 3) * GpuPlanner.SafetyFraction);
            }
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void DecodePoolHasOneThreadPerCoreAndStaysOutOfTheCacheKey()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        info = info with { Path = @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" };
        var plan = RunPlanCalculator.Compute(info, Host, 20.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.Equal("8", plan.EnvVars[RunPlanCalculator.DecodeThreadsVar]);

        var six = new HardwareInfo("AMD Ryzen 5 5600 6-Core", 6, 12, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
        var plan6 = RunPlanCalculator.Compute(info, six, 20.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.Equal("6", plan6.EnvVars[RunPlanCalculator.DecodeThreadsVar]);

        // same computation on both hosts: the prompt cache key does not depend on the pool size
        Assert.Equal(Path.GetFileName(plan.PromptCacheDir), Path.GetFileName(plan6.PromptCacheDir));
    }

    [Fact]
    public void KvStaysOnDiskWhenTheHostHasNoRoomForIt()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        var small = new HardwareInfo("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 11.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
        var plan = RunPlanCalculator.Compute(info, small, 9.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        if (!plan.MnemoKvActive) return;
        Assert.NotEqual("1.00", plan.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
    }

    [Fact]
    public void Mneme1PreviewIsInCatalogWithE5AndGpuSparseKvSupport()
    {
        var spec = ModelCatalog.FindSpec("mneme1");
        Assert.NotNull(spec);
        Assert.Equal("minicpm5_moe", spec!.Arch);
        Assert.True(spec.SupportsE5);
        Assert.Single(spec.Files);
        Assert.Contains("TheRofli/mneme-1-15B-A2.5B-preview-GGUF", spec.Files[0].Url);

        var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec);
        Assert.Null(draft);
        Assert.Equal("minicpm5_moe", info.Arch);
        Assert.Equal(28, info.NLayer);
        Assert.Equal(160, info.NExperts);

        string dir = Path.Combine(Path.GetTempPath(), "mnemonic_mneme1_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            File.WriteAllText(Path.Combine(dir, "llama-server-noomp-vulkan.exe"), "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU");
            File.WriteAllText(Path.Combine(dir, "llama-server-noomp.exe"), "LLAMA_MNEMO_KV");
            info = info with { Path = @"D:\models\mneme1\mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf" };
            var plan = RunPlanCalculator.Compute(info, Host, 20.0, "balanced", 131072, null, dir, mnemoKvEnabled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.True(plan.Gpu!.KvGpuSparse);
            Assert.Equal("1", plan.EnvVars["LLAMA_MNEMO_KV_GPU"]);
            Assert.True(plan.Gpu.EstVramMib <= GpuPlanner.PresetCap(info, 3) * GpuPlanner.SafetyFraction);

            // 32K MAX: mneme-1's heavier dense weights (969 MiB) must step down to q8_0/q4_0 so real VRAM stays <= 2048 MiB (measured 1772 MiB)
            var plan32 = RunPlanCalculator.Compute(info, Host, 20.0, "balanced", 32768, null, dir, mnemoKvEnabled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.Equal("q8_0/q4_0", plan32.Gpu!.KvType);
            Assert.Equal(1024, plan32.Gpu.Ubatch);
            Assert.True(plan32.Gpu.EstVramMib <= GpuPlanner.PresetCap(info, 3) * GpuPlanner.SafetyFraction);
        }
        finally { Directory.Delete(dir, true); }
    }
}
