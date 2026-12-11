using System.Text.RegularExpressions;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v6.8.4 GPU Assist: partial generate (the LM head and the dense part of the last blocks in VRAM) for models whose whole
/// dense part does not fit 2 GB (Qwen4); the streaming presets keep the LM head on the CPU.
/// </summary>
public sealed class V684PartialGpuTests
{
    private static readonly HardwareInfo Ryzen5600 =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 10.5, 34, "DDR4", 3200, @"D:\", 120.0, false);
    private static readonly HardwareInfo Ryzen5600Ram80 =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);
    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false);

    /// <summary>Qwen4 e6 Q3_K as GgufInspector reads it (block_count 41: blk.40 is the MTP block).</summary>
    private static GgufModelInfo Qwen4E6() => new(
        Path: @"D:\models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf",
        SplitFiles: new[] { @"D:\models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf", @"D:\models\qwen4\qwen4_e6_q3k-00002-of-00002.gguf" },
        Arch: "qwen4exp", Name: "Qwen4-35B-A3B", NLayer: 41, NEmbd: 2048,
        NExperts: 256, KTrain: 8, FfnExpDim: 512, NKvHeads: 2, HeadDim: 256,
        TotalBytes: 28_010_274_304L, RoutedBytes: 14_187_233_280L, DenseBytes: 2_302_782_976L,
        LazyBytes: 11_520_258_048L, BlkNextnBytes: 0, ActiveBytesPerTok: 2_396_499_456L,
        HasRouterBias: false, HasAttnNorm: true, KvQ84kBytes: 67_108_864L,
        NAttnLayers: 10, MaxContext: 1048576, MoeLayers: 41, OutputBytes: 417_177_600L);

    /// <summary>MiniCPM5 Q4_K as GgufInspector reads it (Q6_K LM head, 209 MiB).</summary>
    private static GgufModelInfo MiniCpm5() => new(
        Path: @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
        SplitFiles: new[] { @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" },
        Arch: "minicpm5_moe", Name: "MiniCPM5-15B-A2.5B", NLayer: 28, NEmbd: 2048,
        NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 2, HeadDim: 128,
        TotalBytes: 8_548_434_816L, RoutedBytes: 7_644_119_040L, DenseBytes: 904_315_776L,
        LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_450_000_000L,
        HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L,
        NAttnLayers: 28, MaxContext: 524288, MoeLayers: 27, OutputBytes: 219_340_800L);

    private static string ArgAfter(IReadOnlyList<string> args, string flag)
    {
        int i = args.ToList().IndexOf(flag);
        Assert.True(i >= 0 && i + 1 < args.Count, $"missing {flag}");
        return args[i + 1];
    }

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v684_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-noomp-vulkan.exe", "llama-server-clang-vulkan.exe", "llama-server-noomp.exe", "llama-server-clang.exe" })
            File.WriteAllText(Path.Combine(dir, n), "fake engine LLAMA_N_OUTPUTS_MAX --cache-disk-min-new ngram-mod");
        return dir;
    }

    [Fact]
    public void PartialDenseVramMatchesTheQwen4Measurements()
    {
        var q = Qwen4E6();
        // llama-server, 8K f16 KV, ub 256: head only 739 MiB, the last 9 / 19 / 23 / 33 blocks 1080 / 1500 / 1664 / 2067
        Assert.InRange(GpuPlanner.PartialDenseVramMib(q, 8192, 256, 0), 735, 760);
        Assert.InRange(GpuPlanner.PartialDenseVramMib(q, 8192, 256, 9), 1080, 1130);
        Assert.InRange(GpuPlanner.PartialDenseVramMib(q, 8192, 256, 19), 1490, 1540);
        Assert.InRange(GpuPlanner.PartialDenseVramMib(q, 8192, 256, 23), 1655, 1700);
        Assert.InRange(GpuPlanner.PartialDenseVramMib(q, 8192, 256, 28), 1855, 1895);
        Assert.InRange(GpuPlanner.PartialDenseVramMib(q, 8192, 512, 28), 1915, 1955);  // measured 1924 at ub 512
        Assert.InRange(GpuPlanner.PartialDenseVramMib(q, 8192, 256, 33), 2060, 2100);
        // the whole dense part (measured 2438 MiB) is over the 2 GB ceiling
        Assert.True(GpuPlanner.DenseVramMib(q, 8192, 512, "q8_0/q4_0") > GpuPlanner.HardCapMib * GpuPlanner.SafetyFraction);
        Assert.Equal(0, GpuPlanner.NextnLayers(q));
        Assert.Equal(16, GpuPlanner.LargestPartialLayers(q, 8192, 256, 1536 * GpuPlanner.SafetyFraction));
    }

    [Fact]
    public void Qwen4GenerateAndMaxPutTheLastBlocksOnTheGpuUnderTheirCeilings()
    {
        var q = Qwen4E6();
        var g = GpuPlanner.Plan(q, Rtx4070S, true, 3, 8192, 8, true);
        var p = g.Presets!;
        Assert.All(p, x => Assert.True(x.Available, x.Key));
        Assert.Equal(new[] { "stream", "stream", "dense", "dense" }, p.Select(x => x.Mode).ToArray());
        Assert.InRange(p[2].DenseLayers, 14, 18);
        // v6.8.8: Qwen4's MAX may take 2.5 GB, which holds every dense block (0 = all) or nearly all
        Assert.True(p[3].DenseLayers == 0 || p[3].DenseLayers >= 34, $"max {p[3].DenseLayers} blocks");
        Assert.True(p[2].HeadOnGpu && p[3].HeadOnGpu);
        Assert.Equal("f16", p[2].KvType);   // the CPU blocks keep f16 KV in RAM, where quantized KV is slow
        for (int i = 0; i < 4; i++)
            Assert.True(p[i].VramMib <= GpuPlanner.PresetCap(q, i) * GpuPlanner.SafetyFraction, $"{p[i].Key} {p[i].VramMib} MiB");
        for (int i = 1; i < 4; i++) Assert.True(p[i].VramMib > p[i - 1].VramMib, $"preset {i} not larger");
        Assert.Equal(p[3].DenseLayers, g.DenseLayers);
        // the head (398 MiB) does not fit the streaming presets: they stay as they were
        Assert.False(p[0].HeadOnGpu || p[1].HeadOnGpu);
        // 64K with mneme-kv: the KV cache stays in RAM, so the same blocks fit at any context, under the same ceilings
        var g64 = GpuPlanner.Plan(q, Rtx4070S, true, 3, 65536, 8, true, mnemeKv: true);
        var g128 = GpuPlanner.Plan(q, Rtx4070S, true, 3, 131072, 8, true, mnemeKv: true);
        foreach (var gl in new[] { g64, g128 })
        {
            Assert.All(gl.Presets!, x => Assert.True(x.Available, x.Key));
            Assert.InRange(gl.Presets![2].DenseLayers, 13, 17);
            Assert.True(gl.Presets[3].DenseLayers == 0 || gl.Presets[3].DenseLayers >= 34, $"max {gl.Presets[3].DenseLayers}");
            Assert.False(gl.Presets[2].KvOnGpu || gl.Presets[3].KvOnGpu);
            for (int i = 0; i < 4; i++)
                Assert.True(gl.Presets[i].VramMib <= GpuPlanner.PresetCap(q, i) * GpuPlanner.SafetyFraction, $"{gl.Presets[i].Key} {gl.Presets[i].VramMib} MiB");
        }
        Assert.Equal(g64.Presets![3].VramMib, g128.Presets![3].VramMib);
        // past 128K the reserve for the buffers that still grow with the context takes blocks, never the ceiling
        var g256 = GpuPlanner.Plan(q, Rtx4070S, true, 3, 262144, 8, true, mnemeKv: true);
        Assert.True(g256.Presets![3].Available);
        Assert.True(g256.Presets[3].DenseLayers >= GpuPlanner.MinPartialLayers(q));
        Assert.True(g128.Presets[3].DenseLayers == 0 || g256.Presets[3].DenseLayers < g128.Presets[3].DenseLayers);
        Assert.True(g256.Presets[3].VramMib <= GpuPlanner.HardCap(q) * GpuPlanner.SafetyFraction);
        var g1m = GpuPlanner.Plan(q, Rtx4070S, true, 3, 1048576, 8, true, mnemeKv: true);
        Assert.True(g1m.Presets![3].VramMib <= GpuPlanner.HardCap(q));
    }

    [Fact]
    public void KvInRamVramMatchesTheQwen4AndMiniCpm5Measurements()
    {
        var q = Qwen4E6();
        // llama-server, ub 512, head + the last 30 blocks, -nkvo: 1953 MiB at 128K (1843 at 8K) with the v6.8.6 engine, ~100
        // less with v6.8.8 (27 blocks 1845 -> 1743); MiniCPM5 all blocks 1054
        Assert.InRange(GpuPlanner.KvInRamDenseVramMib(q, 512, 30), 1855, 1905);
        Assert.InRange(GpuPlanner.KvInRamDenseVramMib(MiniCpm5(), 512), 1054, 1100);
        Assert.True(GpuPlanner.KvInRamDenseVramMib(q, 512, 30, 262144) > GpuPlanner.KvInRamDenseVramMib(q, 512, 30));
        Assert.Equal(GpuPlanner.KvInRamDenseVramMib(q, 512, 30, 8192), GpuPlanner.KvInRamDenseVramMib(q, 512, 30));
        // generation gain over the CPU path: Qwen4 17 / 30 of 41 measured 1.24 / 1.47-1.50, MiniCPM5 all blocks 1.28
        Assert.InRange(GpuPlanner.KvInRamGain(q, 17 / 41.0), 1.20, 1.28);
        Assert.InRange(GpuPlanner.KvInRamGain(q, 30 / 41.0), 1.45, 1.60);
        // v6.8.8 engine: head + 36 of 41 blocks at 128K 24.9 tok/s vs 14.65 on the CPU path (both with MTP): 1.70
        Assert.InRange(GpuPlanner.KvInRamGain(q, 36 / 41.0), 1.65, 1.80);
        Assert.InRange(GpuPlanner.KvInRamGain(MiniCpm5(), 1.0), 1.24, 1.30);
    }

    [Fact]
    public void Qwen4PartialGenerateLaunchArgumentsAndForecast()
    {
        string dir = FakeEngineDir();
        try
        {
            var q = Qwen4E6();
            var cpu = RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 8192, null, dir);
            var gen = RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 8192, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 2);
            var max = RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 8192, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.Equal("dense", max.GpuMode);
            // v6.8.8: MAX may take 2.5 GB, which holds every block; GENERATE keeps the partial layout
            Assert.True(gen.Gpu!.PartialDense);
            Assert.False(gen.MnemeKvActive);
            var args = gen.BuildServerArgs("127.0.0.1", 11435);
            // llama.cpp offloads its last ngl - 1 layers; the head goes by an anchored name
            Assert.Equal((gen.Gpu.DenseLayers + 1).ToString(), ArgAfter(args, "-ngl"));
            Assert.Equal(@"exps=CPU,^output\.weight=Vulkan0", ArgAfter(args, "-ot"));
            Assert.Equal("on", ArgAfter(args, "-fa"));
            Assert.DoesNotContain("-ctk", args);
            var head = new Regex(EngineRunPlan.HeadOnGpuPattern.Split('=')[0]);
            Assert.Matches(head, "output.weight");
            Assert.DoesNotMatch(head, "blk.3.attn_output.weight");
            Assert.DoesNotMatch(head, "output_hc_up.weight");
            // generation forecast: CPU < generate < max < all blocks (measured 10.7 / ~14 / ~18 / 32.6 tok/s)
            Assert.True(gen.EstimatedTokPerSec > cpu.EstimatedTokPerSec * 1.15, $"gen {gen.EstimatedTokPerSec} cpu {cpu.EstimatedTokPerSec}");
            Assert.True(max.EstimatedTokPerSec > gen.EstimatedTokPerSec, $"max {max.EstimatedTokPerSec} gen {gen.EstimatedTokPerSec}");
            Assert.Equal(max.EstimatedTokPerSec, max.Gpu!.DecodeTpsGpu);
            var fp = max.Gpu.Presets!;
            Assert.True(fp[3].DecodeTps > fp[2].DecodeTps && fp[2].DecodeTps > fp[1].DecodeTps);
            // RAM: the GPU blocks' weights and KV left it, the CPU blocks' KV stayed
            Assert.True(max.FixedBytesGib < cpu.FixedBytesGib);
            Assert.True(max.KvBytesGib > 0);
            Assert.True(max.Gpu.HostWeightsMib > q.RoutedBytes / (1024 * 1024));
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void PartialGenerateIsLockedWhereTheCpuPathIsAsFast()
    {
        string dir = FakeEngineDir();
        try
        {
            // MiniCPM5 at 128K on a PC that gives the engine ~800 MiB: only the head and 7 of 28 blocks fit next to the
            // streaming budget (forecast +7%), so generate and max stay locked and the plan keeps prompt streaming + mneme-kv
            var m = MiniCpm5();
            var max = RunPlanCalculator.Compute(m, Ryzen5600Ram80, 20.0, "balanced", 131072, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, gpuCapMib: 800);
            Assert.Equal("stream", max.GpuMode);
            Assert.True(max.MnemeKvActive);
            Assert.Equal(1, max.Gpu!.Preset);
            foreach (var x in max.Gpu.Presets!.Where(x => x.Index >= 2))
            {
                Assert.False(x.Available, x.Key);
                Assert.Equal(RunPlanCalculator.PartialDenseNoGainLock, x.Lock);
            }
            // Qwen4 at 8K (no mneme-kv on its CPU path): the forecast clears the bar, nothing is locked
            var q = Qwen4E6();
            var max8 = RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 8192, null, dir,
                gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.Equal(3, max8.Gpu!.Preset);
            Assert.All(max8.Gpu.Presets!, x => Assert.True(x.Available, x.Key));
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void PartialDenseForecastFollowsTheMeasuredBlocks()
    {
        // Qwen4 e6, 8K, 2.4K prompt: CPU 10.72, all blocks 32.64 tok/s; 9 / 19 / 33 of 41 measured 12.28 / 14.72 / 20.52
        Assert.InRange(RunPlanCalculator.PredictPartialDenseTps(10.72, 32.64, 9 / 41.0), 11.9, 12.8);
        Assert.InRange(RunPlanCalculator.PredictPartialDenseTps(10.72, 32.64, 19 / 41.0), 14.2, 15.3);
        Assert.InRange(RunPlanCalculator.PredictPartialDenseTps(10.72, 32.64, 33 / 41.0), 19.8, 21.4);
        Assert.Equal(10.7, RunPlanCalculator.PredictPartialDenseTps(10.72, 9.0, 0.5)); // never below the CPU path
    }

    [Fact]
    public void StreamingPresetsKeepTheLmHeadOnTheCpu()
    {
        string dir = FakeEngineDir();
        try
        {
            // measured: the head in VRAM took 399 MiB at ub 1024 (835 vs 436 MiB) for +2% generation: not in a 768 MiB preset
            var m = MiniCpm5();
            foreach (int preset in new[] { 0, 1 })
            {
                var plan = RunPlanCalculator.Compute(m, Ryzen5600, 12.0, "balanced", 4096, null, dir,
                    gpu: Rtx4070S, gpuEnabled: true, gpuPreset: preset);
                Assert.Equal("stream", plan.GpuMode);
                Assert.True(plan.MnemeKvActive);
                Assert.False(plan.Gpu!.HeadOnGpu);
                var args = plan.BuildServerArgs("127.0.0.1", 11435);
                Assert.Equal("0", ArgAfter(args, "-ngl"));
                Assert.DoesNotContain("-ot", args);
                Assert.Equal(GpuPlanner.StreamVramMib(m, plan.Gpu.Ubatch), plan.Gpu.EstVramMib);
            }
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void MiniCpm5KeepsMnemeKvInsteadOfPartialGenerate()
    {
        var m = MiniCpm5();
        // 4K: the whole dense part fits generate
        var g4 = GpuPlanner.Plan(m, Rtx4070S, true, 3, 4096, 8, true, mnemeKv: true);
        Assert.Equal(0, g4.Presets![2].DenseLayers);
        Assert.True(g4.Presets[2].Available);
        // 32K with mneme-kv on the CPU path: no partial generate (stock CPU attention would be slower than mneme-kv); the
        // dense weights alone go to the GPU and the KV cache stays with mneme-kv in RAM
        var g32 = GpuPlanner.Plan(m, Rtx4070S, true, 3, 32768, 8, true, mnemeKv: true);
        Assert.True(g32.Presets![2].Available);
        Assert.Equal(0, g32.Presets[2].DenseLayers);
        Assert.False(g32.Presets[2].KvOnGpu);
        Assert.True(g32.Presets[3].KvOnGpu);                    // max still fits the KV cache (q8_0) at 32K
        Assert.False(GpuPlanner.PartialDenseAllowed(m, mnemeKv: true));
        Assert.True(GpuPlanner.PartialDenseAllowed(m, mnemeKv: false));
        Assert.False(GpuPlanner.PartialDenseAllowed(Qwen4E6(), mnemeKv: true));  // keeps mneme-kv with the KV cache in RAM
        Assert.False(GpuPlanner.PartialDenseAllowed(m with { OutputBytes = 0 }, mnemeKv: false)); // tied head
    }

    [Fact]
    public void LongContextsKeepTheKvCacheInRamWithMnemeKv()
    {
        string dir = FakeEngineDir();
        try
        {
            // 128K, 20% RAM / 80% NVMe tier: measured 23.5 tok/s at 1054 MiB vs 18.3 on the CPU (MiniCPM5)
            var m = MiniCpm5();
            var cpu = RunPlanCalculator.Compute(m, Ryzen5600Ram80, 20.0, "balanced", 131072, null, dir);
            foreach (int preset in new[] { 2, 3 })
            {
                var plan = RunPlanCalculator.Compute(m, Ryzen5600Ram80, 20.0, "balanced", 131072, null, dir,
                    gpu: Rtx4070S, gpuEnabled: true, gpuPreset: preset);
                Assert.Equal("dense", plan.GpuMode);
                Assert.Equal(preset, plan.Gpu!.Preset);
                Assert.False(plan.Gpu.KvOnGpu);
                Assert.True(plan.MnemeKvActive);                 // mneme-kv keeps serving the KV cache
                Assert.Equal("1", plan.EnvVars["LLAMA_MNEME_KV"]);
                var args = plan.BuildServerArgs("127.0.0.1", 11435);
                Assert.Equal("99", ArgAfter(args, "-ngl"));
                Assert.Equal("exps=CPU", ArgAfter(args, "-ot"));
                Assert.Contains("-nkvo", args);
                Assert.DoesNotContain("-ctk", args);
                Assert.InRange(plan.Gpu.EstVramMib, 1000, 1250);   // weights only: the same at any context
                Assert.True(plan.EstimatedTokPerSec > cpu.EstimatedTokPerSec * 1.2, $"{plan.EstimatedTokPerSec} vs {cpu.EstimatedTokPerSec}");
                Assert.True(plan.KvBytesGib > 0);               // the KV cache is still counted in RAM
            }
            Assert.True(GpuPlanner.KvInRamDenseAllowed(Qwen4E6(), mnemeKv: false));
            Assert.False(GpuPlanner.KvInRamDenseAllowed(m, mnemeKv: false));
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void TheDraftModelStaysInRamWithGpuAssist()
    {
        string dir = FakeEngineDir();
        try
        {
            // llama.cpp's default -ngld auto put Qwen4's 1.1 GB MTP draft in VRAM: LITE measured 1748 MiB instead of <= 384
            var q = Qwen4E6();
            foreach (int? preset in new int?[] { null, 0, 3 })
            {
                var plan = preset == null
                    ? RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 8192, @"D:\models\qwen4\mtp-Qwen4-35B-A3B-Q4_0.gguf", dir)
                    : RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 8192, @"D:\models\qwen4\mtp-Qwen4-35B-A3B-Q4_0.gguf", dir,
                        gpu: Rtx4070S, gpuEnabled: true, gpuPreset: preset.Value);
                var args = plan.BuildServerArgs("127.0.0.1", 11435);
                Assert.Contains("-md", args);
                Assert.Equal("none", ArgAfter(args, "-devd"));
                Assert.Equal("0", ArgAfter(args, "-ngld"));
                if (preset != null)
                    Assert.True(plan.Gpu!.EstVramMib <= GpuPlanner.PresetCap(q, preset.Value) * GpuPlanner.SafetyFraction);
            }
        }
        finally { Directory.Delete(dir, true); }
    }

    [Fact]
    public void Qwen4LongContextsKeepTheKvCacheInRamAndTheLinearStatesOnTheGpu()
    {
        string dir = FakeEngineDir();
        try
        {
            // Qwen4 at 128K (kv_in_ram.patch engine): head + the last 30 blocks measured 17.2 tok/s at 1953 MiB vs 11.4 on the
            // CPU, prompt 455 vs 79
            var q = Qwen4E6();
            var cpu = RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 131072, null, dir);
            Assert.True(cpu.MnemeKvActive);
            Assert.False(cpu.EnvVars.ContainsKey("LLAMA_RS_OFFLOAD"));
            double gen = 0;
            foreach (int preset in new[] { 2, 3 })
            {
                var plan = RunPlanCalculator.Compute(q, Ryzen5600Ram80, 40.0, "balanced", 131072, null, dir,
                    gpu: Rtx4070S, gpuEnabled: true, gpuPreset: preset);
                Assert.Equal("dense", plan.GpuMode);
                Assert.Equal(preset, plan.Gpu!.Preset);
                // MAX (2.5 GB since v6.8.8) may hold every dense block
                Assert.True(plan.Gpu.PartialDense || preset == 3);
                Assert.False(plan.Gpu.KvOnGpu);
                Assert.True(plan.MnemeKvActive);
                Assert.Equal("1", plan.EnvVars["LLAMA_RS_OFFLOAD"]);
                var args = plan.BuildServerArgs("127.0.0.1", 11435);
                Assert.Equal(plan.Gpu.PartialDense ? (plan.Gpu.DenseLayers + 1).ToString() : "99", ArgAfter(args, "-ngl"));
                Assert.Equal(plan.Gpu.PartialDense ? @"exps=CPU,^output\.weight=Vulkan0" : "exps=CPU", ArgAfter(args, "-ot"));
                Assert.Contains("-nkvo", args);
                Assert.DoesNotContain("-ctk", args);
                Assert.True(plan.Gpu.EstVramMib <= GpuPlanner.PresetCap(q, preset) * GpuPlanner.SafetyFraction);
                Assert.True(plan.EstimatedTokPerSec > cpu.EstimatedTokPerSec * (preset == 3 ? 1.3 : 1.15),
                    $"{preset}: {plan.EstimatedTokPerSec} vs {cpu.EstimatedTokPerSec}");
                Assert.True(plan.EstimatedTokPerSec > gen);
                gen = plan.EstimatedTokPerSec;
                Assert.True(plan.KvBytesGib > 0);               // the whole KV cache is counted in RAM
                Assert.True(plan.FixedBytesGib < cpu.FixedBytesGib);
            }
        }
        finally { Directory.Delete(dir, true); }
    }
}
