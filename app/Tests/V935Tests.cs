using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.3.5: NemoChonk-Nano-95B-A7B ran at 1.5 tok/s in v9.3.4. Its 28 expert blocks sit among 40 (attention every fifth block,
/// three dense blocks first), its latent experts have two tensors a block, and its 45 GiB of experts in the GPU's pinned host
/// buffer were read at a crawl; the expert cache, forecast too low for its routing, lost to that plan.
/// </summary>
public sealed class V935Tests
{
    private readonly ITestOutputHelper _out;
    public V935Tests(ITestOutputHelper output) => _out = output;

    private const long MiB = 1024L * 1024;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    /// <summary>The expert blocks of NemoChonk-Nano-95B-A7B-Preview (UD-Q4_K_XL, both files).</summary>
    public static readonly int[] NemoMoeIds =
        { 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37 };

    /// <summary>NemoChonk UD-Q4_K_XL as GgufInspector read it on the reference PC.</summary>
    public static GgufModelInfo NemoChonk()
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        return q with
        {
            Path = @"D:\models\NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
            Arch = "nemochonk", Name = "NemoChonk-Nano-95B-A7B-Preview", NLayer = 40, NEmbd = 3072, NExperts = 512, KTrain = 10,
            FfnExpDim = 768, NKvHeads = 1, HeadDim = 256, NAttnLayers = 8, TotalBytes = 53363567164L,
            RoutedBytes = 45696 * MiB, DenseBytes = 5195 * MiB, LazyBytes = 0, BlkNextnBytes = 0, ActiveBytesPerTok = 5528054332L,
            KvQ84kBytes = 67108864L, MaxContext = 1048576, MoeLayers = 28, OutputBytes = 816 * MiB, MtpLayers = 0,
            MtpShardPath = null, MoeLayerIds = NemoMoeIds, ExpertTensorsPerLayer = 2,
        };
    }

    private static string FakeEngineDir(bool mec)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v935_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + (mec ? " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(GgufModelInfo info, string eng, int ctx) =>
        RunPlanCalculator.Compute(info, Host80G, 0.0, "lossless", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);

    [Fact]
    public void NemoChonk_Overload_TakesTheExpertCache_WithEveryExpertPinned()
    {
        var info = NemoChonk();
        Assert.True(info.MoeInterleaved);
        foreach (int ctx in new[] { 16384, 65536 })
        {
            var p = Plan(info, FakeEngineDir(mec: true), ctx);
            var args = p.BuildServerArgs("127.0.0.1", 1);
            _out.WriteLine($"{ctx}: {p.GpuMode} est {p.EstimatedTokPerSec:F1} cache {p.Gpu!.CacheMib} cpu {p.MecCpuLayers}: {string.Join(" ", args)}");
            Assert.Equal("mec", p.GpuMode);
            // v9.5: 44.6 GiB of 80 GB pinned (34.6 tok/s against 29.8 with six expert blocks on the CPU)
            Assert.Equal(0, p.MecCpuLayers);
            Assert.Contains("exps=Vulkan0_Sysmem", args);
            // on a smaller PC: the six last expert blocks, not the six last blocks (34-39 hold three)
            Assert.Equal(@"blk\.(30|32|33|34|36|37)\.ffn_.*_exps=CPU", RunPlanCalculator.MecCpuLayersPattern(info, 6));
            // 8.8 GiB of CPU layers keep the pinned host buffer: their prompts are offloaded (468 vs 246 tok/s at 5K)
            Assert.DoesNotContain("--no-host", args);
        }
    }

    [Fact]
    public void NemoChonk_LayerHybrid_KeepsItsCpuExpertsOutOfThePinnedHostBuffer()
    {
        var p = Plan(NemoChonk(), FakeEngineDir(mec: false), 16384);
        var args = p.BuildServerArgs("127.0.0.1", 1);
        _out.WriteLine($"{p.GpuMode} {p.Gpu!.GpuExpertLayers}/{p.Gpu.MoeLayers} cpu {p.CpuExpertGib:F1} GiB: {string.Join(" ", args)}");
        Assert.Equal("hybrid", p.GpuMode);
        Assert.True(p.CpuExpertGib > 40.0);
        Assert.True(p.CpuExpertsNoHost);
        Assert.Contains("--no-host", args);
        // the expert blocks on the CPU are named: the last ones (37, 36, ...) go to VRAM, never the expert-free 38 / 39
        int gpu = p.Gpu.GpuExpertLayers;
        string pat = args[args.ToList().IndexOf("-ot") + 1];
        foreach (int id in NemoMoeIds.Take(28 - gpu)) Assert.Contains("|" + id + "|", pat.Replace("(", "|").Replace(")", "|"));
        foreach (int id in NemoMoeIds.Skip(28 - gpu)) Assert.DoesNotContain("|" + id + "|", pat.Replace("(", "|").Replace(")", "|"));
    }

    [Fact]
    public void ModelsWithoutInterleavedBlocks_KeepTheirPatterns()
    {
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        var qwen4 = q with { MoeLayerIds = Enumerable.Range(0, q.NLayer).ToList() };
        var mneme = q with { NLayer = 28, MtpLayers = 0, MoeLayers = 27, MoeLayerIds = Enumerable.Range(1, 27).ToList() };
        foreach (var m in new[] { q, qwen4, mneme })
        {
            Assert.False(m.MoeInterleaved);
            Assert.Equal(EngineRunPlan.HybridCpuExpertsPattern(m.NLayer, 12), EngineRunPlan.HybridCpuExpertsPattern(m, 12));
            Assert.Equal(3, m.ExpertTensorsPerLayer);
        }
        // the three-tensor copy estimate is unchanged; NemoChonk's two tensors: one 816 MiB tensor alive (+832 MiB measured)
        Assert.Equal((int)Math.Ceiling(2.3 * q.RoutedBytes / (double)MiB / Math.Max(1, q.MoeLayers) / 3.0), GpuPlanner.MecPromptCopyMib(q));
        Assert.InRange(GpuPlanner.MecPromptCopyMib(NemoChonk()), 830, 880);
    }

    [Fact]
    public void ExpertCacheForecast_NemoChonkRouting_IsHotterThanQwen4s()
    {
        var nemo = NemoChonk();
        Assert.Equal(GpuPlanner.NemoChonkMecHitExponent, GpuPlanner.MecHitExponent(nemo));
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        Assert.Equal(4.0, GpuPlanner.MecHitExponent(q));
        // the measured case: 3955 MiB of banks over the 28 pinned expert blocks, 42.0 tok/s at 16K (engine 1.0.5)
        double ms = GpuPlanner.EstimateMecDecodeMs(nemo, 3955, GpuPlanner.EstimateTflops("NVIDIA GeForce RTX 4070 SUPER", 12288),
            16384, "f16", 0, 31.8);
        _out.WriteLine($"forecast {1000 / ms:F1} tok/s");
        Assert.InRange(1000 / ms, 35.0, 48.0);
    }

    [Fact]
    public void SmallCpuExpertSets_KeepThePinnedHostBuffer()
    {
        // Qwen4 UD-Q4_K_XL in the layer hybrid or dense mode: 20 GiB of CPU experts fit the shared GPU memory of 80 GB
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        var p = Plan(q, FakeEngineDir(mec: false), 16384);
        _out.WriteLine($"{p.GpuMode} cpu {p.CpuExpertGib:F1} GiB");
        Assert.False(p.CpuExpertsNoHost);
        Assert.DoesNotContain("--no-host", p.BuildServerArgs("127.0.0.1", 1));
    }
}
