using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v7.2.0: Generalized C4 v5.2 Vulkan GPU Sparse Attention for Nanbeige4.3-3B (44L 8KV, 32K-128K),
/// DFlash2 CMR (LLAMA_DFLASH_MAX_KV=4096), ngram-mod+DFlash2 chaining, Speculative Cascades
/// (Balanced / Turbo unlocked on dense/looped models), Compact-96 6 GB GPU tier, 4 GB C4 tier,
/// tight-RAM NVMe fallback, and Pure-CPU kq256 Q6_K speed calibration.
/// </summary>
public sealed class V720Tests
{
    private static readonly HardwareInfo Host32G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 32.0, 22.0, 31, "DDR4", 3200, @"D:\", 200.0, false);

    private static readonly HardwareInfo Host16GTight =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 7.5, 53, "DDR4", 3200, @"D:\", 200.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);
    private static readonly GpuInfo Rtx3060_6G = new(0, "NVIDIA GeForce RTX 3060 Laptop", 6144, 5800, false);
    private static readonly GpuInfo Gtx1650_4G = new(0, "NVIDIA GeForce GTX 1650", 4096, 3900, false);

    private static string FakeV72EngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v720_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod");
        return dir;
    }

    [Fact]
    public void Nanbeige43_UnlocksBalancedAndTurbo_WithSpeculativeCascadesAndC4Tuning()
    {
        string eng = FakeV72EngineDir();
        try
        {
            var spec = ModelCatalog.FindSpec("nanbeige43")!;
            var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: false, quant: "gpu");
            Assert.True(info.SupportsBalanced);

            var pLoss = RunPlanCalculator.Compute(info, Host32G, 0.0, "lossless", 32768, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            var pBal = RunPlanCalculator.Compute(info, Host32G, 0.0, "balanced", 32768, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            var pTurb = RunPlanCalculator.Compute(info, Host32G, 0.0, "turbo", 32768, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);

            Assert.True(pLoss.BalancedSupported);
            Assert.True(pLoss.TurboSupported);
            Assert.Equal("lossless", pLoss.Mode);
            Assert.Equal("balanced", pBal.Mode);
            Assert.Equal("turbo", pTurb.Mode);

            // Lossless: zero Cascades deferral (100% bit-exact), C4 v5.2 active!
            Assert.False(pLoss.EnvVars.ContainsKey("LLAMA_SPEC_CASCADE_GAP"));
            Assert.Equal("1", pLoss.EnvVars["LLAMA_MNEMO_KV_GPU"]);
            Assert.Equal("4096", pLoss.EnvVars["LLAMA_DFLASH_MAX_KV"]);
            Assert.Equal("0.85", pLoss.EnvVars["LLAMA_MNEMO_KV_REUSE_COS"]);
            Assert.False(pLoss.EnvVars.ContainsKey("LLAMA_MOE_TAIL_TOPP"));

            // Balanced: conservative Cascades + C4 reuse_cos=0.70
            Assert.Equal("0.35", pBal.EnvVars["LLAMA_SPEC_CASCADE_GAP"]);
            Assert.Equal("0.20", pBal.EnvVars["LLAMA_SPEC_CASCADE_PMIN"]);
            Assert.Equal("0.70", pBal.EnvVars["LLAMA_MNEMO_KV_REUSE_COS"]);
            Assert.False(pBal.EnvVars.ContainsKey("LLAMA_MOE_TAIL_TOPP"));

            // Turbo: fast Cascades + C4 reuse_cos=0.55
            Assert.Equal("0.90", pTurb.EnvVars["LLAMA_SPEC_CASCADE_GAP"]);
            Assert.Equal("0.10", pTurb.EnvVars["LLAMA_SPEC_CASCADE_PMIN"]);
            Assert.Equal("0.55", pTurb.EnvVars["LLAMA_MNEMO_KV_REUSE_COS"]);
            Assert.False(pTurb.EnvVars.ContainsKey("LLAMA_MOE_TAIL_TOPP"));

            // Monotonic calibrated speeds: Lossless < Balanced < Turbo, and all > 60 tok/s at 32K C4!
            Assert.True(pLoss.EstimatedTokPerSec >= 65.0);
            Assert.True(pBal.EstimatedTokPerSec > pLoss.EstimatedTokPerSec);
            Assert.True(pTurb.EstimatedTokPerSec > pBal.EstimatedTokPerSec);
            Assert.True(pTurb.EstimatedBaseTokPerSec >= pTurb.EstimatedTokPerSec);

            // Server args chain ngram-mod,draft-dflash2 + always offload token_embd to CPU
            var args = pTurb.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains("ngram-mod,draft-dflash2", args);
            Assert.Contains("--spec-ngram-mod-n-max", args);
            Assert.Contains(@"^token_embd\.weight=CPU", args);
            Assert.Contains("-nkvo", args);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void Nanbeige43_128K_UsesCompact96On6GbGpu_AndGracefulNvmeFallbackOnTight16GbRam()
    {
        string eng = FakeV72EngineDir();
        try
        {
            var spec = ModelCatalog.FindSpec("nanbeige43")!;
            var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: false, quant: "gpu");

            // 6 GB GPU + 32 GB host RAM @ 128K -> C4 v5.2 Compact-96 (slots=96, <= 3.85 GiB VRAM!)
            var p6g = RunPlanCalculator.Compute(info, Host32G, 0.0, "turbo", 131072, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx3060_6G, gpuEnabled: true, gpuPreset: 3);
            Assert.True(p6g.Gpu!.KvGpuSparse);
            Assert.Equal("1", p6g.EnvVars["LLAMA_MNEMO_KV_GPU"]);
            Assert.Equal("96", p6g.EnvVars["LLAMA_MNEMO_KV_GPU_SLOTS"]);
            Assert.True(p6g.Gpu.EstVramMib <= 3900);

            // 12 GB GPU + tight 16 GB PC (7.5 GiB free) @ 128K -> pure-RAM 128K (~12.5 GiB) doesn't fit ->
            // stays on 20/80 NVMe mnemo-kv and cleanly disables C4 GPU sparse without OOM!
            var pTight = RunPlanCalculator.Compute(info, Host16GTight, 0.0, "turbo", 131072, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.True(pTight.MnemoKvActive);
            Assert.True(pTight.MnemoKvRamFraction < 0.99);
            Assert.False(pTight.Gpu!.KvGpuSparse);
            Assert.False(pTight.EnvVars.ContainsKey("LLAMA_MNEMO_KV_GPU"));
            Assert.Equal("4096", pTight.EnvVars["LLAMA_DFLASH_MAX_KV"]);
            Assert.InRange(pTight.EstimatedTokPerSec, 18.0, 32.0);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void Nanbeige43_PureCpu_CalibratedToKq256Q6K_AndSupportsCascades()
    {
        string eng = FakeV72EngineDir();
        try
        {
            var spec = ModelCatalog.FindSpec("nanbeige43")!;
            var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: false, quant: "cpu");

            var pLoss = RunPlanCalculator.Compute(info, Host32G, 0.0, "lossless", 4096, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: null, gpuEnabled: false, gpuPreset: 1);
            var pTurb = RunPlanCalculator.Compute(info, Host32G, 0.0, "turbo", 4096, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: null, gpuEnabled: false, gpuPreset: 1);

            Assert.Equal("off", pLoss.GpuMode);
            Assert.Equal("1", pLoss.EnvVars["LLAMA_MOE_KQ256"]);
            // v8.1.2: x0.7 typical-content DFlash2 calibration (2K-prompt bench 14.8 Balanced at 4K on DDR4-3200, 14.1 Turbo
            // at 2-8K depth on the 128K plan)
            Assert.InRange(pLoss.EstimatedTokPerSec, 13.0, 16.0);
            Assert.InRange(pTurb.EstimatedTokPerSec, 14.5, 17.5);
            Assert.True(pTurb.EstimatedTokPerSec > pLoss.EstimatedTokPerSec);
            Assert.Equal("0.90", pTurb.EnvVars["LLAMA_SPEC_CASCADE_GAP"]);

            // 4 GB GPU @ 32K gets C4 v5.2 (slots=128): ~23 tok/s on entry GTX 1650, ~51 tok/s on 4 GB-capped RTX 4070 SUPER
            var p4g = RunPlanCalculator.Compute(info, Host32G, 0.0, "turbo", 32768, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Gtx1650_4G, gpuEnabled: true, gpuPreset: 3);
            Assert.True(p4g.Gpu!.KvGpuSparse);
            Assert.Equal("128", p4g.EnvVars["LLAMA_MNEMO_KV_GPU_SLOTS"]);
            Assert.InRange(p4g.EstimatedTokPerSec, 20.0, 26.0);
            Assert.True(p4g.EstimatedBaseTokPerSec >= p4g.EstimatedTokPerSec);

            var p4gFast = RunPlanCalculator.Compute(info, Host32G, 0.0, "turbo", 32768, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, gpuCapMib: 4096);
            Assert.True(p4gFast.Gpu!.KvGpuSparse);
            Assert.True(p4gFast.Gpu.MtpOff);
            Assert.InRange(p4gFast.EstimatedTokPerSec, 48.0, 53.0);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }
}
