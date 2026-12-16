using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v7.1.0: Nanbeige4.3-3B (22x2 looped dense 3B + DFlash2) GPU & CPU modes, mnemo-kv 8-token verify, and locked RAM slider UI.</summary>
public sealed class V710Tests
{
    private static readonly HardwareInfo Host8Core =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 32.0, 22.0, 31, "DDR4", 3200, @"D:\", 200.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);
    private static readonly GpuInfo Gtx1650_4G = new(0, "NVIDIA GeForce GTX 1650", 4096, 3900, false);
    private static readonly GpuInfo Small2G = new(0, "NVIDIA GeForce GT 1030", 2048, 1900, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v710_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX");
        return dir;
    }

    private static string FindAppRoot()
    {
        string dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8; i++)
        {
            if (File.Exists(Path.Combine(dir, "Core", "EngineManager.cs")) &&
                File.Exists(Path.Combine(dir, "wwwroot", "app.js"))) return dir;
            string appSub = Path.Combine(dir, "app");
            if (File.Exists(Path.Combine(appSub, "Core", "EngineManager.cs")) &&
                File.Exists(Path.Combine(appSub, "wwwroot", "app.js"))) return appSub;
            dir = Directory.GetParent(dir)?.FullName ?? dir;
        }
        throw new DirectoryNotFoundException("Could not locate app/ source root");
    }

    [Fact]
    public void Nanbeige43_GpuMode_UsesVramKvAt4K_AndMnemoKvPlusGpuDflash2At32KAnd128K()
    {
        string eng = FakeEngineDir();
        try
        {
            var spec = ModelCatalog.FindSpec("nanbeige43")!;
            var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: false, quant: "gpu");
            Assert.Equal("nanbeige", info.Arch);
            Assert.False(info.IsMoe);
            Assert.Equal(2, info.NLoops);
            Assert.Equal(44, info.EffectiveAttnLayers);

            // 4K on 12 GB GPU: all 22 layers + DFlash2 + Q8_0 KV in VRAM (~141 tok/s)
            var p4k = RunPlanCalculator.Compute(info, Host8Core, 0.0, "lossless", 4096, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.Equal("dense", p4k.GpuMode);
            Assert.True(p4k.Gpu!.KvOnGpu);
            Assert.False(p4k.MnemoKvActive);
            Assert.Equal("draft-dflash2", p4k.DraftSpecType);
            Assert.Equal(7, p4k.DraftNMax);
            Assert.Equal(0, p4k.PoolMb);
            Assert.True(p4k.EstimatedTokPerSec >= 100.0);   // v8.1: x0.85 typical-content DFlash2 (bench: 112-117 at 4K)
            var args4k = p4k.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains("-ngld", args4k);
            Assert.Contains("99", args4k);
            Assert.Contains("draft-dflash2", args4k);
            Assert.DoesNotContain("-devd", args4k);
            Assert.DoesNotContain("exps=CPU", args4k);

            // 128K on 12 GB GPU + 22 GB free RAM: v7.2.0 auto-promotes to Pure-RAM + C4 v5.2 GPU sparse KV + DFlash2 CMR 4096 (q8_0)!
            var p128k = RunPlanCalculator.Compute(info, Host8Core, 0.0, "lossless", 131072, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3);
            Assert.Equal("dense", p128k.GpuMode);
            Assert.False(p128k.Gpu!.KvOnGpu);
            Assert.True(p128k.Gpu.KvGpuSparse);
            Assert.True(p128k.MnemoKvActive);
            Assert.Equal("k8v4", p128k.EnvVars["LLAMA_MNEMO_KV_QUANT"]);
            Assert.Equal("1", p128k.EnvVars["LLAMA_MNEMO_KV_GPU"]);
            Assert.Equal("4096", p128k.EnvVars["LLAMA_DFLASH_MAX_KV"]);
            var args128k = p128k.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains("-nkvo", args128k);
            Assert.Contains("-ctvd", args128k);
            Assert.Contains("q8_0", args128k);
            Assert.InRange(p128k.Gpu.EstVramMib, 3500, 4608);
            // Regression (v7.1.1): BaseTokPerSec (0 ctx) must be >= NetTokPerSec (128K), never swapped!
            Assert.True(p128k.EstimatedBaseTokPerSec > p128k.EstimatedTokPerSec,
                $"Expected 0-ctx speed ({p128k.EstimatedBaseTokPerSec}) > 128K speed ({p128k.EstimatedTokPerSec})");
            Assert.InRange(p128k.EstimatedTokPerSec, 55.0, 95.0);
            // v8.1.2: the C4 sparse-KV plan at 2-8K depth measured 95.1-100.7 tok/s Turbo (x0.63 on the 4K-plan anchors)
            Assert.InRange(p128k.EstimatedBaseTokPerSec, 80.0, 110.0);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void Nanbeige43_4GbGpu_DropsDflash2AndPutsTokEmbdOnCpu_While2GbGpuLocks()
    {
        string eng = FakeEngineDir();
        try
        {
            var spec = ModelCatalog.FindSpec("nanbeige43")!;
            var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: false, quant: "gpu");

            var p4g = RunPlanCalculator.Compute(info, Host8Core, 0.0, "lossless", 32768, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Gtx1650_4G, gpuEnabled: true, gpuPreset: 3);
            Assert.Equal("dense", p4g.GpuMode);
            Assert.Null(p4g.DraftPath); // DFlash2 skipped on 4 GB card to stay under ~2.65 GiB VRAM with C4 v5.2
            Assert.True(p4g.Gpu!.EstVramMib <= 2700);
            Assert.True(p4g.Gpu.KvGpuSparse);
            Assert.Equal("128", p4g.EnvVars["LLAMA_MNEMO_KV_GPU_SLOTS"]);
            var args4g = p4g.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains(@"^token_embd\.weight=CPU", args4g);
            Assert.Contains("-nkvo", args4g);

            var p2g = GpuPlanner.Plan(info, Small2G, true, 3, 4096, 8, true);
            Assert.False(p2g.Available);
            Assert.Contains("4 GB", p2g.LockReason);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void Nanbeige43_PureCpuMode_RunsZeroVramWithDflash2N5()
    {
        string eng = FakeEngineDir();
        try
        {
            var spec = ModelCatalog.FindSpec("nanbeige43")!;
            var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: false, quant: "cpu");

            var pCpu = RunPlanCalculator.Compute(info, Host8Core, 0.0, "lossless", 4096, draft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: null, gpuEnabled: false, gpuPreset: 1);
            Assert.Equal("off", pCpu.GpuMode);
            Assert.Equal("draft-dflash2", pCpu.DraftSpecType);
            Assert.Equal(5, pCpu.DraftNMax);
            Assert.Equal(5, pCpu.Threads);
            Assert.Equal(0, pCpu.PoolMb);
            Assert.True(pCpu.EstimatedTokPerSec >= 10.0);
            var args = pCpu.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains("-devd", args);
            Assert.Contains("none", args);
            Assert.Contains("-ngld", args);
            Assert.Contains("0", args);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void Ui_HasLockedRamSliderAndGpuCpuSelectorForNanbeige()
    {
        string appRoot = FindAppRoot();
        string appJs = File.ReadAllText(Path.Combine(appRoot, "wwwroot", "app.js"));
        string css = File.ReadAllText(Path.Combine(appRoot, "wwwroot", "styles.css"));

        Assert.Contains("ramLocked", appJs);
        Assert.Contains(".m3-exp-slider.locked", css);
        Assert.Contains("isDenseGpu", appJs);
        Assert.Contains(".quant-seg-wrap", css);
        Assert.Contains("DFLASH2", appJs);
        // Regression (v7.1.1): renderGpuBudget(p) must use `p` (never undefined `plan.`) and check `g.enabled`
        int fnStart = appJs.IndexOf("function renderGpuBudget(p)", StringComparison.Ordinal);
        int fnEnd = appJs.IndexOf("function renderSettingsTab()", fnStart, StringComparison.Ordinal);
        Assert.True(fnStart > 0 && fnEnd > fnStart);
        string fnBody = appJs[fnStart..fnEnd];
        Assert.DoesNotContain("plan.", fnBody);
        Assert.Contains("g.enabled", fnBody);
        Assert.Contains("p.arch === \"nanbeige\"", fnBody);
    }

    [Fact]
    public void GgufInspector_RealNanbeige43File_ReadsLooped44AttentionLayers()
    {
        const string realPath = @"D:\Research\moe-ssd-cpu\experiments\step36_nanbeige43\models\Nanbeige4.3-3B-Q4_K_M.gguf";
        if (!File.Exists(realPath)) return;

        var info = GgufInspector.Inspect(realPath);
        Assert.Equal("nanbeige", info.Arch);
        Assert.Equal(22, info.NLayer);
        Assert.Equal(2, info.NLoops);
        Assert.Equal(44, info.EffectiveAttnLayers);
        Assert.Equal(8, info.NKvHeads);
        Assert.Equal(128, info.HeadDim);
        Assert.False(info.IsMoe);
        Assert.True(info.SupportsMnemoKv);
        Assert.True(info.ActiveBytesPerTok > info.DenseBytes, "Looped 2x layers should count 2x active layer traffic");
    }
}
