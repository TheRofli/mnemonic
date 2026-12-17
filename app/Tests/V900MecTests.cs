using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.0 expert cache ("mec"): routed experts pinned in RAM and read by the GPU over PCIe, the hottest ones in VRAM banks.
/// </summary>
public sealed class V900MecTests
{
    private readonly ITestOutputHelper _out;
    public V900MecTests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly HardwareInfo Host16G =
        new("Intel Core i5-10300H", 4, 8, 16.0, 11.0, 30, "DDR4", 2933, @"C:\", 200.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);
    private static readonly GpuInfo Gtx1650Ti = new(0, "NVIDIA GeForce GTX 1650 Ti", 4096, 3800, false);

    private static string FakeEngineDir(bool mec)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v900_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new" + (mec ? " LLAMA_MEC_MIB" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static GgufModelInfo Qwen4(string quant)
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: quant);
        return info;
    }

    private static EngineRunPlan Plan(GgufModelInfo info, HardwareInfo host, GpuInfo gpu, string eng, int ctx, bool overload = true) =>
        RunPlanCalculator.Compute(info, host, 0.0, "turbo", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: gpu, gpuEnabled: true, gpuPreset: 3, overload: overload);

    [Fact]
    public void Overload_Qwen4_UsesExpertCache_WhenTheEngineHasIt()
    {
        string eng = FakeEngineDir(mec: true);
        var info = Qwen4("q4");
        var p = Plan(info, Host80G, Rtx4070S, eng, 16384);
        _out.WriteLine($"mode {p.GpuMode} cache {p.Gpu!.CacheMib} vram {p.Gpu.EstVramMib} kv {p.Gpu.KvType} tps {p.EstimatedBaseTokPerSec}/{p.EstimatedTokPerSec}");
        Assert.Equal("mec", p.GpuMode);
        Assert.True(p.Gpu.ExpertCache);
        Assert.InRange(p.Gpu.CacheMib, 3000, 9000);
        Assert.True(p.Gpu.EstVramMib <= 11000);
        // exact: no tail-skip modes, no tail env
        Assert.Equal("lossless", p.Mode);
        Assert.False(p.BalancedSupported);
        Assert.DoesNotContain(p.EnvVars.Keys, k => k.StartsWith("LLAMA_MOE_TAIL", StringComparison.Ordinal));
        Assert.Equal(p.Gpu.CacheMib.ToString(), p.EnvVars["LLAMA_MEC_MIB"]);
        var args = p.BuildServerArgs("127.0.0.1", 11435).ToList();
        int ot = args.IndexOf("-ot");
        Assert.True(ot >= 0);
        Assert.Equal("exps=Vulkan0_Sysmem", args[ot + 1]);
        Assert.Equal("99", args[args.IndexOf("-ngl") + 1]);
        if (p.SelfMtp)
        {
            // a 2-token MTP draft with the expert cache (n 1 / 2 / 3: 56.0 / 57.6 / 56.9 tok/s)
            Assert.Equal("2", args[args.IndexOf("--spec-draft-n-max") + 1]);
        }
        // measured 53-59 tok/s on UD-Q4_K_XL (6.5 GB banks, 16K); the forecast stays in that band
        Assert.InRange(p.EstimatedTokPerSec, 40.0, 70.0);
    }

    [Fact]
    public void Overload_Qwen4_KeepsHybrid_WithAnEngineWithoutTheCache()
    {
        string eng = FakeEngineDir(mec: false);
        var p = Plan(Qwen4("q3"), Host80G, Rtx4070S, eng, 32768);
        Assert.Equal("hybrid", p.GpuMode);
        Assert.Equal(0, p.Gpu!.CacheMib);
    }

    [Fact]
    public void ExpertCache_IsOnlyForOverload_AndNeedsTheExpertsToFitInSharedMemory()
    {
        string eng = FakeEngineDir(mec: true);
        var safe = Plan(Qwen4("q4"), Host80G, Rtx4070S, eng, 16384, overload: false);
        Assert.NotEqual("mec", safe.GpuMode);
        // 16 GB laptop: Windows shares at most ~8 GB of RAM with the GPU, Qwen4's experts need 13+ GB
        var small = Plan(Qwen4("q3"), Host16G, Gtx1650Ti, eng, 16384);
        _out.WriteLine($"16G: mode {small.GpuMode}");
        Assert.NotEqual("mec", small.GpuMode);
        Assert.False(RunPlanCalculator.MecRamOk(Qwen4("q3"), Host16G));
        Assert.True(RunPlanCalculator.MecRamOk(Qwen4("q4"), Host80G));
    }

    [Fact]
    public void ExpertCache_DoesNotReplaceAHybridThatHoldsEveryLayer()
    {
        string eng = FakeEngineDir(mec: true);
        var (mneme, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("mneme1")!, assumeE5: true, quant: "q3");
        var p = Plan(mneme, Host80G, Rtx4070S, eng, 16384);
        _out.WriteLine($"mneme-1: mode {p.GpuMode} layers {p.Gpu!.GpuExpertLayers}/{p.Gpu.MoeLayers}");
        if (p.GpuMode == "hybrid") Assert.Equal(p.Gpu.MoeLayers, p.Gpu.GpuExpertLayers);
        else Assert.Equal("mec", p.GpuMode);
    }

    [Fact]
    public void RealUdFiles_PlanTheCacheAtEveryContext()
    {
        string eng = FakeEngineDir(mec: true);
        foreach (string q in new[] { "Q4", "Q3" })
        {
            string path = $@"D:\mnemonic-models\qwen4-ud\UD-{q}_K_XL\Qwen4-35B-A3B-UD-{q}_K_XL-00001-of-00002.gguf";
            if (!File.Exists(path)) continue;
            var info = GgufInspector.Inspect(path);
            foreach (int ctx in new[] { 4096, 16384, 32768, 65536, 131072 })
            {
                var p = Plan(info, Host80G, Rtx4070S, eng, ctx);
                _out.WriteLine($"UD-{q} {ctx / 1024}K: mode {p.GpuMode} cache {p.Gpu!.CacheMib} vram {p.Gpu.EstVramMib} kv {p.Gpu.KvType} " +
                    $"ub {p.Gpu.Ubatch} tps {p.EstimatedBaseTokPerSec}/{p.EstimatedTokPerSec} pp {p.Gpu.EstPrefillTps}");
                Assert.Equal("mec", p.GpuMode);
                Assert.True(p.Gpu.EstVramMib <= 11000);
            }
        }
    }

    /// <summary>
    /// Bench hook: with MNEMO_DUMP_ARMS=path set, writes the app's own OVERLOAD plans for the local UD files (16K and 128K) as
    /// bench_v9 arms, so the engine runs exactly what the app would launch.
    /// </summary>
    [Fact]
    public void DumpAppPlansAsBenchArms()
    {
        string? outPath = Environment.GetEnvironmentVariable("MNEMO_DUMP_ARMS");
        string engDir = @"D:\Research\moe-ssd-cpu\third_party\llama.cpp";
        if (string.IsNullOrWhiteSpace(outPath) || !Directory.Exists(engDir)) return;
        var gpu = new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 12282, 10900, false);
        var arms = new List<object>();
        var models = new List<(string Id, string Path, string? Draft, int[] Ctx)>
        {
            ("q4", @"D:\mnemonic-models\qwen4-ud\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", null, new[] { 16384, 131072 }),
            ("q3", @"D:\mnemonic-models\qwen4-ud\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", null, new[] { 16384, 131072 }),
            ("e6", @"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf", null, new[] { 16384 }),
            ("mneme1q3", @"D:\mnemonic-models\mneme1\mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf", null, new[] { 16384 }),
            ("nanbeige", @"D:\mnemonic-models\nanbeige43\Nanbeige4.3-3B-Q4_K_M.gguf", @"D:\mnemonic-models\nanbeige43\Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf", new[] { 32768 }),
            ("q38q3", @"D:\mnemonic-models\qwen38-flash-next\UD-Q3_K_XL\Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf", null, new[] { 16384 }),
            ("q38q4", @"D:\mnemonic-models\qwen38-flash-next\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", null, new[] { 16384 }),
        };
        bool safe = Environment.GetEnvironmentVariable("MNEMO_DUMP_SAFE") == "1";
        foreach (var (q, path, draft, ctxs) in models)
        {
            if (!File.Exists(path)) continue;
            var info = GgufInspector.Inspect(path);
            foreach (int ctx in ctxs)
            {
                var p = RunPlanCalculator.Compute(info, Host80G, 0.0, "lossless", ctx, draft, engDir, mnemoKvEnabled: true,
                    mnemoKvRamFrac: 0.20, isInstalled: true, gpu: gpu, gpuEnabled: true, gpuPreset: 3, overload: !safe);
                var argv = p.BuildServerArgs("127.0.0.1", 18097).ToList();
                arms.Add(new
                {
                    id = $"app_{q}_{ctx / 1024}k" + (safe ? "_safe" : ""),
                    exe = p.BinaryServerPath,
                    argv,
                    base_env = p.EnvVars,
                    desc = $"app plan {p.GpuMode} cache {p.Gpu?.CacheMib} forecast {p.EstimatedBaseTokPerSec}/{p.EstimatedTokPerSec}",
                    policy = "below+noeco",
                    build = "v9 app plan",
                    depth = ctx > 32768 ? 120000 : (int?)null,
                });
                _out.WriteLine($"{q} {ctx}: {p.GpuMode} {p.BinaryServerPath} {string.Join(' ', argv)}");
                if (q != "q4" && q != "q3") continue;
                // the plan an engine without the cache gets (v8.1.3's OVERLOAD hybrid), on the real binaries
                var h = RunPlanCalculator.Compute(info, Host80G, 0.0, "lossless", ctx, draft, FakeEngineDir(mec: false),
                    mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: gpu, gpuEnabled: true, gpuPreset: 3, overload: true);
                string build = Path.GetFileNameWithoutExtension(h.BinaryServerPath) switch
                {
                    "llama-server-clang-vulkan" => "build-mnemo-clang-vulkan",
                    "llama-server-noomp-vulkan" => "build-mnemo-vulkan",
                    "llama-server-clang" => "build-mnemo-clang",
                    _ => "build-mnemo",
                };
                arms.Add(new
                {
                    id = $"app_{q}_{ctx / 1024}k_hyb",
                    exe = Path.Combine(engDir, build, "bin", "llama-server.exe"),
                    argv = h.BuildServerArgs("127.0.0.1", 18097).ToList(),
                    base_env = h.EnvVars,
                    desc = $"app plan without the cache {h.GpuMode} layers {h.Gpu?.GpuExpertLayers} forecast {h.EstimatedBaseTokPerSec}/{h.EstimatedTokPerSec}",
                    policy = "below+noeco",
                    build = "v9 app plan, engine without the cache",
                    depth = ctx > 32768 ? 120000 : (int?)null,
                });
                _out.WriteLine($"{q} {ctx} hyb: {h.GpuMode} layers {h.Gpu?.GpuExpertLayers} fc {h.EstimatedTokPerSec}");
            }
        }
        File.WriteAllText(outPath, System.Text.Json.JsonSerializer.Serialize(arms, new System.Text.Json.JsonSerializerOptions
        {
            WriteIndented = true,
            DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull,
        }));
    }

    [Fact]
    public void MeasureThisRig_WhenAsked()
    {
        // MNEMO_RIGCAL=1: the calibrator on this PC (the reference value of RunPlanCalculator.RefMeasuredRamGbs)
        if (Environment.GetEnvironmentVariable("MNEMO_RIGCAL") != "1") return;
        var rig = RigCalibrator.Run(Host80G, Array.Empty<string>(), s => _out.WriteLine(s), CancellationToken.None);
        foreach (var p in rig.RamBandwidth) _out.WriteLine($"ram t{p.Threads} eco {p.EcoQoS}: {p.GBps} GB/s");
        _out.WriteLine($"measured {RigStore.MeasuredRamGbs(rig)} GB/s");
    }

    [Fact]
    public async Task BenchV2_RealEngine_WhenAsked()
    {
        // MNEMO_BENCH_IT=1: Bench v2 on the real engine (Nanbeige 3B, GPU): a warm-up run, three measured runs, their median
        if (Environment.GetEnvironmentVariable("MNEMO_BENCH_IT") != "1") return;
        string engDir = @"D:\Research\moe-ssd-cpu\third_party\llama.cpp";
        var info = GgufInspector.Inspect(@"D:\mnemonic-models\nanbeige43\Nanbeige4.3-3B-Q4_K_M.gguf");
        var gpu = new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 12282, 10900, false);
        var plan = RunPlanCalculator.Compute(info, Host80G, 0.0, "lossless", 4096, null, engDir, mnemoKvEnabled: true,
            mnemoKvRamFrac: 0.20, isInstalled: true, gpu: gpu, gpuEnabled: true, gpuPreset: 3, overload: true);
        using var em = new EngineManager();
        var res = await em.RunBenchmarkAsync(plan, 96, "Explain in five sentences why NVMe drives are faster than SATA SSDs.",
            s => _out.WriteLine(s), CancellationToken.None);
        _out.WriteLine($"median {res.GenTps} range {res.GenTpsMin}-{res.GenTpsMax} first {res.FirstRunGenTps} ttft {res.TtftMs} ms runs {res.Runs} prompt {res.PromptTps}");
        Assert.Equal(3, res.Runs);
        Assert.InRange(res.GenTps, res.GenTpsMin, res.GenTpsMax);
        Assert.Contains("\"runs\"", res.RawJson);
    }

    [Fact]
    public void Qwen38_InspectPrint()
    {
        foreach (var path in new[]
        {
            @"D:\mnemonic-models\qwen38-flash-next\Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            @"D:\mnemonic-models\qwen38-flash-next\UD-Q3_K_XL\Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf",
        })
        {
            if (!File.Exists(path)) continue;
            var info = GgufInspector.Inspect(path);
            _out.WriteLine((info with { SplitFiles = Array.Empty<string>() }).ToString());
        }
    }

    [Fact]
    public void LaptopPlans_Print()
    {
        // Maxim's laptop: i5-10300H 4C/8T, 16 GB DDR4 (~9 GB free), GTX 1650 Ti 4 GB
        var laptop = new HardwareInfo("Intel Core i5-10300H", 4, 8, 15.8, 9.0, 43, "DDR4", 2933, @"C:\", 60.0, false);
        string eng = FakeEngineDir(mec: true);
        var files = new (string Id, string Path)[]
        {
            ("mneme1q3", @"D:\mnemonic-models\mneme1\mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf"),
            ("mneme1q4", @"D:\mnemonic-models\mneme1\mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf"),
            ("q4ud", @"D:\mnemonic-models\qwen4-ud\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            ("e6", @"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"),
        };
        foreach (var (id, path) in files)
        {
            if (!File.Exists(path)) continue;
            var info = GgufInspector.Inspect(path);
            foreach (bool ov in new[] { false, true })
            foreach (int ctx in new[] { 4096, 32768 })
            {
                var p = Plan(info, laptop, Gtx1650Ti, eng, ctx, overload: ov);
                Assert.True(p.RamTargetGib <= laptop.TotalRamGib, $"{id} {ctx} ov {ov}: RAM {p.RamTargetGib}");
                _out.WriteLine($"{id} {ctx / 1024}K ov {ov}: {p.GpuMode} layers {p.Gpu?.GpuExpertLayers} cache {p.Gpu?.CacheMib} vram {p.Gpu?.EstVramMib} ram {p.RamTargetGib} pool {p.PoolMb} tps {p.EstimatedTokPerSec}");
            }
        }
    }

    [Fact]
    public void BundledProfiles_AreOnlyUsedForAModelOfTheirShape()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v900_prof_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string mec = Path.Combine(dir, "mec.prof"), ssd = Path.Combine(dir, "ssd.prof");
        File.WriteAllText(mec, "MNEME_PROF_V1 41 256\n0 1 2\n");
        File.WriteAllText(ssd, "MNEME_PROF_V1 40 256\n0 1 2\n");
        var qwen4 = Qwen4("q4");
        Assert.True(RunPlanCalculator.ProfileFits(mec, qwen4 with { NLayer = 41, MtpLayers = 1, NExperts = 256 }));
        Assert.True(RunPlanCalculator.ProfileFits(ssd, qwen4 with { NLayer = 41, MtpLayers = 1, NExperts = 256 }));
        // Qwen3.8-Flash-Next: the same architecture name, 48 layers of 512 experts
        Assert.False(RunPlanCalculator.ProfileFits(mec, qwen4 with { NLayer = 48, MtpLayers = 0, NExperts = 512 }));
        Assert.False(RunPlanCalculator.ProfileFits(Path.Combine(dir, "missing.prof"), qwen4));
    }

    [Fact]
    public void Qwen38_PlanInfo()
    {
        string path = @"D:\mnemonic-models\qwen38-flash-next\UD-Q3_K_XL\Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00004.gguf";
        if (!File.Exists(path)) return;
        var info = GgufInspector.Inspect(path);
        const double G = 1024.0 * 1024 * 1024;
        _out.WriteLine($"total {info.TotalBytes / G:F1} routed {info.RoutedBytes / G:F1} dense {info.DenseBytes / G:F1} lazy {info.LazyBytes / G:F1} layers {info.NLayer} moe {info.MoeLayers} mtp {info.MtpLayers}");
        string eng = FakeEngineDir(mec: true);
        foreach (bool ov in new[] { false, true })
        {
            var p = Plan(info, Host80G, Rtx4070S, eng, 16384, overload: ov);
            _out.WriteLine($"ov {ov}: gpu {p.GpuMode} layers {p.Gpu?.GpuExpertLayers} ram {p.RamTargetGib} min {p.RamMinGib} max {p.RamMaxGib} fixed {p.FixedBytesGib} pool {p.PoolMb} tps {p.EstimatedTokPerSec}");
        }
    }

    [Fact]
    public void StageLayout_BigWindowsGetTheControlStage()
    {
        // v9.0.5: windows of at least 1440 x 820 lay the Control tab out as a stage (ring on top, speed-by-context chart)
        string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string html = File.ReadAllText(Path.Combine(appDir, "wwwroot", "index.html"));
        string css = File.ReadAllText(Path.Combine(appDir, "wwwroot", "styles.css"));
        string js = File.ReadAllText(Path.Combine(appDir, "wwwroot", "app.js"));
        string stage = File.ReadAllText(Path.Combine(appDir, "wwwroot", "stage.js"));
        string bridge = File.ReadAllText(Path.Combine(appDir, "Tray", "BridgeController.cs"));
        Assert.Contains("stage.js?v=" + AppSettings.AppVersion.TrimStart('v'), html);
        Assert.Contains("id=\"stage-insight\"", html);
        Assert.Contains("id=\"si-chart\"", html);
        Assert.Contains("html.stage .tab-panel.ctrl-panel.active", css);
        Assert.Contains("html.stage .ctrl-panel .hero-column { display: contents; }", css);
        Assert.Contains("discHorizontal()", js);
        Assert.Contains("STAGE_MIN_W = 1440", stage);
        Assert.Contains("msg.ctxCurve", stage);
        Assert.DoesNotContain("innerHTML", stage);
        Assert.Contains("ctxCurve = BuildCtxCurve(", bridge);
    }

    [Fact]
    public void MecDecodeModel_MatchesTheMeasuredAnchors()
    {
        // RTX 4070 SUPER, 16K, 2K prompts: UD-Q4_K_XL 6.5 GB banks 53.0 tok/s, UD-Q3_K_XL 6.8 GB 62.3 (no MTP)
        string q4Path = @"D:\mnemonic-models\qwen4-ud\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
        string q3Path = @"D:\mnemonic-models\qwen4-ud\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf";
        double tf = GpuPlanner.EstimateTflops(Rtx4070S.Name, Rtx4070S.TotalMib);
        // Q3 E6 (6.8 GB banks, 79.5 tok/s with MTP 2 = ~72.9 without it)
        string e6Path = @"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf";
        foreach (var (path, cache, measured) in new[] { (q4Path, 6500.0, 53.0), (q3Path, 6800.0, 62.3), (e6Path, 6816.0, 72.9) })
        {
            if (!File.Exists(path)) continue;
            var info = GgufInspector.Inspect(path);
            double tps = 1000.0 / GpuPlanner.EstimateMecDecodeMs(info, cache, tf, 8192, "f16");
            _out.WriteLine($"{Path.GetFileName(path)}: routed {info.RoutedBytes / 1048576.0:F0} MiB dense {info.DenseBytes / 1048576.0:F0} MiB forecast {tps:F1} measured {measured}");
            Assert.InRange(tps, measured * 0.85, measured * 1.15);
        }
    }
}
