using System.Drawing;
using System.Text.Json;
using System.Windows.Forms;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v8.0.0: Redesign (Classic Mnemonic + Yandex Vibe themes, infinite rotary disc, M3 Expressive controls,
/// unified 820x560 native-taskbar window, scoped ModelProfiles, Flint v1.1 removal) + OVERLOAD mode
/// (uncapped VRAM/RAM while preserving all mnemonic optimizations + Dual-NVMe & DeepSeek Phase 0 hooks).
/// </summary>
public sealed class V800Tests
{
    [Fact]
    public void AppSettings_V800Defaults_UpgradeCleanlyFromV7_AndMigrateFlint11()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v800_cfg_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            Assert.Equal("v9.5.0", AppSettings.AppVersion);

            string path = Path.Combine(dir, "settings.json");
            File.WriteAllText(path, """
            {
              "SelectedModelId": "flint11",
              "RamTargetGib": 6.5,
              "Mode": "turbo",
              "ContextSize": 32768,
              "GpuEnabled": true,
              "GpuPreset": 2
            }
            """);

            var cfg = AppSettings.Load(path);
            Assert.Equal("minicpm5", cfg.SelectedModelId);
            Assert.Equal("classic", cfg.Theme);
            Assert.False(cfg.OverloadMode);
            Assert.Equal("", cfg.SecondaryModelsDir);
            Assert.NotNull(cfg.ModelProfiles);

            // Rejected/unknown theme falls back cleanly to "classic"
            cfg.Theme = "cyber-hybrid";
            cfg.Normalize();
            Assert.Equal("classic", cfg.Theme);

            cfg.Theme = "VIBE";
            cfg.Normalize();
            Assert.Equal("vibe", cfg.Theme);

            // Scoped profiles keep safe: and overload: strictly isolated
            var safeProf = cfg.GetOrCreateProfile("qwen4", overload: false);
            safeProf.RamTargetGib = 7.8;
            safeProf.Mode = "turbo";
            safeProf.ContextSize = 32768;
            safeProf.GpuEnabled = false;

            var ovProf = cfg.GetOrCreateProfile("qwen4", overload: true);
            ovProf.RamTargetGib = 36.0;
            ovProf.Mode = "balanced";
            ovProf.ContextSize = 131072;
            ovProf.GpuEnabled = true;
            ovProf.GpuPreset = 3;

            cfg.OverloadMode = true;
            cfg.SecondaryModelsDir = @"C:\mnemo_nvme2";
            cfg.Save(path);

            var reloaded = AppSettings.Load(path);
            Assert.Equal("vibe", reloaded.Theme);
            Assert.True(reloaded.OverloadMode);
            Assert.Equal(@"C:\mnemo_nvme2", reloaded.SecondaryModelsDir);

            var rSafe = reloaded.GetProfile("qwen4", overload: false);
            var rOv = reloaded.GetProfile("qwen4", overload: true);
            Assert.NotNull(rSafe);
            Assert.NotNull(rOv);
            Assert.Equal(7.8, rSafe!.RamTargetGib, 2);
            Assert.Equal("balanced", rSafe.Mode); // v9.2.1: a stored Turbo opens as Fast (balanced)
            Assert.False(rSafe.GpuEnabled);
            Assert.Equal(36.0, rOv!.RamTargetGib, 2);
            Assert.Equal("balanced", rOv.Mode);
            Assert.True(rOv.GpuEnabled);
            Assert.Equal(3, rOv.GpuPreset);

            // Legacy bare modelId key normalizes to "safe:<id>"
            File.WriteAllText(path, """
            {
              "ModelProfiles": {
                "minicpm5": { "RamTargetGib": 5.5, "Mode": "balanced", "ContextSize": 16384 }
              }
            }
            """);
            var legacy = AppSettings.Load(path);
            var migrated = legacy.GetProfile("minicpm5", overload: false);
            Assert.NotNull(migrated);
            Assert.Equal(5.5, migrated!.RamTargetGib, 2);
            Assert.Null(legacy.GetProfile("minicpm5", overload: true));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void ModelCatalog_RemovesFlint11_AndKeepsExactlyFourCuratedModels()
    {
        Assert.Null(ModelCatalog.FindSpec("flint11"));
        Assert.Null(ModelCatalog.FindSpec("qwen3_80b"));
        Assert.Equal(
            new[] { "qwen4", "mneme1", "minicpm5", "nanbeige43", "qwen38-flash-next" },
            ModelCatalog.CuratedModels.Select(m => m.Id).ToArray());
    }

    [Fact]
    public void GgufInspector_Inspect_FindsSplitShardsAcrossSecondaryDirectory()
    {
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v800_split_" + Guid.NewGuid().ToString("N"));
        string drive1 = Path.Combine(root, "nvme1");
        string drive2 = Path.Combine(root, "nvme2");
        Directory.CreateDirectory(drive1);
        Directory.CreateDirectory(drive2);
        try
        {
            string s1 = Path.Combine(drive1, "deepseek41-00001-of-00002.gguf");
            string s2 = Path.Combine(drive2, "deepseek41-00002-of-00002.gguf");
            ModelPlanningTests.WriteSyntheticGguf(s1);
            ModelPlanningTests.WriteSyntheticGguf(s2);

            var singleDir = GgufInspector.Inspect(s1);
            Assert.Single(singleDir.SplitFiles);

            var dualDir = GgufInspector.Inspect(s1, new[] { drive2 });
            Assert.Equal(2, dualDir.SplitFiles.Count);
            Assert.Contains(s1, dualDir.SplitFiles);
            Assert.Contains(s2, dualDir.SplitFiles);
            Assert.Equal(singleDir.TotalBytes * 2, dualDir.TotalBytes);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly HardwareInfo Host16G =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 9.5, 40, "DDR4", 3200, @"D:\", 200.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11400, false);

    private static string FakeV8EngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v800_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new");
        return dir;
    }

    [Fact]
    public void Overload_HybridFullVram_EmitsKvCacheTypeWithoutOt_AndSsdModeDegradesToUncappedDense()
    {
        string eng = FakeV8EngineDir();
        try
        {
            // 1. MiniCPM5 (8.0 GiB total) on 12 GB RTX 4070 SUPER in OVERLOAD MAX @ 4K:
            //    All 28 routed MoE layers fit in ~92% VRAM (~11.3 GiB) -> 100% hybrid in VRAM!
            var miniSpec = ModelCatalog.FindSpec("minicpm5")!;
            var (miniInfo, _) = ModelCatalog.BuildPreviewGgufInfo(miniSpec, assumeE5: true, quant: "q4");
            miniInfo = miniInfo with { Path = @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" };

            var safeMax = RunPlanCalculator.Compute(miniInfo, Host80G, 0.0, "turbo", 4096, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: false);
            Assert.Equal("dense", safeMax.GpuMode);
            Assert.True(safeMax.Gpu!.EstVramMib <= 2048);

            var ovMax = RunPlanCalculator.Compute(miniInfo, Host80G, 0.0, "turbo", 4096, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
            Assert.True(ovMax.Overload);
            Assert.Equal("hybrid", ovMax.GpuMode);
            Assert.Equal(27, ovMax.Gpu!.GpuExpertLayers);
            Assert.Equal(27, ovMax.Gpu.MoeLayers);
            Assert.True(ovMax.Gpu.EstVramMib > 8000 && ovMax.Gpu.EstVramMib <= 11300);
            Assert.Equal(0, ovMax.PoolMb);

            // BuildBaseArgs MUST still emit -ctk/-ctv (q8_0) when GpuExpertLayers == MoeLayers, and MUST NOT emit -ot!
            var fullVramArgs = ovMax.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains("-ctk", fullVramArgs);
            Assert.Contains("-ctv", fullVramArgs);
            Assert.DoesNotContain("-ot", fullVramArgs);
            // Optimizations + Zero-Lag threads stay active in OVERLOAD
            Assert.Equal("1", ovMax.EnvVars["LLAMA_MOE_KQ256"]);
            Assert.Contains("--cache-disk", fullVramArgs);
            Assert.Equal(safeMax.Threads, ovMax.Threads); // Zero-Lag thread budget stays identical to 16GB SAFE (IdleBoost scales on idle)

            // 2. Qwen4 (32.2 GiB) on 16 GB PC in OVERLOAD MAX (SSD streaming poolMb > 0):
            //    MUST degrade MAX cleanly to uncapped dense (NOT lock MAX down to GENERATE!)
            var q4Spec = ModelCatalog.FindSpec("qwen4")!;
            var (q4Info, _) = ModelCatalog.BuildPreviewGgufInfo(q4Spec, assumeE5: true, quant: "q4");
            q4Info = q4Info with { Path = @"D:\models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf" };

            var q4Ssd = RunPlanCalculator.Compute(q4Info, Host16G, 7.5, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
            Assert.True(q4Ssd.PoolMb > 0);
            Assert.Equal("dense", q4Ssd.GpuMode);
            Assert.Equal(3, q4Ssd.Gpu!.Preset); // MAX stays selected, never locked to GENERATE!
            Assert.True(q4Ssd.Gpu.Presets![3].Available);
            Assert.True(q4Ssd.Gpu.KvOnGpu); // Uncapped 12 GB VRAM holds full Qwen4 dense + 32K KV!
            Assert.True(q4Ssd.EnvVars.ContainsKey("LLAMA_MOE_TAIL_COLD_TOPP"));

            // 3. Local Qwen3-Next / long-context 256K on 4 GB GPU in OVERLOAD MAX:
            //    Dense stays in VRAM while KV falls back to mnemo-kv + LLAMA_RS_OFFLOAD=1!
            var localQ3Next = q4Info with
            {
                Path = @"D:\models\local\qwen3next.gguf",
                Arch = "qwen3next", NLayer = 48, NAttnLayers = 12, NExperts = 512, KTrain = 10,
                RoutedBytes = 46_800_000_000L, DenseBytes = 1_598_000_000L, LazyBytes = 0L, BlkNextnBytes = 0L, MtpLayers = 0
            };
            var gtx4g = new GpuInfo(0, "NVIDIA GeForce GTX 1650", 4096, 3800, false);
            var q3Long = RunPlanCalculator.Compute(localQ3Next, Host16G, 6.5, "turbo", 262144, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: gtx4g, gpuEnabled: true, gpuPreset: 3, overload: true);
            Assert.Equal("dense", q3Long.GpuMode);
            Assert.False(q3Long.Gpu!.KvOnGpu);
            Assert.True(q3Long.MnemoKvActive);
            Assert.Equal("1", q3Long.EnvVars["LLAMA_RS_OFFLOAD"]);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void Overload_PresetForecasts_ForwardOverloadToMaxPresetTile()
    {
        string eng = FakeV8EngineDir();
        try
        {
            var miniSpec = ModelCatalog.FindSpec("minicpm5")!;
            var (miniInfo, _) = ModelCatalog.BuildPreviewGgufInfo(miniSpec, assumeE5: true, quant: "q4");
            miniInfo = miniInfo with { Path = @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" };

            // Even when currently on preset 1 (PROMPT), presetForecasts must forecast MAX using overload=true!
            var plan = RunPlanCalculator.Compute(miniInfo, Host80G, 0.0, "lossless", 4096, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 1,
                presetForecasts: true, overload: true);

            var maxPreset = plan.Gpu!.Presets![3];
            Assert.True(maxPreset.Available);
            Assert.Equal("hybrid", maxPreset.Mode);
            Assert.True(maxPreset.ExpertLayers > 0);
            Assert.True(maxPreset.VramMib > 4096);
            Assert.True(maxPreset.DecodeTps > plan.Gpu.Presets[2].DecodeTps);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void Overload_DeepSeek41Phase0Hooks_EmitSplitPathMap_PrefetchOff_AndDraftDspark()
    {
        string eng = FakeV8EngineDir();
        try
        {
            var dsInfo = new GgufModelInfo(
                Path: @"D:\models\deepseek41\ds41-00001-of-00004.gguf",
                SplitFiles: new[] { @"D:\models\deepseek41\ds41-00001-of-00004.gguf" },
                Arch: "deepseek41", Name: "DeepSeek-V4.1-Flash", NLayer: 40, NEmbd: 4096,
                NExperts: 384, KTrain: 6, FfnExpDim: 1024, NKvHeads: 4, HeadDim: 128,
                TotalBytes: 240_000_000_000L, RoutedBytes: 200_000_000_000L, DenseBytes: 8_000_000_000L,
                LazyBytes: 32_000_000_000L, BlkNextnBytes: 0L, ActiveBytesPerTok: 4_500_000_000L,
                HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L, NAttnLayers: 40, MaxContext: 131072);

            var plan = RunPlanCalculator.Compute(dsInfo, Host80G, 0.0, "balanced", 32768,
                draftPath: @"D:\models\deepseek41\dspark-deepseek41-Q4_0.gguf", engineDir: eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, mnemoKvDir: @"D:\models",
                isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3,
                overload: true, secondaryModelsDir: @"C:\mnemo_nvme2");

            Assert.Equal("off", plan.PrefetchMode);
            Assert.Equal("draft-dspark", plan.DraftSpecType);
            Assert.Equal(@"D:\models;C:\mnemo_nvme2", plan.EnvVars["LLAMA_SPLIT_PATH_MAP"]);
            Assert.True(plan.RamTargetGib >= 58.0);
            Assert.True(plan.PoolMb > 40000);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void OverlayWindow_HasMinimizeBoxAndSysMenu_AndUnified980x630DpiScaledSize()
    {
        var wa = new Rectangle(0, 0, 1920, 1040);
        var szCtrl96 = OverlayWindow.ComputeScaledSize(compact: true, dpi: 96, workingArea: wa);
        var szChat96 = OverlayWindow.ComputeScaledSize(compact: false, dpi: 96, workingArea: wa);
        Assert.Equal(new Size(980, 630), szCtrl96);
        Assert.Equal(szCtrl96, szChat96); // Zero tab-switch jump!

        // 125% DPI (120 DPI) on 2560x1440 monitor -> exact 1225x788 physical pixels = 980x630 CSS pixels!
        var wa1440 = new Rectangle(0, 0, 2560, 1380);
        var sz125 = OverlayWindow.ComputeScaledSize(compact: true, dpi: 120, workingArea: wa1440);
        Assert.Equal(new Size(1225, 788), sz125);

        // 150% DPI on 1920x1040 fits cleanly without horizontal/vertical overflow
        var sz150 = OverlayWindow.ComputeScaledSize(compact: true, dpi: 144, workingArea: wa);
        Assert.Equal(1470, sz150.Width);
        Assert.Equal(945, sz150.Height);
        Assert.True(sz150.Height <= wa.Height - 24);

        // Auto-fit expansion clamps cleanly on small 1366x728 displays at 150% DPI
        var smallWa = new Rectangle(0, 0, 1366, 728);
        var szSmall = OverlayWindow.ComputeScaledSize(compact: true, dpi: 144, workingArea: smallWa, cssWidth: 1120, cssHeight: 700);
        Assert.True(szSmall.Width <= smallWa.Width - 24);
        Assert.True(szSmall.Height <= smallWa.Height - 24);

        using var win = new OverlayWindow(Path.GetTempPath(), 0);
        var cp = (CreateParams)typeof(OverlayWindow)
            .GetProperty("CreateParams", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .GetValue(win)!;
        const int WS_MINIMIZEBOX = 0x00020000;
        const int WS_SYSMENU = 0x00080000;
        Assert.Equal(WS_MINIMIZEBOX, cp.Style & WS_MINIMIZEBOX);
        Assert.Equal(WS_SYSMENU, cp.Style & WS_SYSMENU);
        Assert.Equal(FormBorderStyle.None, win.FormBorderStyle);
    }

    [Fact]
    public async Task ModelProfiles_ScopeIsolatesSafeAndOverload_AndRestoresLastSelectedModel()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_v800_br_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var settingsPath = Path.Combine(tmpDir, "settings.json");
            var settings = AppSettings.Load(settingsPath);
            settings.ModelsDir = Path.Combine(tmpDir, "models");

            using var engine = new EngineManager();
            using var chat = new ChatSessionService();
            var dl = new ModelDownloader();
            var sent = new List<string>();

            using var bridge = new BridgeController(
                settings, settingsPath, tmpDir, Array.Empty<string>(),
                engine, chat, dl,
                postToUi: json => sent.Add(json),
                requestWindowAction: (_, _) => { },
                pickFolderDialog: () => @"C:\mnemo_nvme2",
                pickGgufDialog: () => null,
                saveJsonDialog: (_, _) => { },
                copyClipboard: _ => { });

            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");

            // Configure qwen4 in 16GB SAFE mode
            await bridge.HandleMessageAsync("{\"cmd\":\"select_model\",\"modelId\":\"qwen4\"}");
            await bridge.HandleMessageAsync("{\"cmd\":\"compute_plan\",\"modelId\":\"qwen4\",\"ramTargetGib\":7.9,\"mode\":\"turbo\",\"ctxSize\":32768}");
            await bridge.HandleMessageAsync("{\"cmd\":\"set_model_gpu\",\"modelId\":\"qwen4\",\"gpuEnabled\":false}");

            // Switch to minicpm5 and configure separately
            await bridge.HandleMessageAsync("{\"cmd\":\"select_model\",\"modelId\":\"minicpm5\"}");
            await bridge.HandleMessageAsync("{\"cmd\":\"compute_plan\",\"modelId\":\"minicpm5\",\"ramTargetGib\":5.2,\"mode\":\"balanced\",\"ctxSize\":16384}");

            // Switch back to qwen4 -> MUST restore 7.9 GiB / turbo / 32768 (NOT reset RamTargetGib to 0!)
            await bridge.HandleMessageAsync("{\"cmd\":\"select_model\",\"modelId\":\"qwen4\"}");
            Assert.Equal(7.9, settings.RamTargetGib, 2);
            Assert.Equal("balanced", settings.Mode); // v9.2.1: a sent Turbo is kept as Fast (balanced)
            Assert.Equal(32768, settings.ContextSize);

            // Toggle Theme to Yandex Vibe
            await bridge.HandleMessageAsync("{\"cmd\":\"set_theme\",\"theme\":\"vibe\"}");
            Assert.Equal("vibe", settings.Theme);

            // Toggle OVERLOAD ON -> configure qwen4 with 32 GiB in OVERLOAD -> SAFE profile stays untouched!
            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload\",\"overload\":true}");
            Assert.True(settings.OverloadMode);
            await bridge.HandleMessageAsync("{\"cmd\":\"compute_plan\",\"modelId\":\"qwen4\",\"ramTargetGib\":32.0,\"mode\":\"balanced\",\"ctxSize\":131072}");
            Assert.Equal(32.0, settings.RamTargetGib, 2);

            // Toggle OVERLOAD OFF -> MUST restore SAFE profile (7.9 GiB / turbo / 32768), NOT 32 GiB!
            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload\",\"overload\":false}");
            Assert.False(settings.OverloadMode);
            Assert.Equal(7.9, settings.RamTargetGib, 2);
            Assert.Equal("balanced", settings.Mode); // v9.2.1: a sent Turbo is kept as Fast (balanced)
            Assert.Equal(32768, settings.ContextSize);

            // Secondary NVMe dir picker & clear
            await bridge.HandleMessageAsync("{\"cmd\":\"pick_secondary_models_dir\"}");
            Assert.Equal(@"C:\mnemo_nvme2", settings.SecondaryModelsDir);
            await bridge.HandleMessageAsync("{\"cmd\":\"clear_secondary_models_dir\"}");
            Assert.Equal("", settings.SecondaryModelsDir);

            // Curated catalog stays strictly 4 models in both modes (no qwen3_80b, no flint11)
            string lastState = sent.Last(s => s.Contains("\"event\":\"state\"", StringComparison.Ordinal));
            using var doc = JsonDocument.Parse(lastState);
            Assert.Equal(ModelCatalog.CuratedModels.Count, doc.RootElement.GetProperty("catalog").GetArrayLength());
            Assert.Equal("vibe", doc.RootElement.GetProperty("settings").GetProperty("theme").GetString());
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true);
        }
    }

    [Fact]
    public void FrontendAssets_MeetV800RedesignInvariants()
    {
        string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string html = File.ReadAllText(Path.Combine(appDir, "wwwroot", "index.html"));
        string css = File.ReadAllText(Path.Combine(appDir, "wwwroot", "styles.css"));
        string js = File.ReadAllText(Path.Combine(appDir, "wwwroot", "app.js"));

        // 1. Version & zero-innerHTML security invariant
        Assert.Contains("v9.5.0", html);
        Assert.Contains("v9.5.0", js);
        Assert.Contains("id=\"btn-reset-gpu-cap\"", html);
        Assert.Contains("clear_gpu_cap", js);
        Assert.Contains("GPU_PILL_SHORT", js);
        Assert.DoesNotContain("innerHTML", js);

        // 2. Dual curated themes (Classic Mnemonic + Yandex Vibe ONLY — no Cyber Hybrid!)
        Assert.Contains("data-theme=\"classic\"", css);
        Assert.Contains("data-theme=\"vibe\"", css);
        Assert.DoesNotContain("cyber-hybrid", css, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("data-overload=\"true\"", css);

        // 3. Zero-bloat idle animation pause + accessibility
        Assert.Contains(".window-blurred", css);
        Assert.Contains("animation-play-state: paused", css);
        Assert.Contains("prefers-reduced-motion: reduce", css);
        Assert.Contains("color-scheme: only dark;", css);

        // 4. Infinite circular rotary model disc (original '(' left-bowing arc, no flip toggle)
        Assert.Contains("id=\"disc-viewport\"", html);
        Assert.Contains("setPointerCapture", js);
        Assert.Contains("requestAnimationFrame", js);

        // 5. Seamless Floating Header (no running-pill clutter) + Sliding Nav + Fixed-Circle Hero FAB + Interactive mnemonic OVERLOAD trigger
        Assert.DoesNotContain("id=\"running-pill\"", html);
        Assert.Contains("id=\"btn-mnemonic-mode\"", html);
        Assert.Contains("id=\"mnemo-wave\"", html);
        Assert.Contains("id=\"nav-indicator\"", html);
        Assert.Contains("id=\"hero-fab\"", html);
        Assert.Contains("id=\"quant-seg\"", html);
        Assert.Contains("id=\"ctx-track\"", html);
        Assert.Contains("id=\"cfg-port\"", html);
        Assert.Contains("id=\"btn-add-gguf\"", html);
        Assert.Contains("switch_model", js);
        Assert.Contains("set_overload", js);
        Assert.Contains("set_theme", js);
        Assert.Contains("set_model_gpu", js);

        // 6. M3 Expressive motion & ripple + wavy bar + Dual-NVMe Config hook + Living Running Aura
        Assert.Contains("m3-ripple", css);
        Assert.Contains("cubic-bezier(0.34, 1.56, 0.64, 1)", css);
        Assert.Contains("data-running=\"true\"", css);
        Assert.Contains("pick_secondary_models_dir", js);

        // 7. Every $("id") reference in app.js exists in index.html
        var idRefs = System.Text.RegularExpressions.Regex.Matches(js, @"\$\(""([a-z0-9-]+)""\)");
        Assert.True(idRefs.Count > 35, $"Expected >35 DOM ID references, found {idRefs.Count}");
        foreach (System.Text.RegularExpressions.Match m in idRefs)
        {
            string id = m.Groups[1].Value;
            Assert.Contains($"id=\"{id}\"", html);
        }
    }

    [Fact]
    public void ReviewFix_DeepSeek41_BalancedAndTurbo_EmitTailSkipEnvVars()
    {
        string eng = FakeV8EngineDir();
        try
        {
            var dsInfo = new GgufModelInfo(
                Path: @"D:\models\deepseek41\ds41-00001-of-00004.gguf",
                SplitFiles: new[] { @"D:\models\deepseek41\ds41-00001-of-00004.gguf" },
                Arch: "deepseek41", Name: "DeepSeek-V4.1-Flash", NLayer: 40, NEmbd: 4096,
                NExperts: 384, KTrain: 6, FfnExpDim: 1024, NKvHeads: 4, HeadDim: 128,
                TotalBytes: 240_000_000_000L, RoutedBytes: 200_000_000_000L, DenseBytes: 8_000_000_000L,
                LazyBytes: 32_000_000_000L, BlkNextnBytes: 0L, ActiveBytesPerTok: 4_500_000_000L,
                HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L, NAttnLayers: 40, MaxContext: 131072);

            var bal = RunPlanCalculator.Compute(dsInfo, Host80G, 40.0, "balanced", 32768, null, eng, overload: true);
            Assert.Equal("off", bal.PrefetchMode);
            Assert.True(bal.EnvVars.ContainsKey("LLAMA_MOE_TAIL_TOPP"), "Balanced must emit LLAMA_MOE_TAIL_TOPP for deepseek41");
            Assert.True(bal.EnvVars.ContainsKey("LLAMA_MOE_TAIL_MIN_K"));

            var turb = RunPlanCalculator.Compute(dsInfo, Host80G, 40.0, "turbo", 32768, null, eng, overload: true);
            Assert.Equal("off", turb.PrefetchMode);
            Assert.True(turb.EnvVars.ContainsKey("LLAMA_MOE_TAIL_TOPP"), "Turbo must emit LLAMA_MOE_TAIL_TOPP for deepseek41");
            Assert.True(turb.EnvVars.ContainsKey("LLAMA_MOE_TAIL_COLD_TOPP"), "Turbo must emit LLAMA_MOE_TAIL_COLD_TOPP for deepseek41");
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void ReviewFix_OverloadSsd_PresetForecasts_DegradeMaxTileMetadataFromHybridToDense()
    {
        string eng = FakeV8EngineDir();
        try
        {
            var q4Spec = ModelCatalog.FindSpec("qwen4")!;
            var (q4Info, _) = ModelCatalog.BuildPreviewGgufInfo(q4Spec, assumeE5: true, quant: "q4");
            q4Info = q4Info with { Path = @"D:\models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf" };

            // Outer call is GPU OFF (or preset 1) in SSD streaming + OVERLOAD -> MAX tile in presetForecasts
            // must reflect the real degraded dense plan (0 expert layers), NOT stale hybrid layers/VRAM!
            var plan = RunPlanCalculator.Compute(q4Info, Host16G, 7.5, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: false, gpuPreset: 1,
                presetForecasts: true, overload: true);

            var maxTile = plan.Gpu!.Presets![3];
            Assert.True(maxTile.Available);
            Assert.Equal("dense", maxTile.Mode);
            Assert.Equal(0, maxTile.ExpertLayers);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public async Task ReviewFix_Bridge_OverloadConfigGpu_CatalogRefresh_V7Upgrade_AndBenchReset()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_v800_rev_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var settingsPath = Path.Combine(tmpDir, "settings.json");
            // 1. v7.x upgrade: RamTargetGib=6.5 with empty ModelProfiles MUST NOT be zeroed out on startup!
            File.WriteAllText(settingsPath, """
            {
              "SelectedModelId": "qwen4",
              "RamTargetGib": 6.5,
              "Mode": "balanced",
              "ContextSize": 16384,
              "GpuEnabled": false,
              "GpuPreset": 1
            }
            """);
            var settings = AppSettings.Load(settingsPath);
            settings.ModelsDir = Path.Combine(tmpDir, "models");

            using var engine = new EngineManager();
            using var chat = new ChatSessionService();
            var dl = new ModelDownloader();
            var sent = new List<string>();

            using var bridge = new BridgeController(
                settings, settingsPath, tmpDir, Array.Empty<string>(),
                engine, chat, dl,
                postToUi: json => sent.Add(json),
                requestWindowAction: (_, _) => { },
                pickFolderDialog: () => null,
                pickGgufDialog: () => null,
                saveJsonDialog: (_, _) => { },
                copyClipboard: _ => { });

            Assert.Equal(6.5, settings.RamTargetGib, 2);

            // 2. Scope switch quant refresh: set q3 in safe, switch to overload, set q4, switch back to safe -> catalog must refresh to q3!
            await bridge.HandleMessageAsync("{\"cmd\":\"set_model_quant\",\"id\":\"qwen4\",\"quant\":\"q3\"}");
            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload\",\"overload\":true}");
            await bridge.HandleMessageAsync("{\"cmd\":\"set_model_quant\",\"id\":\"qwen4\",\"quant\":\"q4\"}");
            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload\",\"overload\":false}");
            string lastSafeState = sent.Last(s => s.Contains("\"event\":\"state\"", StringComparison.Ordinal));
            using (var docSafe = JsonDocument.Parse(lastSafeState))
            {
                var q4Cat = docSafe.RootElement.GetProperty("catalog").EnumerateArray().First(c => c.GetProperty("id").GetString() == "qwen4");
                Assert.Equal("q3", q4Cat.GetProperty("quant").GetString());
            }

            // 3. In OVERLOAD mode, GPU Assist is automatically full-VRAM (no manual CPU/GPU toggle override needed)
            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload\",\"overload\":true}");
            Assert.True(settings.OverloadMode);
            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload\",\"overload\":false}");
            Assert.False(settings.OverloadMode);

            // 4. Running benchmark on uninstalled model MUST emit bench_progress running=false so UI never sticks disabled!
            sent.Clear();
            await bridge.HandleMessageAsync("{\"cmd\":\"run_benchmark\",\"modelId\":\"qwen4\"}");
            Assert.Contains(sent, s => s.Contains("\"event\":\"bench_progress\"", StringComparison.Ordinal) && s.Contains("\"running\":false", StringComparison.Ordinal));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true);
        }
    }

    [Fact]
    public void ReviewFix_OverlayWindow_AndFrontend_DiscClick_SliderCapture_AndHeroLayoutInvariants()
    {
        string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string winCs = File.ReadAllText(Path.Combine(appDir, "Tray", "OverlayWindow.cs"));
        string js = File.ReadAllText(Path.Combine(appDir, "wwwroot", "app.js"));
        string css = File.ReadAllText(Path.Combine(appDir, "wwwroot", "styles.css"));
        string html = File.ReadAllText(Path.Combine(appDir, "wwwroot", "index.html"));

        // Important #2: OverlayWindow.ShowPanel must restore FormWindowState.Normal BEFORE ApplySizeMode/ClampToScreen
        int showStart = winCs.IndexOf("public async void ShowPanel", StringComparison.Ordinal);
        int showEnd = winCs.IndexOf("public void MinimizeToTaskbar", showStart, StringComparison.Ordinal);
        string showBody = winCs[showStart..showEnd];
        int restoreIdx = showBody.IndexOf("WindowState = FormWindowState.Normal", StringComparison.Ordinal);
        int applyIdx = showBody.IndexOf("ApplySizeMode(", StringComparison.Ordinal);
        Assert.True(restoreIdx > 0 && applyIdx > restoreIdx, "ShowPanel must restore WindowState.Normal before ApplySizeMode");

        // Critical #1: setPointerCapture must be deferred to pointermove (NOT unconditional in pointerdown before drag threshold!)
        int pdStart = js.IndexOf("vp.addEventListener(\"pointerdown\"", StringComparison.Ordinal);
        int pmStart = js.IndexOf("vp.addEventListener(\"pointermove\"", pdStart, StringComparison.Ordinal);
        string pdBody = js[pdStart..pmStart];
        Assert.DoesNotContain("setPointerCapture", pdBody);
        Assert.Contains("clearTimeout(disc.commitTimer)", pdBody);

        // Important #4: split-track M3 slider must capture targetModelId synchronously on drag, and select_model clears sliderDebounce
        int slStart = js.IndexOf("function emitSliderPlan", StringComparison.Ordinal);
        int slEnd = js.IndexOf("function setSliderFromClientX", slStart, StringComparison.Ordinal);
        string slBody = js[slStart..slEnd];
        Assert.Contains("const targetModelId =", slBody);

        // Seamless layout & cache-busting invariants: scrollable hero column + versioned assets + DPI/auto-fit hooks
        Assert.Contains("hero-column scroller", html);
        Assert.Contains("styles.css?v=9.5.0", html);
        Assert.Contains("app.js?v=9.5.0", html);
        Assert.Contains("index.html?v=", winCs);
        Assert.Contains("GetDpiForWindow", winCs);
        Assert.Contains("MonitorFromWindow", winCs);
        Assert.Contains("SetWindowPos", winCs);
        Assert.Contains("SyncSizeToCurrentMonitor", winCs);
        Assert.Contains("WM_SETICON", winCs);
        Assert.Contains("ensure_fit", js);
        Assert.Contains("[data-mode=\"turbo\"].active", css);
    }

    [Fact]
    public void V802_ChatSampling_DryPayload_AntiLoopDetector_AndQ3SsdTurboGuard()
    {
        // 1. Sampling payload includes temperature, top_p, min_p, repeat_penalty, and DRY when AntiLoop=true
        var msgs = new List<object> { new { role = "user", content = "hi" } };
        string jsonOn = JsonSerializer.Serialize(ChatSessionService.BuildRequestPayload(
            "mneme1", msgs, new ChatSamplingOptions(0.25, 0.90, 0.08, 1.07, AntiLoop: true)));
        using (var d = JsonDocument.Parse(jsonOn))
        {
            Assert.Equal(0.25, d.RootElement.GetProperty("temperature").GetDouble(), 2);
            Assert.Equal(0.90, d.RootElement.GetProperty("top_p").GetDouble(), 2);
            Assert.Equal(0.08, d.RootElement.GetProperty("min_p").GetDouble(), 2);
            Assert.Equal(1.07, d.RootElement.GetProperty("repeat_penalty").GetDouble(), 2);
            // v8.0.8 code-safe DRY: gentle 0.40 multiplier, allowed_length=5 (6+ token repeats), 256w, no presence_penalty
            Assert.Equal(0.40, d.RootElement.GetProperty("dry_multiplier").GetDouble(), 2);
            Assert.Equal(5, d.RootElement.GetProperty("dry_allowed_length").GetInt32());
            Assert.Equal(256, d.RootElement.GetProperty("dry_penalty_last_n").GetInt32());
            Assert.False(d.RootElement.TryGetProperty("presence_penalty", out _));
            Assert.False(d.RootElement.TryGetProperty("reasoning_budget_tokens", out _));
        }

        // Opt-in reasoning_budget_tokens is OFF (omitted) by default, and emitted only when > 0
        string jsonThink = JsonSerializer.Serialize(ChatSessionService.BuildRequestPayload(
            "mneme1", msgs, new ChatSamplingOptions(ReasoningBudget: 2048)));
        using (var d = JsonDocument.Parse(jsonThink))
        {
            Assert.Equal(1.00, d.RootElement.GetProperty("repeat_penalty").GetDouble(), 2);
            Assert.Equal(2048, d.RootElement.GetProperty("reasoning_budget_tokens").GetInt32());
        }

        // Legacy v8.0.2-v8.0.7 settings.json with default ChatRepeatPenalty=1.05 migrates cleanly to 1.00, while custom 1.12 stays!
        var tmpMig = Path.Combine(Path.GetTempPath(), $"mnemo_v808_mig_{Guid.NewGuid():N}.json");
        try
        {
            File.WriteAllText(tmpMig, """{"ChatRepeatPenalty": 1.05, "ChatAntiLoop": true}""");
            var migrated = AppSettings.Load(tmpMig);
            Assert.Equal(1.00, migrated.ChatRepeatPenalty, 2);
            Assert.Equal(0, migrated.ChatReasoningBudget);

            File.WriteAllText(tmpMig, """{"ChatRepeatPenalty": 1.12, "ChatAntiLoop": true}""");
            var custom = AppSettings.Load(tmpMig);
            Assert.Equal(1.12, custom.ChatRepeatPenalty, 2);
        }
        finally { if (File.Exists(tmpMig)) File.Delete(tmpMig); }

        string jsonOff = JsonSerializer.Serialize(ChatSessionService.BuildRequestPayload(
            "mneme1", msgs, new ChatSamplingOptions(0.60, 0.95, 0.05, 1.05, AntiLoop: false)));
        using (var d = JsonDocument.Parse(jsonOff))
        {
            Assert.False(d.RootElement.TryGetProperty("dry_multiplier", out _));
        }

        // 2. Degenerate verbatim line-loop detection (exact Screenshot #4 pattern) vs normal Python code
        string loopText = "def update():\n" + string.Concat(Enumerable.Repeat("    throwSpeed = 0;\n", 10));
        Assert.True(ChatSessionService.DetectDegenerateLoop(loopText));

        string phraseLoop = "intro text here " + string.Concat(Enumerable.Repeat("let me write the full game carefully. ", 7));
        Assert.True(ChatSessionService.DetectDegenerateLoop(phraseLoop));

        string cleanCode = """
            import tkinter as tk
            def draw_sky():
                for i in range(0, 600, 10):
                    canvas.create_line(0, i, 420, i, fill="#5bc0eb")
            def draw_bird(x, y):
                canvas.create_oval(x - 16, y - 16, x + 16, y + 16, fill="#ffd166")
            def draw_pipes(pipes):
                for p in pipes:
                    canvas.create_rectangle(p["x"], 0, p["x"] + 50, p["top"], fill="#06d6a0")
            """;
        Assert.False(ChatSessionService.DetectDegenerateLoop(cleanCode));

        // 3. Q3_K tight SSD Turbo guard uses gentler min_k=10 & cold_topp=0.82 + caps ngram-mod n-max at 16
        string eng = FakeV8EngineDir();
        try
        {
            var mnemeSpec = ModelCatalog.FindSpec("mneme1")!;
            var (q3Info, _) = ModelCatalog.BuildPreviewGgufInfo(mnemeSpec, assumeE5: true, quant: "q3");
            q3Info = q3Info with { Path = @"D:\models\mneme1\mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf" };

            var ssdPlan = RunPlanCalculator.Compute(q3Info, Host16G, 4.5, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 2, overload: false);
            Assert.True(ssdPlan.PoolMb > 0);
            Assert.Equal("10", ssdPlan.EnvVars["LLAMA_MOE_TAIL_MIN_K"]);
            Assert.Equal("0.82", ssdPlan.EnvVars["LLAMA_MOE_TAIL_COLD_TOPP"]);
            Assert.Equal("10", ssdPlan.EnvVars["LLAMA_MOE_TAIL_COLD_MIN_K"]);

            var args = ssdPlan.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains("--spec-ngram-mod-n-max", args);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public async Task V800Polish_RigAdvisor_SummerVibe_GlassGlint_AndSculptedIcons()
    {
        string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string html = File.ReadAllText(Path.Combine(appDir, "wwwroot", "index.html"));
        string css = File.ReadAllText(Path.Combine(appDir, "wwwroot", "styles.css"));

        // 1. Summer Vibe rename + Rig tab + subtle specular glint
        Assert.Contains("Summer Vibe", html);
        Assert.DoesNotContain("Yandex Vibe", html);
        Assert.Contains("id=\"tab-rig\"", html);
        Assert.Contains("id=\"panel-rig\"", html);
        Assert.Contains("id=\"btn-rig-pick-sec\"", html);
        Assert.Contains("glassSheenGlint", css);

        // 2. Sculpted 3D liquid-glass PNG icons + updated app ICO
        foreach (string icon in new[] { "mneme1.png", "minicpm5.png", "nanbeige43.png", "mnemonic-safe.png", "mnemonic-overload.png" })
        {
            string iconPath = Path.Combine(appDir, "wwwroot", "icons", icon);
            Assert.True(File.Exists(iconPath), $"Missing liquid-glass icon: {iconPath}");
            Assert.True(new FileInfo(iconPath).Length > 4096, $"Icon unexpectedly small: {icon}");
        }
        string icoPath = Path.Combine(appDir, "Assets", "mnemonic.ico");
        Assert.True(File.Exists(icoPath) && new FileInfo(icoPath).Length > 8192);

        // 3. HardwareProbe.ProbeDrives enumerates fixed drives safely
        var drives = HardwareProbe.ProbeDrives(Path.GetTempPath(), "");
        Assert.NotEmpty(drives);
        Assert.All(drives, d => Assert.True(d.TotalGib > 0));

        // 4. BridgeController emits full rig compatibility matrix on get_state
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_v800_rig_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var settingsPath = Path.Combine(tmpDir, "settings.json");
            var settings = AppSettings.Load(settingsPath);
            settings.ModelsDir = Path.Combine(tmpDir, "models");

            using var engine = new EngineManager();
            using var chat = new ChatSessionService();
            var dl = new ModelDownloader();
            var sent = new List<string>();

            using var bridge = new BridgeController(
                settings, settingsPath, tmpDir, Array.Empty<string>(),
                engine, chat, dl,
                postToUi: json => sent.Add(json),
                requestWindowAction: (_, _) => { },
                pickFolderDialog: () => null,
                pickGgufDialog: () => null,
                saveJsonDialog: (_, _) => { },
                copyClipboard: _ => { });

            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");
            string stateJson = sent.Last(s => s.Contains("\"event\":\"state\"", StringComparison.Ordinal));
            using var doc = JsonDocument.Parse(stateJson);
            var rig = doc.RootElement.GetProperty("rig");
            Assert.False(string.IsNullOrWhiteSpace(rig.GetProperty("rigTier").GetString()));
            Assert.True(rig.GetProperty("drives").GetArrayLength() >= 1);
            var models = rig.GetProperty("models");
            Assert.Equal(ModelCatalog.CuratedModels.Count, models.GetArrayLength());
            foreach (var m in models.EnumerateArray())
            {
                Assert.True(m.GetProperty("safeTps").GetDouble() > 0);
                Assert.True(m.GetProperty("overloadTps").GetDouble() > 0);
                Assert.False(string.IsNullOrWhiteSpace(m.GetProperty("verdict").GetString()));
            }
            var giant = rig.GetProperty("giantOverload");
            Assert.False(string.IsNullOrWhiteSpace(giant.GetProperty("verdict").GetString()));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true);
        }
    }

    [Fact]
    public async Task V803_Qwen4Q4PreviewMax_NanbeigeCapAndOverload_AndStaleVramCapHealing()
    {
        string eng = FakeV8EngineDir();
        try
        {
            // 1. Regression (Screenshot #1): Qwen4 Q4 E5 preview @ 128K with MAX preset MUST NOT drop to PROMPT (~638 MB)!
            var q4Spec = ModelCatalog.FindSpec("qwen4")!;
            var (q4Preview, _) = ModelCatalog.BuildPreviewGgufInfo(q4Spec, assumeE5: true, quant: "q4");
            Assert.True(q4Preview.OutputBytes > 300_000_000L, "Qwen4 preview must carry real OutputBytes (~398 MiB)");

            var q4SafeMax = RunPlanCalculator.Compute(q4Preview, Host80G, 0.0, "turbo", 131072, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: false, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: false);
            Assert.Equal("dense", q4SafeMax.GpuMode);
            Assert.Equal(3, q4SafeMax.Gpu!.Preset);
            Assert.InRange(q4SafeMax.Gpu.EstVramMib, 1800, GpuPlanner.Qwen4MaxCapMib);
            // v8.1.2: the forecast is for the filled 128K context (Q3 measured 21.1 tok/s at 120K with the KV cache in RAM)
            Assert.True(q4SafeMax.EstimatedTokPerSec >= 15.0, $"Expected >=15 t/s for Qwen4 Q4 MAX, got {q4SafeMax.EstimatedTokPerSec}");

            var q4OvMax = RunPlanCalculator.Compute(q4Preview, Host80G, 0.0, "turbo", 131072, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: false, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
            // v8.1.2: with under half of its expert layers in VRAM, Qwen4 (exact routing + MTP verified against CPU experts) ran
            // slower as hybrid than dense (Q3, 13 of 41 layers: 25.3 vs 29.4 tok/s), so OVERLOAD MAX is the uncapped dense plan
            Assert.Equal("dense", q4OvMax.GpuMode);
            Assert.Equal(3, q4OvMax.Gpu!.Preset);
            Assert.Equal(0, q4OvMax.Gpu.GpuExpertLayers);
            Assert.True(q4OvMax.EstimatedTokPerSec >= q4SafeMax.EstimatedTokPerSec);

            // 2. Regression (Screenshot #2): Nanbeige4.3-3B on RTX 4070 SUPER with stale 3353 MiB cap MUST NOT fall back to CPU!
            var nbSpec = ModelCatalog.FindSpec("nanbeige43")!;
            var (nbInfo, nbDraft) = ModelCatalog.BuildPreviewGgufInfo(nbSpec, assumeE5: false, quant: "gpu");

            var nbCapped = RunPlanCalculator.Compute(nbInfo, Host80G, 0.0, "turbo", 32768, nbDraft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3,
                gpuCapMib: 3353, overload: false);
            Assert.True(nbCapped.Gpu!.Available, "3353 MiB cap must degrade Nanbeige to 2.6 GB 22L GPU mode, not lock to CPU!");
            Assert.Equal("dense", nbCapped.GpuMode);
            Assert.True(nbCapped.EstimatedTokPerSec >= 45.0, $"Expected >=45 t/s in capped GPU mode, got {nbCapped.EstimatedTokPerSec}");

            // Clean RTX 4070 SUPER @ 32K Turbo: CPU (~20.3) < 16GB SAFE C4 (~88.8) < OVERLOAD Full-VRAM KV (>100 t/s)!
            var nbCpu = RunPlanCalculator.Compute(nbInfo, Host80G, 0.0, "turbo", 32768, nbDraft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: false, gpuPreset: 3, overload: false);
            var nbSafe = RunPlanCalculator.Compute(nbInfo, Host80G, 0.0, "turbo", 32768, nbDraft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: false);
            var nbOv32 = RunPlanCalculator.Compute(nbInfo, Host80G, 0.0, "turbo", 32768, nbDraft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
            var nbOv128 = RunPlanCalculator.Compute(nbInfo, Host80G, 0.0, "turbo", 131072, nbDraft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
            var nbSafe128 = RunPlanCalculator.Compute(nbInfo, Host80G, 0.0, "turbo", 131072, nbDraft, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: false);

            Assert.Equal("off", nbCpu.GpuMode);
            Assert.Equal("dense", nbSafe.GpuMode);
            Assert.True(nbSafe.Gpu!.KvGpuSparse);
            Assert.True(nbSafe.EstimatedTokPerSec > nbCpu.EstimatedTokPerSec * 3.0);
            Assert.True(nbOv32.Gpu!.KvOnGpu, "OVERLOAD on 12 GB GPU @ 32K must fit full Q8_0 KV in VRAM");
            // v8.1.2 measured at 24K of 32K, Turbo: OVERLOAD (KV in VRAM) 73.5 tok/s, prompts 2186 tok/s; SAFE (C4 sparse) 86.5, 136
            Assert.InRange(nbOv32.EstimatedTokPerSec, nbSafe.EstimatedTokPerSec * 0.7, nbSafe.EstimatedTokPerSec * 1.05);
            Assert.True(nbOv128.Gpu!.KvGpuSparse);
            Assert.Equal("512", nbOv128.EnvVars["LLAMA_MNEMO_KV_GPU_SLOTS"]);
            Assert.True(nbOv128.EstimatedTokPerSec > nbSafe128.EstimatedTokPerSec);

            // C4 HostStore KV bytes must be counted in HostWeightsMib so GpuMemoryProbe never false-positives on Nanbeige!
            Assert.True(nbSafe.Gpu.HostWeightsMib >= 1500, $"Expected Nanbeige C4 HostWeightsMib >= 1500 MiB, got {nbSafe.Gpu.HostWeightsMib}");

            // 3. Stale gaming VRAM cap auto-healing & Bridge clear_gpu_cap / set_overload
            Assert.True(GpuPlanner.IsStaleGamingCap(capMib: 3353, totalMib: 12288, freeMib: 11229));
            Assert.False(GpuPlanner.IsStaleGamingCap(capMib: 5800, totalMib: 12288, freeMib: 11229));
            Assert.False(GpuPlanner.IsStaleGamingCap(capMib: 3353, totalMib: 12288, freeMib: 4000));

            var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_v803_br_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tmpDir);
            try
            {
                var settingsPath = Path.Combine(tmpDir, "settings.json");
                var settings = AppSettings.Load(settingsPath);
                settings.ModelsDir = Path.Combine(tmpDir, "models");
                settings.GpuVramCapMib = 3353;
                settings.GpuVramCapUtc = DateTime.UtcNow;

                using var engine = new EngineManager();
                using var chat = new ChatSessionService();
                var dl = new ModelDownloader();
                var sent = new List<string>();
                using var bridge = new BridgeController(
                    settings, settingsPath, tmpDir, Array.Empty<string>(),
                    engine, chat, dl,
                    postToUi: json => sent.Add(json),
                    requestWindowAction: (_, _) => { },
                    pickFolderDialog: () => null,
                    pickGgufDialog: () => null,
                    saveJsonDialog: (_, _) => { },
                    copyClipboard: _ => { });

                await bridge.HandleMessageAsync("{\"cmd\":\"clear_gpu_cap\"}");
                Assert.Equal(0, settings.GpuVramCapMib);

                settings.GpuVramCapMib = 3353;
                settings.GpuVramCapUtc = DateTime.UtcNow;
                await bridge.HandleMessageAsync("{\"cmd\":\"set_overload\",\"overload\":true}");
                Assert.Equal(0, settings.GpuVramCapMib);
            }
            finally
            {
                if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, true);
            }
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void V804_MiniCpm5Mneme1Parity_HybridExactMode_TwoGpuPresets_AndCenteredDockLayout()
    {
        string eng = FakeV8EngineDir();
        try
        {
            // 1. MiniCPM5 and mneme-1 share identical Q4 routed bytes (7,644,119,040 B) & GPU speed;
            //    MiniCPM5 Q3 uses exact 110/144 (5,839,257,600 B), while mneme-1 Q3 uses the official 7.17 GiB imatrix-prot file!
            var miniSpec = ModelCatalog.FindSpec("minicpm5")!;
            var mnemeSpec = ModelCatalog.FindSpec("mneme1")!;
            var (miniQ4, _) = ModelCatalog.BuildPreviewGgufInfo(miniSpec, assumeE5: true, quant: "q4");
            var (mnemeQ4, _) = ModelCatalog.BuildPreviewGgufInfo(mnemeSpec, assumeE5: true, quant: "q4");
            var (miniQ3, _) = ModelCatalog.BuildPreviewGgufInfo(miniSpec, assumeE5: true, quant: "q3");
            var (mnemeQ3, _) = ModelCatalog.BuildPreviewGgufInfo(mnemeSpec, assumeE5: true, quant: "q3");
            Assert.Equal(mnemeQ4.RoutedBytes, miniQ4.RoutedBytes);
            Assert.InRange(miniQ3.RoutedBytes, 5_835_000_000L, 5_845_000_000L); // exact 7,644,119,040 * 110 / 144
            Assert.Equal(7_698_410_880L, mnemeQ3.TotalBytes); // official Q3_K_M-imatrix-prot.gguf
            Assert.Contains("Q3_K_M-imatrix-prot.gguf", mnemeSpec.Q3Files![0].Url);

            var pMiniGpu = RunPlanCalculator.Compute(miniQ4, Host80G, 0.0, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: false, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: false);
            var pMnemeGpu = RunPlanCalculator.Compute(mnemeQ4, Host80G, 0.0, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: false);
            // v8.1.2: the VRAM KV scan is weighted x2.5 (measured), so a small KV-layout difference between the previews shows more
            Assert.InRange(Math.Abs(pMiniGpu.EstimatedTokPerSec - pMnemeGpu.EstimatedTokPerSec), 0.0, 1.0);

            var pMnemeImx = RunPlanCalculator.Compute(mnemeQ3, Host80G, 0.0, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: false);
            Assert.True(pMnemeImx.UseNoomp, "mneme-1 Q3_K_M-imatrix-prot must stay on narrow-expert -nr noomp!");
            Assert.Equal("dense", pMnemeImx.GpuMode);
            Assert.True(pMnemeImx.Gpu!.EstVramMib <= 2048);

            // 2. In OVERLOAD Hybrid mode, GPU runs exact routing (0% loss & faster) -> Balanced/Turbo must be disabled (no redundant buttons!)
            var q4Spec = ModelCatalog.FindSpec("qwen4")!;
            var (q4Q3, _) = ModelCatalog.BuildPreviewGgufInfo(q4Spec, assumeE5: true, quant: "q3");
            var q4Ov = RunPlanCalculator.Compute(q4Q3, Host80G, 0.0, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
            Assert.Equal("hybrid", q4Ov.GpuMode);
            Assert.False(q4Ov.BalancedSupported, "Hybrid VRAM mode runs exact GPU routing; Balanced/Turbo have zero effect and must lock");
            Assert.False(q4Ov.TurboSupported);
            Assert.Equal("lossless", q4Ov.Mode);

            // 3. Frontend invariants: 2-column GPU presets (PROMPT + GENERATE), dead-center 1fr auto 1fr transport dock,
            //    nav centered over right hero column, and OVERLOAD hides the Hero GPU/CPU toggle!
            string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
            string css = File.ReadAllText(Path.Combine(appDir, "wwwroot", "styles.css"));
            string js = File.ReadAllText(Path.Combine(appDir, "wwwroot", "app.js"));

            Assert.Contains("grid-template-columns: 1fr auto 1fr;", css);
            Assert.Contains("grid-template-columns: 288px 1fr;", css);
            Assert.Contains("grid-template-columns: repeat(2, 1fr);", css);
            Assert.Contains("grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);", css);
            Assert.Contains("#cfg-update-prog { margin:", css);
            Assert.Contains("p.overload", js);
            Assert.Contains("Exact on GPU", js);
            Assert.DoesNotContain("innerHTML", js);
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void V806_LiveFreeVramBudget_AndHonestSpillRecovery()
    {
        string eng = FakeV8EngineDir();
        try
        {
            // 1. Live free VRAM constrains OVERLOAD so a 12 GB RTX 4070 SUPER with ~9.1 GiB (9287 MiB) free
            //    does NOT plan a 9.7 GiB 100%-VRAM allocation that overflows and triggers a WDDM 4 GiB slab eviction!
            Assert.Equal(10976, GpuPlanner.OverloadMaxVramMib(11997));
            int liveCeil = GpuPlanner.OverloadMaxVramMib(11997, 9287);
            Assert.InRange(liveCeil, 8400, 8600); // v8.1: 9287 - 6% of total (749) = ~8538 MiB (ReBAR spill fixed at the root)

            var mnemeSpec = ModelCatalog.FindSpec("mneme1")!;
            var (mnemeQ3, _) = ModelCatalog.BuildPreviewGgufInfo(mnemeSpec, assumeE5: true, quant: "q3");
            var rtxBusyDesktop = new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 9287, false);
            // v9.4.4: 0 = OVERLOAD's own RAM choice (a value is its RAM slider's setting since then)
            var p128k = RunPlanCalculator.Compute(mnemeQ3, Host80G, 0.0, "turbo", 131072, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: rtxBusyDesktop, gpuEnabled: true, gpuPreset: 3, overload: true);
            Assert.Equal("hybrid", p128k.GpuMode);
            Assert.Equal(0, p128k.PoolMb);
            Assert.True(p128k.Gpu!.EstVramMib <= liveCeil,
                $"Expected mneme-1 Q3 128K OVERLOAD with 9287 MiB free to stay <= {liveCeil} MiB (live-free ceiling), got {p128k.Gpu.EstVramMib} MiB");
            Assert.True(p128k.Gpu.GpuExpertLayers >= 14,
                $"Expected most expert layers in VRAM, got {p128k.Gpu.GpuExpertLayers}/{p128k.Gpu.MoeLayers}");

            // Regression for the WDDM 6.2 GB relaunch disaster: under a 6100 MiB WDDM cap OVERLOAD auto-allocates RAM (zero
            // SSD streaming), keeps hybrid GPU layers (NOT dense 0L + 16 tok/s SSD) and reports honest physical speed. v9.4.4:
            // a stale Safe RAM target can no longer reach it at all: OVERLOAD plans take only OVERLOAD's own RAM slider (0 = auto).
            var pWddm6g = RunPlanCalculator.Compute(mnemeQ3, Host80G, 0.0, "turbo", 131072, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: rtxBusyDesktop, gpuEnabled: true, gpuPreset: 3, gpuCapMib: 6100, overload: true);
            Assert.Equal("hybrid", pWddm6g.GpuMode);
            Assert.Equal(0, pWddm6g.PoolMb);
            Assert.True(pWddm6g.Gpu!.GpuExpertLayers >= 9, $"Expected >=9 GPU expert layers under 6.1 GB WDDM cap, got {pWddm6g.Gpu.GpuExpertLayers}");
            Assert.True(pWddm6g.RamTargetGib >= 4.0, $"Expected OVERLOAD auto-RAM >= 4.0 GiB to fit remaining layers, got {pWddm6g.RamTargetGib}");
            Assert.InRange(pWddm6g.EstimatedTokPerSec, 32.0, 60.0);
            Assert.True(pWddm6g.EstimatedKvPenaltyTokPerSec > 1.0, "128K VRAM KV must report honest GPU KV scan penalty");

            // Frontend invariants: OVERLOAD's locked bar keeps its title where the RAM has no choice, and Chat has no empty welcome box
            string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
            string html = File.ReadAllText(Path.Combine(appDir, "wwwroot", "index.html"));
            string js = File.ReadAllText(Path.Combine(appDir, "wwwroot", "app.js"));
            Assert.DoesNotContain("mnemonic Local Chat", html);
            Assert.DoesNotContain("chat-empty", html);
            Assert.DoesNotContain("createEmptyPlaceholder", js);
            Assert.Contains("Auto Allocation (OVERLOAD)", js);

            // With an empty desktop (11400 MiB free), 32K still fits 100% resident in VRAM cleanly.
            var p32kIdle = RunPlanCalculator.Compute(mnemeQ3, Host80G, 0.0, "turbo", 32768, null, eng,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);
            Assert.Equal("hybrid", p32kIdle.GpuMode);
            Assert.Equal(p32kIdle.Gpu!.MoeLayers, p32kIdle.Gpu.GpuExpertLayers);
            Assert.Equal(0, p32kIdle.Gpu.HostWeightsMib);

            // 2. ComputeSpillRecovery Case A: Vulkan 4 GiB slab eviction (user's exact bug: 9.3 GB / 9287 MiB free,
            //    no fullscreen game, 9700 MiB plan spilled to 4840 MiB dedicated!).
            //    Must NOT falsely blame "Another app/game (~4.6 GB free)", must NOT persist a bogus 4.6 GB cap,
            //    and must step down near ~8.0 GiB instead of crashing to 4.6 GiB!
            var slab = GpuPlanner.ComputeSpillRecovery(
                dedicatedMib: 4840, sharedMib: 5000, estVramMib: 9700, hostWeightsMib: 150,
                totalGpuMib: 11997, liveFreeMib: 9287, fullscreenApp: false);
            Assert.False(slab.OtherAppHoldingVram);
            Assert.True(slab.LikelySlabEviction);
            Assert.False(slab.PersistCap);
            Assert.InRange(slab.RetryCapMib, 8000, 8600);
            Assert.DoesNotContain("Another app/game", slab.ToastMessage);
            Assert.Contains("9.1 GB free", slab.ToastMessage);

            // 3. ComputeSpillRecovery Case B: Genuine game holding VRAM (only 3.4 GB free OR fullscreen game running).
            var game = GpuPlanner.ComputeSpillRecovery(
                dedicatedMib: 3400, sharedMib: 3000, estVramMib: 6000, hostWeightsMib: 200,
                totalGpuMib: 11997, liveFreeMib: 3500, fullscreenApp: false);
            Assert.True(game.OtherAppHoldingVram);
            Assert.False(game.PersistCap);
            Assert.Contains("Another app/game", game.ToastMessage);
            Assert.Contains("3.4 GB free", game.ToastMessage);

            // 4. ComputeSpillRecovery Case C: Genuine WDDM per-process budget cap (9.1 GB free, 8.0 GB plan got 6.0 GB).
            var wddm = GpuPlanner.ComputeSpillRecovery(
                dedicatedMib: 6000, sharedMib: 2500, estVramMib: 8000, hostWeightsMib: 200,
                totalGpuMib: 11997, liveFreeMib: 9287, fullscreenApp: false);
            Assert.False(wddm.OtherAppHoldingVram);
            Assert.False(wddm.LikelySlabEviction);
            Assert.True(wddm.PersistCap);
            Assert.Equal(5872, wddm.RetryCapMib);
            Assert.Contains("Windows WDDM", wddm.ToastMessage);
            Assert.Contains("9.1 GB free", wddm.ToastMessage);

            // 5. Effective free VRAM helper prefers PDH live free over Vulkan static budget.
            Assert.Equal(9287, GpuMemoryProbe.ComputeEffectiveFreeMib(11997, 9287, 11229));
            Assert.Equal(11229, GpuMemoryProbe.ComputeEffectiveFreeMib(11997, null, 11229));
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }

    [Fact]
    public void V813_Qwen4OverloadHybridUpTo32K_DenseAbove()
    {
        // v8.1.3 measured (Qwen4 Q3, 9.5 GB free, 17 of 41 layers): hybrid 40.5 / 44.6 tok/s vs dense 34.9 / 36.0 at 16K,
        // 42.3 vs 32.8 at 30K of 32K; at 128K the hybrid fell to 7.8 at 120K (dense 26.0)
        string eng = FakeV8EngineDir();
        try
        {
            var q4Spec = ModelCatalog.FindSpec("qwen4")!;
            var (q3, _) = ModelCatalog.BuildPreviewGgufInfo(q4Spec, assumeE5: true, quant: "q3");
            var busyDesktop = new GpuInfo(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 9300, false);
            foreach (int ctx in new[] { 16384, 32768 })
            {
                var p = RunPlanCalculator.Compute(q3, Host80G, 0.0, "turbo", ctx, null, eng,
                    mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: busyDesktop, gpuEnabled: true, gpuPreset: 3, overload: true);
                Assert.Equal("hybrid", p.GpuMode);
                Assert.True(p.Gpu!.GpuExpertLayers >= p.Gpu.MoeLayers * GpuPlanner.OverloadHybridMinFrac);
            }
            foreach (int ctx in new[] { 65536, 131072 })
            {
                var p = RunPlanCalculator.Compute(q3, Host80G, 0.0, "turbo", ctx, null, eng,
                    mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: busyDesktop, gpuEnabled: true, gpuPreset: 3, overload: true);
                Assert.NotEqual("hybrid", p.GpuMode);
            }
        }
        finally
        {
            if (Directory.Exists(eng)) Directory.Delete(eng, true);
        }
    }
}
