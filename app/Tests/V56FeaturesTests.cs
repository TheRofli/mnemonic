using System.Text.Json;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

public sealed class V56FeaturesTests
{
    private static readonly HardwareInfo SampleDdr4Host =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 10.5, 34, "DDR4", 3200, @"D:\", 120.0, false);

    private static GgufModelInfo MakeMiniCpm5Info() => new(
        Path: @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
        SplitFiles: new[] { @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" },
        Arch: "minicpm5_moe", Name: "MiniCPM5-15B-A2.5B", NLayer: 28, NEmbd: 2048,
        NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 2, HeadDim: 128,
        TotalBytes: 8_560_000_000L, RoutedBytes: 7_660_000_000L, DenseBytes: 880_000_000L,
        LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_450_000_000L,
        HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L,
        NAttnLayers: 28, MaxContext: 524288);

    [Fact]
    public void AppSettings_V56Defaults_VersionMnemeKvOnAndSetupIncomplete()
    {
        Assert.Equal("v6.3.0", AppSettings.AppVersion);

        var cfg = new AppSettings();
        Assert.True(cfg.MnemeKvEnabled);
        Assert.Equal(0.20, cfg.MnemeKvRamFraction);
        Assert.False(cfg.SetupCompleted);
        Assert.True(cfg.AutoE5);

        var tmp = Path.Combine(Path.GetTempPath(), $"mnemo_v56_{Guid.NewGuid():N}.json");
        try
        {
            cfg.SetupCompleted = true;
            cfg.MnemeKvEnabled = false;
            cfg.MnemeKvRamFraction = 0.35;
            cfg.Save(tmp);

            var loaded = AppSettings.Load(tmp);
            Assert.True(loaded.SetupCompleted);
            Assert.False(loaded.MnemeKvEnabled);
            Assert.Equal(0.35, loaded.MnemeKvRamFraction);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void RunPlanCalculator_DefaultOnMnemeKv_AutoActivatesAt16KAndStaysOffAt4K()
    {
        var mini = MakeMiniCpm5Info();

        // At 4K and 8K on dense-attention models (MiniCPM5): lightweight Pure-RAM K8V4 v4.0 (0 SSD slab, ~2 ms/tok!)
        var plan4k = RunPlanCalculator.Compute(mini, SampleDdr4Host, 5.5, "lossless", 4096, null, @"D:\engine");
        Assert.True(plan4k.MnemeKvSupported);
        Assert.True(plan4k.MnemeKvActive);
        Assert.Equal("1.00", plan4k.EnvVars["LLAMA_MNEME_KV_RAM_FRAC"]);
        Assert.Equal("0.25", plan4k.EnvVars["LLAMA_MNEME_KV_BUDGET"]);
        Assert.Equal("6", plan4k.EnvVars["LLAMA_MNEME_KV_STEP_REUSE"]);
        Assert.Equal("1", plan4k.EnvVars["LLAMA_MNEME_KV_HIER"]);
        Assert.Equal("0.85", plan4k.EnvVars["LLAMA_MNEME_KV_REUSE_COS"]);
        Assert.Equal("96", plan4k.EnvVars["LLAMA_MNEME_KV_MAX_PAGES"]);
        Assert.Equal("16", plan4k.EnvVars["LLAMA_MNEME_KV_MIN_PAGES"]);
        Assert.False(plan4k.EnvVars.ContainsKey("LLAMA_MNEME_KV_DIR"));
        Assert.False(plan4k.EnvVars.ContainsKey("LLAMA_MNEME_KV_MAX_RAM_PAGES"));
        // 4K KV penalty must stay tiny (<= 2.5 tok/s)
        Assert.True(plan4k.EstimatedKvPenaltyTokPerSec < 2.5);

        var plan8k = RunPlanCalculator.Compute(mini, SampleDdr4Host, 5.5, "lossless", 8192, null, @"D:\engine", mnemeKvEnabled: true);
        Assert.True(plan8k.MnemeKvActive);
        Assert.Equal("1.00", plan8k.EnvVars["LLAMA_MNEME_KV_RAM_FRAC"]);

        // At >=16K (16K, 32K, 128K, 256K): auto-switch to 20/80 NVMe tier with v4.0 HiSparse 256-page cap + StepReuse=6
        var plan16k = RunPlanCalculator.Compute(mini, SampleDdr4Host, 6.0, "lossless", 16384, null, @"D:\engine");
        Assert.True(plan16k.MnemeKvActive);
        Assert.Equal("1", plan16k.EnvVars["LLAMA_MNEME_KV"]);
        Assert.Equal("0.20", plan16k.EnvVars["LLAMA_MNEME_KV_RAM_FRAC"]);
        Assert.Equal("6", plan16k.EnvVars["LLAMA_MNEME_KV_STEP_REUSE"]);
        Assert.Equal("256", plan16k.EnvVars["LLAMA_MNEME_KV_MAX_RAM_PAGES"]);

        // v4.0 breakthrough: MiniCPM5 128K Full-RAM Turbo KV penalty must be < 4.5 tok/s (down from -12.9 in v3.0!)
        var plan128kTurbo = RunPlanCalculator.Compute(mini, SampleDdr4Host, 9.5, "turbo", 131072, null, @"D:\engine");
        Assert.Equal("64", plan128kTurbo.EnvVars["LLAMA_MNEME_KV_MAX_PAGES"]);
        Assert.Equal("12", plan128kTurbo.EnvVars["LLAMA_MNEME_KV_MIN_PAGES"]);
        Assert.Equal("256", plan128kTurbo.EnvVars["LLAMA_MNEME_KV_MAX_RAM_PAGES"]);
        Assert.True(plan128kTurbo.EstimatedKvPenaltyTokPerSec < 4.5,
            $"Expected v4.0 128K KV penalty < 4.5 tok/s, got {plan128kTurbo.EstimatedKvPenaltyTokPerSec}");

        var plan256k = RunPlanCalculator.Compute(mini, SampleDdr4Host, 7.2, "balanced", 262144, null, @"D:\engine");
        Assert.True(plan256k.MnemeKvActive);
        Assert.True(plan256k.KvBytesGib < plan256k.StockKvBytesGib * 0.25);

        // Explicit Off ("0.00" -> mnemeKvEnabled: false) disables mneme-kv even at 256K
        var planOff = RunPlanCalculator.Compute(mini, SampleDdr4Host, 7.2, "lossless", 262144, null, @"D:\engine", mnemeKvEnabled: false);
        Assert.False(planOff.MnemeKvActive);
        Assert.False(planOff.EnvVars.ContainsKey("LLAMA_MNEME_KV"));

        // Pure-RAM Sparse (1.00) activates at >=16K with RAM_FRAC=1.00
        var planPureRam = RunPlanCalculator.Compute(mini, SampleDdr4Host, 7.2, "lossless", 32768, null, @"D:\engine", mnemeKvEnabled: true, mnemeKvRamFrac: 1.00);
        Assert.True(planPureRam.MnemeKvActive);
        Assert.Equal("1.00", planPureRam.EnvVars["LLAMA_MNEME_KV_RAM_FRAC"]);

        // Qwen4 v4.0 supports Native QSA K8V4 at >=16K AND SSD Turbo-3% (0.84/0.68) vs Full-RAM Turbo (0.90/0.72)!
        var qwen = mini with { Arch = "qwen4exp", KTrain = 8, NExperts = 256, NAttnLayers = 10, RoutedBytes = 20_300_000_000L, DenseBytes = 2_700_000_000L };
        var qwen16k = RunPlanCalculator.Compute(qwen, SampleDdr4Host, 7.9, "balanced", 16384, null, @"D:\engine");
        Assert.True(qwen16k.BalancedSupported);
        Assert.Equal(6, qwen16k.KActive);
        Assert.Equal(8, qwen16k.K2Norm);
        Assert.Equal("0.88", qwen16k.EnvVars["LLAMA_MOE_TAIL_TOPP"]);
        Assert.True(qwen16k.MnemeKvSupported);
        Assert.True(qwen16k.MnemeKvActive);
        Assert.Equal("k8v4", qwen16k.EnvVars["LLAMA_MNEME_KV_QUANT"]);

        var qwenTurboSsd = RunPlanCalculator.Compute(qwen, SampleDdr4Host, 7.9, "turbo", 16384, null, @"D:\engine");
        Assert.Equal("turbo", qwenTurboSsd.Mode);
        Assert.True(qwenTurboSsd.PoolMb > 0);
        Assert.Equal("0.84", qwenTurboSsd.EnvVars["LLAMA_MOE_TAIL_TOPP"]);
        Assert.Equal("4", qwenTurboSsd.EnvVars["LLAMA_MOE_TAIL_MIN_K"]);
        Assert.Equal("0.68", qwenTurboSsd.EnvVars["LLAMA_MOE_TAIL_COLD_TOPP"]);
        Assert.Equal("4", qwenTurboSsd.EnvVars["LLAMA_MOE_TAIL_COLD_MIN_K"]);
        Assert.Equal("0.75", qwenTurboSsd.EnvVars["LLAMA_MNEME_KV_ADAPTIVE_TOPP"]);
        Assert.True(qwenTurboSsd.EstimatedTurboTokPerSec > qwenTurboSsd.EstimatedBalancedTokPerSec);

        var qwenFullRam = RunPlanCalculator.Compute(qwen, SampleDdr4Host, 28.0, "turbo", 32768, null, @"D:\engine");
        Assert.Equal(0, qwenFullRam.PoolMb);
        Assert.Equal("0.90", qwenFullRam.EnvVars["LLAMA_MOE_TAIL_TOPP"]);
        Assert.Equal("5", qwenFullRam.EnvVars["LLAMA_MOE_TAIL_MIN_K"]);
        Assert.True(qwenFullRam.EstimatedTurboTokPerSec > qwenFullRam.EstimatedBalancedTokPerSec);
        Assert.True(qwenFullRam.EstimatedBalancedTokPerSec > qwenFullRam.EstimatedLosslessTokPerSec);
        // Zero-lag server args: -np 1, -tb, --prio -1, no -ctk q8_0 when mneme-kv handles K8V4
        var qwenSrvArgs = qwenTurboSsd.BuildServerArgs("127.0.0.1", 11435);
        Assert.Contains("-np", qwenSrvArgs);
        Assert.Contains("-tb", qwenSrvArgs);
        Assert.Contains("--prio", qwenSrvArgs);
        Assert.DoesNotContain("-ctk", qwenSrvArgs);

        // Safety invariant: MiniCPM5 Turbo MUST keep cold_min_k >= 8 and use --poll 0!
        var miniTurbo = RunPlanCalculator.Compute(mini, SampleDdr4Host, 5.5, "turbo", 32768, null, @"D:\engine");
        Assert.Equal("turbo", miniTurbo.Mode);
        Assert.Equal("8", miniTurbo.EnvVars["LLAMA_MOE_TAIL_COLD_MIN_K"]);
        Assert.True(miniTurbo.EstimatedTurboTokPerSec > miniTurbo.EstimatedBalancedTokPerSec);
        Assert.True(miniTurbo.EstimatedBaseTokPerSec > miniTurbo.EstimatedTokPerSec);
        Assert.True(miniTurbo.EstimatedKvPenaltyTokPerSec > 0.5);
        var miniSrvArgs = miniTurbo.BuildServerArgs("127.0.0.1", 11435);
        int pollIdx = miniSrvArgs.ToList().IndexOf("--poll");
        Assert.True(pollIdx >= 0 && miniSrvArgs[pollIdx + 1] == "0");

        // LFM2.5 locks Balanced (KTrain=4), uses Pure-RAM K8V4 at 4K and 20/80 NVMe at >=16K
        var lfm = mini with { Arch = "lfm2moe", KTrain = 4, NExperts = 64, NAttnLayers = 10, NKvHeads = 8, HeadDim = 64 };
        var lfm4k = RunPlanCalculator.Compute(lfm, SampleDdr4Host, 7.0, "balanced", 4096, null, @"D:\engine");
        var lfm16k = RunPlanCalculator.Compute(lfm, SampleDdr4Host, 7.0, "balanced", 16384, null, @"D:\engine");
        Assert.False(lfm4k.BalancedSupported);
        Assert.Equal("lossless", lfm4k.Mode);
        Assert.True(lfm4k.MnemeKvActive);
        Assert.Equal("1.00", lfm4k.EnvVars["LLAMA_MNEME_KV_RAM_FRAC"]);
        Assert.True(lfm16k.MnemeKvActive);
        Assert.Equal("0.20", lfm16k.EnvVars["LLAMA_MNEME_KV_RAM_FRAC"]);

        // Qwen4 at 4K stays native Stock QSA (mneme-kv auto-activates at >=16K)
        var qwenReal = qwen with { ActiveBytesPerTok = 3_040_000_000L };
        var qwen4k = RunPlanCalculator.Compute(qwenReal, SampleDdr4Host, 7.9, "turbo", 4096, null, @"D:\engine");
        Assert.False(qwen4k.MnemeKvActive);
        Assert.True(qwen4k.EstimatedKvPenaltyTokPerSec < 1.0);
    }

    [Fact]
    public void HardwareProbe_ComputeRecommendedThreads_RespectsZeroLagCaps()
    {
        Assert.Equal(2, HardwareProbe.ComputeRecommendedThreads(4, narrowExperts: true));
        Assert.Equal(2, HardwareProbe.ComputeRecommendedThreads(4, narrowExperts: false));
        Assert.Equal(3, HardwareProbe.ComputeRecommendedThreads(6, narrowExperts: true));
        Assert.Equal(4, HardwareProbe.ComputeRecommendedThreads(6, narrowExperts: false));
        Assert.Equal(3, HardwareProbe.ComputeRecommendedThreads(8, narrowExperts: true));
        Assert.Equal(4, HardwareProbe.ComputeRecommendedThreads(8, narrowExperts: false));
        Assert.Equal(4, HardwareProbe.ComputeRecommendedThreads(16, narrowExperts: true));
        Assert.Equal(5, HardwareProbe.ComputeRecommendedThreads(16, narrowExperts: false));

        // Background CPU affinity mask reserves at least half of lower physical cores exclusively for Windows/DWM/UI!
        nint mask8cMini = HardwareProbe.ComputeBackgroundAffinityMask(8, 16, 3);
        Assert.Equal((nint)0xFF00, mask8cMini);
        nint mask8cQwen = HardwareProbe.ComputeBackgroundAffinityMask(8, 16, 4);
        Assert.Equal((nint)0xFF00, mask8cQwen);
        nint mask6c = HardwareProbe.ComputeBackgroundAffinityMask(6, 12, 3);
        Assert.Equal((nint)0x0FC0, mask6c);
        Assert.Equal((nint)0, HardwareProbe.ComputeBackgroundAffinityMask(2, 4, 2));
    }

    [Fact]
    public async Task BridgeController_CompleteSetup_PersistsSettingsCreatesFolderAndRevealsCtrl()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_setup_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var settingsPath = Path.Combine(tmpDir, "settings.json");
            var targetModelsDir = Path.Combine(tmpDir, "my-nvme-models");
            var settings = AppSettings.Load(settingsPath);
            settings.ModelsDir = targetModelsDir;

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

            // Before setup: get_state reports setupCompleted=false and v6.3.0
            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");
            using (var before = JsonDocument.Parse(sent[^1]))
            {
                Assert.Equal("v6.3.0", before.RootElement.GetProperty("version").GetString());
                var sEl = before.RootElement.GetProperty("settings");
                Assert.False(sEl.GetProperty("setupCompleted").GetBoolean());
                Assert.True(sEl.GetProperty("mnemeKvEnabled").GetBoolean());
                Assert.Equal(0.20, sEl.GetProperty("mnemeKvRamFraction").GetDouble(), 2);
            }

            // Complete setup with custom folder + Warm 35/65 KV tier + AutoE5=true
            string cmdJson = JsonSerializer.Serialize(new
            {
                cmd = "complete_setup",
                modelsDir = targetModelsDir,
                mnemeKvEnabled = true,
                mnemeKvRamFraction = 0.35,
                autoE5 = true,
            });
            await bridge.HandleMessageAsync(cmdJson);

            Assert.True(Directory.Exists(targetModelsDir), "complete_setup must create the selected models folder.");
            Assert.True(File.Exists(settingsPath), "complete_setup must save settings.json.");

            var reloaded = AppSettings.Load(settingsPath);
            Assert.True(reloaded.SetupCompleted);
            Assert.Equal(targetModelsDir, reloaded.ModelsDir);
            Assert.True(reloaded.MnemeKvEnabled);
            Assert.Equal(0.35, reloaded.MnemeKvRamFraction);
            Assert.True(reloaded.AutoE5);

            var stateMsg = sent.Last(m => m.Contains("\"event\":\"state\"", StringComparison.Ordinal));
            using var after = JsonDocument.Parse(stateMsg);
            Assert.True(after.RootElement.GetProperty("settings").GetProperty("setupCompleted").GetBoolean());
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public async Task BridgeController_SaveSettings_SingleKvTierHandlesOffAndActiveFractions()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_kvt_{Guid.NewGuid():N}");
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

            await bridge.HandleMessageAsync("{\"cmd\":\"save_settings\",\"mnemeKvEnabled\":false}");
            Assert.False(settings.MnemeKvEnabled);

            await bridge.HandleMessageAsync("{\"cmd\":\"save_settings\",\"mnemeKvEnabled\":true,\"mnemeKvRamFraction\":1.0}");
            Assert.True(settings.MnemeKvEnabled);
            Assert.Equal(1.0, settings.MnemeKvRamFraction);

            // Defensive: sending 0.00 fraction disables mneme-kv cleanly
            await bridge.HandleMessageAsync("{\"cmd\":\"save_settings\",\"mnemeKvRamFraction\":0.0}");
            Assert.False(settings.MnemeKvEnabled);
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void FrontendAssets_MeetV56UxAndModernWebInvariants()
    {
        string wwwroot = LocateWwwroot();
        string html = File.ReadAllText(Path.Combine(wwwroot, "index.html"));
        string js = File.ReadAllText(Path.Combine(wwwroot, "app.js"));
        string css = File.ReadAllText(Path.Combine(wwwroot, "styles.css"));

        // 1. Version bump & 3-way Runtime Mode + 0->max KV range + CTRL Context Window + live Thinking Trace
        Assert.Contains("v6.3.0", html);
        Assert.Contains("v6.3.0", js);
        Assert.Contains("id=\"mode-turbo\"", html);
        Assert.Contains("id=\"ctrl-sel-ctx\"", html);
        Assert.DoesNotContain("id=\"cfg-sel-ctx\"", html);
        Assert.Contains("id=\"base-tps\"", html);
        Assert.Contains("id=\"kv-cost-tps\"", html);
        Assert.Contains("id=\"net-speed-key\"", html);
        Assert.DoesNotContain("DDR5-5600+", html);
        Assert.Contains("estimatedTurboTokPerSec", js);
        Assert.Contains("estimatedBaseTokPerSec", js);
        Assert.Contains("estimatedKvPenaltyTokPerSec", js);
        Assert.Contains("updateMessageNodeInPlace", js);
        Assert.Contains("openThinkingIds", js);

        // 2. Plain-language BALANCED hints + live speed preview (no ΔPPL jargon!)
        Assert.DoesNotContain("ΔPPL", js);
        Assert.DoesNotContain("ΔPPL", html);
        Assert.Contains("~1% quality loss", js);
        Assert.Contains("<1% quality loss", js);
        Assert.Contains("LOCKED · LOSSLESS ONLY", js);
        Assert.Contains("estimatedLosslessTokPerSec", js);
        Assert.Contains("estimatedBalancedTokPerSec", js);

        // 3. Future-proof scrollable model list
        Assert.Contains("class=\"model-list scroller\"", html);
        Assert.Contains("max-height: 216px;", css);
        Assert.Contains("overflow-y: auto;", css);

        // 4. Single clean KV Cache Tier selector (no old checkbox)
        Assert.Contains("cfg-sel-kv-tier", html);
        Assert.DoesNotContain("chk-mneme-kv", html);
        Assert.Contains("20% RAM / 80% NVMe (Recommended)", html);
        Assert.Contains("35% RAM / 65% NVMe (Warm)", html);
        Assert.Contains("100% Pure-RAM Sparse (No SSD)", html);
        Assert.Contains("Off (Stock llama.cpp KV)", html);
        Assert.Contains("NATIVE QSA", js);

        // 5. Centered First-Run Hardware Scan + Animated Initialize + modern-web-guidance entry/exit
        Assert.Contains("id=\"setup-overlay\"", html);
        Assert.Contains("id=\"wiz-hero\"", html);
        Assert.Contains("INITIALIZE mnemonic", html);
        Assert.Contains("complete_setup", js);
        Assert.Contains("@starting-style", css);
        Assert.Contains("transition-behavior: allow-discrete;", css);
        Assert.Contains("prefers-reduced-motion: no-preference", css);
        Assert.Contains("canTransitionDisplay", js);

        // 6. Modern-web-guidance: zero innerHTML, forced dark color-scheme, scrollbar-color, prefers-reduced-motion
        Assert.DoesNotContain("innerHTML", js);
        Assert.Contains("color-scheme: only dark;", css);
        Assert.Contains("scrollbar-color:", css);
        Assert.Contains("prefers-reduced-motion: reduce", css);

        // 7. Every $("id") reference in app.js MUST exist as id="..." in index.html
        var idRefs = System.Text.RegularExpressions.Regex.Matches(js, @"\$\(""([a-z0-9-]+)""\)");
        Assert.True(idRefs.Count > 30, "Expected at least 30 DOM ID lookups in app.js");
        foreach (System.Text.RegularExpressions.Match m in idRefs)
        {
            string id = m.Groups[1].Value;
            Assert.Contains($"id=\"{id}\"", html);
        }
    }

    [Fact]
    public async Task BridgeController_PreDownloadPreview_ComputesLosslessAndBalancedSpeedsForAllCuratedModels()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_prev_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var settingsPath = Path.Combine(tmpDir, "settings.json");
            var settings = AppSettings.Load(settingsPath);
            settings.ModelsDir = Path.Combine(tmpDir, "empty-models");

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

            foreach (string modelId in new[] { "minicpm5", "lfm25", "flint11", "qwen4" })
            {
                await bridge.HandleMessageAsync($"{{\"cmd\":\"select_model\",\"modelId\":\"{modelId}\"}}");
                using var doc = JsonDocument.Parse(sent[^1]);
                var planEl = doc.RootElement.GetProperty("plan");
                Assert.Equal(JsonValueKind.Object, planEl.ValueKind);
                Assert.False(planEl.GetProperty("isInstalled").GetBoolean());

                double ll = planEl.GetProperty("estimatedLosslessTokPerSec").GetDouble();
                double bal = planEl.GetProperty("estimatedBalancedTokPerSec").GetDouble();
                Assert.True(ll > 5.0, $"Expected positive lossless speed preview for {modelId}, got {ll}");
                if (modelId == "lfm25")
                {
                    Assert.False(planEl.GetProperty("balancedSupported").GetBoolean());
                    Assert.Equal(ll, bal);
                }
                else
                {
                    Assert.True(planEl.GetProperty("balancedSupported").GetBoolean());
                    Assert.True(bal > ll, $"Expected balanced ({bal}) > lossless ({ll}) for {modelId}");
                }
            }
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    private static string LocateWwwroot()
    {
        var cur = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && cur != null; i++, cur = cur.Parent)
        {
            string cand = Path.Combine(cur.FullName, "wwwroot");
            if (File.Exists(Path.Combine(cand, "index.html"))) return cand;
            string appCand = Path.Combine(cur.FullName, "app", "wwwroot");
            if (File.Exists(Path.Combine(appCand, "index.html"))) return appCand;
        }
        throw new DirectoryNotFoundException("Could not locate app/wwwroot directory for frontend invariant test.");
    }
}
