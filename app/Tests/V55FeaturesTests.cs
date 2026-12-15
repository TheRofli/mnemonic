using System.Drawing;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

public sealed class V55FeaturesTests
{
    [Fact]
    public void AppUpdater_CompareSemVer_AndParseReleaseJson_Works()
    {
        Assert.True(AppUpdater.CompareSemVer("v5.4.1", "v5.5.0") < 0);
        Assert.Equal(0, AppUpdater.CompareSemVer("v5.5.0", "5.5.0"));
        Assert.True(AppUpdater.CompareSemVer("v5.5.1", "v5.5.0") > 0);

        string sampleJson = """
        {
          "tag_name": "v5.6.0",
          "html_url": "https://github.com/TheRofli/mnemonic/releases/tag/v5.6.0",
          "body": "Faster NVMe streaming",
          "assets": [
            {
              "name": "mnemonic-win64-v5.6.0.zip",
              "browser_download_url": "https://example.com/mnemonic-win64-v5.6.0.zip",
              "size": 75000000
            },
            {
              "name": "SHA256SUMS.txt",
              "browser_download_url": "https://example.com/SHA256SUMS.txt",
              "size": 128
            }
          ]
        }
        """;

        var parsed = AppUpdater.ParseReleaseJson("v5.5.0", sampleJson);
        Assert.True(parsed.UpdateAvailable);
        Assert.Equal("v5.6.0", parsed.LatestVersion);
        Assert.Equal("mnemonic-win64-v5.6.0.zip", parsed.AssetName);
        Assert.Equal("https://example.com/SHA256SUMS.txt", parsed.ChecksumUrl);

        string sums = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  mnemonic-win64-v5.6.0.zip\n";
        Assert.Equal(
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            AppUpdater.FindExpectedSha256(sums, "mnemonic-win64-v5.6.0.zip"));
    }

    [Fact]
    public void RunPlanCalculator_Lfm25LocksBalanced_AndMiniCpm5EnablesMnemoKvAt256K()
    {
        var host = new HardwareInfo("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 10.5, 34, "DDR4", 3200, @"D:\", 120.0, false);

        var mini = new GgufModelInfo(
            Path: @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
            SplitFiles: new[] { @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" },
            Arch: "minicpm5_moe", Name: "MiniCPM5-15B-A2.5B", NLayer: 28, NEmbd: 2048,
            NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 2, HeadDim: 128,
            TotalBytes: 8_560_000_000L, RoutedBytes: 7_660_000_000L, DenseBytes: 880_000_000L,
            LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_450_000_000L,
            HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L,
            NAttnLayers: 28, MaxContext: 524288);

        var planKv = RunPlanCalculator.Compute(
            mini, host, 7.2, "balanced", 262144, null, @"D:\engine",
            mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, mnemoKvDir: @"D:\mnemonic-models");

        Assert.True(planKv.BalancedSupported);
        Assert.Equal("balanced", planKv.Mode);
        Assert.True(planKv.MnemoKvSupported);
        Assert.True(planKv.MnemoKvActive);
        Assert.Equal("1", planKv.EnvVars["LLAMA_MNEMO_KV"]);
        Assert.Equal("0.20", planKv.EnvVars["LLAMA_MNEMO_KV_RAM_FRAC"]);
        Assert.True(planKv.KvBytesGib < planKv.StockKvBytesGib * 0.55,
            $"Expected mnemo-kv 20/80 ({planKv.KvBytesGib}G) << stock Q8_0 ({planKv.StockKvBytesGib}G) at 256K");

        // LFM2.5 has KTrain=4 -> Balanced MUST be locked & coerced to lossless
        var lfm = mini with { Arch = "lfm2moe", KTrain = 4, NExperts = 64, NAttnLayers = 10, NKvHeads = 8, HeadDim = 64 };
        var lfmPlan = RunPlanCalculator.Compute(lfm, host, 7.0, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.False(lfmPlan.BalancedSupported);
        Assert.Equal("lossless", lfmPlan.Mode);
        Assert.True(lfmPlan.MnemoKvActive);

        // Qwen4 v6.1 + mnemo-kv v2.1 supports Native QSA K8V4 offloading at >=16K!
        var qwen = mini with { Arch = "qwen4exp", KTrain = 8, NExperts = 256, NAttnLayers = 10 };
        var qwenPlan = RunPlanCalculator.Compute(qwen, host, 7.9, "balanced", 131072, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.True(qwenPlan.BalancedSupported);
        Assert.True(qwenPlan.MnemoKvSupported);
        Assert.True(qwenPlan.MnemoKvActive);
        Assert.Equal("k8v4", qwenPlan.EnvVars["LLAMA_MNEMO_KV_QUANT"]);
    }

    [Fact]
    public void OverlayWindow_CompactAndChat_HaveIdenticalHeightToPreventVerticalJump()
    {
        var wa = new Rectangle(0, 0, 1920, 1040);
        var compact = OverlayWindow.ComputeScaledSize(compact: true, dpi: 96, workingArea: wa);
        var chat = OverlayWindow.ComputeScaledSize(compact: false, dpi: 96, workingArea: wa);
        Assert.Equal(compact.Height, chat.Height);
        Assert.Equal(compact.Width, chat.Width); // v8.0 unified 820x560 eliminates horizontal jump too!
    }

    [Fact]
    public void AppSettings_Persists256KContextAndMnemoKvFlag()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"mnemo_v55_{Guid.NewGuid():N}.json");
        try
        {
            var cfg = new AppSettings
            {
                ContextSize = 262144,
                MnemoKvEnabled = true,
                MnemoKvRamFraction = 0.20,
                AutoE5 = false,
            };
            cfg.Save(tmp);
            var loaded = AppSettings.Load(tmp);
            Assert.Equal(262144, loaded.ContextSize);
            Assert.True(loaded.MnemoKvEnabled);
            Assert.Equal(0.20, loaded.MnemoKvRamFraction);
            Assert.False(loaded.AutoE5);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }
}
