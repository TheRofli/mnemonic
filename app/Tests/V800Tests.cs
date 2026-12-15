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
            Assert.Equal("v8.0.0", AppSettings.AppVersion);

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
            Assert.Equal("turbo", rSafe.Mode);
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
            new[] { "qwen4", "mneme1", "minicpm5", "nanbeige43" },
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
}
