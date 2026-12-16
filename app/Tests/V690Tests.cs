using System.Security.Cryptography;
using System.Text;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v6.9: mneme-kv became mnemo-kv. What users already have on disk must keep working.</summary>
public sealed class V690Tests
{
    private static readonly HardwareInfo Host =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 60.0, 30, "DDR4", 3200, @"D:\", 400.0, false);

    [Fact]
    public void SettingsWrittenBeforeTheRenameKeepTheirKvChoices()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemonic_v690_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "settings.json");
            File.WriteAllText(path, "{ \"MnemeKvEnabled\": false, \"MnemeKvRamFraction\": 0.5 }");
            var old = AppSettings.Load(path);
            Assert.False(old.MnemoKvEnabled);
            Assert.Equal(0.5, old.MnemoKvRamFraction, 3);

            old.Save(path);
            string saved = File.ReadAllText(path);
            Assert.Contains("MnemoKvEnabled", saved);
            Assert.DoesNotContain("MnemeKv", saved);

            // the new keys win when both are present
            File.WriteAllText(path, "{ \"MnemoKvEnabled\": true, \"MnemeKvEnabled\": false }");
            Assert.True(AppSettings.Load(path).MnemoKvEnabled);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void PromptCacheFoldersKeepTheirPreRenameKey()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!);
        info = info with { Path = @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" };
        var plan = RunPlanCalculator.Compute(info, Host, 6.0, "balanced", 32768, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.True(plan.MnemoKvActive);
        Assert.Contains(plan.EnvVars.Keys, k => k.StartsWith("LLAMA_MNEMO_KV_", StringComparison.Ordinal));

        // the tag the v6.8 app computed: same variables under their old names
        var legacy = plan.EnvVars
            .Where(e => (e.Key.StartsWith("LLAMA_MNEMO_KV", StringComparison.Ordinal) && e.Key != "LLAMA_MNEMO_KV_DIR"
                         && e.Key != RunPlanCalculator.DecodeThreadsVar)   // v6.9.1, not in the v6.8 key
                     || e.Key.StartsWith("LLAMA_MOE_TAIL", StringComparison.Ordinal)
                     || e.Key.StartsWith("LLAMA_MOE_NORM", StringComparison.Ordinal)
                     || e.Key.StartsWith("LLAMA_MOE_AMAX", StringComparison.Ordinal))
            .Select(e => new KeyValuePair<string, string>(e.Key.Replace("LLAMA_MNEMO_KV", "LLAMA_MNEME_KV"), e.Value))
            .OrderBy(e => e.Key, StringComparer.Ordinal)
            .Select(e => e.Key + "=" + e.Value);
        string tag = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(plan.Mode + "|" + string.Join(";", legacy))))[..8]
            .ToLowerInvariant();
        Assert.EndsWith("_" + tag, plan.PromptCacheDir);
        Assert.Contains("_mkv_", Path.GetFileName(plan.PromptCacheDir));
    }

    [Fact]
    public void Lfm25LeftTheCuratedList()
    {
        Assert.Null(ModelCatalog.FindSpec("lfm25"));
        Assert.Equal(new[] { "qwen4", "mneme1", "minicpm5", "nanbeige43", "qwen38-flash-next" }, ModelCatalog.CuratedModels.Select(m => m.Id));

        string dir = Path.Combine(Path.GetTempPath(), "mnemonic_v690_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "settings.json");
            File.WriteAllText(path, "{ \"SelectedModelId\": \"lfm25\" }");
            Assert.Equal("minicpm5", AppSettings.Load(path).SelectedModelId);   // a removed model falls back to the default
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
