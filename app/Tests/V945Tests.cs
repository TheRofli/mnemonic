using System.Text.Json;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.4.5: the speed on screen follows OVERLOAD's RAM and SSD sliders, not only the VRAM slider.
/// </summary>
public sealed class V945Tests
{
    private readonly ITestOutputHelper _out;
    public V945Tests(ITestOutputHelper output) => _out = output;

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v945_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    /// <summary>The plan and the speed-at-each-context curve of the last state the bridge sent.</summary>
    private static (double planTps, double curveTps, double ramMin, double ramMax) LastState(List<string> sent, int ctx)
    {
        for (int i = sent.Count - 1; i >= 0; i--)
        {
            using var doc = JsonDocument.Parse(sent[i]);
            var r = doc.RootElement;
            if (!r.TryGetProperty("plan", out var plan) || plan.ValueKind != JsonValueKind.Object) continue;
            if (!r.TryGetProperty("ctxCurve", out var curve) || curve.ValueKind != JsonValueKind.Array) continue;
            double c = curve.EnumerateArray().Where(e => e.GetProperty("ctx").GetInt32() == ctx)
                .Select(e => e.GetProperty("tps").GetDouble()).FirstOrDefault();
            return (plan.GetProperty("estimatedTokPerSec").GetDouble(), c,
                plan.GetProperty("ramMinGib").GetDouble(), plan.GetProperty("ramSliderMaxGib").GetDouble());
        }
        throw new InvalidOperationException("no state with a plan was sent");
    }

    [Fact]
    public async Task TheSpeedCurve_FollowsOverloadsRamSlider()
    {
        string eng = FakeEngineDir();
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_v945_br_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var settingsPath = Path.Combine(tmpDir, "settings.json");
            var settings = AppSettings.Load(settingsPath);
            settings.ModelsDir = Path.Combine(tmpDir, "models");
            settings.SelectedModelId = "qwen4";
            settings.OverloadMode = true;
            settings.ContextSize = 16384;

            using var engine = new EngineManager();
            using var chat = new ChatSessionService();
            var sent = new List<string>();
            using var bridge = new BridgeController(
                settings, settingsPath, eng, Array.Empty<string>(),
                engine, chat, new ModelDownloader(),
                postToUi: json => sent.Add(json),
                requestWindowAction: (_, _) => { },
                pickFolderDialog: () => null,
                pickGgufDialog: () => null,
                saveJsonDialog: (_, _) => { },
                copyClipboard: _ => { });

            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload_ram\",\"gib\":0}");
            var auto = LastState(sent, 16384);
            double low = Math.Round(auto.ramMin + 0.25 * (auto.ramMax - auto.ramMin), 1);
            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload_ram\",\"gib\":" + low.ToString(System.Globalization.CultureInfo.InvariantCulture) + "}");
            var manual = LastState(sent, 16384);
            _out.WriteLine($"auto: plan {auto.planTps} curve {auto.curveTps}; {low} GB: plan {manual.planTps} curve {manual.curveTps}");

            Assert.True(manual.planTps < auto.planTps, "less RAM in OVERLOAD reads experts from the SSD and must forecast slower");
            Assert.Equal(manual.planTps, manual.curveTps, 1);
            Assert.Equal(auto.planTps, auto.curveTps, 1);

            await bridge.HandleMessageAsync("{\"cmd\":\"set_overload_auto\"}");
            var back = LastState(sent, 16384);
            Assert.Equal(auto.curveTps, back.curveTps, 1);
        }
        finally
        {
            try { Directory.Delete(tmpDir, true); } catch { }
            try { Directory.Delete(eng, true); } catch { }
        }
    }
}
