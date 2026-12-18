using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v9.2.1: a "turbo" saved by an older version opens as Fast (balanced), so the Fast label, the speed line and the chart all
/// describe the plan that runs.
/// </summary>
public sealed class V921Tests
{
    [Theory]
    [InlineData("turbo", "balanced")]
    [InlineData("TURBO", "balanced")]
    [InlineData("balanced", "balanced")]
    [InlineData("Balanced", "balanced")]
    [InlineData("lossless", "lossless")]
    [InlineData(null, "lossless")]
    [InlineData("", "lossless")]
    [InlineData("fast", "lossless")]
    public void UserMode_Has_Two_Modes(string? stored, string expected)
    {
        Assert.Equal(expected, AppSettings.ValidateUserMode(stored));
    }

    [Fact]
    public void Planner_Keeps_Turbo()
    {
        Assert.Equal("turbo", AppSettings.ValidateMode("turbo"));
    }

    [Fact]
    public void Stored_Turbo_Opens_As_Fast_Everywhere()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemonic-v921-" + Path.GetRandomFileName());
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "settings.json");
            File.WriteAllText(path, """
            {
              "SelectedModelId": "mneme1",
              "Mode": "turbo",
              "ModelProfiles": {
                "safe:mneme1": { "Quant": "q3", "RamTargetGib": 0, "Mode": "turbo", "ContextSize": 32768 },
                "overload:qwen4": { "Quant": "q3", "RamTargetGib": 0, "Mode": "turbo", "ContextSize": 131072 },
                "safe:minicpm5": { "Quant": "q3", "RamTargetGib": 0, "Mode": "lossless", "ContextSize": 65536 }
              }
            }
            """);
            var s = AppSettings.Load(path);
            Assert.Equal("balanced", s.Mode);
            Assert.Equal("balanced", s.GetProfile("mneme1", false)!.Mode);
            Assert.Equal("balanced", s.GetProfile("qwen4", true)!.Mode);
            Assert.Equal("lossless", s.GetProfile("minicpm5", false)!.Mode);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    private static GgufModelInfo Mneme1(double temp, double topP, int topK)
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("mneme1")!);
        return info with { SamplingTemp = temp, SamplingTopP = topP, SamplingTopK = topK };
    }

    [Fact]
    public void Each_Model_Chats_With_Its_Own_Recommended_Sampling()
    {
        var rec = AppSettings.RecommendedChatSampling(Mneme1(1.0, 0.95, 20))!;
        Assert.Equal(1.0, rec.Temperature, 2);
        Assert.Equal(0.95, rec.TopP, 2);
        Assert.Equal(20, rec.TopK);
        Assert.Equal(0.0, rec.MinP, 2);
        Assert.Equal(1.0, rec.RepeatPenalty, 2);
        Assert.Null(AppSettings.RecommendedChatSampling(Mneme1(0, 0, 0)));

        var s = new AppSettings();
        var eff = s.EffectiveChatSampling("mneme1", Mneme1(1.0, 0.95, 0), out string src);
        Assert.Equal("model", src);
        Assert.Equal(1.0, eff.Temperature, 2);
        Assert.Equal(0, eff.TopK);

        var app = s.EffectiveChatSampling("custom-gguf", Mneme1(0, 0, 0), out src);
        Assert.Equal("app", src);
        Assert.Equal(s.ChatTemperature, app.Temperature, 2);
        Assert.Equal(s.ChatMinP, app.MinP, 2);

        s.ChatSamplingByModel["MNEME1"] = new ChatSamplingPreset { Temperature = 0.3, TopP = 0.9, MinP = 0.0, TopK = 0, RepeatPenalty = 1.0 };
        var own = s.EffectiveChatSampling("mneme1", Mneme1(1.0, 0.95, 0), out src);
        Assert.Equal("custom", src);
        Assert.Equal(0.3, own.Temperature, 2);
        // a copy: changing the returned preset leaves the stored one alone
        own.Temperature = 1.2;
        Assert.Equal(0.3, s.ChatSamplingByModel["mneme1"].Temperature, 2);
    }

    [Fact]
    public void Per_Model_Sampling_Survives_A_Restart()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemonic-v921s-" + Path.GetRandomFileName());
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "settings.json");
            var s = new AppSettings();
            s.ChatSamplingByModel["qwen4"] = new ChatSamplingPreset { Temperature = 0.7, TopP = 0.8, MinP = 0.0, TopK = 20, RepeatPenalty = 1.0 };
            s.ChatSamplingByModel["bad"] = new ChatSamplingPreset { Temperature = 9.0, TopP = 0.0, MinP = 2.0, TopK = 5000, RepeatPenalty = 0.1 };
            s.Save(path);
            var r = AppSettings.Load(path);
            Assert.Equal(0.7, r.ChatSamplingByModel["QWEN4"].Temperature, 2);
            Assert.Equal(20, r.ChatSamplingByModel["qwen4"].TopK);
            var bad = r.ChatSamplingByModel["bad"];
            Assert.Equal(2.0, bad.Temperature, 2);
            Assert.Equal(0.05, bad.TopP, 2);
            Assert.Equal(0.5, bad.MinP, 2);
            Assert.Equal(200, bad.TopK);
            Assert.Equal(1.0, bad.RepeatPenalty, 2);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void Payload_Sends_TopK_Only_When_The_Model_Gives_One()
    {
        var msgs = new List<object> { new { role = "user", content = "hi" } };
        string withK = JsonSerializer.Serialize(ChatSessionService.BuildRequestPayload("qwen4", msgs, new ChatSamplingOptions(1.0, 0.95, 0.0, 1.0, TopK: 20)));
        using (var d = JsonDocument.Parse(withK))
        {
            Assert.Equal(20, d.RootElement.GetProperty("top_k").GetInt32());
            Assert.Equal(0.0, d.RootElement.GetProperty("min_p").GetDouble(), 2);
            Assert.Equal(1.0, d.RootElement.GetProperty("temperature").GetDouble(), 2);
        }
        string noK = JsonSerializer.Serialize(ChatSessionService.BuildRequestPayload("mneme1", msgs, new ChatSamplingOptions(1.0, 0.95, 0.0, 1.0)));
        using (var d = JsonDocument.Parse(noK))
        {
            Assert.False(d.RootElement.TryGetProperty("top_k", out _));
        }
    }

    [Fact]
    public void LoopGuard_Catches_A_Long_Block_Repeated()
    {
        // a block of filler lines like the tail of the mneme-1 reply (there a 372-character block, 14 times in a row)
        string block = "\nLet me write.\n\nFinal.\n\nI'll write the response.\n\nI'll now produce the final answer.\n\nLet me write.\n\nOK.\n\n"
            + "I'll write the response.\n\nFinal.\n\nI'll produce the final answer.\n\nI'll write the response.\n\nOK.\n\n"
            + "Let me write the final answer.\n\nI'll produce it.\n\nFinal.\n\nI'll write the response.\n\nI'll now write the final answer.\n\n"
            + "Let me write.\n\nOK.\n\nI'll produce the final answer.\n";
        Assert.True(block.Length > 200);
        string answer = "# Subway Surfer\n\n```python\nimport pygame\n```\n" + string.Concat(Enumerable.Repeat("Some varied reasoning line number x.\n", 1).ToArray());
        Assert.False(ChatSessionService.DetectDegenerateLoop(answer + block + block + block));
        Assert.True(ChatSessionService.DetectDegenerateLoop(answer + string.Concat(Enumerable.Repeat(block, 4))));
        Assert.True(ChatSessionService.DetectDegenerateLoop(answer + string.Concat(Enumerable.Repeat(block, 14))));
    }

    [Fact]
    public void LoopGuard_Leaves_Long_Varied_Code_Alone()
    {
        var sb = new StringBuilder("```python\n");
        for (int i = 0; i < 400; i++)
        {
            sb.Append($"def handler_{i}(event, ctx):\n    value = compute({i}, event.payload)\n    return value * {i % 7} + ctx.offset\n\n");
        }
        Assert.False(ChatSessionService.DetectDegenerateLoop(sb.ToString()));
    }

    [Fact]
    public async Task Bridge_Keeps_Sampling_Per_Model_And_Resets_To_The_Model()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_v921_br_{System.Guid.NewGuid():N}");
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
                settings, settingsPath, tmpDir, System.Array.Empty<string>(),
                engine, chat, dl,
                postToUi: json => sent.Add(json),
                requestWindowAction: (_, _) => { },
                pickFolderDialog: () => null,
                pickGgufDialog: () => null,
                saveJsonDialog: (_, _) => { },
                copyClipboard: _ => { });

            JsonElement LastSampling()
            {
                var json = sent.Last(x => x.Contains("\"event\":\"state\""));
                return JsonDocument.Parse(json).RootElement.GetProperty("chatSampling").Clone();
            }

            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");
            await bridge.HandleMessageAsync("{\"cmd\":\"select_model\",\"modelId\":\"mneme1\"}");
            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");
            var cs = LastSampling();
            Assert.Equal("mneme1", cs.GetProperty("modelId").GetString());
            string src0 = cs.GetProperty("source").GetString()!;
            Assert.True(src0 is "model" or "app");   // "model" once its GGUF is installed

            await bridge.HandleMessageAsync("{\"cmd\":\"save_settings\",\"chatTemperature\":0.3,\"chatTopP\":0.9,\"chatMinP\":0.0,\"chatRepeatPenalty\":1.0}");
            Assert.True(settings.ChatSamplingByModel.ContainsKey("mneme1"));
            Assert.Equal(0.3, settings.ChatSamplingByModel["mneme1"].Temperature, 2);
            Assert.Equal(0.0, settings.ChatSamplingByModel["mneme1"].MinP, 2);
            Assert.False(settings.ChatSamplingByModel.ContainsKey("qwen4"));
            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");
            Assert.Equal("custom", LastSampling().GetProperty("source").GetString());

            await bridge.HandleMessageAsync("{\"cmd\":\"reset_chat_sampling\"}");
            Assert.False(settings.ChatSamplingByModel.ContainsKey("mneme1"));
            Assert.Equal(src0, LastSampling().GetProperty("source").GetString());
        }
        finally
        {
            try { Directory.Delete(tmpDir, true); } catch { }
        }
    }
}
