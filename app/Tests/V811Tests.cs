using System.Text.Json;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v8.1.1: chat quality guards. CJK tokens are banned in the engine unless the user writes CJK themselves
/// (MiniCPM / Qwen / Nanbeige bases drift into Chinese), and the setting round-trips through the payload.
/// </summary>
public sealed class V811Tests
{
    [Theory]
    [InlineData("Напиши игру про лыжника на pygame", false)]
    [InlineData("Explain LRU cache in 5 sentences", false)]
    [InlineData("стрелки → и «кавычки» — тире, 25°C, 3×4", false)]
    [InlineData("翻译成中文", true)]
    [InlineData("こんにちは", true)]
    [InlineData("안녕하세요", true)]
    [InlineData("a，b", true)] // fullwidth comma
    [InlineData("", false)]
    public void ContainsCjk_DetectsOnlyCjkScripts(string text, bool expected)
    {
        Assert.Equal(expected, ChatSessionService.ContainsCjk(text));
    }

    [Fact]
    public void Payload_BansCjk_ByDefault_UnlessConversationHasCjk_OrDisabled()
    {
        var msgs = new List<object> { new { role = "user", content = "hi" } };

        using (var d = JsonDocument.Parse(JsonSerializer.Serialize(
                   ChatSessionService.BuildRequestPayload("m", msgs, new ChatSamplingOptions()))))
        {
            Assert.True(d.RootElement.GetProperty("mnemonic_ban_cjk").GetBoolean());
        }

        using (var d = JsonDocument.Parse(JsonSerializer.Serialize(
                   ChatSessionService.BuildRequestPayload("m", msgs, new ChatSamplingOptions(), conversationHasCjk: true))))
        {
            Assert.False(d.RootElement.TryGetProperty("mnemonic_ban_cjk", out _));
        }

        using (var d = JsonDocument.Parse(JsonSerializer.Serialize(
                   ChatSessionService.BuildRequestPayload("m", msgs, new ChatSamplingOptions(BlockCjk: false)))))
        {
            Assert.False(d.RootElement.TryGetProperty("mnemonic_ban_cjk", out _));
        }
    }

    [Fact]
    public void Settings_BlockCjk_DefaultsOn()
    {
        Assert.True(new AppSettings().ChatBlockCjk);
    }
}
