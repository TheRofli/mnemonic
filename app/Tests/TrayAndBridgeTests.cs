using System.Text.Json;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

public sealed class TrayAndBridgeTests
{
    [Fact]
    public void TrayIconFactory_CreateArcIcon_ReturnsValid32x32Icon()
    {
        using var icon = TrayIconFactory.CreateArcIcon();
        Assert.NotNull(icon);
        Assert.Equal(32, icon.Width);
        Assert.Equal(32, icon.Height);
    }

    [Fact]
    public async Task BridgeController_GetState_EmitsHardwareCatalogAndSettingsJson()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_br_{Guid.NewGuid():N}");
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

            var bridge = new BridgeController(
                settings, settingsPath, tmpDir, Array.Empty<string>(),
                engine, chat, dl,
                postToUi: json => sent.Add(json),
                requestWindowAction: (_, _) => { },
                pickFolderDialog: () => null,
                pickGgufDialog: () => null,
                saveJsonDialog: (_, _) => { },
                copyClipboard: _ => { });

            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");

            Assert.Single(sent);
            using var doc = JsonDocument.Parse(sent[0]);
            Assert.Equal("state", doc.RootElement.GetProperty("event").GetString());
            Assert.Equal(3, doc.RootElement.GetProperty("catalog").GetArrayLength());
            Assert.Equal(11435, doc.RootElement.GetProperty("settings").GetProperty("apiPort").GetInt32());
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }
}
