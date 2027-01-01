using System.Drawing;
using System.Text.Json;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// A window made on a test thread leaves its message-loop context there; nothing pumps it, and an async test that ran on that thread
/// later waited for ever.
/// </summary>
internal static class NoWindowContext
{
    [System.Runtime.CompilerServices.ModuleInitializer]
    internal static void Init() => System.Windows.Forms.WindowsFormsSynchronizationContext.AutoInstall = false;
}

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
            Assert.Equal(ModelCatalog.CuratedModels.Count, doc.RootElement.GetProperty("catalog").GetArrayLength());
            Assert.Equal(11435, doc.RootElement.GetProperty("settings").GetProperty("apiPort").GetInt32());
            // Critical #1 fix: get_state without SetPendingTab must emit null initialTab (never kick user off CHAT!)
            Assert.Equal(JsonValueKind.Null, doc.RootElement.GetProperty("initialTab").ValueKind);
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public async Task BridgeController_ChatClearAndSaveSettings_NeverForceSwitchBackToCtrl()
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

            using var bridge = new BridgeController(
                settings, settingsPath, tmpDir, Array.Empty<string>(),
                engine, chat, dl,
                postToUi: json => sent.Add(json),
                requestWindowAction: (_, _) => { },
                pickFolderDialog: () => null,
                pickGgufDialog: () => null,
                saveJsonDialog: (_, _) => { },
                copyClipboard: _ => { });

            bridge.SetPendingTab("chat");
            await bridge.HandleMessageAsync("{\"cmd\":\"get_state\"}");
            using (var doc1 = JsonDocument.Parse(sent[^1]))
            {
                Assert.Equal("chat", doc1.RootElement.GetProperty("initialTab").GetString());
            }

            // Subsequent chat_clear / save_settings must NOT emit initialTab:"ctrl"!
            await bridge.HandleMessageAsync("{\"cmd\":\"chat_clear\"}");
            using (var doc2 = JsonDocument.Parse(sent[^1]))
            {
                Assert.Equal(JsonValueKind.Null, doc2.RootElement.GetProperty("initialTab").ValueKind);
            }

            await bridge.HandleMessageAsync("{\"cmd\":\"save_settings\",\"ctxSize\":8192}");
            using (var doc3 = JsonDocument.Parse(sent[^1]))
            {
                Assert.Equal(JsonValueKind.Null, doc3.RootElement.GetProperty("initialTab").ValueKind);
                Assert.True(doc3.RootElement.TryGetProperty("activeDownloads", out _));
                Assert.True(doc3.RootElement.TryGetProperty("isBenchmarking", out _));
            }
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void OverlayWindow_ScaleForDpi_Scales150PercentCleanlyWithinWorkingArea()
    {
        var wa = new Rectangle(0, 0, 1920, 1040);
        var sz96 = OverlayWindow.ComputeScaledSize(compact: true, dpi: 96, workingArea: wa);
        var sz144 = OverlayWindow.ComputeScaledSize(compact: true, dpi: 144, workingArea: wa);
        Assert.Equal(980, sz96.Width);
        Assert.Equal(1470, sz144.Width); // 980 * 1.5
        Assert.True(sz144.Height <= wa.Height - 24);
    }

    [Fact]
    public void OverlayWindow_ShowInTaskbar_IsEnabledSoFocusChangesNeverHideApp()
    {
        using var win = new OverlayWindow(Path.GetTempPath(), 0);
        Assert.True(win.ShowInTaskbar);
        Assert.NotNull(win.Icon);
    }
}
