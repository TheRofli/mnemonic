using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v9.8.1: OVERLOAD's sliders belong to the model they were moved for.</summary>
public sealed class V981BridgeTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mnemo_v981b_" + Guid.NewGuid().ToString("N"));
    public V981BridgeTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { try { Directory.Delete(_dir, true); } catch { } }

    private async Task WithBridge(Func<AppSettings, string, Func<string, Task>, Task> body, Action<AppSettings>? before = null)
    {
        string path = Path.Combine(_dir, "settings.json");
        var settings = AppSettings.Load(path);
        settings.ModelsDir = Path.Combine(_dir, "models");
        settings.OverloadMode = true;
        before?.Invoke(settings);
        settings.Save(path);
        using var engine = new EngineManager();
        using var chat = new ChatSessionService();
        using var bridge = new BridgeController(settings, path, _dir, Array.Empty<string>(), engine, chat, new ModelDownloader(),
            postToUi: _ => { }, requestWindowAction: (_, _) => { }, pickFolderDialog: () => null, pickGgufDialog: () => null,
            saveJsonDialog: (_, _) => { }, copyClipboard: _ => { });
        await body(settings, path, m => bridge.HandleMessageAsync(m));
    }

    [Fact]
    public async Task The_Vram_Slider_Stays_With_Its_Model()
    {
        await WithBridge(async (s, path, send) =>
        {
            await send("{\"cmd\":\"select_model\",\"modelId\":\"qwen4\"}");
            await send("{\"cmd\":\"set_overload_ram\",\"gib\":27.3}");
            await send("{\"cmd\":\"set_overload_vram\",\"mib\":6144}");
            Assert.Equal(6144, s.OverloadVramCapMib);
            await send("{\"cmd\":\"select_model\",\"modelId\":\"mneme1\"}");
            Assert.Equal(0, s.OverloadVramCapMib);      // never moved for this one: the whole card
            Assert.Equal(0.0, s.OverloadRamGib);
            await send("{\"cmd\":\"set_overload_vram\",\"mib\":9000}");
            await send("{\"cmd\":\"select_model\",\"modelId\":\"qwen4\"}");
            Assert.Equal(6144, s.OverloadVramCapMib);
            Assert.Equal(27.3, s.OverloadRamGib, 3);
            Assert.Equal(9000, AppSettings.Load(path).GetProfile("mneme1", true)!.OverloadVramCapMib);
            // a plan asked for another model brings that model's sliders, and the reset holds for the shown one alone
            await send("{\"cmd\":\"compute_plan\",\"modelId\":\"mneme1\"}");
            Assert.Equal(("mneme1", 9000), (s.SelectedModelId, s.OverloadVramCapMib));
            await send("{\"cmd\":\"clear_gpu_cap\"}");
            await send("{\"cmd\":\"select_model\",\"modelId\":\"qwen4\"}");
            await send("{\"cmd\":\"select_model\",\"modelId\":\"mneme1\"}");
            Assert.Equal(0, s.OverloadVramCapMib);
            Assert.Equal(6144, s.GetProfile("qwen4", true)!.OverloadVramCapMib);
        });
    }

    [Fact]
    public async Task A_Ceiling_From_Before_Stays_With_The_Model_It_Was_Set_For()
    {
        await WithBridge(async (s, _, send) =>
        {
            Assert.Equal(6144, s.OverloadVramCapMib);
            await send("{\"cmd\":\"select_model\",\"modelId\":\"mneme1\"}");
            Assert.Equal(0, s.OverloadVramCapMib);
            await send("{\"cmd\":\"select_model\",\"modelId\":\"qwen4\"}");
            Assert.Equal(6144, s.OverloadVramCapMib);
        }, s =>
        {
            s.SelectedModelId = "qwen4";
            s.OverloadVramCapMib = 6144;
            s.GetOrCreateProfile("qwen4", true).ContextSize = 16384;
            s.GetOrCreateProfile("mneme1", true).ContextSize = 16384;
        });
    }

    [Theory]
    [InlineData(false, 50.0, 12.0, 12.0)]   // another program took the RAM: plan for what is left
    [InlineData(true, 50.0, 12.0, 50.0)]    // v9.8.2: our own engine holds it (Ornith 122B, 41 GB): the next start gets it back
    [InlineData(true, 50.0, 55.0, 55.0)]
    public void Plans_Count_The_Ram_Of_Our_Own_Engine_As_Free(bool ownEngine, double before, double now, double planned) =>
        Assert.Equal(planned, BridgeController.FreeRamToPlanWith(ownEngine, before, now));
}
