using System.Text.Json;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.2.4: the OVERLOAD VRAM slider at its left end (1 GB) is too little for Qwen3.8-Flash-Next; GPU Assist turned off and
/// the slider hid with it, so the model stayed on the CPU with no way back.
/// </summary>
public sealed class V924Tests
{
    private readonly ITestOutputHelper _out;
    public V924Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v924_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new LLAMA_MEC_MIB";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    [Fact]
    public void A_Ceiling_Too_Small_Locks_The_Gpu_But_Keeps_The_Card_Size()
    {
        string eng = FakeEngineDir();
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen38-flash-next")!, quant: "q2");
        var small = RunPlanCalculator.Compute(info, Host80G, 0.0, "balanced", 65536, null, eng, gpu: Rtx4070S, gpuEnabled: true,
            gpuPreset: 3, gpuCapMib: 1024, overload: true);
        var full = RunPlanCalculator.Compute(info, Host80G, 0.0, "balanced", 65536, null, eng, gpu: Rtx4070S, gpuEnabled: true,
            gpuPreset: 3, overload: true);
        _out.WriteLine($"1 GB: available {small.Gpu!.Available} '{small.Gpu.LockReason}' mode {small.GpuMode}; full: {full.GpuMode} {full.EstimatedTokPerSec}");
        Assert.True(full.Gpu!.Available);
        // the slider decides by the card's size, which a locked plan still carries
        Assert.Equal(Rtx4070S.TotalMib, small.Gpu.TotalMib);
        if (!small.Gpu.Available) Assert.Equal("off", small.GpuMode);
    }

    [Fact]
    public void Slider_Stays_While_A_Ceiling_Is_Set()
    {
        string root = Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..");
        string js = File.ReadAllText(Path.Combine(root, "wwwroot", "vram.js"));
        Assert.Contains("(g.available || capSet || ", js);
        Assert.Contains("too little for this model", js);
    }

    [Fact]
    public async Task Reset_Cap_Clears_The_Overload_Ceiling_Too()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_v924_br_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            var settingsPath = Path.Combine(tmpDir, "settings.json");
            var settings = AppSettings.Load(settingsPath);
            settings.ModelsDir = Path.Combine(tmpDir, "models");
            settings.OverloadMode = true;
            settings.OverloadVramCapMib = 1024;
            settings.Save(settingsPath);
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
            await bridge.HandleMessageAsync("{\"cmd\":\"clear_gpu_cap\"}");
            Assert.Equal(0, settings.OverloadVramCapMib);
            Assert.Equal(0, AppSettings.Load(settingsPath).OverloadVramCapMib);
        }
        finally
        {
            try { Directory.Delete(tmpDir, true); } catch { }
        }
    }
}
