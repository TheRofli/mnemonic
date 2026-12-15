using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v7.0.3: curated display name override (mneme-1), full safe Markdown DOM rendering, honest GPU/128K RAM Working Set overhead, and fast startup GPU warm-up.</summary>
public sealed class V703Tests
{
    private static readonly HardwareInfo TypicalHost =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 32.0, 22.0, 31, "DDR4", 3200, @"D:\", 200.0, false);

    private static readonly GpuInfo MidGpu =
        new(0, "NVIDIA GeForce RTX 4070 SUPER", 11997, 11229, false);

    private static string FindAppRoot()
    {
        string dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8; i++)
        {
            if (File.Exists(Path.Combine(dir, "Core", "EngineManager.cs")) &&
                File.Exists(Path.Combine(dir, "wwwroot", "app.js"))) return dir;
            string appSub = Path.Combine(dir, "app");
            if (File.Exists(Path.Combine(appSub, "Core", "EngineManager.cs")) &&
                File.Exists(Path.Combine(appSub, "wwwroot", "app.js"))) return appSub;
            dir = Directory.GetParent(dir)?.FullName ?? dir;
        }
        throw new DirectoryNotFoundException("Could not locate app/ source root");
    }

    [Fact]
    public void ModelCatalog_Scan_UsesCuratedDisplayName_OverridingBaseGgufGeneralName()
    {
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v703_name_" + Guid.NewGuid().ToString("N"));
        string dir = Path.Combine(root, "mneme1");
        Directory.CreateDirectory(dir);
        try
        {
            // WriteSyntheticGguf sets general.name = "SyntheticMiniCPM5" (different from mneme-1 DisplayName)
            string path = Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q3_K_M-imatrix-prot.gguf");
            ModelPlanningTests.WriteSyntheticGguf(path);

            var scanned = ModelCatalog.Scan(root, null, new Dictionary<string, string> { ["mneme1"] = "q3" });
            var mneme = scanned.First(s => s.Spec.Id == "mneme1");

            Assert.True(mneme.IsInstalled);
            Assert.NotNull(mneme.InspectedInfo);
            Assert.Equal("mneme-1 Preview (15B-A2.5B)", mneme.InspectedInfo!.Name);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void RunPlanCalculator_IncludesVulkanHostOverhead_AndLongContextOverhead()
    {
        var spec = ModelCatalog.FindSpec("qwen4")!;
        var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: true, quant: "q3");

        string engDir = Path.Combine(Path.GetTempPath(), "mnemo_v703_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(engDir);
        try
        {
            foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
                File.WriteAllText(Path.Combine(engDir, n), "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX");

            // Preset 1 = PROMPT (stream mode: dense stays on CPU, so Vulkan host overhead shows directly in FixedBytesGib)
            var cpu4k = RunPlanCalculator.Compute(info, TypicalHost, 8.0, "balanced", 4096, draft, engDir,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: MidGpu, gpuEnabled: false, gpuPreset: 1);
            var gpu4k = RunPlanCalculator.Compute(info, TypicalHost, 8.0, "balanced", 4096, draft, engDir,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: MidGpu, gpuEnabled: true, gpuPreset: 1);
            var cpu128k = RunPlanCalculator.Compute(info, TypicalHost, 8.0, "balanced", 131072, draft, engDir,
                mnemoKvEnabled: true, mnemoKvRamFrac: 0.20, isInstalled: true, gpu: MidGpu, gpuEnabled: false, gpuPreset: 1);

            Assert.Equal("stream", gpu4k.GpuMode);
            double vulkanDeltaGib = gpu4k.FixedBytesGib - cpu4k.FixedBytesGib;
            Assert.InRange(vulkanDeltaGib, 0.45, 0.56);
            Assert.True(gpu4k.PoolMb < cpu4k.PoolMb, "GPU host overhead should reduce expert pool so real WS matches slider");

            double longCtxDeltaGib = cpu128k.FixedBytesGib - cpu4k.FixedBytesGib;
            Assert.True(longCtxDeltaGib >= 0.20, $"128K context should account for QuestIndex/table overhead (+{longCtxDeltaGib:F2} GiB)");
        }
        finally
        {
            if (Directory.Exists(engDir)) Directory.Delete(engDir, true);
        }
    }

    [Fact]
    public void ChatMarkdownRenderer_HandlesHeadingsListsTablesQuotes_WithoutInnerHtml()
    {
        string appRoot = FindAppRoot();
        string appJs = File.ReadAllText(Path.Combine(appRoot, "wwwroot", "app.js"));
        string css = File.ReadAllText(Path.Combine(appRoot, "wwwroot", "styles.css"));

        Assert.DoesNotContain("innerHTML", appJs);
        foreach (string cls in new[] { "md-h", "md-list", "md-quote", "md-table", "md-hr", "md-p", "md-link" })
        {
            Assert.Contains(cls, appJs);
            Assert.Contains("." + cls, css);
        }
        Assert.Contains("WARMING GPU", appJs);
    }

    [Fact]
    public void EngineManager_WarmUpGpu_UsesShortTokenBudgetInSsdMode()
    {
        string appRoot = FindAppRoot();
        string emCs = File.ReadAllText(Path.Combine(appRoot, "Core", "EngineManager.cs"));

        Assert.Contains("plan.PoolMb > 0 ? 48", emCs);
        Assert.Contains("n_predict = 1", emCs);
    }
}
