using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.1.1: an engine that guards its expert-cache banks (LLAMA_MEC_RESERVE_MIB) is asked for more than the plan's own
/// estimate; the Control ring's short names; the pixel light field.
/// </summary>
public sealed class V911Tests
{
    private readonly ITestOutputHelper _out;
    public V911Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir(bool guard)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v911_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new LLAMA_MEC_MIB"
            + (guard ? " LLAMA_MEC_RESERVE_MIB" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(GgufModelInfo info, string eng, int ctx = 16384) =>
        RunPlanCalculator.Compute(info, Host80G, 0.0, "turbo", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);

    [Fact]
    public void GuardedEngine_IsAskedForMoreBanksThanThePlan()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, quant: "q4");
        var plain = Plan(info, FakeEngineDir(guard: false));
        var guarded = Plan(info, FakeEngineDir(guard: true));
        Assert.True(plain.Gpu?.ExpertCache == true && guarded.Gpu?.ExpertCache == true);
        int cache = guarded.Gpu!.CacheMib;
        int routed = (int)Math.Ceiling(info.RoutedBytes / (1024.0 * 1024.0));
        _out.WriteLine($"plan {cache} MiB, asked plain {plain.EnvVars[RunPlanCalculator.MecVar]} guarded {guarded.EnvVars[RunPlanCalculator.MecVar]}");
        Assert.Equal(plain.Gpu!.CacheMib, cache);
        Assert.Equal(cache.ToString(), plain.EnvVars[RunPlanCalculator.MecVar]);
        // v9.4.0: all routed experts; the engine cuts the banks to what fits
        Assert.Equal(routed.ToString(), guarded.EnvVars[RunPlanCalculator.MecVar]);
        // the forecast stays the plan's own: the engine may find less room on another PC
        Assert.Equal(plain.EstimatedTokPerSec, guarded.EstimatedTokPerSec);
    }

    private static string WwwRoot()
    {
        // the sources first (app/wwwroot), then a copy next to the test binaries
        for (var cur = new DirectoryInfo(AppContext.BaseDirectory); cur != null; cur = cur.Parent)
        {
            string src = Path.Combine(cur.FullName, "app", "wwwroot");
            if (File.Exists(Path.Combine(src, "index.html"))) return src;
            string own = Path.Combine(cur.FullName, "wwwroot");
            if (File.Exists(Path.Combine(own, "index.html")) && File.Exists(Path.Combine(cur.FullName, "Mnemonic.App.csproj"))) return own;
        }
        return Path.Combine(AppContext.BaseDirectory, "wwwroot");
    }

    [Fact]
    public void Ring_ShowsShortSideNamesAndSpacesByTheirWidths()
    {
        string root = WwwRoot();
        if (!Directory.Exists(root)) return;
        string app = File.ReadAllText(Path.Combine(root, "app.js"));
        string css = File.ReadAllText(Path.Combine(root, "styles.css"));
        Assert.Contains("function discShortName", app);
        Assert.Contains("measureText", app);
        Assert.Contains("dn-short", css);
        Assert.Contains("html.stage .disc-item:not(.is-center) .disc-name .dn-full { display: none; }", css);
    }

    [Fact]
    public void LightField_IsDitheredAndLoaded()
    {
        string root = WwwRoot();
        if (!Directory.Exists(root)) return;
        string js = File.ReadAllText(Path.Combine(root, "dither.js"));
        Assert.Contains("BAYER", js);
        Assert.DoesNotContain("innerHTML", js);
        Assert.Contains("dither.js", File.ReadAllText(Path.Combine(root, "index.html")));
    }

    [Fact]
    public async Task Accelerator_CopiesTheBudgetIntoSparseFiles()
    {
        // a real model on this PC: the 2nd-drive copy of the experts past a pool, within a small budget
        const string model = @"D:\mnemonic-models\qwen4-ud\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf";
        string prof = model.Replace(".gguf", ".mec.prof");
        if (!File.Exists(model) || !File.Exists(prof)) return;
        var info = GgufInspector.Inspect(model);
        var files = info.SplitFiles.Count > 0 ? info.SplitFiles : new[] { info.Path };
        var plan = SecondDriveAccelerator.MakePlan(files, prof, skipBytes: 4L << 30, budgetBytes: 96L << 20);
        _out.WriteLine($"{plan.Experts} experts, {plan.Bytes / 1048576.0:F1} MiB in {plan.Ranges.Count} ranges");
        Assert.InRange(plan.Bytes, 1, (96L << 20) + plan.Ranges.Count * 2L * SecondDriveAccelerator.Unit);
        Assert.All(plan.Ranges, r => Assert.True(r.Begin % SecondDriveAccelerator.Unit == 0 && r.End > r.Begin));
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_accel_" + Guid.NewGuid().ToString("N"));
        try
        {
            long done = await SecondDriveAccelerator.BuildAsync(plan, dir, null, CancellationToken.None);
            Assert.Equal(plan.Bytes, done);
            foreach (var f in plan.Ranges.Select(r => r.File).Distinct())
            {
                var copy = new FileInfo(Path.Combine(dir, Path.GetFileName(f)));
                Assert.True(copy.Exists);
                Assert.Equal(new FileInfo(f).Length, copy.Length);
                Assert.True(copy.Attributes.HasFlag(FileAttributes.SparseFile));
                Assert.False(File.Exists(copy.FullName + ".partial"));
            }
            // on disk it takes about the budget, not the model's size
            long alloc = SecondDriveAccelerator.AllocatedBytes(dir);
            _out.WriteLine($"allocated {alloc / 1048576.0:F1} MiB");
            Assert.InRange(alloc, plan.Bytes, plan.Bytes + (16L << 20));
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }

    [Fact]
    public void Drives_LeaveOutSmallVolumes()
    {
        // a recovery partition with a letter (E:\ here, 0.3 GB) used to show in Rig as "E:\ 0/0 GB"
        var drives = HardwareProbe.ProbeDrives();
        _out.WriteLine(string.Join(", ", drives.Select(d => $"{d.Root} {d.TotalGib} GB")));
        Assert.All(drives, d => Assert.True(d.TotalGib >= HardwareProbe.MinModelDriveBytes / 1073741824.0 - 0.1));
    }

    [Fact]
    public void Qwen38Q2_Plans_Print()
    {
        // which plans put Qwen3.8's 42.9 GiB of experts in the CPU's memory with -lm dio (the loader then pins them as the
        // GPU's host buffer: 1.3 tok/s with every expert there, 14.1 in plain RAM, step39 diag)
        string path = @"D:\mnemonic-models\qwen38-flash-next\UD-Q2_K_XL\Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf";
        if (!File.Exists(path)) return;
        var info = GgufInspector.Inspect(path);
        string eng = FakeEngineDir(guard: true);
        foreach (bool ov in new[] { false, true })
        foreach (bool gpuOn in new[] { true, false })
        {
            var p = RunPlanCalculator.Compute(info, Host80G, 0.0, "turbo", 16384, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
                isInstalled: true, gpu: Rtx4070S, gpuEnabled: gpuOn, gpuPreset: 3, overload: ov);
            _out.WriteLine($"ov {ov} gpu {gpuOn}: mode {p.GpuMode} pool {p.PoolMb} tps {p.EstimatedTokPerSec} | {string.Join(" ", p.BuildServerArgs("127.0.0.1", 11435))}");
        }
    }

    [Fact]
    public void Catalog_SubtitlesCarryNoSpeeds()
    {
        foreach (var spec in ModelCatalog.CuratedModels)
        {
            Assert.DoesNotContain("tok/s", spec.Subtitle);
            Assert.DoesNotContain("150+", spec.Subtitle);
        }
    }
}
