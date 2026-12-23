using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.1: Qwen3.8-Flash-Next's shared MTP head appended as an extra shard, the Rig expert map, the giant card.
/// </summary>
public sealed class V910Tests
{
    private readonly ITestOutputHelper _out;
    public V910Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v910_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new LLAMA_MEC_MIB";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static EngineRunPlan Plan(GgufModelInfo info, string eng, int ctx = 16384) =>
        RunPlanCalculator.Compute(info, Host80G, 0.0, "turbo", ctx, null, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
            isInstalled: true, gpu: Rtx4070S, gpuEnabled: true, gpuPreset: 3, overload: true);

    [Fact]
    public void Qwen38_Preview_CountsTheSharedMtpHead()
    {
        var spec = ModelCatalog.FindSpec("qwen38-flash-next")!;
        foreach (string q in new[] { "q2", "q3", "q4" })
        {
            Assert.Contains(spec.FilesFor(q), f => f.Role == "mtp" && ModelCatalog.IsOptionalFile(f));
            var (info, _) = ModelCatalog.BuildPreviewGgufInfo(spec, quant: q);
            Assert.Equal(49, info.NLayer);
            Assert.Equal(1, info.MtpLayers);
            Assert.True(RunPlanCalculator.SelfMtpSupported(info));
        }
    }

    [Fact]
    public void MtpShard_IsAppendedWithTheBlockCountOverridden()
    {
        string eng = FakeEngineDir();
        var (prev, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen38-flash-next")!, quant: "q2");
        var info = prev with { Path = @"X:\m\Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf", MtpShardPath = @"X:\m\mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf" };
        var p = Plan(info, eng);
        var args = p.BuildServerArgs("127.0.0.1", 11435).ToList();
        _out.WriteLine(string.Join(" ", args));
        Assert.True(p.SelfMtp);
        int sh = args.IndexOf("--shard");
        Assert.True(sh >= 0);
        Assert.Equal(info.MtpShardPath, args[sh + 1]);
        Assert.Equal("qwen4exp.block_count=int:49,qwen4exp.nextn_predict_layers=int:1", args[args.IndexOf("--override-kv") + 1]);
        Assert.Single(args, a => a == "--override-kv");
        Assert.Equal("draft-mtp", args[args.IndexOf("--spec-type") + 1]);
        // v9.5: 42.9 GiB of experts, past half of the 80 GB, are pinned all the same (engine 1.0.5)
        int ot = args.IndexOf("-ot");
        Assert.True(ot >= 0);
        Assert.Equal("exps=Vulkan0_Sysmem", args[ot + 1]);
        // when they do not fit: the trunk's last layers stay on the CPU, and (v9.1.1) the MTP block's experts (blk.48) with them
        Assert.Equal(@"blk\.(39|40|41|42|43|44|45|46|47|48)\.ffn_.*_exps=CPU", RunPlanCalculator.MecCpuLayersPattern(info, 9));

        // a model without its head: no shard, no override
        var bare = prev with { NLayer = 48, MtpLayers = 0, MoeLayers = 48, MtpShardPath = null };
        var args2 = Plan(bare, eng).BuildServerArgs("127.0.0.1", 11435).ToList();
        Assert.DoesNotContain("--shard", args2);
        Assert.DoesNotContain("--override-kv", args2);
    }

    [Fact]
    public void Qwen38_RealFiles_FindTheirMtpHead()
    {
        string q2 = @"D:\mnemonic-models\qwen38-flash-next\UD-Q2_K_XL\Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf";
        if (!File.Exists(q2) || GgufInspector.FindMtpSidecar(q2) == null) return;
        var info = GgufInspector.Inspect(q2);
        _out.WriteLine($"layers {info.NLayer} mtp {info.MtpLayers} moe {info.MoeLayers} routed {info.RoutedBytes / 1073741824.0:F2} GiB shard {info.MtpShardPath}");
        Assert.Equal(49, info.NLayer);
        Assert.Equal(1, info.MtpLayers);
        Assert.NotNull(info.MtpShardPath);
        var p = Plan(info, FakeEngineDir());
        _out.WriteLine($"plan {p.GpuMode} cpu {p.MecCpuLayers} cache {p.Gpu?.CacheMib} tps {p.EstimatedTokPerSec} | {string.Join(" ", p.BuildServerArgs("127.0.0.1", 11435))}");
    }

    [Fact]
    public void DiscardPartial_KeepsAnInstallWithoutTheOptionalHead()
    {
        var spec = ModelCatalog.FindSpec("qwen38-flash-next")!;
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v910_dl_" + Guid.NewGuid().ToString("N"));
        string dir = Path.Combine(root, spec.Id);
        Directory.CreateDirectory(dir);
        foreach (var f in spec.Q2Files!.Where(f => !ModelCatalog.IsOptionalFile(f)))
            File.WriteAllText(Path.Combine(dir, f.FileName), "x");
        ModelDownloader.DiscardPartialDownloads(spec, root);
        Assert.All(spec.Q2Files!.Where(f => !ModelCatalog.IsOptionalFile(f)), f => Assert.True(File.Exists(Path.Combine(dir, f.FileName))));
    }

    [Fact]
    public void ExpertMap_SortsEachLayerAndScalesToItsTopExpert()
    {
        string path = Path.Combine(Path.GetTempPath(), "mnemo_v910_map_" + Guid.NewGuid().ToString("N") + ".prof");
        File.WriteAllText(path, "MNEME_PROF_V1 2 8\nL 0 8 3 1:5 4:20 7:10\nL 1 8 2 0:3 2:3\n");
        var map = MecProfileMap.Read(path, maxColumns: 8);
        Assert.NotNull(map);
        Assert.Equal(2, map!.Layers);
        Assert.Equal(8, map.Experts);
        Assert.Equal(2, map.Rows.Count);
        Assert.Equal(255, map.Rows[0][0]);
        Assert.True(map.Rows[0][0] >= map.Rows[0][1] && map.Rows[0][1] >= map.Rows[0][2] && map.Rows[0][2] > map.Rows[0][3]);
        Assert.Equal(0, map.Rows[0][3]);
        Assert.Equal(255, map.Rows[1][1]);
        Assert.Null(MecProfileMap.Read(Path.Combine(Path.GetTempPath(), "missing_" + Guid.NewGuid().ToString("N"))));
    }

    [Fact]
    public void RigUi_HasTheLiveSensorsSplitAndMap()
    {
        string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string html = File.ReadAllText(Path.Combine(appDir, "wwwroot", "index.html"));
        Assert.Contains("id=\"rig-live\"", html);
        Assert.Contains("id=\"rig-split\"", html);
        Assert.Contains("id=\"rig-map\"", html);
        Assert.Contains("rigx.js", html);
        Assert.DoesNotContain("DeepSeek-V4.1", html);
        string js = File.ReadAllText(Path.Combine(appDir, "wwwroot", "rigx.js"));
        Assert.DoesNotContain("innerHTML", js);
        Assert.Contains("rig_live", js);
    }
}
