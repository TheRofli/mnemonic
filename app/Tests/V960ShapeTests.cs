using System.Text;
using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.6: the passport of an unfamiliar model is read layer by layer, and a model without experts runs on the card. Before,
/// Nemotron 3.5 Bolt's per-layer lists were dropped (88 values, the reader stopped at 64), gemma-4's sliding-window KV cache was
/// planned at full length, and every model without experts ran on the CPU alone.
/// </summary>
public sealed class V960ShapeTests : IDisposable
{
    private const long MiB = 1024L * 1024;
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mnemo_v960_" + Guid.NewGuid().ToString("N"));
    public V960ShapeTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, true); } catch { } }

    /// <summary>A GGUF header: string, number, number-list and bool-list values, and tensors (name, dims, type).</summary>
    public static string WriteGguf(string path, string arch, Dictionary<string, object> kv, IEnumerable<(string Name, ulong[] Dims, uint Type)> tensors)
    {
        using var bw = new BinaryWriter(File.Create(path), Encoding.UTF8);
        void Str(string s) { var b = Encoding.UTF8.GetBytes(s); bw.Write((ulong)b.Length); bw.Write(b); }
        var all = tensors.ToList();
        bw.Write(Encoding.ASCII.GetBytes("GGUF")); bw.Write(3u); bw.Write((ulong)all.Count); bw.Write((ulong)(kv.Count + 1));
        Str("general.architecture"); bw.Write(8u); Str(arch);
        foreach (var (k, v) in kv)
        {
            Str(k.StartsWith('.') ? arch + k : k);
            switch (v)
            {
                case string s: bw.Write(8u); Str(s); break;
                case int i: bw.Write(4u); bw.Write((uint)i); break;
                case int[] l: bw.Write(9u); bw.Write(5u); bw.Write((ulong)l.Length); foreach (int x in l) bw.Write(x); break;
                case bool[] l: bw.Write(9u); bw.Write(7u); bw.Write((ulong)l.Length); foreach (bool x in l) bw.Write((byte)(x ? 1 : 0)); break;
                default: throw new NotSupportedException();
            }
        }
        ulong off = 0;
        foreach (var (name, dims, type) in all)
        {
            Str(name); bw.Write((uint)dims.Length); foreach (ulong d in dims) bw.Write(d); bw.Write(type); bw.Write(off); off += 32;
        }
        bw.Write(new byte[256]);
        return path;
    }

    /// <summary>gemma-4-12B: every sixth block keeps the whole context with 1 KV head of 512, the others 1024 tokens with 8 of 256.</summary>
    private GgufModelInfo Gemma12B() => GgufInspector.Inspect(WriteGguf(Path.Combine(_dir, "gemma.gguf"), "gemma4", new()
    {
        [".block_count"] = 48, [".embedding_length"] = 3840, [".context_length"] = 262144, [".attention.head_count"] = 16,
        [".attention.head_count_kv"] = Enumerable.Range(0, 48).Select(i => i % 6 == 5 ? 1 : 8).ToArray(),
        [".attention.key_length"] = 512, [".attention.value_length"] = 512, [".attention.key_length_swa"] = 256, [".attention.value_length_swa"] = 256,
        [".attention.sliding_window"] = 1024, [".attention.sliding_window_pattern"] = Enumerable.Range(0, 48).Select(i => i % 6 != 5).ToArray(),
    }, Enumerable.Range(0, 48).Select(i => ($"blk.{i}.ffn_up.weight", new ulong[] { 3840, 64256 }, 12u))
        .Append(("token_embd.weight", new ulong[] { 3840, 262144 }, 13u))));

    /// <summary>A hybrid model of 88 blocks: 40 with experts (up to 496, 9 used), 8 with attention.</summary>
    private GgufModelInfo Bolt()
    {
        int Experts(int i) => i % 11 is 1 or 3 or 5 or 7 or 9 ? 496 - 8 * (i % 5) : 0;
        return GgufInspector.Inspect(WriteGguf(Path.Combine(_dir, "bolt.gguf"), "nemotron_h_moe", new()
        {
            [".block_count"] = 88, [".embedding_length"] = 4096, [".attention.head_count"] = 32, [".attention.key_length"] = 128,
            [".attention.value_length"] = 128,
            [".attention.head_count_kv"] = Enumerable.Range(0, 88).Select(i => i % 11 == 10 ? 2 : 0).ToArray(),
            [".expert_count"] = Enumerable.Range(0, 88).Select(Experts).ToArray(),
            [".expert_used_count"] = Enumerable.Range(0, 88).Select(i => Experts(i) > 0 ? 9 : 0).ToArray(),
            [".expert_feed_forward_length"] = Enumerable.Range(0, 88).Select(i => Experts(i) > 0 ? 1024 : 0).ToArray(),
        }, Enumerable.Range(0, 88).Where(i => Experts(i) > 0).SelectMany(i => new[] { "gate", "up", "down" }
            .Select(t => ($"blk.{i}.ffn_{t}_exps.weight", new ulong[] { 1024, 512, (ulong)Experts(i) }, 12u)))
            .Append(("output.weight", new ulong[] { 4096, 131072 }, 14u))));
    }

    [Fact]
    public void Lists_OfMoreThan64Layers_AreRead()
    {
        var b = Bolt();
        Assert.Equal(88, b.NLayer);
        Assert.Equal(40, b.MoeLayers);
        Assert.Equal(496, b.NExperts);
        Assert.Equal(9, b.KTrain);
        Assert.Equal(1024, b.FfnExpDim);
        Assert.Equal((8, 2), (b.NAttnLayers, b.NKvHeads));
        // 8 blocks x 2 heads x 128 x K+V x f16 x 16K tokens
        Assert.Equal(128.0, b.KvBytesF16(16384) / MiB, 3);
        Assert.Equal(128.0, GpuPlanner.KvF16Mib(b, 16384), 3);
    }

    [Fact]
    public void ExpertShare_FollowsEveryLayersOwnExperts()
    {
        var b = Bolt();
        Assert.InRange(b.ActiveExpertShare, 9.0 / 496, 9.0 / 464);
        Assert.Equal(b.RoutedBytes * b.ActiveExpertShare + b.OutputBytes, b.ActiveBytesPerTok, 2.0);
        // the same experts in every layer: the plain ratio, exactly as before
        var (q, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("qwen4")!, assumeE5: true, quant: "q4");
        Assert.Equal(0.0, q.RoutedShare);
        Assert.Equal(q.KTrain / (double)q.NExperts, q.ActiveExpertShare, 12);
    }

    [Fact]
    public void SlidingWindowLayers_KeepTheirWindowOnly()
    {
        var g = Gemma12B();
        Assert.Equal(1024, g.SlidingWindow);
        // 8 blocks x 1 x (512 + 512) x 2 B, and 40 blocks x 8 x (256 + 256) x 2 B over the window and one batch
        Assert.Equal(8 * 1024 * 2.0, g.KvFullPerTok);
        Assert.Equal(40 * 8 * 512 * 2.0, g.KvWindowPerTok);
        Assert.Equal((16384 * 16384.0 + 327680.0 * (1024 + 512)) / MiB, GpuPlanner.KvF16Mib(g, 16384, 512), 3);
        // eight times the context adds the full layers only: 1.75 GB, not the 75 GB of one size for all
        Assert.Equal(114688 * 16384.0 / MiB, GpuPlanner.KvF16Mib(g, 131072, 512) - GpuPlanner.KvF16Mib(g, 16384, 512), 3);
    }

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v960_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), "LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT LLAMA_MEC_BORROW");
        return dir;
    }

    private static readonly HardwareInfo Pc = new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 50.0, 22, "DDR4", 3200, @"D:\", 400.0, false);
    private static GpuInfo Card(int total) => new(0, total > 10000 ? "NVIDIA GeForce RTX 4070 SUPER" : "NVIDIA GeForce RTX 4060", total, total - 1100, false);

    private EngineRunPlan Plan(GgufModelInfo info, GpuInfo? gpu, int ctx = 16384, bool overload = true, int cap = 0, PlanOverrides? tune = null, string? draft = null)
    {
        var p = RunPlanCalculator.Compute(info, Pc, 0.0, "lossless", ctx, draft, FakeEngineDir(), isInstalled: true, gpu: gpu, gpuEnabled: gpu != null,
            gpuPreset: 3, gpuCapMib: cap, overload: overload, tune: tune);
        _out.WriteLine($"{info.Arch} {ctx} {gpu?.TotalMib}: {p.GpuMode} {p.Gpu?.DenseLayers}/{info.NLayer} {p.EstimatedTokPerSec} tok/s prompt {p.Gpu?.EstPrefillTps} "
            + $"VRAM {p.Gpu?.EstVramMib} RAM {p.RamTargetGib}: {string.Join(" ", p.BuildServerArgs("127.0.0.1", 1).Skip(2).Take(20))}");
        return p;
    }

    [Fact]
    public void AModelWithoutExperts_ThatFits_RunsWholeOnTheCard()
    {
        var g = Gemma12B();
        Assert.False(g.IsMoe);
        var cpu = Plan(g, null);
        var p = Plan(g, Card(12282));
        Assert.Equal("dense", p.GpuMode);
        Assert.False(p.Gpu!.PartialDense);
        var a = p.BuildServerArgs("127.0.0.1", 1).ToList();
        Assert.Equal("99", a[a.IndexOf("-ngl") + 1]);
        Assert.DoesNotContain("-ot", a);
        Assert.True(p.EstimatedTokPerSec > 8 * cpu.EstimatedTokPerSec, $"{p.EstimatedTokPerSec} against {cpu.EstimatedTokPerSec}");
        Assert.InRange(p.Gpu.EstVramMib, 7500, GpuPlanner.OverloadMaxVramMib(12282, 11182));
        Assert.InRange(p.RamTargetGib, 0.5, 2.5);          // the weights are on the card, not in RAM
        Assert.Equal("1", p.EnvVars["GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"]);
    }

    [Fact]
    public void AModelWithoutExperts_ThatDoesNotFit_PutsItsLastBlocksThere()
    {
        var g = Gemma12B();
        var p = Plan(g, Card(8188));
        Assert.Equal("dense", p.GpuMode);
        Assert.True(p.Gpu!.PartialDense);
        var a = p.BuildServerArgs("127.0.0.1", 1).ToList();
        Assert.Equal((p.Gpu.DenseLayers + 1).ToString(), a[a.IndexOf("-ngl") + 1]);   // and the head
        Assert.True(p.Gpu.EstVramMib <= GpuPlanner.OverloadMaxVramMib(8188, 7088));
        Assert.True(p.EstimatedTokPerSec > 2 * Plan(g, null).EstimatedTokPerSec);
        // a limit of 4 GB: fewer blocks, more RAM
        var q = Plan(g, Card(8188), cap: 4096);
        Assert.True(q.Gpu!.DenseLayers < p.Gpu.DenseLayers && q.Gpu.EstVramMib <= 4096);
        Assert.True(q.RamTargetGib > p.RamTargetGib);
    }

    [Fact]
    public void Safe_KeepsItsCeiling()
    {
        var p = Plan(Gemma12B(), Card(12282), overload: false);
        Assert.True(p.Gpu!.Available);
        Assert.True(p.Gpu.EstVramMib <= GpuPlanner.HardCapMib);
    }

    [Fact]
    public void AModelsOwnDraftBlock_RunsWhereItWasMeasured()
    {
        GgufModelInfo Dense27(string arch) => GgufInspector.Inspect(WriteGguf(Path.Combine(_dir, arch + "27.gguf"), arch, new()
        {
            [".block_count"] = 65, [".embedding_length"] = 5120, [".attention.head_count"] = 24, [".attention.head_count_kv"] = 4, [".attention.key_length"] = 256,
            [".nextn_predict_layers"] = 1,
        }, Enumerable.Range(0, 65).Select(n => ($"blk.{n}.ffn_up.weight", new ulong[] { 5120, 80000 }, 11u)).Append(("output.weight", new ulong[] { 5120, 248320 }, 12u))
            .Append(("blk.64.nextn.eh_proj.weight", new ulong[] { 10240, 5120 }, 12u))));
        // in part on the card: more blocks are worth more than the draft
        var info = Dense27("qwen35");
        var p = Plan(info, Card(12282));
        Assert.True(p.Gpu!.PartialDense);
        Assert.False(p.SelfMtp);
        // when the tuner asks for it, it takes room from the blocks
        var asked = Plan(info, Card(12282), tune: new(Draft: "mtp", DraftN: 2));
        var a = asked.BuildServerArgs("127.0.0.1", 1).ToList();
        Assert.Equal("draft-mtp", a[a.IndexOf("--spec-type") + 1]);
        Assert.Equal("2", a[a.IndexOf("--spec-draft-n-max") + 1]);
        Assert.Equal("512", a[a.IndexOf("--spec-draft-n-ubatch") + 1]);
        Assert.True(asked.Gpu!.DenseLayers < p.Gpu.DenseLayers);
        Assert.InRange(asked.Gpu.EstVramMib, 9000, GpuPlanner.OverloadMaxVramMib(12282, 11182));
        // whole on the card it drafts unasked, for an architecture where that was measured; another waits for the tuner
        var big = new GpuInfo(0, "NVIDIA GeForce RTX 4090", 24564, 23000, false);
        Assert.True(Plan(info, big).SelfMtp);
        Assert.False(Plan(info, big).Gpu!.PartialDense);
        Assert.False(Plan(info, null).SelfMtp);
        Assert.False(Plan(info, Card(12282), overload: false).SelfMtp);
        Assert.False(Plan(Dense27("step35"), big).SelfMtp);
        Assert.True(Plan(Dense27("step35"), big, tune: new(Draft: "mtp", DraftN: 1)).SelfMtp);
    }

    [Fact]
    public void ADrafterBesideTheModel_IsFound_AndGetsItsRoom()
    {
        string main = WriteGguf(Path.Combine(_dir, "Muse-Test-30B-UD-Q4_K_XL.gguf"), "muse-glimmer", new()
        {
            [".block_count"] = 52, [".embedding_length"] = 6656, [".attention.head_count"] = 52, [".attention.head_count_kv"] = 2, [".attention.key_length"] = 128,
        }, Enumerable.Range(0, 52).Select(n => ($"blk.{n}.ffn_up.weight", new ulong[] { 6656, 76000 }, 12u)).Append(("output.weight", new ulong[] { 6656, 201000 }, 12u)));
        Assert.Null(LocalGgufs.FindDrafter(main, "muse-glimmer", false));
        string other = WriteGguf(Path.Combine(_dir, "dflash-Muse-Test-9B-Q4_K_M.gguf"), "dflash", new() { [".block_size"] = 8 }, new[] { ("blk.0.ffn_up.weight", new ulong[] { 64, 64 }, 0u) });
        Assert.Null(LocalGgufs.FindDrafter(main, "muse-glimmer", false));                          // made for another model
        string mine = WriteGguf(Path.Combine(_dir, "dflash-Muse-Test-30B-Q4_K_M.gguf"), "dflash", new() { [".block_size"] = 16 }, new[] { ("blk.0.ffn_up.weight", new ulong[] { 64, 64 }, 0u) });
        Assert.Equal(mine, LocalGgufs.FindDrafter(main, "muse-glimmer", false));
        string tuned = WriteGguf(Path.Combine(_dir, "Muse-Test-30B-GSQ-RCO-IQ3_S.gguf"), "muse-glimmer", new() { [".block_count"] = 1 }, new[] { ("blk.0.ffn_up.weight", new ulong[] { 64, 64 }, 0u) });
        Assert.Equal(mine, LocalGgufs.FindDrafter(tuned, "muse-glimmer", false));                  // made from the same model
        Assert.Equal(15, RunPlanCalculator.DrafterTokens(mine));
        Assert.DoesNotContain(LocalGgufs.Find(_dir, Array.Empty<string>()), f => f.Contains("dflash"));
        var info = GgufInspector.Inspect(main);
        var p = Plan(info, Card(12282), draft: mine);
        var a = p.BuildServerArgs("127.0.0.1", 1).ToList();
        Assert.Equal(mine, a[a.IndexOf("-md") + 1]);
        Assert.Equal("99", a[a.IndexOf("-ngld") + 1]);
        Assert.Equal("ngram-mod,draft-dflash2", a[a.IndexOf("--spec-type") + 1]);
        Assert.Equal("15", a[a.IndexOf("--spec-draft-n-max") + 1]);
        Assert.True(p.Gpu!.DenseLayers < Plan(info, Card(12282)).Gpu!.DenseLayers);
        Assert.DoesNotContain("-md", Plan(info, null, draft: mine).BuildServerArgs("127.0.0.1", 1));
    }

    [Fact]
    public void Gemma4sAssistant_DraftsOnTheCard()
    {
        var g = Gemma12B();
        string it = Path.Combine(Path.GetDirectoryName(g.Path)!, "mtp-" + Path.GetFileName(g.Path));
        WriteGguf(it, "gemma4-assistant", new() { [".block_count"] = 4 }, new[] { ("blk.0.ffn_up.weight", new ulong[] { 64, 64 }, 0u) });
        Assert.Equal(it, LocalGgufs.FindDrafter(g.Path, "gemma4", false));
        Assert.Null(LocalGgufs.FindDrafter(g.Path, "qwen35", false));
        var p = Plan(g, Card(12282), draft: it);
        var a = p.BuildServerArgs("127.0.0.1", 1).ToList();
        Assert.Equal("draft-mtp", a[a.IndexOf("--spec-type") + 1]);
        Assert.Equal("3", a[a.IndexOf("--spec-draft-n-max") + 1]);
        Assert.Equal("99", a[a.IndexOf("-ngld") + 1]);
        Assert.DoesNotContain("-devd", a);
        Assert.False(p.Gpu!.PartialDense);
        Assert.InRange(p.EstimatedTokPerSec, 75, 115);          // measured 102.7
        Assert.DoesNotContain("-md", Plan(g, null, draft: it).BuildServerArgs("127.0.0.1", 1));
        // half of the blocks in RAM: the CPU checks five tokens at the price of two
        var half = Plan(g, Card(8188), draft: it);
        Assert.True(half.Gpu!.PartialDense);
        Assert.Contains("-md", half.BuildServerArgs("127.0.0.1", 1));
        Assert.Equal(4, half.DraftNMax);
    }

    [Fact]
    public void ARepository_ShowsModelsWithADraftBlockInside_AndHidesLorasAndTables()
    {
        var host = new HfHost(64, 48, 12282, 500);
        HfFile F(string p, double gb) => new(p, (long)(gb * 1e9), null);
        var (q, side) = HfHubClient.GroupQuants(new[] { F("X-27B-NEO-MTP-Q4_K_M.gguf", 18.5), F("X-27B-NEO-Q4_K_M.gguf", 18.0), F("X-27B-NEO-LOW-MTP-IQ4_XS.gguf", 15.3), F("X-mtp-Q8_0.gguf", 0.5),
            F("mtp-X-27B-Q8_0.gguf", 4.1), F("X-27B-LoRA.gguf", 0.1), F("ngram/X-ngram-Q8_0.gguf", 21.8), F("mmproj-F16.gguf", 0.9), F("dflash-X-Q4_K_M.gguf", 1.1) }, host, false);
        Assert.Equal(new[] { "X-27B-NEO-LOW-MTP-IQ4_XS.gguf", "X-27B-NEO-Q4_K_M.gguf", "X-27B-NEO-MTP-Q4_K_M.gguf" }, q.Select(x => x.Key));
        Assert.Equal(6, side.Count);
    }
}
