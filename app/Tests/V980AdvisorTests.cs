using System.Net;
using System.Net.Sockets;
using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>v9.8: a model on the Hub gets its speed forecast before the download, from its header alone.</summary>
public sealed class V980AdvisorTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mnemo_v980_" + Guid.NewGuid().ToString("N"));
    public V980AdvisorTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, true); } catch { } }

    private string Model(ulong width = 3840) => V960ShapeTests.WriteGguf(Path.Combine(_dir, $"m{width}.gguf"), "gemma4", new()
    {
        [".block_count"] = 48, [".embedding_length"] = (int)width, [".attention.head_count"] = 16, [".attention.head_count_kv"] = 8, [".attention.key_length"] = 256,
        ["tokenizer.chat_template"] = new string('x', 300_000),
    }, Enumerable.Range(0, 48).Select(i => ($"blk.{i}.ffn_up.weight", new ulong[] { width, 64256 }, 12u)).Append(("token_embd.weight", new ulong[] { width, 262144 }, 13u)));

    /// <summary>A server that answers ranges of one file, and counts the bytes it sent.</summary>
    private sealed class Files : HttpMessageHandler
    {
        public long Sent;
        public readonly Dictionary<string, byte[]> Data = new();
        protected override HttpResponseMessage Send(HttpRequestMessage req, CancellationToken ct)
        {
            var all = Data[req.RequestUri!.AbsolutePath];
            var r = req.Headers.Range!.Ranges.First();
            long from = r.From!.Value, to = Math.Min(all.Length - 1, r.To!.Value);
            if (from >= all.Length) return new HttpResponseMessage(HttpStatusCode.RequestedRangeNotSatisfiable);
            Interlocked.Add(ref Sent, to - from + 1);
            return new HttpResponseMessage(HttpStatusCode.PartialContent) { Content = new ByteArrayContent(all, (int)from, (int)(to - from + 1)) };
        }
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage req, CancellationToken ct) => Task.FromResult(Send(req, ct));
    }

    [Fact]
    public void TheHeader_IsReadInPieces_AndGivesTheSamePassport()
    {
        string path = Model();
        var srv = new Files();
        // the file on the server goes on with its weights, which are never asked for
        srv.Data["/m.gguf"] = File.ReadAllBytes(path).Concat(new byte[8 << 20]).ToArray();
        using var http = new HttpClient(srv);
        HttpRangeStream? s = null;
        var far = GgufInspector.InspectRemote(new[] { "m.gguf" }, n => s = new HttpRangeStream(http, "https://hub.test/" + n, 17_000_000_000, CancellationToken.None, piece: 64 << 10));
        var near = GgufInspector.Inspect(path);
        Assert.Equal(near.Fingerprint, far.Fingerprint);
        Assert.Equal((near.DenseBytes, near.TokEmbdBytes, near.NLayer), (far.DenseBytes, far.TokEmbdBytes, far.NLayer));
        Assert.InRange(srv.Sent, 300_000, 1_000_000);
        // a header that never ends stops at the limit
        Assert.Throws<InvalidDataException>(() => GgufInspector.InspectRemote(new[] { "m.gguf" },
            n => new HttpRangeStream(http, "https://hub.test/" + n, 17_000_000_000, CancellationToken.None, limit: 100_000, piece: 64 << 10)));
    }

    [Theory]
    [InlineData("UD-Q3_K_XL", 3), InlineData("Q4_K_M", 4), InlineData("IQ4_XS", 4), InlineData("UD-IQ2_XXS", 2), InlineData("Q8_0", 8), InlineData("BF16", 16), InlineData("main", 0)]
    public void Bits_ComeFromTheName(string label, int bits) => Assert.Equal(bits, HfAdvisor.BitsOf(label));

    private static HfForecast F(string label, double gb, double tps, bool vram = false) => new(label, label, (long)(gb * 1e9), tps / 3, tps, vram);

    [Fact]
    public void TheAdvice_IsTheMostPreciseQuantThatIsStillFast()
    {
        var all = new[] { F("UD-Q2_K_XL", 11.8, 110), F("UD-Q3_K_XL", 15.6, 92), F("UD-Q4_K_XL", 20.4, 76), F("Q6_K", 28.9, 50), F("Q8_0", 37.3, 38), F("BF16", 70, 5) };
        Assert.Equal("UD-Q4_K_XL", HfAdvisor.Pick(all, 35_000_000_000)!.Label);
        // a model that is slow in 4 bits: 3 bits if those are comfortable, and never 2 below 80 billion parameters
        Assert.Equal("UD-Q3_K_XL", HfAdvisor.Pick(new[] { F("UD-Q2_K_XL", 9, 50), F("UD-Q3_K_XL", 13, 35), F("UD-Q4_K_XL", 16, 7) }, 27_000_000_000)!.Label);
        Assert.Equal("UD-Q3_K_XL", HfAdvisor.Pick(new[] { F("UD-Q2_K_XL", 9, 50), F("UD-Q3_K_XL", 13, 9), F("UD-Q4_K_XL", 16, 7) }, 27_000_000_000)!.Label);
        Assert.Equal("UD-Q2_K_XL", HfAdvisor.Pick(new[] { F("UD-Q2_K_XL", 38, 42), F("UD-Q4_K_XL", 53, 22) }, 95_000_000_000)!.Label);
        // a small model stays in VRAM in 8 bits too
        Assert.Equal("Q8_0", HfAdvisor.Pick(new[] { F("UD-Q4_K_XL", 3, 120, true), F("Q8_0", 5, 80, true), F("BF16", 9, 45, true) }, 4_000_000_000)!.Label);
        Assert.Null(HfAdvisor.Pick(new[] { F("UD-Q4_K_XL", 900, 0.1) }, null));
        Assert.Null(HfAdvisor.Pick(Array.Empty<HfForecast>(), null));
    }

    [Fact]
    public void AnotherQuant_IsTheSameModelInProportion()
    {
        var a = GgufInspector.Inspect(Model());
        var b = HfAdvisor.Scale(a, a.TotalBytes / 2);
        Assert.Equal(a.NLayer, b.NLayer);
        Assert.InRange(b.DenseBytes, a.DenseBytes / 2 - 1, a.DenseBytes / 2 + 1);
        Assert.Equal(a.KvBytesF16(16384), b.KvBytesF16(16384));     // the KV cache does not shrink with the weights
        Assert.Same(a, HfAdvisor.Scale(a, a.TotalBytes));
    }

    [Fact]
    public void AnArchitectureTheEngineDoesNotName_IsSaidBeforeTheDownload()
    {
        string exe = Path.Combine(_dir, "engine.exe");
        File.WriteAllText(exe, "xx\0llama\0gemma4\0qwen35moe\0yy");
        Assert.True(HfAdvisor.EngineRuns(exe, "gemma4"));
        Assert.False(HfAdvisor.EngineRuns(exe, "gemma"));
        Assert.False(HfAdvisor.EngineRuns(exe, "brand-new"));
        Assert.True(HfAdvisor.EngineRuns(Path.Combine(_dir, "none.exe"), "brand-new"));
    }

    [Fact]
    public void TheDrafter_IsTheOneTheModelCanUse()
    {
        var side = new[] { new HfFile("mmproj-F16.gguf", 900_000_000, null), new HfFile("mtp-gemma-4-12b-it.gguf", 340_000_000, null), new HfFile("dflash-m-Q8_0.gguf", 1_900_000_000, null),
            new HfFile("dflash-m-Q4_K_M.gguf", 1_100_000_000, null), new HfFile("old/dflash-m-Q2_K.gguf", 700_000_000, null) };
        Assert.Equal("mtp-gemma-4-12b-it.gguf", HfAdvisor.DrafterOf("gemma4", false, side)!.Path);
        Assert.Equal("mtp-gemma-4-12b-it.gguf", HfAdvisor.DrafterOf("gemma4", true, side)!.Path);
        Assert.Equal("dflash-m-Q4_K_M.gguf", HfAdvisor.DrafterOf("muse", false, side)!.Path);
        Assert.Null(HfAdvisor.DrafterOf("qwen35moe", true, side));
        Assert.Null(HfAdvisor.DrafterOf(null, false, side.Take(2).ToList()));
    }

    [Fact]
    public void AFileThatCannotRun_SaysWhy()
    {
        string W(string name, params (string, ulong[], uint)[] t) => GgufInspector.Inspect(V960ShapeTests.WriteGguf(Path.Combine(_dir, name), "qwen35", new() { [".block_count"] = 1 }, t)).Unsupported;
        Assert.Equal("", W("ok.gguf", ("blk.0.ffn_up.weight", new ulong[] { 64, 64 }, 12u)));
        Assert.Contains("no layers", W("table.gguf", ("per_layer_token_embd.weight", new ulong[] { 64, 64 }, 8u)));
        Assert.Contains("type 142", W("bonsai.gguf", ("blk.0.ffn_up.weight", new ulong[] { 64, 64 }, 142u)));
        Assert.Contains("packed", W("les.gguf", ("blk.0.moe_exps_packed.weight", new ulong[] { 4096, 1, 1, 8 }, 24u)));
    }

    [Fact]
    public void ASharedTable_IsTheLastPartOfEveryQuant()
    {
        HfFile F(string p, double gb) => new(p, (long)(gb * 1e9), "aa");
        var (q, side) = HfHubClient.GroupQuants(new[] { F("M-IQ2_S-00001-of-00002.gguf", 13.4), F("M-Q3_K-00001-of-00002.gguf", 16.6), F("ngram/M-ngram-BF16.gguf", 41), F("ngram/M-ngram-Q8_0.gguf", 21.8),
            F("half-Q4_K-00001-of-00003.gguf", 9) }, new HfHost(80, 50, 12282, 200), true);
        Assert.Equal(new[] { "M-IQ2_S.gguf", "M-Q3_K.gguf" }, q.Select(x => x.Key));
        Assert.Equal("ngram/M-ngram-Q8_0.gguf", q[1].Files[1].Path);
        Assert.EndsWith("M-Q3_K-00002-of-00002.gguf", HfHubClient.LocalPath(_dir, "a/b", q[1].Files[1]));
        Assert.Equal(38_400_000_000, q[1].TotalBytes);
        Assert.Equal(2, side.Count);
    }

    [Fact]
    public void AmongAsManyBits_TheMixIsPicked_NotTheLargestFile()
    {
        HfForecast Q(string label, double gb, double tps) => new(label, label, (long)(gb * 1e9), 10, tps);
        var list = new[] { Q("UD-Q3_K_XL", 13.8, 88), Q("Q4_0", 17.4, 78), Q("UD-Q4_K_XL", 17.7, 78), Q("Q4_K_M", 18.6, 75), Q("Q4_1", 19.2, 73), Q("Q5_K_M", 21.7, 60) };
        Assert.Equal("UD-Q4_K_XL", HfAdvisor.Pick(list, 30_500_000_000)!.Key);
        Assert.Equal("Q4_K_M", HfAdvisor.Pick(list.Where(x => !x.Label.StartsWith("UD")).ToList(), 30_500_000_000)!.Key);
        Assert.Equal("Q4_K_S", HfAdvisor.Pick(new[] { Q("IQ3_S", 15, 90), Q("Q3_K", 16.6, 88), Q("Q4_K_S", 20.9, 80) }, 35_000_000_000)!.Key);
    }

    [Fact]
    public void ASmallFileBesideTheModels_IsNoQuant()
    {
        HfFile F(string p, double gb) => new(p, (long)(gb * 1e9), null);
        var (q, side) = HfHubClient.GroupQuants(new[] { F("Hy-flash-Q3_K_S.gguf", 68.7), F("Hy-flash-IQ2_M.gguf", 50), F("Hy-dfly-Q8_0.gguf", 0.9) }, new HfHost(80, 50, 12282, 200), true);
        Assert.Equal(2, q.Count);
        Assert.Single(side);
        // the first part of a split model holds only its header: it stays a part
        (q, side) = HfHubClient.GroupQuants(new[] { F("M-Q4_K_M-00001-of-00002.gguf", 0.01), F("M-Q4_K_M-00002-of-00002.gguf", 49), F("M-IQ1_S.gguf", 2.5) }, new HfHost(80, 50, 12282, 200), true);
        Assert.Equal(2, q.Count);
        Assert.Empty(side);
        // a repository with another program's files beside the plain ones, of the same size (MiniCPM-o 5.5), and one with lookup tables (DeepSeek V4.1)
        HfQuant Quant(string key, string label, double gb) => new(key, label, new[] { F(key, gb) }, (long)(gb * 1e9), "", "");
        var o = new[] { Quant("LCO-MiniCPM-o-5_5-Q4_K_M.gguf", "Q4_K_M", 21.167), Quant("LCO-MiniCPM-o-5_5-Q8_0.gguf", "Q8_0", 36.9), Quant("MiniCPM-o-5_5-Q4_K_M.gguf", "Q4_K_M", 21.166) };
        Assert.Equal(("lco-minicpm-o-5_5", "minicpm-o-5_5"), (HfAdvisor.StemOf(o[1]), HfAdvisor.StemOf(o[2])));
        Assert.Equal(o[0], HfAdvisor.Reference(o));
        Assert.Equal(o[2], HfAdvisor.NextReference(o, new[] { o[0] }));
        var d = new[] { Quant("engram-M-IQ4_NL.gguf", "IQ4_NL", 110), Quant("engram-M-Q8_0.gguf", "Q8_0", 209), Quant("UD-IQ2_M/M-UD-IQ2_M.gguf", "UD-IQ2_M", 200) };
        Assert.Equal(d[2], HfAdvisor.NextReference(d, new[] { d[0] }));
        Assert.Null(HfAdvisor.NextReference(d, d));
    }

    /// <summary>Inkling 2: 24 layers of 128 experts, the twelve in the middle run three times. One token reads and caches 48 layers.</summary>
    [Fact]
    public void ALoopedCore_CountsEveryPass()
    {
        GgufModelInfo Model(string name, int count) => GgufInspector.Inspect(V960ShapeTests.WriteGguf(Path.Combine(_dir, name), "inkling2_loop", new()
        {
            [".block_count"] = 24, [".embedding_length"] = 2304, [".attention.head_count"] = 24, [".attention.key_length"] = 128, [".attention.value_length"] = 128,
            [".attention.head_count_kv"] = Enumerable.Repeat(8, 24).ToArray(), [".expert_count"] = 128, [".expert_used_count"] = 8, [".expert_feed_forward_length"] = 1152,
            [".loop.start"] = 6, [".loop.end"] = 18, [".loop.count"] = count,
        }, Enumerable.Range(0, 24).SelectMany(i => new (string, ulong[], uint)[] { ($"blk.{i}.ffn_gate_up_exps.weight", new ulong[] { 2304, 2304, 128 }, 12u),
            ($"blk.{i}.ffn_down_exps.weight", new ulong[] { 1152, 2304, 128 }, 12u), ($"blk.{i}.attn_q.weight", new ulong[] { 2304, 3072 }, 8u) })));
        var (once, loop) = (Model("once.gguf", 1), Model("loop.gguf", 3));
        Assert.Equal((24, 48), (once.LayerRuns, loop.LayerRuns));
        Assert.Equal((24, 48), (once.NAttnLayers, loop.NAttnLayers));
        Assert.Equal(once.RoutedBytes, loop.RoutedBytes);
        Assert.InRange(loop.ActiveBytesPerTok / (double)once.ActiveBytesPerTok, 1.99, 2.01);
        Assert.InRange(loop.KvBytesF16(16384) / once.KvBytesF16(16384), 1.99, 2.01);
        Assert.InRange(GpuPlanner.EstimateMecDecodeMs(loop, 4000, 35.5, 16384, "f16") / GpuPlanner.EstimateMecDecodeMs(once, 4000, 35.5, 16384, "f16"), 1.9, 2.1);
    }

    [Fact]
    public void ADrafter_SaysItDoesNotRunAlone()
    {
        var info = GgufInspector.Inspect(V960ShapeTests.WriteGguf(Path.Combine(_dir, "dspark-x.gguf"), "dflash", new() { [".block_count"] = 3, [".embedding_length"] = 2304 },
            Enumerable.Range(0, 3).Select(i => ($"blk.{i}.ffn_up.weight", new ulong[] { 2304, 9216 }, 8u))));
        Assert.Contains("draft model", HfAdvisor.WhyNot(info, ""));
        Assert.Contains("draft model", HfAdvisor.WhyNot(info, "", sure: true));
    }
}
