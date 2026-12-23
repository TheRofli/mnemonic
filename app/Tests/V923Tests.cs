using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.2.3: in OVERLOAD's MAX (layer hybrid, expert cache) Exact runs the most precise KV cache that fits and Fast the fastest
/// at the chosen context. Before, the most expert layers won and the KV type followed: mneme-1 Q4 at 32K went from 123.7 to
/// 115.4 tok/s forecast when the VRAM slider moved from 8.8 to 9.0 GB (the same layers; the forecast charged the cache by bytes).
/// </summary>
public sealed class V923Tests
{
    private readonly ITestOutputHelper _out;
    public V923Tests(ITestOutputHelper output) => _out = output;

    private static readonly HardwareInfo Host80G =
        new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false);

    private static readonly GpuInfo Rtx4070S = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12288, 11000, false);

    private static string FakeEngineDir(bool mec)
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v923_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new" + (mec ? " LLAMA_MEC_MIB" : "");
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static GgufModelInfo Model(string id, string quant) =>
        ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec(id)!, assumeE5: true, quant: quant).Item1;

    private static EngineRunPlan Plan(GgufModelInfo info, string eng, string mode, int ctx, int capMib) =>
        RunPlanCalculator.Compute(info, Host80G, 0.0, mode, ctx, null, eng, isInstalled: true, gpu: Rtx4070S, gpuEnabled: true,
            gpuPreset: 3, gpuCapMib: capMib, overload: true);

    private static string Row(EngineRunPlan p) =>
        $"{p.Mode,-8} {p.GpuMode,-6} kv {p.Gpu!.KvType,-9} ub {p.Gpu.Ubatch,4} layers {p.Gpu.GpuExpertLayers,2}/{p.Gpu.MoeLayers} " +
        $"cache {p.Gpu.CacheMib,5} vram {p.Gpu.EstVramMib,5} tps {p.EstimatedTokPerSec,6} (Exact {p.EstimatedLosslessTokPerSec}, Fast {p.EstimatedBalancedTokPerSec})";

    [Theory]
    [InlineData("mneme1", "q4", 32768, true)]
    [InlineData("mneme1", "q4", 32768, false)]
    [InlineData("mneme1", "q3", 65536, true)]
    [InlineData("mneme1", "q4", 131072, true)]
    [InlineData("qwen4", "q4", 16384, true)]
    public void More_Vram_Never_Slows_The_Chosen_Mode_Down(string id, string quant, int ctx, bool mec)
    {
        string eng = FakeEngineDir(mec);
        var info = Model(id, quant);
        EngineRunPlan? lastExact = null, lastFast = null;
        for (int cap = 7168; cap <= 11264; cap += 128)
        {
            var exact = Plan(info, eng, "lossless", ctx, cap);
            var fast = Plan(info, eng, "balanced", ctx, cap);
            if (exact.GpuMode is not ("hybrid" or "mec")) { lastExact = lastFast = null; continue; }
            _out.WriteLine($"{cap,5} Exact {Row(exact)}");
            _out.WriteLine($"{cap,5} Fast  {Row(fast)}");
            // Exact never trades the KV cache for speed: q8_0 (f16 next to the expert cache up to 32K), never q8_0/q4_0
            Assert.True(GpuPlanner.KvPrecisionRank(exact.Gpu!.KvType) <= GpuPlanner.KvPrecisionRank("q8_0"), $"Exact took {exact.Gpu.KvType} at {cap} MiB");
            // more VRAM adds layers or banks: generation never slows down, except where the expert cache takes a larger batch
            // (a 2.2x faster prompt for some banks, by design since v9.0); Fast may lose GpuPlanner.FastKvTieFrac at most
            if (lastExact != null && exact.Gpu.Ubatch <= lastExact.Gpu!.Ubatch)
                Assert.True(exact.EstimatedTokPerSec >= lastExact.EstimatedTokPerSec - 0.05, $"Exact slowed down at {cap} MiB");
            if (lastFast != null && fast.Gpu!.Ubatch <= lastFast.Gpu!.Ubatch)
                Assert.True(fast.EstimatedTokPerSec >= lastFast.EstimatedTokPerSec * GpuPlanner.FastKvTieFrac - 0.05, $"Fast slowed down at {cap} MiB");
            // Fast is never slower than Exact
            Assert.True(fast.EstimatedTokPerSec >= exact.EstimatedTokPerSec - 0.05);
            lastExact = exact;
            lastFast = fast;
        }
    }

    [Fact]
    public void Kv_Type_Alone_Does_Not_Change_The_Decode_Forecast()
    {
        // measured: mneme-1 Q4, all 27 layers, 30K of 32K filled, q8_0 131.0 tok/s and q8_0/q4_0 131.1
        var info = Model("mneme1", "q4");
        foreach (int ctx in new[] { 8192, 32768, 131072 })
        {
            var rank = RunPlanCalculator.MaxDecodeRanker(info, Host80G, Rtx4070S, ctx, null);
            GpuPresetInfo H(string kv, int layers) => new(3, "max", "hybrid", 1024, 9000, layers, true, "", KvType: kv);
            GpuPresetInfo M(string kv, int cache) => new(3, "max", "mec", 1024, 9000, 0, true, "", KvType: kv, CacheMib: cache);
            _out.WriteLine($"{ctx}: hybrid 27 {rank(H("q8_0", 27)):F1}, 26 {rank(H("q8_0", 26)):F1}; mec 1500 {rank(M("f16", 1500)):F1}, 3000 {rank(M("q8_0", 3000)):F1}");
            Assert.Equal(rank(H("q8_0", 27)), rank(H("q8_0/q4_0", 27)), 6);
            Assert.Equal(rank(M("f16", 4000)), rank(M("q8_0/q4_0", 4000)), 6);
            // a smaller cache pays by what it frees: one more expert layer in VRAM, or more banks
            Assert.True(rank(H("q8_0/q4_0", 27)) > rank(H("q8_0", 26)) * 1.05);
            Assert.True(rank(M("q8_0", 3000)) > rank(M("f16", 1500)));
        }
    }

    [Fact]
    public void Mneme1_Q4_Under_A_Limit_Takes_The_Expert_Cache_Instead_Of_The_Layer_Hybrid()
    {
        // RTX 4070 SUPER, 16K, 4 short prompts, engine 1.0.5: under 8 GB 169 tok/s with the cache, 114 with whole layers;
        // without a limit every expert layer is in VRAM (196 tok/s) and there is nothing to cache
        var info = Model("mneme1", "q4");
        foreach (int cap in new[] { 6144, 8192 })
        {
            var p = Plan(info, FakeEngineDir(mec: true), "lossless", 16384, cap);
            _out.WriteLine($"{cap} {Row(p)}");
            Assert.Equal("mec", p.GpuMode);
            Assert.True(p.EstimatedTokPerSec > Plan(info, FakeEngineDir(mec: false), "lossless", 16384, cap).EstimatedTokPerSec);
        }
        var full = Plan(info, FakeEngineDir(mec: true), "lossless", 16384, 0);
        Assert.Equal("hybrid", full.GpuMode);
        Assert.Equal(full.Gpu!.MoeLayers, full.Gpu.GpuExpertLayers);
    }

    [Fact]
    public void Mneme1_Q4_32K_Fast_Offered_Only_Where_A_Smaller_Kv_Frees_A_Layer()
    {
        // the user's case: at 8.75 GB Exact (q8_0) held 26 of 27 layers, Fast (q8_0/q4_0) all 27: 114.3 vs 130.0 tok/s measured.
        // An engine without the expert cache: since v9.5 the cache takes every limit below the whole model (next test)
        string eng = FakeEngineDir(mec: false);
        var info = Model("mneme1", "q4");
        int offered = 0, locked = 0;
        for (int cap = 7168; cap <= 11264; cap += 64)
        {
            var exact = Plan(info, eng, "lossless", 32768, cap);
            var fast = Plan(info, eng, "balanced", 32768, cap);
            if (exact.GpuMode != "hybrid" || fast.GpuMode != "hybrid") continue;
            Assert.Equal("q8_0", exact.Gpu!.KvType);
            Assert.Equal("lossless", exact.Mode);
            if (exact.BalancedSupported)
            {
                offered++;
                _out.WriteLine($"{cap} Exact {Row(exact)}");
                _out.WriteLine($"{cap} Fast  {Row(fast)}");
                Assert.Equal("q8_0/q4_0", exact.BalancedKvType);
                Assert.Equal("balanced", fast.Mode);
                Assert.Equal("q8_0/q4_0", fast.Gpu!.KvType);
                Assert.True(fast.Gpu.GpuExpertLayers > exact.Gpu.GpuExpertLayers);
                Assert.Equal(exact.EstimatedBalancedTokPerSec, fast.EstimatedTokPerSec);
                Assert.Equal(fast.EstimatedLosslessTokPerSec, exact.EstimatedTokPerSec);
                Assert.False(fast.TurboSupported);
                Assert.DoesNotContain(fast.EnvVars.Keys, k => k.StartsWith("LLAMA_MOE_TAIL", StringComparison.Ordinal));
                var fa = fast.BuildServerArgs("127.0.0.1", 11435).ToList();
                Assert.Equal("q8_0", fa[fa.IndexOf("-ctk") + 1]);
                Assert.Equal("q4_0", fa[fa.IndexOf("-ctv") + 1]);
            }
            else
            {
                locked++;
                // the same layers either way: Fast is Exact, as before v9.2.3
                Assert.Equal("lossless", fast.Mode);
                Assert.False(fast.BalancedSupported);
                Assert.Equal("q8_0", fast.Gpu!.KvType);
                Assert.Equal("", fast.BalancedKvType);
            }
        }
        _out.WriteLine($"offered {offered}, locked {locked}");
        Assert.True(offered > 0);
        Assert.True(locked > 0);
        // every expert layer fits with q8_0: Fast stays locked
        var full = Plan(info, eng, "balanced", 32768, 11264);
        Assert.Equal(full.Gpu!.MoeLayers, full.Gpu.GpuExpertLayers);
        Assert.Equal("lossless", full.Mode);
    }

    [Fact]
    public void Short_Contexts_Keep_Fast_Locked_Where_A_Smaller_Kv_Buys_Little()
    {
        string eng = FakeEngineDir(mec: true);
        var p = Plan(Model("mneme1", "q4"), eng, "balanced", 8192, 11264);
        _out.WriteLine(Row(p));
        Assert.Equal("hybrid", p.GpuMode);
        Assert.Equal("lossless", p.Mode);
        Assert.False(p.BalancedSupported);
        Assert.Equal("q8_0", p.Gpu!.KvType);
        Assert.Equal("", p.BalancedKvType);
    }

    [Fact]
    public void PickPrecise_And_PickFastest()
    {
        GpuPresetInfo C(string kv, int layers, int ub) => new(3, "max", "hybrid", ub, 9000, layers, true, "", KvType: kv);
        var cands = new[] { C("q8_0", 26, 2048), C("q8_0", 26, 1024), C("q8_0/q4_0", 27, 2048), C("q8_0", 27, 512) };
        var precise = GpuPlanner.PickPrecise(cands)!;
        Assert.Equal(("q8_0", 27, 512), (precise.KvType, precise.ExpertLayers, precise.Ubatch));
        // the fastest wins unless a more precise one is within 3%
        var tps = new Dictionary<GpuPresetInfo, double> { [cands[0]] = 103, [cands[1]] = 103, [cands[2]] = 124, [cands[3]] = 115 };
        Assert.Equal("q8_0/q4_0", GpuPlanner.PickFastest(cands, c => tps[c])!.KvType);
        tps[cands[3]] = 121;
        Assert.Equal(cands[3], GpuPlanner.PickFastest(cands, c => tps[c]));
        Assert.Null(GpuPlanner.PickFastest(Array.Empty<GpuPresetInfo>(), _ => 1));
    }

    [Fact]
    public void Ui_Labels_Fast_By_Its_Kv_Cache()
    {
        string root = Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..");
        string js = File.ReadAllText(Path.Combine(root, "wwwroot", "app.js"));
        string bridge = File.ReadAllText(Path.Combine(root, "Tray", "BridgeController.cs"));
        Assert.Contains("plan.balancedKvType", js);
        Assert.Contains("\"q8_0/q4_0\": \"8/4-bit\"", js);
        Assert.Contains("balancedKvType = p.BalancedKvType", bridge);
    }
}
