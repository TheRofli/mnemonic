using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v9.8.1: a model's lookup table is read into RAM after the start.</summary>
public sealed class V981Tests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mnemo_v981_" + Guid.NewGuid().ToString("N"));
    public V981Tests() => Directory.CreateDirectory(_dir);
    public void Dispose() { try { Directory.Delete(_dir, true); } catch { } }

    [Theory]
    [InlineData(40.0, 10.7, 10.7)]  // fits beside what stays free
    [InlineData(10.0, 10.7, 6.0)]   // a part of it
    [InlineData(4.1, 10.7, 0.0)]    // a PC that is full
    [InlineData(40.0, 0.1, 0.0)]    // a small table
    public void The_Table_Is_Read_Only_Into_Memory_That_Is_Free(double availGib, double tableGib, double readGib) =>
        Assert.Equal(readGib, TableWarmup.BytesToRead((long)(tableGib * 1073741824.0), availGib) / 1073741824.0, 3);

    [Fact]
    public async Task Reads_The_Tables_Bytes_And_Nothing_Without_One()
    {
        // 300 MiB of table: 128 x 4 915 200 rows at 4 bits (64 bytes a row, Q4_0: 72 bytes)
        string f = V960ShapeTests.WriteGguf(Path.Combine(_dir, "t.gguf"), "qwen4exp", new() { [".block_count"] = 1, [".embedding_length"] = 2048 },
            new[] { ("blk.0.ffn_up.weight", new ulong[] { 2048, 64 }, 0u), ("per_layer_token_embd.weight", new ulong[] { 128, 4_915_200 }, 2u) });
        var info = GgufInspector.Inspect(f);
        Assert.Equal(4_915_200L * 72, info.LazyBytes);
        var range = GgufInspector.ReadTensorRanges(new[] { f }).Single(r => r.Name.StartsWith("per_layer"));
        using (var w = new FileStream(f, FileMode.Open, FileAccess.Write)) w.SetLength(range.Offset + range.Bytes);
        Assert.Equal(range.Bytes, (await TableWarmup.RunAsync(info, default, availGib: 64.0)).Bytes);
        Assert.Equal(0, (await TableWarmup.RunAsync(info, default, availGib: 3.0)).Bytes);
        Assert.Equal(0, (await TableWarmup.RunAsync(info with { LazyBytes = 0 }, default, availGib: 64.0)).Bytes);
        Assert.Equal(0, (await TableWarmup.RunAsync(info, new CancellationToken(true), availGib: 64.0)).Bytes);
        Assert.Equal(0, (await TableWarmup.RunAsync(info with { SplitFiles = new[] { f + ".gone" } }, default, availGib: 64.0)).Bytes);
    }

    [Theory]
    [InlineData(11u, false)]    // Q3_K, like Muse Glimmer 30B at IQ3_XXS: the blocks on the CPU wait for the cores, a drafter costs more than it brings
    [InlineData(12u, true)]     // Q4_K: they wait for the RAM and check several drafted tokens at the cost of one
    public void A_Drafter_Takes_Room_On_The_Card_Only_Where_It_Pays(uint type, bool pays)
    {
        string f = V960ShapeTests.WriteGguf(Path.Combine(_dir, "Muse-Test-30B-IQ3_XXS.gguf"), "muse-glimmer", new()
        {
            [".block_count"] = 52, [".embedding_length"] = 6656, [".attention.head_count"] = 52, [".attention.head_count_kv"] = 2, [".attention.key_length"] = 128,
        }, Enumerable.Range(0, 52).Select(i => ($"blk.{i}.ffn_up.weight", new ulong[] { 6656, 62_000 }, type))
            .Append(("token_embd.weight", new ulong[] { 6656, 200_000 }, 11u)).Append(("output.weight", new ulong[] { 6656, 200_000 }, 11u)));
        string eng = Path.Combine(_dir, "eng");
        Directory.CreateDirectory(eng);
        foreach (string n in new[] { "llama-server-clang-vulkan.exe", "llama-server-clang.exe" }) File.WriteAllText(Path.Combine(eng, n), "ngram-mod GGML_VK_SHADER_CACHE");
        var info = GgufInspector.Inspect(f);
        EngineRunPlan Plan(int freeMib, string? draft) => RunPlanCalculator.Compute(info, new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false),
            0.0, "lossless", 16384, draft, eng, isInstalled: true, gpu: new(0, "NVIDIA GeForce RTX 4070 SUPER", 12282, freeMib, false), gpuEnabled: true, gpuPreset: 3, overload: true);
        string drafter = Path.Combine(_dir, "dflash-Muse-Test-30B-Q4_K.gguf");
        int kept = 0, left = 0;
        for (int free = 11_600; free >= 5_000; free -= 200)
        {
            var with = Plan(free, drafter);
            var alone = Plan(free, null);
            Assert.True(with.EstimatedTokPerSec >= alone.EstimatedTokPerSec - 0.05, $"{free} MiB free: {with.EstimatedTokPerSec} with the drafter beside the file, {alone.EstimatedTokPerSec} without");
            if (with.Gpu!.PartialDense) { if (with.DraftPath != null) kept++; else left++; }
        }
        Assert.True(left > 0 && kept > 0 == pays, $"kept {kept}, left {left}");
    }

    [Fact]
    public void A_Model_That_Compiles_At_Every_Start_Gets_A_Shader_Folder_Of_Its_Own()
    {
        string root = Path.Combine(_dir, "driver"), shared = Path.Combine(_dir, "GLCache"), own = Path.Combine(root, "GLCache");
        Directory.CreateDirectory(Path.Combine(shared, "driver1"));
        File.WriteAllBytes(Path.Combine(shared, "driver1", "a.bin"), new byte[800]);
        Dictionary<string, string?> Env(string model, long max = 2000)
        {
            var e = new Dictionary<string, string?>();
            DriverShaderCache.Apply(e, model, root, max);
            return e;
        }
        // a quick start, or a shared cache with room left: nothing changes
        Assert.False(DriverShaderCache.NoteWarmUp("m.gguf", 1.5, root, shared, 800));
        Assert.False(DriverShaderCache.NoteWarmUp("m.gguf", 22, root, shared, 1000));
        Assert.Empty(Env("m.gguf"));
        Assert.False(Directory.Exists(root));
        // compiled, and nothing was stored: from the next start on it has its own
        Assert.True(DriverShaderCache.NoteWarmUp("m.gguf", 22, root, shared, 800));
        Assert.False(DriverShaderCache.NoteWarmUp("M.gguf", 47, root, shared, 800));     // its first start there compiles once more
        Assert.Equal((root, "2000"), (Env("m.gguf")[DriverShaderCache.PathVar], Env("m.gguf")[DriverShaderCache.SizeVar]));
        Assert.Empty(Env("other.gguf"));                                                // its shaders are in the shared cache
        // full itself: from the beginning
        Directory.CreateDirectory(own);
        File.WriteAllBytes(Path.Combine(own, "b.bin"), new byte[1900]);
        Assert.Equal(root, Env("m.gguf")[DriverShaderCache.PathVar]);
        Assert.False(Directory.Exists(own));
        // the user's own choice
        var set = new Dictionary<string, string?> { [DriverShaderCache.PathVar] = "E:\\gl" };
        DriverShaderCache.Apply(set, "m.gguf", root);
        Assert.Equal("E:\\gl", set[DriverShaderCache.PathVar]);
    }

    [Theory]
    [InlineData("nemotron_h_moe", 0.70)]    // v9.8.2: Nemotron 3.5 Lightning and Bolt, both with 32% of their experts in the cache
    [InlineData("granitehybrid", 0.70)]
    [InlineData("lfm2moe", 0.76)]
    [InlineData("qwen35moe", 0.84)]
    public void Recurrent_Hybrids_Find_Fewer_Of_Their_Experts_In_The_Cache(string arch, double hits) =>
        Assert.Equal(hits, GpuPlanner.MecHitRate(V935Tests.NemoChonk() with { Arch = arch }, 0.3185), 2);
}
