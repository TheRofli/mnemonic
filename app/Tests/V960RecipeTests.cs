using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>v9.6: what this PC measured is kept per model, hardware, engine, mode and context, and the tuner only keeps a plan that wins twice.</summary>
public sealed class V960RecipeTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "mnemo_v960r_" + Guid.NewGuid().ToString("N"));
    public V960RecipeTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, true); } catch { } }

    private static readonly HardwareInfo Pc = new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 50.0, 22, "DDR4", 3200, @"D:\", 400.0, false);
    private static readonly GpuInfo Card = new(0, "NVIDIA GeForce RTX 4070 SUPER", 12282, 11100, false);

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_v960r_eng_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), "xx mnemonic-engine 1.0.6 (llama.cpp 752103e95) LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT LLAMA_MEC_BORROW");
        return dir;
    }

    /// <summary>A model of 41 blocks, 256 experts of which 8 run, whose last block drafts.</summary>
    private GgufModelInfo Moe(bool mtpTensors = true, string type = "") => GgufInspector.Inspect(V960ShapeTests.WriteGguf(Path.Combine(_dir, $"m{mtpTensors}{type}.gguf"), "glm4moe", new()
    {
        [".block_count"] = 41, [".embedding_length"] = 2048, [".attention.head_count"] = 16, [".attention.head_count_kv"] = 2, [".attention.key_length"] = 256,
        [".expert_count"] = 256, [".expert_used_count"] = 8, [".expert_feed_forward_length"] = 512, [".nextn_predict_layers"] = 1,
    }, Enumerable.Range(0, 41).SelectMany(i => new[] { "gate", "up", "down" }.Select(t => ($"blk.{i}.ffn_{t}_exps.weight", new ulong[] { 2048, 512, 256 }, 11u)))
        .Append(("output.weight", new ulong[] { 2048, 248320 }, type == "b" ? 13u : 14u))
        .Concat(mtpTensors ? new[] { ("blk.40.nextn.eh_proj.weight", new ulong[] { 4096, 2048 }, 12u) } : Array.Empty<(string, ulong[], uint)>())));

    private static EngineRunPlan Plan(GgufModelInfo info, PlanOverrides? tune = null, GpuInfo? gpu = null) => RunPlanCalculator.Compute(info, Pc, 0.0, "lossless",
        16384, null, FakeEngineDir(), isInstalled: true, gpu: gpu ?? Card, gpuEnabled: true, gpuPreset: 3, overload: true, tune: tune);

    [Fact]
    public void APlainPlan_IsLlamaCppsOwn_WithNoneOfOurCaches()
    {
        var m = Moe();
        var ours = Plan(m);
        var plain = Plan(m, new(Fit: true));
        Assert.False(ours.Plain);
        Assert.True(plain.Plain);
        Assert.Equal("fit", plain.GpuMode);
        var a = plain.BuildServerArgs("127.0.0.1", 1).ToList();
        Assert.Equal("auto", a[a.IndexOf("-ngl") + 1]);
        Assert.Equal("512", a[a.IndexOf("-ub") + 1]);
        foreach (string x in new[] { "-ot", "--moe-ssd-mb", "--spec-type", "-nkvo", "-md", "-ctk" }) Assert.DoesNotContain(x, a);
        Assert.DoesNotContain(plain.EnvVars.Keys, k => k.StartsWith("LLAMA_MEC") || k.StartsWith("LLAMA_MNEMO") || k.StartsWith("LLAMA_MOE_SSD"));
        Assert.Contains("vulkan", plain.BinaryServerPath);
        Assert.Equal(8, plain.Threads);
        // Safe keeps its VRAM budget, which -fit does not know: the CPU alone
        var safe = RunPlanCalculator.Compute(m, Pc, 0.0, "lossless", 16384, null, FakeEngineDir(), isInstalled: true, gpu: Card, gpuEnabled: true, gpuPreset: 3, overload: false, tune: new(Fit: true));
        Assert.Equal("off", safe.GpuMode);
        Assert.Equal("0", safe.GpuLayersArg);
        Assert.DoesNotContain("vulkan", safe.BinaryServerPath);
    }

    [Fact]
    public void Store_KeepsWhatTheTunerFound_AndReadsItBack()
    {
        string path = Path.Combine(_dir, "sub", "recipes.json");
        var s = new RecipeStore(path);
        var a = Moe(); var b = Moe(type: "b");
        string ka = RecipeStore.KeyOf(a, Pc, Card, "mnemonic-engine 1.0.6", true, 16384);
        Assert.NotEqual(a.Fingerprint, b.Fingerprint);          // another quant of one tensor
        Assert.NotEqual(ka, RecipeStore.KeyOf(b, Pc, Card, "mnemonic-engine 1.0.6", true, 16384));
        Assert.NotEqual(ka, RecipeStore.KeyOf(a, Pc, Card, "mnemonic-engine 1.0.7", true, 16384));
        Assert.NotEqual(ka, RecipeStore.KeyOf(a, Pc, Card with { Name = "NVIDIA GeForce RTX 5070" }, "mnemonic-engine 1.0.6", true, 16384));
        Assert.NotEqual(ka, RecipeStore.KeyOf(a, Pc, Card, "mnemonic-engine 1.0.6", false, 16384));
        Assert.Equal(ka, RecipeStore.KeyOf(a with { Path = "elsewhere", Name = "x" }, Pc with { AvailRamGib = 10 }, Card with { FreeMib = 5000 }, "mnemonic-engine 1.0.6", true, 16384));

        var tuned = new Recipe(ka, "m", new(Draft: "mtp", DraftN: 2), new("base", 50, 2000, 6.1), new("mtp", 60, 2000, 5.3), null, "2027-01-02 02:00", true);
        s.Put(tuned);
        s.Put(new Recipe(ka, "m", null, null, new("benchmark", 61, 2100, 5.2), null, "2027-01-02 03:00"));   // a benchmark refreshes the numbers only
        var back = new RecipeStore(path).Find(ka)!;
        Assert.Equal(new PlanOverrides(Draft: "mtp", DraftN: 2), back.Overrides);
        Assert.Equal(61, back.Best!.GenTps);
        Assert.True(back.Tuned);
        Assert.True(s.Remove(ka));
        Assert.Null(new RecipeStore(path).Find(ka));
        File.WriteAllText(path, "{ not json");
        Assert.Null(new RecipeStore(path).Find(ka));
    }

    [Fact]
    public void EngineVersion_ComesFromTheBinary()
    {
        string dir = FakeEngineDir();
        Assert.Equal("mnemonic-engine 1.0.6", EngineCapabilities.VersionOf(Path.Combine(dir, "llama-server-clang.exe")));
        Assert.Equal("", EngineCapabilities.VersionOf(Path.Combine(dir, "none.exe")));
    }

    [Fact]
    public void OwnDraft_IsOfferedOnlyWithItsWeightsInTheFile()
    {
        Assert.True(RunPlanCalculator.MtpAvailable(Moe()));
        Assert.False(RunPlanCalculator.MtpAvailable(Moe(mtpTensors: false)));
        Assert.False(RunPlanCalculator.MtpAvailable(Moe() with { Arch = "brand-new" }));
        var p = Plan(Moe(), new(Draft: "mtp", DraftN: 3));
        var a = p.BuildServerArgs("127.0.0.1", 1).ToList();
        Assert.Equal("draft-mtp", a[a.IndexOf("--spec-type") + 1]);
        Assert.Equal("3", a[a.IndexOf("--spec-draft-n-max") + 1]);
        Assert.DoesNotContain("draft-mtp", Plan(Moe(mtpTensors: false), new(Draft: "mtp", DraftN: 3)).BuildServerArgs("127.0.0.1", 1));
        Assert.DoesNotContain("draft-mtp", Plan(Moe(), new(Draft: "ngram")).BuildServerArgs("127.0.0.1", 1));
        Assert.Equal(6, Plan(Moe(), new(Threads: 6)).Threads);
    }

    private (AutoTuner Tuner, List<string> Started) Tuner(Func<EngineRunPlan, int, TuneProbe> speed, double loadSec = 15, GpuInfo? gpu = null)
    {
        double now = 0;
        var started = new List<string>();
        var info = Moe();
        var t = new AutoTuner((p, ct) =>
        {
            ct.ThrowIfCancellationRequested();
            string id = $"{(p.SelfMtp ? "mtp" + p.DraftNMax : "ngram")}-t{p.Threads}";
            started.Add(id);
            now += loadSec + 10;
            return Task.FromResult(speed(p, started.Count(x => x == id)));
        }, o => Plan(info, o, gpu), s => _out.WriteLine(s), () => TimeSpan.FromSeconds(now));
        return (t, started);
    }

    private static TuneProbe Replies(params double[] gen) => new(gen.Select(g => new BenchRun(2000, g, 1000, 2000, 128, 0, 0, 2)).ToList(), 15);

    [Fact]
    public async Task Tuner_KeepsThePlanThatWinsTwice()
    {
        var (t, started) = Tuner((p, _) => p.SelfMtp ? Replies(70, 74) : Replies(60, 60));
        var r = await t.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None);
        _out.WriteLine(r.Summary);
        var chosen = Plan(Moe(), r.Recipe!.Overrides);
        Assert.Equal(!Plan(Moe()).SelfMtp, r.Recipe.Overrides != null);
        Assert.True(chosen.SelfMtp);
        Assert.True(r.Recipe.Tuned);
        Assert.Equal(started[0], started[^1]);      // the planner's own plan is measured first and last
    }

    [Fact]
    public async Task Tuner_StartsNoPlanTwiceUnderAnotherName()
    {
        // v9.8.2: Ornith 122B's draft block found no room: "own draft, 2 tokens" and "1 token" were the planner's plan again, a minute each
        int starts = 0;
        var info = Moe();
        var one = Plan(info, new(Draft: "ngram"));
        var t = new AutoTuner((p, _) => { starts++; return Task.FromResult(Replies(60, 60)); }, o => o is { Fit: true } ? Plan(info, o) : one, s => _out.WriteLine(s), () => TimeSpan.Zero);
        var r = await t.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None);
        Assert.Equal(r.Recipe!.Tried!.Count, starts);
        Assert.True(starts <= 2, $"{starts} starts");    // the plan itself, and llama.cpp's own split
    }

    [Fact]
    public async Task Tuner_KeepsThePlanner_WhenTheWinDoesNotRepeat_OrComesOnOneTextOnly()
    {
        bool Own(EngineRunPlan p) => p.SelfMtp == Plan(Moe()).SelfMtp && p.DraftNMax == Plan(Moe()).DraftNMax;
        var (luck, _) = Tuner((p, n) => Own(p) ? Replies(60, 60) : n == 1 ? Replies(80, 80) : Replies(55, 55));
        Assert.Null((await luck.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None)).Recipe!.Overrides);
        var (oneText, _) = Tuner((p, _) => Own(p) ? Replies(60, 60) : Replies(90, 59));
        Assert.Null((await oneText.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None)).Recipe!.Overrides);
        // a plan that left the card's memory, and one that crashed
        var (spill, _) = Tuner((p, _) => Own(p) ? Replies(60, 60) : Replies(90, 90) with { SpilledMib = 2000 });
        Assert.Null((await spill.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None)).Recipe!.Overrides);
        // shared memory that every plan of the model has is no reason to turn one down
        var (same, _) = Tuner((p, _) => (Own(p) ? Replies(60, 60) : Replies(90, 90)) with { SpilledMib = 2000 });
        Assert.NotNull((await same.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None)).Recipe!.Overrides);
        var (crash, _) = Tuner((p, _) => Own(p) ? Replies(60, 60) : throw new InvalidOperationException("exited with code -1073741819"));
        Assert.Null((await crash.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None)).Recipe!.Overrides);
    }

    [Fact]
    public async Task Tuner_KeepsLlamaCppsSplit_WhenOursDoesNotStart_OrIsSlower()
    {
        var (broken, started) = Tuner((p, _) => p.Plain ? Replies(50, 50) : throw new InvalidOperationException("exited with code -1073741819"));
        var r = (await broken.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None)).Recipe!;
        Assert.Equal(new PlanOverrides(Fit: true), r.Overrides);
        Assert.Equal(50, r.Best!.GenTps);
        Assert.Equal(2, started.Count);
        var (slower, _) = Tuner((p, _) => p.Plain ? Replies(70, 70) : Replies(60, 60));
        Assert.Equal(new PlanOverrides(Fit: true), (await slower.RunAsync("k", TimeSpan.FromMinutes(6), null, CancellationToken.None)).Recipe!.Overrides);
    }

    [Fact]
    public async Task Tuner_StaysInItsTime_AndStopsWhenAsked()
    {
        var (slow, started) = Tuner((p, _) => Replies(60, 60), loadSec: 110);
        var r = await slow.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None);
        Assert.Equal(2, started.Count);             // two starts of 120 s are all that fits four minutes
        Assert.Null(r.Recipe!.Overrides);
        using var cts = new CancellationTokenSource();
        var (stop, _) = Tuner((p, n) => { cts.Cancel(); return Replies(60, 60); });
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => stop.RunAsync("k", AutoTuner.DefaultBudget, null, cts.Token));
        var (dead, _) = Tuner((p, _) => throw new InvalidOperationException("no"));
        Assert.Null((await dead.RunAsync("k", AutoTuner.DefaultBudget, null, CancellationToken.None)).Recipe);
    }

    [Theory]
    [InlineData("Hf Packed 6226", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB")]
    [InlineData("Gemma-4-12B-It", "gemma-4-12b-it-UD-Q4_K_XL.gguf", "Gemma-4-12B-It")]
    [InlineData("", "model-Q4_K_M-00001-of-00002.gguf", "model-Q4_K_M")]
    [InlineData("Test-MiniCPM5", "model.gguf", "Test-MiniCPM5")]
    [InlineData("Qwen4 35B A3B", "qwen4_e6_q3k-00001-of-00002.gguf", "Qwen4 35B A3B")]
    public void AName_IsTheFilesOwn_WhenTheOneInsideSaysNothing(string inside, string file, string shown) => Assert.Equal(shown, GgufInspector.NameOf(inside, file));

    [Fact]
    public void ADrafterBesideTheModel_IsTriedWithOtherLengths_AndWithoutIt()
    {
        var p = Plan(Moe()) with { DraftPath = "dflash-x.gguf", DraftSpecType = "draft-dflash2", DraftNMax = 15, SelfMtp = false };
        Assert.Equal(new[] { new PlanOverrides(Draft: "file", DraftN: 7), new(Draft: "file", DraftN: 3), new(Draft: "ngram") }, AutoTuner.CandidatesFor(p).Take(3).Select(c => c.Overrides));
        Assert.Equal(new PlanOverrides(Draft: "ngram"), AutoTuner.CandidatesFor(p with { DraftPMin = 0.5 })[0].Overrides);
        Assert.Equal(new[] { 2, 4, 0 }, AutoTuner.CandidatesFor(p with { DraftSpecType = "draft-mtp", DraftNMax = 3 }).Take(3).Select(c => c.Overrides.DraftN));
    }
}
