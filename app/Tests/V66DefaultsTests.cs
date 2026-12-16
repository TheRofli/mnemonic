using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v6.6 measured defaults (MiniCPM5-15B-A2.5B, Ryzen 7 5800XT, DDR4-3200)
/// </summary>
public sealed class V66DefaultsTests
{
    private static readonly HardwareInfo Ryzen5600 =
        new("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 10.5, 34, "DDR4", 3200, @"D:\", 120.0, false);

    private static GgufModelInfo MiniCpm5() => new(
        Path: @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
        SplitFiles: new[] { @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" },
        Arch: "minicpm5_moe", Name: "MiniCPM5-15B-A2.5B", NLayer: 28, NEmbd: 2048,
        NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 2, HeadDim: 128,
        TotalBytes: 8_560_000_000L, RoutedBytes: 7_660_000_000L, DenseBytes: 880_000_000L,
        LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_450_000_000L,
        HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 64_000_000L,
        NAttnLayers: 28, MaxContext: 524288);

    private static string ArgAfter(IReadOnlyList<string> args, string flag)
    {
        int i = args.ToList().IndexOf(flag);
        Assert.True(i >= 0 && i + 1 < args.Count, $"missing {flag}");
        return args[i + 1];
    }

    [Fact]
    public void PrefillUsesAllMaskedLogicalCpusAndPathSpecificUbatch()
    {
        var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 5.5, "turbo", 32768, null, @"D:\engine");
        var args = plan.BuildServerArgs("127.0.0.1", 11435);
        Assert.True(int.Parse(ArgAfter(args, "-tb")) >= Ryzen5600.PhysicalCores);
        // v8.1: one batch thread per physical core when there is no mask (speculative verification batches run on -tb and
        // lost 30% on SMT siblings: Qwen4 GENERATE 22.8 at -tb 16 vs 32.3 at -tb 8)
        nint mask = HardwareProbe.ComputeBackgroundAffinityMask(Ryzen5600.PhysicalCores, Ryzen5600.LogicalCores, plan.Threads);
        int avail = mask == 0 ? Ryzen5600.PhysicalCores : System.Numerics.BitOperations.PopCount(unchecked((ulong)mask));
        Assert.Equal(Math.Max(plan.Threads, avail), int.Parse(ArgAfter(args, "-tb")));
        Assert.True(int.Parse(ArgAfter(args, "-t")) <= int.Parse(ArgAfter(args, "-tb")));
        Assert.Equal(plan.MnemoKvActive ? "512" : "2048", ArgAfter(args, "-ub"));
        Assert.Equal("2048", ArgAfter(args, "-b"));
    }

    [Fact]
    public void LosslessUsesK8V8_OtherModesKeepK8V4()
    {
        var lossless = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 8.0, "lossless", 32768, null, @"D:\engine", mnemoKvEnabled: true);
        if (lossless.MnemoKvActive)
            Assert.Equal("q8_0", lossless.EnvVars["LLAMA_MNEMO_KV_QUANT"]);
        var turbo = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 5.5, "turbo", 32768, null, @"D:\engine", mnemoKvEnabled: true);
        if (turbo.MnemoKvActive)
            Assert.Equal("k8v4", turbo.EnvVars["LLAMA_MNEMO_KV_QUANT"]);
    }

    [Fact]
    public void NonMnemoFallbackNeverUsesLlamaQuantizedKv()
    {
        var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 8.0, "lossless", 32768, null, @"D:\engine", mnemoKvEnabled: false);
        var args = plan.BuildServerArgs("127.0.0.1", 11435);
        Assert.DoesNotContain("-ctk", args);
        Assert.DoesNotContain("-ctv", args);
    }

    [Fact]
    public void PromptCacheDiskOnlyWhenEngineSupportsIt()
    {
        var oldPlan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 5.5, "turbo", 32768, null, @"Z:
o-such-engine");
        Assert.DoesNotContain("--cache-disk", oldPlan.BuildServerArgs("127.0.0.1", 11435));

        string dir = Path.Combine(Path.GetTempPath(), $"mnemo_s26_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var name in new[] { "llama-server-noomp.exe", "llama-server-clang.exe" })
                File.WriteAllBytes(Path.Combine(dir, name),
                    System.Text.Encoding.ASCII.GetBytes("MZ....--cache-disk-min-new....--cache-disk"));
            var plan = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 5.5, "turbo", 32768, null, dir);
            var args = plan.BuildServerArgs("127.0.0.1", 11435);
            Assert.Contains("--cache-disk", args);
            string cacheDir = ArgAfter(args, "--cache-disk");
            Assert.Contains("_prompt_cache", cacheDir);
            Assert.Contains("mkv_k8v4", cacheDir);                       // keyed by KV format
            Assert.InRange(int.Parse(ArgAfter(args, "--cache-ram")), 512, 4096);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void NgramSpeculationOnlyFullRamWithoutDraftAndSupportedEngine()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"mnemo_s26n_{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var name in new[] { "llama-server-noomp.exe", "llama-server-clang.exe" })
                File.WriteAllBytes(Path.Combine(dir, name), System.Text.Encoding.ASCII.GetBytes("MZ..ngram-mod..--cache-disk-min-new"));
            var full = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 8192, null, dir);
            var fullArgs = full.BuildServerArgs("127.0.0.1", 11435);
            if (full.PoolMb == 0 && string.IsNullOrWhiteSpace(full.DraftPath))
                Assert.Equal("ngram-mod", ArgAfter(fullArgs, "--spec-type"));
            var ssd = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 4.5, "turbo", 8192, null, dir);
            if (ssd.PoolMb > 0 && string.IsNullOrWhiteSpace(ssd.DraftPath))
                Assert.Equal("ngram-mod", ArgAfter(ssd.BuildServerArgs("127.0.0.1", 11435), "--spec-type"));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void IdleBoostDecisionAndMasks()
    {
        Assert.False(IdleBoost.ShouldBoost(0));
        Assert.False(IdleBoost.ShouldBoost(IdleBoost.IdleThresholdMs - 1));
        Assert.True(IdleBoost.ShouldBoost(IdleBoost.IdleThresholdMs));
        Assert.Equal((nint)0xFFFF, IdleBoost.FullMask(16));
        Assert.Equal((nint)0xFFF, IdleBoost.FullMask(12));
        Assert.Equal((nint)0, HardwareProbe.ComputeBackgroundAffinityMask(8, 16, 4));   // v8.1: no mask below 12 cores
        nint narrow = HardwareProbe.ComputeBackgroundAffinityMask(16, 32, 6);
        Assert.NotEqual((nint)0, narrow);
        Assert.Equal(narrow, narrow & IdleBoost.FullMask(32));    // boost only widens, never moves the engine
    }

    [Fact]
    public void PromptCacheDirSeparatesModesAndIsStable()
    {
        var lossless = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 8192, null, @"D:\engine", mnemoKvEnabled: true);
        var again    = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "lossless", 8192, null, @"D:\engine", mnemoKvEnabled: true);
        var turbo    = RunPlanCalculator.Compute(MiniCpm5(), Ryzen5600, 12.0, "turbo", 8192, null, @"D:\engine", mnemoKvEnabled: true);
        Assert.Equal(lossless.PromptCacheDir, again.PromptCacheDir);       // same settings -> same cache across restarts
        Assert.NotEqual(lossless.PromptCacheDir, turbo.PromptCacheDir);    // turbo KV never restored into lossless
    }

    [Fact]
    public void IdleBoostIsOnByDefaultAndPersists()
    {
        Assert.True(new AppSettings().IdleBoost);
        string dir = Path.Combine(Path.GetTempPath(), "mnemonic_idleboost_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "settings.json");
            new AppSettings { IdleBoost = false }.Save(path);
            Assert.False(AppSettings.Load(path).IdleBoost);
            using var engine = new EngineManager();
            Assert.True(engine.IdleBoostEnabled);
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }
}
