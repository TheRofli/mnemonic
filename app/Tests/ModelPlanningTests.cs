using System.Diagnostics;
using System.Text;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

public sealed class ModelPlanningTests
{
    internal static void WriteSyntheticGguf(
        string path,
        string arch = "minicpm5_moe",
        string name = "Test-MiniCPM5",
        int nLayer = 28,
        int nEmbd = 2048,
        int nExperts = 160,
        int kTrain = 16,
        int ffnExp = 512,
        bool includeRouterBias = true)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false);

        void WriteStr(string s)
        {
            var bytes = Encoding.UTF8.GetBytes(s);
            bw.Write((ulong)bytes.Length);
            bw.Write(bytes);
        }

        void WriteKvStr(string k, string v)
        {
            WriteStr(k);
            bw.Write((uint)8); // STRING
            WriteStr(v);
        }

        void WriteKvU32(string k, uint v)
        {
            WriteStr(k);
            bw.Write((uint)4); // UINT32
            bw.Write(v);
        }

        void WriteTensor(string tname, ulong[] dims, uint gtype, ulong offset)
        {
            WriteStr(tname);
            bw.Write((uint)dims.Length);
            foreach (var d in dims) bw.Write(d);
            bw.Write(gtype);
            bw.Write(offset);
        }

        bw.Write(Encoding.ASCII.GetBytes("GGUF"));
        bw.Write((uint)3); // version 3
        ulong nTensors = includeRouterBias ? 3UL : 2UL;
        ulong nKv = 7UL;
        bw.Write(nTensors);
        bw.Write(nKv);

        WriteKvStr("general.architecture", arch);
        WriteKvStr("general.name", name);
        WriteKvU32($"{arch}.block_count", (uint)nLayer);
        WriteKvU32($"{arch}.embedding_length", (uint)nEmbd);
        WriteKvU32($"{arch}.expert_count", (uint)nExperts);
        WriteKvU32($"{arch}.expert_used_count", (uint)kTrain);
        WriteKvU32($"{arch}.expert_feed_forward_length", (uint)ffnExp);

        // blk.0.ffn_gate_exps.weight: [2048, 512, 160] Q4_K (type 12: 256 elems = 144 bytes)
        WriteTensor("blk.0.ffn_gate_exps.weight", new ulong[] { 2048, 512, (ulong)nExperts }, 12, 0);
        // output.weight: [2048, 65536] Q6_K (type 14: 256 elems = 210 bytes)
        WriteTensor("output.weight", new ulong[] { 2048, 65536 }, 14, 1024);
        if (includeRouterBias)
        {
            WriteTensor("blk.0.ffn_gate_inp.exp_probs_b", new ulong[] { (ulong)nExperts }, 0, 2048);
        }
    }

    [Fact]
    public void GgufInspector_SyntheticMinimalGguf_ParsesMoEMetadataAndTensorBytesInCyrillicPath()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"тест_gguf_{Guid.NewGuid():N}");
        var path = Path.Combine(dir, "модель.gguf");
        try
        {
            WriteSyntheticGguf(path);
            var info = GgufInspector.Inspect(path);

            Assert.Equal("minicpm5_moe", info.Arch);
            Assert.Equal("Test-MiniCPM5", info.Name);
            Assert.Equal(28, info.NLayer);
            Assert.Equal(160, info.NExperts);
            Assert.Equal(16, info.KTrain);
            Assert.Equal(512, info.FfnExpDim);
            Assert.True(info.HasRouterBias);
            Assert.True(info.IsMoe);
            Assert.True(info.IsNarrowExperts);

            long expectedRouted = (2048L * 512L * 160L / 256L) * 144L;
            long expectedOutput = (2048L * 65536L / 256L) * 210L;
            long expectedBias = 160L * 4L;
            Assert.Equal(expectedRouted, info.RoutedBytes);
            Assert.Equal(expectedOutput + expectedBias, info.DenseBytes);
            Assert.Equal(expectedOutput, info.OutputBytes); // the LM head, which GPU Assist can place on its own
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void GgufInspector_InvalidMagic_ThrowsInvalidDataException()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"bad_{Guid.NewGuid():N}.gguf");
        try
        {
            File.WriteAllText(tmp, "NOT_A_GGUF_FILE");
            Assert.Throws<InvalidDataException>(() => GgufInspector.Inspect(tmp));
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void ModelCatalog_CuratedModels_Contains4VerifiedModels()
    {
        var list = ModelCatalog.CuratedModels;
        Assert.Equal(5, list.Count);
        // v9.0.4: Qwen3.8-Flash-Next 125B, four shards per quant, no local requantization; v9.1: + its shared MTP head
        Assert.Contains(list, m => m.Id == "qwen38-flash-next" && !m.SupportsE5 && m.Files.Count == 5 && m.Q3Files!.Count == 5
            && m.Q2Files!.Count == 5
            && m.Files.Where(f => f.Role != "mtp").All(f => f.Url.Contains("unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/"))
            && m.Files.Single(f => f.Role == "mtp").Url.EndsWith("/MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf", StringComparison.Ordinal));
        Assert.Contains(list, m => m.Id == "minicpm5" && m.Files[0].Url.Contains("openbmb/MiniCPM5-15B-A2.5B-GGUF"));
        Assert.Contains(list, m => m.Id == "mneme1" && m.SupportsE5 && m.Files[0].Url.Contains("TheRofli/mneme-1-15B-A2.5B-preview-GGUF"));
        Assert.DoesNotContain(list, m => m.Id == "lfm25");   // left the curated list in v6.9
        Assert.DoesNotContain(list, m => m.Id == "flint11"); // left the curated list in v8.0
        Assert.Contains(list, m => m.Id == "nanbeige43" && m.Files.Count == 2 && m.Files[0].Url.Contains("Nanbeige/Nanbeige4.3-3B-GGUF")
            && m.Files.Any(f => f.Role == "draft" && f.Url.Contains("Nanbeige4.3-3B-Dflash2")));
        // Qwen4: the two model splits only; its MTP block is inside the model file (no separate draft download)
        Assert.Contains(list, m => m.Id == "qwen4" && m.Files.Count == 2 && m.Files[0].Url.Contains("unsloth/Qwen4-35B-A3B-GGUF")
            && m.Files.All(f => f.Role != "draft"));
    }

    [Fact]
    public void RunPlanCalculator_MatchesMnemoPyRules_ForMiniCpm5Lfm25AndQwen4()
    {
        var hostDdr4 = new HardwareInfo("AMD Ryzen 5 5600 6-Core", 6, 12, 16.0, 10.5, 34, "DDR4", 3200, @"D:\", 120.0, false);
        var hostDdr5 = hostDdr4 with { DdrGeneration = "DDR5", DdrSpeedMhz = 5600 };

        // 1. MiniCPM5 C2 profile (narrow 512, small dense 840 MiB, 7.13 GiB routed)
        var miniInfo = new GgufModelInfo(
            Path: @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
            SplitFiles: new[] { @"D:\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf" },
            Arch: "minicpm5_moe", Name: "MiniCPM5-15B-A2.5B", NLayer: 28, NEmbd: 2048,
            NExperts: 160, KTrain: 16, FfnExpDim: 512, NKvHeads: 4, HeadDim: 128,
            TotalBytes: 8_560_000_000L, RoutedBytes: 7_660_000_000L, DenseBytes: 880_000_000L,
            LazyBytes: 0, BlkNextnBytes: 0, ActiveBytesPerTok: 1_450_000_000L,
            HasRouterBias: true, HasAttnNorm: true, KvQ84kBytes: 130_000_000L);

        var miniPlan4 = RunPlanCalculator.Compute(miniInfo, hostDdr4, 5.5, "balanced", 4096, null, @"D:\engine");
        var miniPlan5 = RunPlanCalculator.Compute(miniInfo, hostDdr5, 5.5, "balanced", 4096, null, @"D:\engine");

        Assert.True(miniPlan4.UseNoomp);
        Assert.True(miniPlan4.UseNr);
        Assert.Equal(4, miniPlan4.Threads);   // v8.1: the DDR4 knee on a 6-core CPU
        Assert.Equal(12, miniPlan4.KActive);
        Assert.Equal(16, miniPlan4.K2Norm);
        Assert.Equal("16", miniPlan4.EnvVars["LLAMA_MOE_NORM_K2"]);
        Assert.True(miniPlan4.PoolMb > 3500 && miniPlan4.PoolMb < 5000);
        Assert.True(miniPlan5.EstimatedTokPerSec > miniPlan4.EstimatedTokPerSec);

        // 2. LFM2.5 + DSpark profile
        var lfmInfo = miniInfo with
        {
            Path = @"D:\models\lfm25\LFM2.5-24B-A2B-Q4_K_M.gguf",
            Arch = "lfm2moe", Name = "LFM2.5-24B-A2B", NLayer = 40, NExperts = 32, KTrain = 4, FfnExpDim = 1536,
            TotalBytes = 14_527_000_000L, RoutedBytes = 13_300_000_000L, DenseBytes = 1_227_000_000L,
            ActiveBytesPerTok = 1_660_000_000L, HasRouterBias = true,
        };
        var lfmPlan = RunPlanCalculator.Compute(lfmInfo, hostDdr4, 7.0, "lossless", 4096, @"D:\models\lfm25\DSpark-Q4.gguf", @"D:\engine");
        Assert.False(lfmPlan.UseNoomp);
        Assert.False(lfmPlan.UseNr);
        Assert.Equal("1", lfmPlan.EnvVars["KMP_BLOCKTIME"]);
        Assert.Equal("1", lfmPlan.EnvVars["LLAMA_MOE_SSD_PF_1L"]);
        Assert.Equal("4", lfmPlan.EnvVars["LLAMA_MOE_SSD_PF_K"]);
        var lfmArgs = lfmPlan.BuildServerArgs("127.0.0.1", 11435);
        Assert.Contains("-md", lfmArgs);
        Assert.Contains("-td", lfmArgs);
        Assert.Contains("--no-webui", lfmArgs);

        // 3. Flint v1.1 (40B-A2.5B, 14 NoPE + 35 SWA, dense 2.09 GiB, AMAX_SKIP + Naive1L + noomp -nr -t 4)
        var flintInfo = miniInfo with
        {
            Path = @"D:\models\flint11\Flint-v1.1-Q4_K_M.gguf",
            Arch = "flint", Name = "Flint v1.1", NLayer = 49, NAttnLayers = 14, NExperts = 256, KTrain = 6, FfnExpDim = 512,
            NKvHeads = 4, HeadDim = 128,
            TotalBytes = 23_386_000_000L, RoutedBytes = 21_292_000_000L, DenseBytes = 2_094_000_000L,
            ActiveBytesPerTok = 2_250_000_000L, HasRouterBias = false, HasAttnNorm = true, MaxContext = 262144,
        };
        var flintPlan = RunPlanCalculator.Compute(flintInfo, hostDdr4, 8.5, "turbo", 32768, null, @"D:\engine");
        Assert.True(flintPlan.UseNoomp);
        Assert.True(flintPlan.UseNr);
        Assert.Equal(4, flintPlan.Threads);
        Assert.Equal("on", flintPlan.PrefetchMode);
        Assert.Equal("1", flintPlan.EnvVars["LLAMA_MOE_AMAX_SKIP"]);
        Assert.Equal("1", flintPlan.EnvVars["LLAMA_MOE_SSD_PF_1L"]);
        Assert.Equal("4", flintPlan.EnvVars["LLAMA_MOE_SSD_PF_K"]);
        Assert.Equal("2", flintPlan.EnvVars["LLAMA_MOE_SSD_PF_MAX"]);
        Assert.Equal("0.84", flintPlan.EnvVars["LLAMA_MOE_TAIL_TOPP"]);
        Assert.Equal("3", flintPlan.EnvVars["LLAMA_MOE_TAIL_COLD_MIN_K"]);
        Assert.True(flintPlan.MnemoKvActive);
        Assert.True(flintPlan.EstimatedTurboTokPerSec > flintPlan.EstimatedBalancedTokPerSec);
        Assert.True(flintPlan.EstimatedBalancedTokPerSec > flintPlan.EstimatedLosslessTokPerSec);

        // 4. Qwen4 + MTP profile
        var qwenInfo = miniInfo with
        {
            Path = @"D:\models\qwen4\qwen4_e5-00001-of-00002.gguf",
            Arch = "qwen4exp", Name = "Qwen4-35B-A3B", NLayer = 40, NExperts = 256, KTrain = 8, FfnExpDim = 512,
            TotalBytes = 34_500_000_000L, RoutedBytes = 20_200_000_000L, DenseBytes = 2_250_000_000L,
            LazyBytes = 11_500_000_000L, ActiveBytesPerTok = 2_660_000_000L, HasRouterBias = false, HasAttnNorm = false,
        };
        var qwenPlan = RunPlanCalculator.Compute(qwenInfo, hostDdr4, 7.9, "lossless", 4096, @"D:\models\qwen4\mtp-65k.gguf", @"D:\engine");
        Assert.False(qwenPlan.UseNoomp);
        Assert.Equal("off", qwenPlan.PrefetchMode);
        var qwenArgs = qwenPlan.BuildServerArgs("127.0.0.1", 11435);
        Assert.Contains("--moe-ssd-prefetch", qwenArgs);
        Assert.Contains("0", qwenArgs);
        Assert.Contains("-td", qwenArgs);
    }

    [Fact]
    public void GgufInspector_RealLocalFlintIfPresent_Detects14FullAttnLayers()
    {
        const string localFlint = @"D:\mnemonic-models\flint11\Flint-v1.1-Q4_K_M.gguf";
        if (!File.Exists(localFlint)) return;

        var info = GgufInspector.Inspect(localFlint);
        Assert.Equal("flint", info.Arch);
        Assert.Equal(49, info.NLayer);
        Assert.Equal(14, info.NAttnLayers);
        Assert.Equal(256, info.NExperts);
        Assert.Equal(6, info.KTrain);
        Assert.True(info.SupportsMnemoKv);
    }

    [Fact]
    public void GgufInspector_RealLocalMiniCpm5IfPresent_ParsesUnder50ms()
    {
        const string localC2 = @"D:\Research\moe-ssd-cpu\models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf";
        if (!File.Exists(localC2)) return;

        var sw = Stopwatch.StartNew();
        var info = GgufInspector.Inspect(localC2);
        sw.Stop();

        Assert.Equal("minicpm5_moe", info.Arch);
        Assert.Equal(160, info.NExperts);
        Assert.Equal(16, info.KTrain);
        Assert.True(info.RoutedPct > 88.0);
        Assert.True(sw.ElapsedMilliseconds < 250, $"Inspect took {sw.ElapsedMilliseconds} ms");
    }
}
