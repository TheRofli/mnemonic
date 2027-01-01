using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Mnemonic.App.Core;
using Xunit;
using Xunit.Abstractions;

namespace Mnemonic.Tests;

/// <summary>
/// v9.6: the launch plans of the tuned models on four PCs, recorded from v9.5.5 (golden_plans.txt: key, GPU mode, forecast and a
/// hash of the arguments and the environment). A rule for unfamiliar models must not move them. To accept a wanted change, run
/// the test with MNEMONIC_GOLDEN=write; MNEMONIC_GOLDEN_DUMP=folder writes the full plans for a diff.
/// </summary>
public sealed class GoldenPlansTests
{
    private readonly ITestOutputHelper _out;
    public GoldenPlansTests(ITestOutputHelper output) => _out = output;

    private static string GoldenPath([System.Runtime.CompilerServices.CallerFilePath] string me = "") =>
        Path.Combine(Path.GetDirectoryName(me)!, "golden_plans.txt");

    private static string FakeEngineDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemo_golden_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        const string flags = "LLAMA_KV_GPU_LAYERS LLAMA_MNEMO_KV_GPU LLAMA_N_OUTPUTS_MAX ngram-mod --cache-disk-min-new"
            + " LLAMA_MEC_MIB LLAMA_MEC_RESERVE_MIB LLAMA_MEC_SPLIT GGML_VK_SHADER_CACHE LLAMA_MEC_CAP_MIB LLAMA_MEC_BORROW";
        foreach (var n in new[] { "llama-server-clang-vulkan.exe", "llama-server-noomp-vulkan.exe", "llama-server-clang.exe", "llama-server-noomp.exe" })
            File.WriteAllText(Path.Combine(dir, n), flags);
        return dir;
    }

    private static IEnumerable<(string Name, GgufModelInfo Info, string? Draft)> Models()
    {
        foreach (var spec in ModelCatalog.CuratedModels)
            foreach (string quant in new[] { "q4", "q3", "q2" })
            {
                var (info, draft) = ModelCatalog.BuildPreviewGgufInfo(spec, assumeE5: true, quant: quant);
                yield return ($"{spec.Id}-{quant}", info, draft);
            }
        yield return ("nemochonk-q4", V935Tests.NemoChonk() with { Path = "nemochonk.gguf" }, null);   // no folder: the same on every system
    }

    private static readonly (string Name, HardwareInfo Host, GpuInfo? Gpu)[] Rigs =
    {
        ("80g-4070s", new("AMD Ryzen 7 5800XT 8-Core", 8, 16, 80.0, 62.0, 22, "DDR4", 3200, @"D:\", 400.0, false), new(0, "NVIDIA GeForce RTX 4070 SUPER", 12282, 11100, false)),
        ("32g-4060", new("AMD Ryzen 5 7600 6-Core", 6, 12, 32.0, 25.0, 22, "DDR5", 6000, @"C:\", 300.0, false), new(0, "NVIDIA GeForce RTX 4060", 8188, 7300, false)),
        ("16g-1660", new("Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz", 6, 12, 16.0, 11.0, 31, "DDR4", 2666, @"C:\", 200.0, false), new(0, "NVIDIA GeForce GTX 1660 SUPER", 6144, 5400, false)),
        ("64g-cpu", new("Intel(R) Core(TM) i7-12700K", 12, 20, 64.0, 52.0, 19, "DDR5", 4800, @"C:\", 200.0, false), null),
    };

    public static List<(string Key, string Line, string Full)> Build()
    {
        string eng = FakeEngineDir();
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string Clean(string s)
        {
            s = s.Replace(eng, "ENG");
            if (local.Length > 0) s = s.Replace(local, "LOCAL");
            return s.Replace('\\', '/');
        }
        var rows = new List<(string, string, string)>();
        foreach (var (name, info, draft) in Models())
            foreach (var (rig, host, gpu) in Rigs)
                foreach (int ctx in new[] { 8192, 32768, 131072 })
                    foreach (var (style, overload, preset, mode) in new[] { ("safe", false, 1, "balanced"), ("max", false, 3, "lossless"), ("over", true, 3, "lossless"), ("fast", true, 3, "balanced") })
                    {
                        if (gpu == null && style is "max" or "fast") continue;
                        var p = RunPlanCalculator.Compute(info, host, 0.0, mode, ctx, draft, eng, mnemoKvEnabled: true, mnemoKvRamFrac: 0.20,
                            isInstalled: true, gpu: gpu, gpuEnabled: gpu != null, gpuPreset: preset, overload: overload);
                        string args = Clean(string.Join(" ", p.BuildServerArgs("127.0.0.1", 1)));
                        string env = Clean(string.Join(";", p.EnvVars.OrderBy(e => e.Key, StringComparer.Ordinal).Select(e => e.Key + "=" + e.Value)));
                        string key = $"{name}|{rig}|{ctx}|{style}";
                        string hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(args + "\n" + env))).Substring(0, 10);
                        rows.Add((key, string.Create(CultureInfo.InvariantCulture, $"{key}|{p.GpuMode}|{p.EstimatedTokPerSec:F1}|{hash}"),
                            string.Create(CultureInfo.InvariantCulture, $"{key}|{p.GpuMode}|{p.EstimatedTokPerSec:F1}|{args}|{env}")));
                    }
        try { Directory.Delete(eng, true); } catch { }
        return rows;
    }

    [Fact]
    public void GoldenPlans_Unchanged()
    {
        var rows = Build();
        if (Environment.GetEnvironmentVariable("MNEMONIC_GOLDEN_DUMP") is { Length: > 0 } dump)
            File.WriteAllLines(Path.Combine(dump, "plans.txt"), rows.Select(r => r.Full));
        if (Environment.GetEnvironmentVariable("MNEMONIC_GOLDEN") == "write")
        {
            File.WriteAllText(GoldenPath(), string.Join("\n", rows.Select(r => r.Line)) + "\n");
            return;
        }
        var golden = File.ReadAllLines(GoldenPath()).Where(l => l.Length > 0).ToDictionary(l => string.Join('|', l.Split('|').Take(4)));
        var moved = rows.Where(r => !golden.TryGetValue(r.Key, out var g) || g != r.Line).ToList();
        foreach (var m in moved.Take(40)) _out.WriteLine($"{m.Line}\n   was {(golden.TryGetValue(m.Key, out var g) ? g : "absent")}");
        Assert.Empty(moved);
        Assert.Equal(golden.Count, rows.Count);
    }
}
