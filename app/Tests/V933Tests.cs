using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v9.3.3: what a weak laptop's Bench export showed (i5-10300H, 16 GB DDR4-2933, GTX 1650 Ti): a RAM bandwidth reading of
/// 330.6 GB/s on 46.9 GB/s memory, the power plan in mojibake, a subst drive listed as a second SSD, and Bench runs that
/// repeated one answer so the n-gram drafts copied it.
/// </summary>
public sealed class V933Tests
{
    private static readonly MemoryModuleInfo[] TwoDdr4_2933 =
    {
        new("ChannelA-DIMM0", "BANK 0", 8, 2933, 2933, "KF3200C20S4/8G"),
        new("ChannelB-DIMM0", "BANK 2", 8, 2933, 2933, "LV32D4S2S8HD-8"),
    };

    private static RigCalibration LaptopRig(params RamBandwidthPoint[] bw) => new(
        "2026-12-19T10:10:40Z", "v9.3.2", "Microsoft Windows 10.0.19045", "Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz", 4, 8,
        15.87, 3.57, TwoDdr4_2933, 2, "ac", 97, "Balanced", bw, 17.4, 17.1, Array.Empty<SsdReadPoint>(),
        Array.Empty<StorageDriveInfo>(), Array.Empty<string>());

    [Fact]
    public void Peak_IsChannelsTimesEightBytesTimesMts()
    {
        Assert.Equal(46.9, RigCalibrator.TheoreticalPeakGbs(TwoDdr4_2933, 2));
        Assert.Equal(0, RigCalibrator.TheoreticalPeakGbs(Array.Empty<MemoryModuleInfo>(), 2));
    }

    [Fact]
    public void MeasuredRam_SkipsReadingsAboveWhatTheMemoryCanDeliver()
    {
        // the laptop's export: 4.1 / 19.1 / 14.5 / 330.6 GB/s with 1 / 2 / 4 / 8 threads, then EcoQoS 21.7 / 18.2
        var rig = LaptopRig(new(1, false, 4.1), new(2, false, 19.1), new(4, false, 14.5), new(8, false, 330.6),
            new(4, true, 21.7), new(2, true, 18.2));
        Assert.Equal(19.1, RigStore.MeasuredRamGbs(rig));

        var host = new HardwareInfo("Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz", 4, 8, 15.87, 3.57, 77, "DDR4", 2933, @"D:\", 49.3, false);
        double est = RunPlanCalculator.HostBandwidthGbs(host, null);
        double withRig = RunPlanCalculator.HostBandwidthGbs(host, rig);
        // before: the broken reading set the forecasts' bandwidth to the 1.3x cap above the DDR guess
        Assert.True(withRig < est, $"{withRig} vs guess {est}");
    }

    [Fact]
    public void Drives_OnOneVolume_AreListedOnce_KeepingTheModelsDrive()
    {
        var c = new StorageDriveInfo(@"C:\", "", "NVMe", 139.7, 9.2, false, false);
        var d = new StorageDriveInfo(@"D:\", "", "NVMe", 336.6, 49.3, true, false);
        var z = new StorageDriveInfo(@"Z:\", "", "SSD", 336.6, 49.3, false, false);
        var merged = HardwareProbe.MergeSameVolume(new[] { (c, 1u), (d, 7u), (z, 7u) });
        Assert.Equal(new[] { @"C:\", @"D:\" }, merged.Select(x => x.Root));

        var zModels = z with { IsPrimaryModels = true };
        var dPlain = d with { IsPrimaryModels = false };
        Assert.Equal(new[] { @"C:\", @"Z:\" }, HardwareProbe.MergeSameVolume(new[] { (c, 1u), (dPlain, 7u), (zModels, 7u) }).Select(x => x.Root));

        // an unknown serial is never merged
        Assert.Equal(3, HardwareProbe.MergeSameVolume(new[] { (c, 0u), (d, 0u), (z, 0u) }).Count);
    }

    [Fact]
    public void Bench_AsksEachRunSomethingElse_OfTheSameKind()
    {
        var p = BridgeController.BenchPrompts;
        Assert.True(p.Length >= 4);
        Assert.Equal(p.Length, p.Distinct().Count());
        int[] words = p.Select(s => s.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length).ToArray();
        Assert.True(words.Max() <= words.Min() * 1.3, string.Join(",", words));
    }

    [Fact]
    public void FailedLaunch_ShowsTheEnginesCause_NotItsLastLine()
    {
        // NemoChonk-Nano-95B in the app: the last line said only that loading failed
        Assert.True(EngineManager.IsCauseLine("0.14.072.492 E ggml_vulkan: device lost on Vulkan0"));
        Assert.True(EngineManager.IsCauseLine("0.16.984.135 E llama_model_load: error loading model: vk::Queue::submit: ErrorDeviceLost"));
        Assert.False(EngineManager.IsCauseLine("0.16.985.336 E srv  server_run_i: exiting due to model loading error"));
        Assert.False(EngineManager.IsCauseLine("0.16.984.143 E llama_model_load_from_file_impl: failed to load model"));
        Assert.False(EngineManager.IsCauseLine("0.07.051.555 I load_tensors:      Vulkan0 model buffer size =  4379.49 MiB"));
    }

    [Fact]
    public void RamBandwidth_NeverReadsAboveWhatTheMemoryCanDeliver()
    {
        if (Environment.GetEnvironmentVariable("MNEMO_RAMBW") != "1") return;
        var buf = new ulong[(512L << 20) / 8];
        for (int i = 0; i < buf.Length; i += 512) buf[i] = (ulong)i * 2654435761UL;
        foreach (int t in new[] { 1, 4, 8, 16 })
        {
            double gbs = RigCalibrator.ReadBandwidth(buf, t, eco: false);
            Console.WriteLine($"ram bw {t} threads: {gbs:F1} GB/s");
            Assert.InRange(gbs, 1.0, 51.2 * RigCalibrator.PeakTolerance); // dual-channel DDR4-3200 on the reference PC
        }
    }

    [Fact]
    public void PowerPlan_ComesInReadableText()
    {
        string plan = RigCalibrator.ProbePowerPlan();
        // the mojibake of an OEM code page read as ANSI is full of soft hyphens, no-break spaces and box quotes
        Assert.DoesNotContain('\u00AD', plan);
        Assert.DoesNotContain('\u2018', plan);
    }
}
