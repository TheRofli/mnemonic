using System.Diagnostics;
using System.Globalization;
using System.Management;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Text;

namespace Mnemonic.App.Core;

public sealed record MemoryModuleInfo(string Locator, string Bank, double CapacityGib, int SpeedMhz, int ConfiguredMhz, string Part);
public sealed record RamBandwidthPoint(int Threads, bool EcoQoS, double GBps);
public sealed record SsdReadPoint(string Drive, string File, int BlockKib, int QueueDepth, double MBps, double AvgMs, double P99Ms, long Reads);

/// <summary>What a machine can actually deliver, measured in ~30-60 s: memory modules and channels, read bandwidth by thread
/// count (with and without Windows EcoQoS), unbuffered random reads of a model file per drive at QD 1/4/8 (one handle per
/// thread, as the engine does), power source and plan. Exported as JSON so a rig can be calibrated remotely.</summary>
public sealed record RigCalibration(
    string TimestampUtc,
    string AppVersion,
    string Os,
    string CpuName,
    int PhysicalCores,
    int LogicalCores,
    double TotalRamGib,
    double AvailRamGib,
    IReadOnlyList<MemoryModuleInfo> Modules,
    int ChannelsGuess,
    string PowerSource,
    int BatteryPct,
    string PowerPlan,
    IReadOnlyList<RamBandwidthPoint> RamBandwidth,
    double ComputeGflops1T,
    double ComputeGflops1TEco,
    IReadOnlyList<SsdReadPoint> Ssd,
    IReadOnlyList<StorageDriveInfo> Drives,
    IReadOnlyList<string> Notes,
    double BackgroundCpuPct = -1,
    double PeakRamGbs = 0);

public static class RigCalibrator
{
    /// <summary>v9.3.3: a bandwidth reading above this share of the memory's peak (channels x 8 bytes x MT/s) is a broken one.</summary>
    public const double PeakTolerance = 1.2;

    /// <summary>Most the memory can deliver: channels x 8 bytes x the slowest module's MT/s, in GB/s; 0 when unknown.</summary>
    public static double TheoreticalPeakGbs(IReadOnlyList<MemoryModuleInfo>? modules, int channels)
    {
        if (modules == null || modules.Count == 0 || channels <= 0) return 0;
        int mts = modules.Select(m => m.ConfiguredMhz > 0 ? m.ConfiguredMhz : m.SpeedMhz).Where(v => v > 0).DefaultIfEmpty(0).Min();
        return mts > 0 ? Math.Round(channels * 8.0 * mts / 1000.0, 1) : 0;
    }

    public static RigCalibration Run(HardwareInfo host, IEnumerable<string> sampleFiles, Action<string>? progress, CancellationToken ct)
    {
        var notes = new List<string>();
        progress?.Invoke("Memory modules...");
        var modules = ProbeModules();
        int channels = GuessChannels(modules);
        var (src, pct) = ProbePower();
        string plan = ProbePowerPlan();
        // v9.3.3: what else runs while we measure (a laptop measured 4-19 GB/s with 75% of its CPU taken by other programs)
        progress?.Invoke("Background load...");
        double busy = EngineManager.CpuBusyPct(1000);
        if (busy > 25.0)
            notes.Add($"Other programs kept the CPU {busy:F0}% busy while measuring, so bandwidth and compute may read low: close them and run Analyze system again");

        var bw = new List<RamBandwidthPoint>();
        var counts = new SortedSet<int> { 1, 2, Math.Max(1, host.PhysicalCores / 2), host.PhysicalCores, host.LogicalCores };
        if (host.PhysicalCores > 4) counts.Add(4);
        long bytes = Math.Clamp((long)(host.AvailRamGib * 0.08 * 1024 * 1024 * 1024), 256L << 20, 1024L << 20);
        var buf = new ulong[bytes / 8];
        for (int i = 0; i < buf.Length; i += 512) buf[i] = (ulong)i * 2654435761UL;
        foreach (int t in counts)
        {
            ct.ThrowIfCancellationRequested();
            progress?.Invoke($"RAM read bandwidth, {t} thread(s)...");
            bw.Add(new RamBandwidthPoint(t, false, Math.Round(ReadBandwidth(buf, t, eco: false), 1)));
        }
        progress?.Invoke("RAM read bandwidth with EcoQoS...");
        bw.Add(new RamBandwidthPoint(host.PhysicalCores, true, Math.Round(ReadBandwidth(buf, host.PhysicalCores, eco: true), 1)));
        bw.Add(new RamBandwidthPoint(2, true, Math.Round(ReadBandwidth(buf, 2, eco: true), 1)));
        buf = null!;
        GC.Collect();
        double peak = TheoreticalPeakGbs(modules, channels);
        int broken = peak > 0 ? bw.Count(p => p.GBps > peak * PeakTolerance) : 0;
        if (broken > 0)
            notes.Add($"{broken} bandwidth reading(s) above what this memory can deliver ({peak:F1} GB/s) are ignored");

        progress?.Invoke("Single-core compute...");
        double gf = Math.Round(Gflops(eco: false), 1);
        double gfEco = Math.Round(Gflops(eco: true), 1);
        if (gfEco < gf * 0.8) notes.Add($"EcoQoS cuts single-core compute to {gfEco / gf:P0} on this machine");

        var ssd = new List<SsdReadPoint>();
        var seenRoots = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string f in sampleFiles.Where(File.Exists).OrderByDescending(f => new FileInfo(f).Length))
        {
            string root = Path.GetPathRoot(Path.GetFullPath(f)) ?? f;
            if (!seenRoots.Add(root)) continue;
            foreach (int blockKib in new[] { 512, 2048 })
                foreach (int qd in new[] { 1, 4, 8 })
                {
                    ct.ThrowIfCancellationRequested();
                    progress?.Invoke($"SSD {root} unbuffered random {blockKib} KiB x QD{qd}...");
                    try { ssd.Add(RandomRead(root, f, blockKib, qd, TimeSpan.FromSeconds(2.5))); }
                    catch (Exception ex) { notes.Add($"SSD test on {root} failed: {ex.GetType().Name}: {ex.Message}"); }
                }
        }
        if (channels == 1) notes.Add("One memory module or one populated channel: decode is limited to about half the bandwidth of dual channel");
        if (src == "battery") notes.Add("Running on battery: Windows lowers CPU clocks; plug in for full speed");

        return new RigCalibration(
            DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture), AppSettings.AppVersion, RuntimeInformation.OSDescription,
            host.CpuName, host.PhysicalCores, host.LogicalCores, host.TotalRamGib, host.AvailRamGib,
            modules, channels, src, pct, plan, bw, gf, gfEco, ssd, host.Drives ?? Array.Empty<StorageDriveInfo>(), notes,
            busy, peak);
    }

    public static IReadOnlyList<MemoryModuleInfo> ProbeModules()
    {
        var list = new List<MemoryModuleInfo>();
        try
        {
            using var s = new ManagementObjectSearcher("SELECT DeviceLocator, BankLabel, Capacity, Speed, ConfiguredClockSpeed, PartNumber FROM Win32_PhysicalMemory");
            foreach (ManagementObject o in s.Get())
            {
                double cap = o["Capacity"] != null ? Convert.ToDouble(o["Capacity"], CultureInfo.InvariantCulture) / (1024.0 * 1024 * 1024) : 0;
                list.Add(new MemoryModuleInfo(
                    (o["DeviceLocator"] as string ?? "").Trim(), (o["BankLabel"] as string ?? "").Trim(), Math.Round(cap, 1),
                    o["Speed"] != null ? Convert.ToInt32(o["Speed"], CultureInfo.InvariantCulture) : 0,
                    o["ConfiguredClockSpeed"] != null ? Convert.ToInt32(o["ConfiguredClockSpeed"], CultureInfo.InvariantCulture) : 0,
                    (o["PartNumber"] as string ?? "").Trim()));
            }
        }
        catch { }
        return list;
    }

    /// <summary>Distinct channel letters in the locators ("ChannelA-DIMM0", "DIMM A1", "BANK 0"/"BANK 2"), else the module count.</summary>
    public static int GuessChannels(IReadOnlyList<MemoryModuleInfo> modules)
    {
        if (modules.Count == 0) return 0;
        var chans = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var m in modules)
        {
            var mm = System.Text.RegularExpressions.Regex.Match(m.Locator + " " + m.Bank, @"(?:Channel|CH|DIMM)\s*[-_]?\s*([A-H])\b",
                System.Text.RegularExpressions.RegexOptions.IgnoreCase);
            if (mm.Success) chans.Add(mm.Groups[1].Value);
        }
        return chans.Count > 0 ? Math.Min(chans.Count, modules.Count) : Math.Min(2, modules.Count);
    }

    private static (string, int) ProbePower()
    {
        try
        {
            var ps = System.Windows.Forms.SystemInformation.PowerStatus;
            string src = ps.PowerLineStatus == System.Windows.Forms.PowerLineStatus.Online ? "ac"
                : ps.PowerLineStatus == System.Windows.Forms.PowerLineStatus.Offline ? "battery" : "unknown";
            int pct = ps.BatteryChargeStatus.HasFlag(System.Windows.Forms.BatteryChargeStatus.NoSystemBattery) ? -1 : (int)Math.Round(ps.BatteryLifePercent * 100);
            return (src, pct);
        }
        catch { return ("unknown", -1); }
    }

    [DllImport("powrprof.dll")] private static extern uint PowerGetActiveScheme(IntPtr root, out IntPtr scheme);
    [DllImport("powrprof.dll")] private static extern uint PowerReadFriendlyName(IntPtr root, IntPtr scheme, IntPtr subGroup, IntPtr setting, byte[]? buffer, ref uint size);
    [DllImport("kernel32.dll")] private static extern IntPtr LocalFree(IntPtr mem);
    [DllImport("kernel32.dll")] private static extern uint GetOEMCP();

    /// <summary>
    /// The active power plan's name as Windows shows it. v9.3.3: read through the power API, in Unicode. powercfg prints in
    /// the console's OEM code page, which was read as ANSI, so a Russian Windows reported its balanced plan in mojibake;
    /// powercfg stays the fallback, read in that code page.
    /// </summary>
    public static string ProbePowerPlan()
    {
        try
        {
            if (PowerGetActiveScheme(IntPtr.Zero, out IntPtr scheme) == 0 && scheme != IntPtr.Zero)
            {
                try
                {
                    uint size = 0;
                    PowerReadFriendlyName(IntPtr.Zero, scheme, IntPtr.Zero, IntPtr.Zero, null, ref size);
                    if (size > 0 && size < 4096)
                    {
                        var name = new byte[size];
                        if (PowerReadFriendlyName(IntPtr.Zero, scheme, IntPtr.Zero, IntPtr.Zero, name, ref size) == 0)
                        {
                            string s = Encoding.Unicode.GetString(name, 0, (int)Math.Min(size, (uint)name.Length)).TrimEnd('\0').Trim();
                            if (s.Length > 0) return s;
                        }
                    }
                }
                finally { LocalFree(scheme); }
            }
        }
        catch { }
        try
        {
            Encoding oem = Encoding.Default;
            try
            {
                Encoding.RegisterProvider(CodePagesEncodingProvider.Instance);
                oem = Encoding.GetEncoding((int)GetOEMCP());
            }
            catch { }
            var psi = new ProcessStartInfo("powercfg", "/getactivescheme")
            {
                RedirectStandardOutput = true, UseShellExecute = false, CreateNoWindow = true, StandardOutputEncoding = oem,
            };
            using var p = Process.Start(psi)!;
            string o = p.StandardOutput.ReadToEnd();
            p.WaitForExit(5000);
            var m = System.Text.RegularExpressions.Regex.Match(o, @"\(([^)]+)\)");
            return m.Success ? m.Groups[1].Value : o.Trim();
        }
        catch { return ""; }
    }

    // ---- EcoQoS on the measuring threads (the same hint the engine process gets) ----
    [StructLayout(LayoutKind.Sequential)]
    private struct THREAD_POWER_THROTTLING_STATE { public uint Version, ControlMask, StateMask; }
    [DllImport("kernel32.dll")] private static extern IntPtr GetCurrentThread();
    [DllImport("kernel32.dll")] private static extern bool SetThreadInformation(IntPtr h, int cls, ref THREAD_POWER_THROTTLING_STATE info, uint size);
    private static void SetEco(bool on)
    {
        var st = new THREAD_POWER_THROTTLING_STATE { Version = 1, ControlMask = 1, StateMask = on ? 1u : 0u };
        try { SetThreadInformation(GetCurrentThread(), 3 /* ThreadPowerThrottling */, ref st, (uint)Marshal.SizeOf<THREAD_POWER_THROTTLING_STATE>()); } catch { }
    }

    /// <summary>
    /// GB/s of a streaming read (AVX2 xor-reduce) of the buffer split across threads, median of 3 x ~0.4 s. v9.3.3: the time
    /// is taken by the reading threads themselves, from the first one's start to the last one's end. It was the calling
    /// thread's stopwatch, which started late when the readers (above normal priority) took every logical CPU of a busy
    /// laptop: 330.6 GB/s reported on dual-channel DDR4-2933 (46.9 GB/s at most), and the best of 3 kept that reading.
    /// </summary>
    public static double ReadBandwidth(ulong[] buf, int threads, bool eco)
    {
        var results = new List<double>();
        for (int rep = 0; rep < 3; rep++)
        {
            long total = 0;
            var barrier = new Barrier(threads + 1);
            var starts = new long[threads];
            var ends = new long[threads];
            var ths = new Thread[threads];
            long chunk = buf.Length / threads / 4 * 4;
            ulong sink = 0;
            for (int t = 0; t < threads; t++)
            {
                int ti = t;
                ths[t] = new Thread(() =>
                {
                    SetEco(eco);
                    var span = MemoryMarshal.Cast<ulong, Vector256<ulong>>(buf.AsSpan((int)(ti * chunk), (int)chunk));
                    barrier.SignalAndWait();
                    long done = 0;
                    var acc = Vector256<ulong>.Zero;
                    long t0 = Stopwatch.GetTimestamp();
                    long stopAt = t0 + Stopwatch.Frequency * 2 / 5;
                    long now;
                    do
                    {
                        for (int i = 0; i + 3 < span.Length; i += 4)
                            acc ^= span[i] ^ span[i + 1] ^ span[i + 2] ^ span[i + 3];
                        done += (long)span.Length * 32;
                        now = Stopwatch.GetTimestamp();
                    } while (now < stopAt);
                    starts[ti] = t0;
                    ends[ti] = now;
                    Interlocked.Add(ref total, done);
                    Interlocked.Exchange(ref sink, acc.GetElement(0));
                    barrier.SignalAndWait();
                }) { IsBackground = true, Priority = ThreadPriority.AboveNormal };
                ths[t].Start();
            }
            barrier.SignalAndWait();
            barrier.SignalAndWait();
            foreach (var th in ths) th.Join();
            double secs = (ends.Max() - starts.Min()) / (double)Stopwatch.Frequency;
            if (secs > 0) results.Add(total / secs / 1e9);
        }
        if (results.Count == 0) return 0;
        results.Sort();
        return results[results.Count / 2];
    }

    /// <summary>Single-thread FMA throughput (8 independent AVX2 chains), GFLOP/s, ~0.3 s.</summary>
    public static double Gflops(bool eco)
    {
        double r = 0;
        var th = new Thread(() =>
        {
            SetEco(eco);
            var a = new Vector256<float>[8];
            for (int i = 0; i < 8; i++) a[i] = Vector256.Create(1.0f + i * 1e-3f);
            var m = Vector256.Create(0.999999f); var c = Vector256.Create(1e-7f);
            long iters = 0;
            var sw = Stopwatch.StartNew();
            while (sw.ElapsedMilliseconds < 300)
            {
                for (int k = 0; k < 4096; k++)
                    for (int i = 0; i < 8; i++) a[i] = a[i] * m + c;
                iters += 4096;
            }
            sw.Stop();
            r = iters * 8 * 8 * 2 / sw.Elapsed.TotalSeconds / 1e9;
            GC.KeepAlive(a);
        }) { IsBackground = true, Priority = ThreadPriority.AboveNormal };
        th.Start(); th.Join();
        return r;
    }

    /// <summary>Unbuffered (FILE_FLAG_NO_BUFFERING) random reads of whole aligned blocks, one handle per thread.</summary>
    public static SsdReadPoint RandomRead(string root, string file, int blockKib, int qd, TimeSpan duration)
    {
        const FileOptions NoBuffering = (FileOptions)0x20000000;
        long len = new FileInfo(file).Length;
        int block = blockKib * 1024;
        long slots = Math.Max(1, (len - block) / block);
        var lat = new List<double>[qd];
        long reads = 0;
        var ths = new Thread[qd];
        var start = new ManualResetEventSlim(false);
        for (int t = 0; t < qd; t++)
        {
            int ti = t;
            lat[ti] = new List<double>(4096);
            ths[t] = new Thread(() =>
            {
                using var h = File.OpenHandle(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, NoBuffering);
                var raw = GC.AllocateUninitializedArray<byte>(block + 4096, pinned: true);
                long addr = Marshal.UnsafeAddrOfPinnedArrayElement(raw, 0).ToInt64();
                int off = (int)((4096 - addr % 4096) % 4096);
                var rnd = new Random(1234 + ti);
                start.Wait();
                var sw = Stopwatch.StartNew();
                while (sw.Elapsed < duration)
                {
                    long pos = rnd.NextInt64(slots) * block;
                    long t0 = Stopwatch.GetTimestamp();
                    RandomAccess.Read(h, raw.AsSpan(off, block), pos);
                    lat[ti].Add((Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency);
                    Interlocked.Increment(ref reads);
                }
            }) { IsBackground = true };
            ths[t].Start();
        }
        var wall = Stopwatch.StartNew();
        start.Set();
        foreach (var th in ths) th.Join();
        wall.Stop();
        var all = lat.SelectMany(l => l).OrderBy(x => x).ToArray();
        double avg = all.Length > 0 ? all.Average() : 0;
        double p99 = all.Length > 0 ? all[Math.Min(all.Length - 1, (int)(all.Length * 0.99))] : 0;
        return new SsdReadPoint(root, Path.GetFileName(file), blockKib, qd,
            Math.Round(reads * (double)block / wall.Elapsed.TotalSeconds / 1e6, 0), Math.Round(avg, 2), Math.Round(p99, 2), reads);
    }
}
