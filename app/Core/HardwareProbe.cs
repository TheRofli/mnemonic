using System.Management;
using System.Runtime.InteropServices;
using Microsoft.Win32;

namespace Mnemonic.App.Core;

public sealed record StorageDriveInfo(
    string Root,
    string Label,
    string MediaType,
    double TotalGib,
    double FreeGib,
    bool IsPrimaryModels,
    bool IsSecondaryModels
);

public sealed record HardwareInfo(
    string CpuName,
    int PhysicalCores,
    int LogicalCores,
    double TotalRamGib,
    double AvailRamGib,
    int MemLoadPct,
    string DdrGeneration,
    int DdrSpeedMhz,
    string ModelsDriveRoot,
    double ModelsDriveFreeGib,
    bool IsSystemDriveLowSpace,
    IReadOnlyList<StorageDriveInfo>? Drives = null
);

public static class HardwareProbe
{
    public static string MapSmbiosMemoryType(int smbiosCode) => smbiosCode switch
    {
        24 => "DDR3",
        26 => "DDR4",
        27 => "LPDDR",
        28 => "LPDDR2",
        29 => "LPDDR3",
        30 => "LPDDR4",
        34 => "DDR5",
        35 => "LPDDR5",
        _ => "DDR",
    };

    public static double ComputeRecommendedRamGib(double totalGib, double availGib, double minGib, double maxGib)
    {
        // v8.1: a model that fits whole in RAM with room to spare runs from RAM. On a 16 GB laptop mneme-1 Q3 needs 7.5 GiB:
        // the old 55%-of-total rule gave it 6.8 GiB and streamed the other 12% of its experts from a busy SSD on every token.
        if (FitsWholeInRam(totalGib, availGib, maxGib)) return Math.Round(maxGib, 2);
        // Safe default leaves ~2.2 GiB headroom for Windows + browser/IDE, capped at Full-RAM plateau
        double safe = Math.Min(availGib - 2.2, totalGib * 0.55);
        double clamped = Math.Clamp(safe, minGib, maxGib);
        return Math.Round(clamped, 2);
    }

    /// <summary>Whole model in RAM still leaves max(1.25 GiB, 8% of RAM) of what is available now and 4 GiB of the total.</summary>
    public static bool FitsWholeInRam(double totalGib, double availGib, double maxGib) =>
        maxGib > 0 && maxGib <= availGib - Math.Max(1.25, totalGib * 0.08) && maxGib <= totalGib - 4.0;

    public static int ComputeRecommendedThreads(int physicalCores, bool narrowExperts = false)
    {
        // v8.1: decode is memory-bound and saturates DDR4 dual channel at about 4 Zen 3 cores (mneme-1 Q3 full RAM, 5800XT:
        // 18.6 / 20.6 / 22.4 / 22.1 / 22.2 tok/s at -t 2 / 3 / 4 / 6 / 8; Qwen4 14.8 at both 4 and 6). Weaker laptop cores need
        // every physical core to reach it, so small CPUs use all of theirs (v8.0.8 gave a 4-core laptop 2 threads).
        if (physicalCores <= 4) return Math.Max(2, physicalCores);
        if (physicalCores <= 8) return 4;
        if (physicalCores <= 12) return 5;
        return 6;
    }

    public static nint ComputeBackgroundAffinityMask(int physicalCores, int logicalCores, int llmThreads)
    {
        // v8.1: no core mask below 12 physical cores. On 8 cores the upper-half mask squeezed the decode threads, the mnemo-kv
        // pool and the prompt threads onto 4 cores: -9% decode and -17% prompt speed (Ryzen 7 5800XT, mneme-1 Q3); a 4-core
        // laptop lost half its cores. Below-normal priority keeps the desktop responsive instead.
        if (physicalCores < 12) return 0;
        if (logicalCores <= 4 || logicalCores > 64) return 0;
        int effPhys = Math.Clamp(physicalCores > 0 ? physicalCores : logicalCores / 2, 2, logicalCores);
        int tpc = Math.Max(1, logicalCores / effPhys);
        // Reserve AT LEAST half of lower physical cores (e.g., Cores 0..3 on 8C/16T -> 0xFF00, or full CCD 0 on 16C)
        // exclusively for Windows DWM, mouse, Excel, and browser, while keeping upper cores for compute + IOCP.
        int upperPhys = Math.Max(Math.Max(llmThreads, 2), (effPhys + 1) / 2);
        int reservePhys = Math.Clamp(effPhys - upperPhys, 1, Math.Max(1, effPhys / 2));
        int reserveLogical = Math.Clamp(reservePhys * tpc, 2, Math.Max(2, logicalCores - Math.Max(2, llmThreads)));
        if (reserveLogical >= logicalCores) return 0;
        ulong allMask = logicalCores == 64 ? ulong.MaxValue : ((1UL << logicalCores) - 1UL);
        ulong reserveMask = (1UL << reserveLogical) - 1UL;
        ulong affinity = allMask & ~reserveMask;
        return affinity == 0 ? 0 : unchecked((nint)affinity);
    }

    public static HardwareInfo Probe(string? modelsDrivePath = null, string? secondaryDrivePath = null)
    {
        int logicalCores = Math.Max(2, Environment.ProcessorCount);
        int physicalCores = Math.Max(2, logicalCores / 2);
        string cpuName = "Unknown x64 CPU";
        double totalGib = 16.0;
        double availGib = 8.0;
        int memLoadPct = 50;
        string ddrGen = "DDR4";
        int ddrMhz = 3200;

        // 1. RAM via GlobalMemoryStatusEx (no admin rights)
        var ms = new MEMORYSTATUSEX { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
        if (GlobalMemoryStatusEx(ref ms))
        {
            totalGib = Math.Round(ms.ullTotalPhys / (1024.0 * 1024.0 * 1024.0), 2);
            availGib = Math.Round(ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0), 2);
            memLoadPct = (int)ms.dwMemoryLoad;
        }

        // 2. CPU name from Registry (fast, <1 ms, no admin)
        try
        {
            using var key = Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
            var val = key?.GetValue("ProcessorNameString")?.ToString();
            if (!string.IsNullOrWhiteSpace(val))
            {
                cpuName = string.Join(" ", val.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
            }
        }
        catch { }

        // 3. Exact physical cores via Win32_Processor
        try
        {
            using var searcher = new ManagementObjectSearcher("SELECT NumberOfCores FROM Win32_Processor");
            int sumCores = 0;
            foreach (ManagementBaseObject obj in searcher.Get())
            {
                if (obj["NumberOfCores"] != null)
                {
                    sumCores += Convert.ToInt32(obj["NumberOfCores"]);
                }
            }
            if (sumCores >= 2) physicalCores = sumCores;
        }
        catch { }

        // 4. Exact DDR generation + MHz via Win32_PhysicalMemory (no admin)
        try
        {
            using var searcher = new ManagementObjectSearcher("SELECT SMBIOSMemoryType, ConfiguredClockSpeed, Speed FROM Win32_PhysicalMemory");
            int bestType = 0;
            int bestSpeed = 0;
            foreach (ManagementBaseObject obj in searcher.Get())
            {
                int t = obj["SMBIOSMemoryType"] != null ? Convert.ToInt32(obj["SMBIOSMemoryType"]) : 0;
                int cs = obj["ConfiguredClockSpeed"] != null ? Convert.ToInt32(obj["ConfiguredClockSpeed"]) : 0;
                int sp = obj["Speed"] != null ? Convert.ToInt32(obj["Speed"]) : 0;
                int effSpeed = cs > 0 ? cs : sp;
                if (t > 0 && bestType == 0) bestType = t;
                if (effSpeed > bestSpeed) bestSpeed = effSpeed;
            }
            if (bestType > 0) ddrGen = MapSmbiosMemoryType(bestType);
            if (bestSpeed > 0) ddrMhz = bestSpeed;
            else if (bestType == 0) ddrMhz = 0;
        }
        catch
        {
            ddrGen = "DDR";
            ddrMhz = 0;
        }

        // 5. Target drive free space
        string targetPath = string.IsNullOrWhiteSpace(modelsDrivePath) ? AppContext.BaseDirectory : modelsDrivePath;
        string driveRoot = Path.GetPathRoot(Path.GetFullPath(targetPath)) ?? @"C:\";
        double driveFreeGib = 0.0;
        try
        {
            var di = new DriveInfo(driveRoot);
            if (di.IsReady)
            {
                driveFreeGib = Math.Round(di.AvailableFreeSpace / (1024.0 * 1024.0 * 1024.0), 2);
            }
        }
        catch { }

        bool isC = driveRoot.StartsWith("C:", StringComparison.OrdinalIgnoreCase);
        bool isLowC = isC && driveFreeGib < 35.0;
        var drives = ProbeDrives(modelsDrivePath, secondaryDrivePath);

        return new HardwareInfo(
            CpuName: cpuName,
            PhysicalCores: physicalCores,
            LogicalCores: logicalCores,
            TotalRamGib: totalGib,
            AvailRamGib: availGib,
            MemLoadPct: memLoadPct,
            DdrGeneration: ddrGen,
            DdrSpeedMhz: ddrMhz,
            ModelsDriveRoot: driveRoot,
            ModelsDriveFreeGib: driveFreeGib,
            IsSystemDriveLowSpace: isLowC,
            Drives: drives
        );
    }

    /// <summary>v9.2: fixed volumes smaller than this are not listed as drives.</summary>
    public const long MinModelDriveBytes = 8L << 30;

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool GetVolumeInformationW(string root, System.Text.StringBuilder? name, int nameSize, out uint serial,
        out uint maxComponent, out uint flags, System.Text.StringBuilder? fileSystem, int fileSystemSize);

    private static uint VolumeSerial(string root)
    {
        try { return GetVolumeInformationW(root, null, 0, out uint s, out _, out _, null, 0) ? s : 0u; }
        catch { return 0u; }
    }

    /// <summary>
    /// v9.3.3: drive letters on one volume (a subst or a second letter of the same partition) are one drive: the first is
    /// kept, or the one holding the models. A laptop listed Z: as a second 336.6 GB SSD with D:'s free space. Serial 0
    /// (unknown) is never merged.
    /// </summary>
    public static IReadOnlyList<StorageDriveInfo> MergeSameVolume(IReadOnlyList<(StorageDriveInfo Drive, uint Serial)> drives)
    {
        var list = new List<StorageDriveInfo>();
        var at = new Dictionary<uint, int>();
        foreach (var (d, serial) in drives)
        {
            if (serial != 0 && at.TryGetValue(serial, out int i))
            {
                var kept = list[i];
                if ((d.IsPrimaryModels || d.IsSecondaryModels) && !(kept.IsPrimaryModels || kept.IsSecondaryModels)) list[i] = d;
                continue;
            }
            if (serial != 0) at[serial] = list.Count;
            list.Add(d);
        }
        return list;
    }

    public static IReadOnlyList<StorageDriveInfo> ProbeDrives(string? primaryDir = null, string? secondaryDir = null)
    {
        var mediaByLetter = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            var diskMedia = new Dictionary<int, string>();
            using (var ds = new ManagementObjectSearcher(@"root\Microsoft\Windows\Storage", "SELECT DeviceId, BusType, MediaType FROM MSFT_PhysicalDisk"))
            {
                foreach (ManagementBaseObject d in ds.Get())
                {
                    if (d["DeviceId"] == null || !int.TryParse(d["DeviceId"].ToString(), out int num)) continue;
                    int bus = d["BusType"] != null ? Convert.ToInt32(d["BusType"]) : 0;
                    int med = d["MediaType"] != null ? Convert.ToInt32(d["MediaType"]) : 0;
                    string kind = bus == 17 ? "NVMe" : (med == 4 ? "SSD" : (med == 3 ? "HDD" : "SSD"));
                    diskMedia[num] = kind;
                }
            }
            using (var ps = new ManagementObjectSearcher(@"root\Microsoft\Windows\Storage", "SELECT DiskNumber, DriveLetter FROM MSFT_Partition"))
            {
                foreach (ManagementBaseObject p in ps.Get())
                {
                    if (p["DiskNumber"] == null || p["DriveLetter"] == null) continue;
                    char letter = Convert.ToChar(p["DriveLetter"]);
                    if (letter < 'A' || letter > 'Z') continue;
                    int num = Convert.ToInt32(p["DiskNumber"]);
                    if (diskMedia.TryGetValue(num, out string? kind))
                    {
                        mediaByLetter[$"{letter}:\\"] = kind;
                    }
                }
            }
        }
        catch { }

        string? priRoot = null;
        string? secRoot = null;
        try { if (!string.IsNullOrWhiteSpace(primaryDir)) priRoot = Path.GetPathRoot(Path.GetFullPath(primaryDir)); } catch { }
        try { if (!string.IsNullOrWhiteSpace(secondaryDir)) secRoot = Path.GetPathRoot(Path.GetFullPath(secondaryDir)); } catch { }

        var list = new List<(StorageDriveInfo, uint)>();
        try
        {
            foreach (var di in DriveInfo.GetDrives())
            {
                if (di.DriveType != DriveType.Fixed || !di.IsReady) continue;
                // v9.2: a recovery or boot partition with a letter (a few hundred MB) is no place for models
                if (di.TotalSize < MinModelDriveBytes) continue;
                string root = di.Name;
                string lbl = "";
                try { lbl = di.VolumeLabel ?? ""; } catch { }
                double totalG = Math.Round(di.TotalSize / (1024.0 * 1024.0 * 1024.0), 1);
                double freeG = Math.Round(di.AvailableFreeSpace / (1024.0 * 1024.0 * 1024.0), 1);
                string media = mediaByLetter.TryGetValue(root, out var m) ? m : "SSD";
                bool isPri = !string.IsNullOrWhiteSpace(priRoot) && root.Equals(priRoot, StringComparison.OrdinalIgnoreCase);
                bool isSec = !string.IsNullOrWhiteSpace(secRoot) && root.Equals(secRoot, StringComparison.OrdinalIgnoreCase);
                list.Add((new StorageDriveInfo(root, lbl, media, totalG, freeG, isPri, isSec), VolumeSerial(root)));
            }
        }
        catch { }
        return MergeSameVolume(list);
    }

    /// <summary>Available physical RAM and memory load right now (the HardwareInfo snapshot is taken at app start).</summary>
    public static (double AvailGib, int LoadPct) ReadMemoryNow()
    {
        var ms = new MEMORYSTATUSEX { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
        return GlobalMemoryStatusEx(ref ms)
            ? (Math.Round(ms.ullAvailPhys / (1024.0 * 1024.0 * 1024.0), 2), (int)ms.dwMemoryLoad)
            : (0.0, 0);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MEMORYSTATUSEX
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);
}
