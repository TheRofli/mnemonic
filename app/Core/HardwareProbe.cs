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
        // Safe default leaves ~2.2 GiB headroom for Windows + browser/IDE, capped at Full-RAM plateau
        double safe = Math.Min(availGib - 2.2, totalGib * 0.55);
        double clamped = Math.Clamp(safe, minGib, maxGib);
        return Math.Round(clamped, 2);
    }

    public static int ComputeRecommendedThreads(int physicalCores, bool narrowExperts = false)
    {
        // Stay below CCX/XI DRAM queueing knee while leaving 50%+ physical cores free for 120/165Hz UI + Excel/Chrome
        if (physicalCores <= 4) return 2;
        if (physicalCores <= 8) return narrowExperts ? 3 : 4;
        return narrowExperts ? 4 : 5;
    }

    public static nint ComputeBackgroundAffinityMask(int physicalCores, int logicalCores, int llmThreads)
    {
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

        var list = new List<StorageDriveInfo>();
        try
        {
            foreach (var di in DriveInfo.GetDrives())
            {
                if (di.DriveType != DriveType.Fixed || !di.IsReady) continue;
                string root = di.Name;
                string lbl = "";
                try { lbl = di.VolumeLabel ?? ""; } catch { }
                double totalG = Math.Round(di.TotalSize / (1024.0 * 1024.0 * 1024.0), 1);
                double freeG = Math.Round(di.AvailableFreeSpace / (1024.0 * 1024.0 * 1024.0), 1);
                string media = mediaByLetter.TryGetValue(root, out var m) ? m : "SSD";
                bool isPri = !string.IsNullOrWhiteSpace(priRoot) && root.Equals(priRoot, StringComparison.OrdinalIgnoreCase);
                bool isSec = !string.IsNullOrWhiteSpace(secRoot) && root.Equals(secRoot, StringComparison.OrdinalIgnoreCase);
                list.Add(new StorageDriveInfo(root, lbl, media, totalG, freeG, isPri, isSec));
            }
        }
        catch { }
        return list;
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
