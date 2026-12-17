using System.Runtime.InteropServices;

namespace Mnemonic.App.Core;

/// <summary>One second of the machine as Rig shows it live.</summary>
public sealed record RigLiveSample(double CpuPct, double RamUsedGib, double RamTotalGib, double VramUsedMib, double GpuPct);

/// <summary>
/// v9.1 Rig live sensors: CPU, RAM, VRAM and GPU load from Windows performance counters (one PDH query kept open, read
/// once a second while the Rig tab is visible). Rate counters (CPU and GPU engine utilization) need two reads, so the first
/// sample reports 0 for them.
/// </summary>
public sealed class RigLiveSampler : IDisposable
{
    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern int PdhOpenQueryW(string? dataSource, IntPtr userData, out IntPtr query);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern int PdhAddEnglishCounterW(IntPtr query, string fullCounterPath, IntPtr userData, out IntPtr counter);

    [DllImport("pdh.dll")]
    private static extern int PdhCollectQueryData(IntPtr query);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern int PdhGetFormattedCounterArrayW(IntPtr counter, uint format, ref uint bufferSize, out uint itemCount, IntPtr itemBuffer);

    [DllImport("pdh.dll")]
    private static extern int PdhCloseQuery(IntPtr query);

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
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
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx buffer);

    private const uint PdhFmtDouble = 0x00000200;
    private const int PdhMoreData = unchecked((int)0x800007D2);

    private readonly object _lock = new();
    private IntPtr _query;
    private IntPtr _cpu, _gpuEngine, _gpuMem;
    private bool _ok;

    public RigLiveSampler()
    {
        try
        {
            if (PdhOpenQueryW(null, IntPtr.Zero, out _query) != 0) return;
            _ok = PdhAddEnglishCounterW(_query, @"\Processor(_Total)\% Processor Time", IntPtr.Zero, out _cpu) == 0;
            PdhAddEnglishCounterW(_query, @"\GPU Engine(*)\Utilization Percentage", IntPtr.Zero, out _gpuEngine);
            PdhAddEnglishCounterW(_query, @"\GPU Adapter Memory(*)\Dedicated Usage", IntPtr.Zero, out _gpuMem);
            PdhCollectQueryData(_query);
        }
        catch
        {
            _ok = false;
        }
    }

    public RigLiveSample Sample()
    {
        double cpu = 0, gpu = 0, vram = 0;
        lock (_lock)
        {
            if (_ok && _query != IntPtr.Zero && PdhCollectQueryData(_query) == 0)
            {
                cpu = Read(_cpu).Sum(x => x.Value);
                // engine utilization per process and engine: the busiest engine type (3D or compute) of the adapter
                var byType = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);
                foreach (var (name, v) in Read(_gpuEngine))
                {
                    int i = name.IndexOf("engtype_", StringComparison.OrdinalIgnoreCase);
                    string type = i >= 0 ? name[(i + 8)..] : name;
                    byType[type] = (byType.TryGetValue(type, out var s) ? s : 0) + v;
                }
                gpu = byType.Count > 0 ? byType.Values.Max() : 0;
                vram = Read(_gpuMem).Select(x => x.Value).DefaultIfEmpty(0).Max() / (1024.0 * 1024.0);
            }
        }
        var ms = new MemoryStatusEx { dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        double total = 0, used = 0;
        if (GlobalMemoryStatusEx(ref ms))
        {
            total = ms.ullTotalPhys / 1073741824.0;
            used = (ms.ullTotalPhys - ms.ullAvailPhys) / 1073741824.0;
        }
        return new RigLiveSample(Math.Round(Math.Clamp(cpu, 0, 100), 1), Math.Round(used, 2), Math.Round(total, 1),
            Math.Round(vram), Math.Round(Math.Clamp(gpu, 0, 100), 1));
    }

    private static List<(string Name, double Value)> Read(IntPtr counter)
    {
        var res = new List<(string, double)>();
        if (counter == IntPtr.Zero) return res;
        uint size = 0;
        int rc = PdhGetFormattedCounterArrayW(counter, PdhFmtDouble, ref size, out _, IntPtr.Zero);
        if (rc != PdhMoreData || size == 0) return res;
        IntPtr buf = Marshal.AllocHGlobal((int)size);
        try
        {
            rc = PdhGetFormattedCounterArrayW(counter, PdhFmtDouble, ref size, out uint count, buf);
            if (rc != 0) return res;
            // PDH_FMT_COUNTERVALUE_ITEM_W = { LPWSTR szName; { DWORD CStatus; (pad); double doubleValue } }
            int stride = IntPtr.Size + 16;
            for (int i = 0; i < count; i++)
            {
                IntPtr item = buf + i * stride;
                string name = Marshal.PtrToStringUni(Marshal.ReadIntPtr(item)) ?? "";
                uint status = (uint)Marshal.ReadInt32(item + IntPtr.Size);
                if (status > 1) continue; // PDH_CSTATUS_VALID_DATA / NEW_DATA
                double v = BitConverter.Int64BitsToDouble(Marshal.ReadInt64(item + IntPtr.Size + 8));
                if (!double.IsNaN(v) && !double.IsInfinity(v)) res.Add((name, v));
            }
        }
        finally
        {
            Marshal.FreeHGlobal(buf);
        }
        return res;
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_query != IntPtr.Zero) PdhCloseQuery(_query);
            _query = IntPtr.Zero;
            _ok = false;
        }
    }
}

/// <summary>
/// v9.1 Rig: the expert cache's learned profile (MNEME_PROF_V1, written by the engine every 64 x 8 decode steps) as a map:
/// one row per layer, the experts sorted by how often the chats picked them, scaled 0..255 against the layer's top expert.
/// Sorted rows show how concentrated each layer is, and the share the VRAM banks hold.
/// </summary>
public static class MecProfileMap
{
    public sealed record Map(int Layers, int Experts, int Columns, IReadOnlyList<int[]> Rows, string Source);

    public static Map? Read(string? path, int maxColumns = 128)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path)) return null;
        try
        {
            using var sr = new StreamReader(path);
            string[] head = (sr.ReadLine() ?? "").Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (head.Length < 3 || head[0] != "MNEME_PROF_V1") return null;
            int nLayer = int.Parse(head[1], System.Globalization.CultureInfo.InvariantCulture);
            int nExpert = int.Parse(head[2], System.Globalization.CultureInfo.InvariantCulture);
            if (nLayer <= 0 || nExpert <= 0 || nLayer > 512 || nExpert > 4096) return null;
            int cols = Math.Clamp(Math.Min(maxColumns, nExpert), 1, 512);
            var rows = new List<int[]>();
            // the rest of the file is whitespace-separated: "L il n_expert n_nonzero e:count ..."
            string all = sr.ReadToEnd();
            var tok = all.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            int p = 0;
            while (p < tok.Length)
            {
                if (tok[p] != "L" || p + 3 >= tok.Length) break;
                int nz = int.Parse(tok[p + 3], System.Globalization.CultureInfo.InvariantCulture);
                var counts = new List<double>(nz);
                for (int i = 0; i < nz && p + 4 + i < tok.Length; i++)
                {
                    string t = tok[p + 4 + i];
                    int c = t.IndexOf(':');
                    if (c > 0 && double.TryParse(t[(c + 1)..], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v)) counts.Add(v);
                }
                p += 4 + nz;
                counts.Sort((a, b) => b.CompareTo(a));
                double top = counts.Count > 0 ? counts[0] : 0;
                var row = new int[cols];
                for (int c = 0; c < cols; c++)
                {
                    // bucket the sorted experts into the columns (the mean of each bucket)
                    int a = (int)((long)c * nExpert / cols), b = (int)((long)(c + 1) * nExpert / cols);
                    double s = 0;
                    for (int e = a; e < b; e++) s += e < counts.Count ? counts[e] : 0;
                    double mean = b > a ? s / (b - a) : 0;
                    row[c] = top > 0 ? (int)Math.Round(255.0 * Math.Sqrt(mean / top)) : 0;
                }
                rows.Add(row);
            }
            return rows.Count > 0 ? new Map(nLayer, nExpert, cols, rows, Path.GetFileName(path)) : null;
        }
        catch
        {
            return null;
        }
    }
}
