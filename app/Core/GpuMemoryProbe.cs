using System.Runtime.InteropServices;

namespace Mnemonic.App.Core;

/// <summary>
/// GPU memory of one process from the Windows "GPU Process Memory" counters (English names, so any UI language works).
/// Vulkan and DXGI can report ~11 GB free on a 12 GB card while Windows hands the process only ~5 GB of dedicated VRAM;
/// the rest of an allocation then lands in shared (system) memory and decode slows down (MiniCPM5 50.8 -> 34.0 tok/s with
/// 1.8 GB spilled). Shared usage is ~50-120 MB when everything fits, 0.77-1.8 GB when it spilled (RTX 4070 SUPER).
/// </summary>
public static class GpuMemoryProbe
{
    public const double SpillSharedMib = 350.0;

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

    private const uint PdhFmtLarge = 0x00000400;
    private const int PdhMoreData = unchecked((int)0x800007D2);

    /// <summary>Dedicated and shared GPU memory of the process in MiB, or null when the counters are unavailable.</summary>
    public static (double DedicatedMib, double SharedMib)? ReadProcess(int pid)
    {
        if (!OperatingSystem.IsWindows()) return null;
        IntPtr query = IntPtr.Zero;
        try
        {
            if (PdhOpenQueryW(null, IntPtr.Zero, out query) != 0) return null;
            if (PdhAddEnglishCounterW(query, $@"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage", IntPtr.Zero, out var dedicated) != 0) return null;
            if (PdhAddEnglishCounterW(query, $@"\GPU Process Memory(pid_{pid}_*)\Shared Usage", IntPtr.Zero, out var shared) != 0) return null;
            if (PdhCollectQueryData(query) != 0) return null;
            return (Sum(dedicated) / (1024.0 * 1024.0), Sum(shared) / (1024.0 * 1024.0));
        }
        catch
        {
            return null;
        }
        finally
        {
            if (query != IntPtr.Zero) PdhCloseQuery(query);
        }
    }

    /// <summary>
    /// Spill = shared usage beyond the weights that stay in RAM (llama.cpp pins those as GPU-shared host memory: MiniCPM5
    /// dense 7.5 GB, max with 11 expert layers in VRAM 4.6 GB) and dedicated usage well below the plan. Measured: 24 expert
    /// layers planned at ~8.2 GB got 6.0 GB dedicated and 3.0 GB shared (2.0 GB over the pinned weights).
    /// </summary>
    public static bool Spilled((double DedicatedMib, double SharedMib)? mem, int estVramMib, int hostWeightsMib) =>
        mem is { } m && m.SharedMib - hostWeightsMib > SpillSharedMib && m.DedicatedMib < estVramMib * 0.85 - 200;

    private static double Sum(IntPtr counter)
    {
        uint size = 0;
        int rc = PdhGetFormattedCounterArrayW(counter, PdhFmtLarge, ref size, out _, IntPtr.Zero);
        if (rc != PdhMoreData || size == 0) return 0.0;
        IntPtr buf = Marshal.AllocHGlobal((int)size);
        try
        {
            rc = PdhGetFormattedCounterArrayW(counter, PdhFmtLarge, ref size, out uint count, buf);
            if (rc != 0) return 0.0;
            // PDH_FMT_COUNTERVALUE_ITEM_W = { LPWSTR szName; { DWORD CStatus; (pad); LONGLONG largeValue } }
            int stride = IntPtr.Size + 16;
            double total = 0.0;
            for (int i = 0; i < count; i++)
            {
                IntPtr item = buf + i * stride;
                int status = Marshal.ReadInt32(item + IntPtr.Size);
                if (status is 0 or 1) total += Marshal.ReadInt64(item + IntPtr.Size + 8);
            }
            return total;
        }
        finally
        {
            Marshal.FreeHGlobal(buf);
        }
    }
}
