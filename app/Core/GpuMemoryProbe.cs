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

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct DXGI_ADAPTER_DESC1
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string Description;
        public uint VendorId, DeviceId, SubSysId, Revision;
        public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
        public uint AdapterLuidLow;
        public int AdapterLuidHigh;
        public uint Flags;
    }

    [DllImport("dxgi.dll")]
    private static extern int CreateDXGIFactory1(ref Guid riid, out IntPtr ppFactory);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    private delegate int EnumAdapters1Del(IntPtr factory, uint adapter, out IntPtr ppAdapter);

    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    private delegate int GetDesc1Del(IntPtr adapter, out DXGI_ADAPTER_DESC1 pDesc);

    private static readonly object LuidCacheLock = new();
    private static int _cachedLuidTotalMib = -1;
    private static string[]? _cachedLuidPrefixes;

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
    /// Live adapter-wide Dedicated VRAM currently in use (MiB) from Windows PDH "\GPU Adapter Memory(*)\Dedicated Usage",
    /// matching Task Manager and nvidia-smi (unlike Vulkan VK_EXT_memory_budget, which often ignores desktop/browser VRAM).
    /// When <paramref name="expectedTotalMib"/> is provided, matches the discrete GPU's DXGI LUID(s) so multi-GPU laptops
    /// never confuse an iGPU's usage with the discrete card's usage.
    /// </summary>
    public static double? ReadAdapterDedicatedUsedMib(int expectedTotalMib = 0) => ReadAdapterMib("Dedicated Usage", expectedTotalMib);

    /// <summary>v9.3.2: adapter-wide shared GPU memory in use (MiB): host memory pinned for the GPU, as Task Manager shows it.</summary>
    public static double? ReadAdapterSharedUsedMib(int expectedTotalMib = 0) => ReadAdapterMib("Shared Usage", expectedTotalMib);

    private static double? ReadAdapterMib(string counterName, int expectedTotalMib)
    {
        if (!OperatingSystem.IsWindows()) return null;
        IntPtr query = IntPtr.Zero;
        try
        {
            if (PdhOpenQueryW(null, IntPtr.Zero, out query) != 0) return null;
            if (PdhAddEnglishCounterW(query, $@"\GPU Adapter Memory(*)\{counterName}", IntPtr.Zero, out var dedicated) != 0) return null;
            if (PdhCollectQueryData(query) != 0) return null;
            var prefixes = GetMatchingAdapterLuidPrefixes(expectedTotalMib);
            return MaxAdapterBytes(dedicated, prefixes) is double bytes ? bytes / (1024.0 * 1024.0) : null;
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
    /// Live free Dedicated VRAM in MiB for the target GPU, excluding our own running engine process (if any) so the
    /// planner sees the true headroom available for launching or relaunching a model.
    /// </summary>
    public static int? ReadLiveFreeVramMib(int totalMib, int? excludePid = null)
    {
        if (!OperatingSystem.IsWindows() || totalMib <= 0) return null;
        double? usedMib = ReadAdapterDedicatedUsedMib(totalMib);
        if (usedMib == null) return null;
        double ownDedicated = excludePid is > 0 ? (ReadProcess(excludePid.Value)?.DedicatedMib ?? 0.0) : 0.0;
        double otherUsed = Math.Max(0.0, usedMib.Value - ownDedicated);
        return Math.Clamp((int)Math.Round(totalMib - otherUsed), 0, totalMib);
    }

    /// <summary>Combines live PDH free VRAM (preferred, accounts for desktop apps) with Vulkan's static probe fallback.</summary>
    public static int ComputeEffectiveFreeMib(int totalMib, int? pdhLiveFreeMib, int vulkanFreeMib)
    {
        if (totalMib <= 0) return 0;
        if (pdhLiveFreeMib is >= 0) return Math.Clamp(pdhLiveFreeMib.Value, 0, totalMib);
        return vulkanFreeMib > 0 ? Math.Clamp(vulkanFreeMib, 0, totalMib) : totalMib;
    }

    /// <summary>
    /// Spill = shared usage beyond the weights that stay in RAM (llama.cpp pins those as GPU-shared host memory: MiniCPM5
    /// dense 7.5 GB, max with 11 expert layers in VRAM 4.6 GB) and dedicated usage well below the plan. Measured: 24 expert
    /// layers planned at ~8.2 GB got 6.0 GB dedicated and 3.0 GB shared (2.0 GB over the pinned weights).
    /// </summary>
    /// <summary>
    /// v9.3.4: the plan's VRAM and host-weight figures corrected by where the engine really put its weights (its log's
    /// host model buffers). Weights the GPU backend cannot run stay in host memory: NemoChonk-Nano-95B's 56 MXFP4 expert
    /// tensors left VRAM 3.4 GB under the plan and shared memory over it, which read as a spill.
    /// </summary>
    public static (int EstVramMib, int HostWeightsMib) AdjustForEngineBuffers(int estVramMib, int hostWeightsMib, double hostModelMib)
    {
        if (hostModelMib <= hostWeightsMib) return (estVramMib, hostWeightsMib);
        int moved = (int)Math.Round(hostModelMib - hostWeightsMib);
        return (Math.Max(256, estVramMib - moved), (int)Math.Round(hostModelMib));
    }

    public static bool Spilled((double DedicatedMib, double SharedMib)? mem, int estVramMib, int hostWeightsMib) =>
        mem is { } m && m.SharedMib - hostWeightsMib > SpillSharedMib && m.DedicatedMib < estVramMib * 0.85 - 200;

    private static string[]? GetMatchingAdapterLuidPrefixes(int expectedTotalMib)
    {
        lock (LuidCacheLock)
        {
            if (_cachedLuidTotalMib == expectedTotalMib) return _cachedLuidPrefixes;
        }
        string[]? result = null;
        IntPtr factory = IntPtr.Zero;
        try
        {
            var iidFactory1 = new Guid("770aae78-f26f-4dba-a829-253c83d1b387");
            if (CreateDXGIFactory1(ref iidFactory1, out factory) == 0 && factory != IntPtr.Zero)
            {
                var enumAdapters1 = Marshal.GetDelegateForFunctionPointer<EnumAdapters1Del>(
                    Marshal.ReadIntPtr(Marshal.ReadIntPtr(factory), 12 * IntPtr.Size));
                var matched = new List<string>();
                for (uint i = 0; i < 16; i++)
                {
                    if (enumAdapters1(factory, i, out IntPtr adapter) != 0 || adapter == IntPtr.Zero) break;
                    try
                    {
                        var getDesc1 = Marshal.GetDelegateForFunctionPointer<GetDesc1Del>(
                            Marshal.ReadIntPtr(Marshal.ReadIntPtr(adapter), 10 * IntPtr.Size));
                        if (getDesc1(adapter, out var desc) == 0)
                        {
                            double dedMib = desc.DedicatedVideoMemory.ToUInt64() / (1024.0 * 1024.0);
                            bool match = expectedTotalMib > 0
                                ? Math.Abs(dedMib - expectedTotalMib) <= Math.Max(1024.0, expectedTotalMib * 0.12)
                                : dedMib >= 1536.0;
                            if (match)
                            {
                                matched.Add($"luid_0x{(uint)desc.AdapterLuidHigh:x8}_0x{desc.AdapterLuidLow:x8}");
                            }
                        }
                    }
                    finally
                    {
                        Marshal.Release(adapter);
                    }
                }
                if (matched.Count > 0) result = matched.ToArray();
            }
        }
        catch
        {
            result = null;
        }
        finally
        {
            if (factory != IntPtr.Zero) Marshal.Release(factory);
        }
        lock (LuidCacheLock)
        {
            _cachedLuidTotalMib = expectedTotalMib;
            _cachedLuidPrefixes = result;
        }
        return result;
    }

    private static double? MaxAdapterBytes(IntPtr counter, string[]? luidPrefixes)
    {
        uint size = 0;
        int rc = PdhGetFormattedCounterArrayW(counter, PdhFmtLarge, ref size, out _, IntPtr.Zero);
        if (rc != PdhMoreData || size == 0) return null;
        IntPtr buf = Marshal.AllocHGlobal((int)size);
        try
        {
            rc = PdhGetFormattedCounterArrayW(counter, PdhFmtLarge, ref size, out uint count, buf);
            if (rc != 0 || count == 0) return null;
            int stride = IntPtr.Size + 16;
            double? matchedMax = null;
            double? anyMax = null;
            for (int i = 0; i < count; i++)
            {
                IntPtr item = buf + i * stride;
                int status = Marshal.ReadInt32(item + IntPtr.Size);
                if (status is not (0 or 1)) continue;
                double val = Marshal.ReadInt64(item + IntPtr.Size + 8);
                if (val < 0) continue;
                if (anyMax == null || val > anyMax.Value) anyMax = val;
                if (luidPrefixes != null)
                {
                    string name = Marshal.PtrToStringUni(Marshal.ReadIntPtr(item)) ?? "";
                    foreach (var pfx in luidPrefixes)
                    {
                        if (name.StartsWith(pfx, StringComparison.OrdinalIgnoreCase))
                        {
                            if (matchedMax == null || val > matchedMax.Value) matchedMax = val;
                            break;
                        }
                    }
                }
            }
            return matchedMax ?? anyMax;
        }
        finally
        {
            Marshal.FreeHGlobal(buf);
        }
    }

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
