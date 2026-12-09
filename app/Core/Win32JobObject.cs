using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Mnemonic.App.Core;

public sealed class Win32JobObject : IDisposable
{
    private IntPtr _handle;
    private bool _disposed;

    public Win32JobObject()
    {
        _handle = CreateJobObjectW(IntPtr.Zero, null);
        if (_handle == IntPtr.Zero)
        {
            throw new Win32Exception(Marshal.GetLastWin32Error(), "CreateJobObjectW failed");
        }

        var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            BasicLimitInformation = new JOBOBJECT_BASIC_LIMIT_INFORMATION
            {
                LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            },
        };

        int length = Marshal.SizeOf<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>();
        IntPtr ptr = Marshal.AllocHGlobal(length);
        try
        {
            Marshal.StructureToPtr(info, ptr, false);
            if (!SetInformationJobObject(_handle, JobObjectExtendedLimitInformation, ptr, (uint)length))
            {
                throw new Win32Exception(Marshal.GetLastWin32Error(), "SetInformationJobObject failed");
            }
        }
        finally
        {
            Marshal.FreeHGlobal(ptr);
        }
    }

    public void AssignProcess(Process process)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!AssignProcessToJobObject(_handle, process.Handle))
        {
            int err = Marshal.GetLastWin32Error();
            // ERROR_ACCESS_DENIED (5) can occur if already in a non-nested job on legacy OS, otherwise surface error
            if (err != 5)
            {
                throw new Win32Exception(err, "AssignProcessToJobObject failed");
            }
        }
    }

    public static (long WorkingSet, long PeakWorkingSet, long PrivateBytes) GetProcessMemoryBytes(int pid)
    {
        IntPtr hProc = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, false, pid);
        if (hProc == IntPtr.Zero)
        {
            return (0, 0, 0);
        }
        try
        {
            var pmc = new PROCESS_MEMORY_COUNTERS_EX { cb = (uint)Marshal.SizeOf<PROCESS_MEMORY_COUNTERS_EX>() };
            if (GetProcessMemoryInfo(hProc, out pmc, pmc.cb))
            {
                return ((long)pmc.WorkingSetSize, (long)pmc.PeakWorkingSetSize, (long)pmc.PrivateUsage);
            }
            return (0, 0, 0);
        }
        finally
        {
            CloseHandle(hProc);
        }
    }

    /// <summary>
    /// Applies user-space zero-lag CPU QoS while PROTECTING the hot MoE RAM cache from Windows pagefile.sys eviction:
    ///   - ProcessMemoryPriority = MEMORY_PRIORITY_NORMAL (5): keeps hot expert slab in physical RAM so Windows
    ///     compresses idle background tabs/standby first instead of paging llama-server to SSD!
    ///   - Soft SetProcessWorkingSetSizeEx floor (flags=0, no admin required): hints the Memory Manager to keep
    ///     the configured hot RAM target resident without risking hard-limit OOM.
    ///   - ProcessPowerThrottling = EcoQoS (EXECUTION_SPEED): yields CPU immediately to foreground UI (0 lag).
    /// Note: intentionally leaves I/O Priority at Normal so NVMe Direct I/O expert reads are never throttled.
    /// </summary>
    public static void ApplyZeroLagProcessQoS(Process process, bool enableEcoQoS = true, double targetRamGib = 0.0, double totalRamGib = 0.0)
    {
        IntPtr hProc = IntPtr.Zero;
        try
        {
            hProc = process.Handle;
        }
        catch
        {
            return;
        }
        if (hProc == IntPtr.Zero) return;

        // 1. MEMORY_PRIORITY_NORMAL (5) — explicitly prevent Windows from treating hot MoE RAM cache as first-to-page!
        try
        {
            var memInfo = new MEMORY_PRIORITY_INFORMATION { MemoryPriority = MEMORY_PRIORITY_NORMAL };
            int sz = Marshal.SizeOf<MEMORY_PRIORITY_INFORMATION>();
            IntPtr ptr = Marshal.AllocHGlobal(sz);
            try
            {
                Marshal.StructureToPtr(memInfo, ptr, false);
                SetProcessInformation(hProc, ProcessMemoryPriority, ptr, (uint)sz);
            }
            finally
            {
                Marshal.FreeHGlobal(ptr);
            }
        }
        catch { }

        // 2. Soft Working Set floor hint (no admin rights, flags=0 = soft) to discourage premature pagefile.sys trimming on 16 GB PCs
        if (targetRamGib > 0.5 && totalRamGib > 4.0)
        {
            try
            {
                double safeFloorGib = Math.Clamp(targetRamGib * 0.85, 0.5, Math.Max(1.0, totalRamGib - 2.5));
                double safeCapGib = Math.Max(safeFloorGib + 1.0, Math.Min(targetRamGib + 2.0, totalRamGib - 1.5));
                ulong minBytes = (ulong)(safeFloorGib * 1024.0 * 1024.0 * 1024.0);
                ulong maxBytes = (ulong)(safeCapGib * 1024.0 * 1024.0 * 1024.0);
                SetProcessWorkingSetSizeEx(hProc, (UIntPtr)minBytes, (UIntPtr)maxBytes, 0);
            }
            catch { }
        }

        // 2. Windows 11 Efficiency Mode (EcoQoS) — safely no-ops on Windows 10
        if (enableEcoQoS)
        {
            try
            {
                var pwr = new PROCESS_POWER_THROTTLING_STATE
                {
                    Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                    ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                    StateMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                };
                int sz = Marshal.SizeOf<PROCESS_POWER_THROTTLING_STATE>();
                IntPtr ptr = Marshal.AllocHGlobal(sz);
                try
                {
                    Marshal.StructureToPtr(pwr, ptr, false);
                    SetProcessInformation(hProc, ProcessPowerThrottling, ptr, (uint)sz);
                }
                finally
                {
                    Marshal.FreeHGlobal(ptr);
                }
            }
            catch { }
        }
    }

    /// <summary>Turns Windows 11 EcoQoS (EXECUTION_SPEED power throttling) on or off for a running process.</summary>
    public static bool SetEcoQoS(Process process, bool enabled)
    {
        try
        {
            IntPtr hProc = process.Handle;
            var pwr = new PROCESS_POWER_THROTTLING_STATE
            {
                Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                StateMask = enabled ? PROCESS_POWER_THROTTLING_EXECUTION_SPEED : 0,
            };
            int sz = Marshal.SizeOf<PROCESS_POWER_THROTTLING_STATE>();
            IntPtr ptr = Marshal.AllocHGlobal(sz);
            try
            {
                Marshal.StructureToPtr(pwr, ptr, false);
                return SetProcessInformation(hProc, ProcessPowerThrottling, ptr, (uint)sz);
            }
            finally
            {
                Marshal.FreeHGlobal(ptr);
            }
        }
        catch
        {
            return false;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_handle != IntPtr.Zero)
        {
            CloseHandle(_handle);
            _handle = IntPtr.Zero;
        }
    }

    private const int JobObjectExtendedLimitInformation = 9;
    private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;
    private const uint PROCESS_QUERY_INFORMATION = 0x0400;
    private const uint PROCESS_VM_READ = 0x0010;
    private const int ProcessMemoryPriority = 0;
    private const int ProcessPowerThrottling = 4;
    private const uint MEMORY_PRIORITY_NORMAL = 5;
    private const uint PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1;
    private const uint PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetProcessWorkingSetSizeEx(IntPtr hProcess, UIntPtr dwMinimumWorkingSetSize, UIntPtr dwMaximumWorkingSetSize, uint Flags);

    [StructLayout(LayoutKind.Sequential)]
    private struct MEMORY_PRIORITY_INFORMATION
    {
        public uint MemoryPriority;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_POWER_THROTTLING_STATE
    {
        public uint Version;
        public uint ControlMask;
        public uint StateMask;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IO_COUNTERS
    {
        public ulong ReadOperationCount;
        public ulong WriteOperationCount;
        public ulong OtherOperationCount;
        public ulong ReadTransferCount;
        public ulong WriteTransferCount;
        public ulong OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    {
        public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
        public IO_COUNTERS IoInfo;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_MEMORY_COUNTERS_EX
    {
        public uint cb;
        public uint PageFaultCount;
        public UIntPtr PeakWorkingSetSize;
        public UIntPtr WorkingSetSize;
        public UIntPtr QuotaPeakPagedPoolUsage;
        public UIntPtr QuotaPagedPoolUsage;
        public UIntPtr QuotaPeakNonPagedPoolUsage;
        public UIntPtr QuotaNonPagedPoolUsage;
        public UIntPtr PagefileUsage;
        public UIntPtr PeakPagefileUsage;
        public UIntPtr PrivateUsage;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateJobObjectW(IntPtr lpJobAttributes, string? lpName);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(IntPtr hJob, int infoClass, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr OpenProcess(uint dwDesiredAccess, bool bInheritHandle, int dwProcessId);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetProcessInformation(IntPtr hProcess, int processInformationClass, IntPtr processInformation, uint processInformationSize);

    [DllImport("psapi.dll", SetLastError = true)]
    private static extern bool GetProcessMemoryInfo(IntPtr hProcess, out PROCESS_MEMORY_COUNTERS_EX ppsmemCounters, uint cb);
}
