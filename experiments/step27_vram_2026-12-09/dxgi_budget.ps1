$src = @"
using System;
using System.Runtime.InteropServices;
public static class DxgiBudget {
    [StructLayout(LayoutKind.Sequential)] public struct LUID { public uint Low; public int High; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct DXGI_ADAPTER_DESC1 {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
        public uint VendorId, DeviceId, SubSysId, Revision;
        public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
        public LUID AdapterLuid; public uint Flags;
    }
    [StructLayout(LayoutKind.Sequential)]
    public struct DXGI_QUERY_VIDEO_MEMORY_INFO { public ulong Budget, CurrentUsage, AvailableForReservation, CurrentReservation; }
    [ComImport, Guid("770aae78-f26f-4dba-a829-253c83d1b387"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IDXGIFactory1 {
        void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
        void EnumAdapters(); void MakeWindowAssociation(); void GetWindowAssociation(); void CreateSwapChain(); void CreateSoftwareAdapter();
        [PreserveSig] int EnumAdapters1(uint i, out IntPtr adapter);
        [PreserveSig] bool IsCurrent();
    }
    [ComImport, Guid("645967A4-1392-4310-A798-8053CE3E93FD"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    public interface IDXGIAdapter3 {
        void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
        void EnumOutputs(); void GetDesc(); void CheckInterfaceSupport();
        [PreserveSig] int GetDesc1(out DXGI_ADAPTER_DESC1 desc);
        void GetDesc2();
        void RegisterHardwareContentProtectionTeardownStatusEvent(); void UnregisterHardwareContentProtectionTeardownStatus();
        [PreserveSig] int QueryVideoMemoryInfo(uint node, int group, out DXGI_QUERY_VIDEO_MEMORY_INFO info);
    }
    [DllImport("dxgi.dll")] static extern int CreateDXGIFactory1(ref Guid riid, out IntPtr f);
    public static string Run() {
        var sb = new System.Text.StringBuilder();
        Guid g = typeof(IDXGIFactory1).GUID; IntPtr pf;
        if (CreateDXGIFactory1(ref g, out pf) != 0) return "no factory";
        var f = (IDXGIFactory1)Marshal.GetObjectForIUnknown(pf);
        for (uint i = 0; ; i++) {
            IntPtr pa; if (f.EnumAdapters1(i, out pa) != 0) break;
            var a3 = (IDXGIAdapter3)Marshal.GetObjectForIUnknown(pa);
            DXGI_ADAPTER_DESC1 d; a3.GetDesc1(out d);
            DXGI_QUERY_VIDEO_MEMORY_INFO loc, non;
            a3.QueryVideoMemoryInfo(0, 0, out loc); a3.QueryVideoMemoryInfo(0, 1, out non);
            sb.AppendFormat("{0} | dedicated {1} MiB | local budget {2} MiB usage {3} MiB | nonlocal budget {4} MiB\n", d.Description,
                (ulong)d.DedicatedVideoMemory >> 20, loc.Budget >> 20, loc.CurrentUsage >> 20, non.Budget >> 20);
        }
        return sb.ToString();
    }
}
"@
Add-Type -TypeDefinition $src
[DxgiBudget]::Run()
