using System.Diagnostics;
using System.Globalization;
using System.Text.RegularExpressions;

namespace Mnemonic.App.Core;

/// <summary>A Vulkan device as the engine sees it (llama-server --list-devices).</summary>
public sealed record GpuInfo(int Index, string Name, int TotalMib, int FreeMib, bool IsIntegrated)
{
    public string VulkanName => "Vulkan" + Index.ToString(CultureInfo.InvariantCulture);
}

/// <summary>
/// GPU discovery through the Vulkan engine binary itself: if it lists a device, the driver, the loader (vulkan-1.dll) and
/// the engine agree, which is the only test that matters for launching it. No WMI, no vendor SDK. The result is cached
/// per binary (path + mtime) because the probe initialises Vulkan (~0.3-1 s).
/// </summary>
public static class GpuProbe
{
    // "  Vulkan0: NVIDIA GeForce RTX 4070 SUPER (11997 MiB, 11229 MiB free)"
    private static readonly Regex ReDevice = new(
        @"^\s*Vulkan(?<idx>\d+)\s*:\s*(?<name>.+?)\s*\((?<total>\d+)\s*MiB,\s*(?<free>\d+)\s*MiB free\)\s*$",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    // Integrated GPUs share system RAM: weight streaming buys nothing there and it was never measured, so they stay locked.
    private static readonly Regex ReIntegrated = new(
        @"Intel\(R\)\s+(UHD|HD|Iris)|\bUHD Graphics\b|Radeon\(TM\)\s+Graphics|Radeon\s+Vega|Radeon\s+\d{3}M\b|\bAdreno\b|Microsoft Basic Render|llvmpipe|SwiftShader",
        RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private static readonly object CacheLock = new();
    private static string? _cacheKey;
    private static IReadOnlyList<GpuInfo> _cache = Array.Empty<GpuInfo>();
    private static readonly Dictionary<string, int> VisibleCache = new(StringComparer.Ordinal);

    public static bool IsIntegratedName(string name) => ReIntegrated.IsMatch(name ?? "");

    public static IReadOnlyList<GpuInfo> ParseListDevices(string output)
    {
        var list = new List<GpuInfo>();
        foreach (var raw in (output ?? "").Split('\n'))
        {
            var m = ReDevice.Match(raw.TrimEnd('\r'));
            if (!m.Success) continue;
            string name = m.Groups["name"].Value.Trim();
            list.Add(new GpuInfo(
                int.Parse(m.Groups["idx"].Value, CultureInfo.InvariantCulture),
                name,
                int.Parse(m.Groups["total"].Value, CultureInfo.InvariantCulture),
                int.Parse(m.Groups["free"].Value, CultureInfo.InvariantCulture),
                IsIntegratedName(name)));
        }
        return list;
    }

    /// <summary>The discrete device with the most VRAM, else null (none, or integrated only).</summary>
    public static GpuInfo? PickBest(IReadOnlyList<GpuInfo> devices) =>
        devices.Where(d => !d.IsIntegrated).OrderByDescending(d => d.TotalMib).FirstOrDefault();

    /// <summary>Runs `vulkanServerExe --list-devices` (cached per binary). Never throws; an empty list means no usable GPU.</summary>
    public static IReadOnlyList<GpuInfo> Probe(string? vulkanServerExe, int timeoutMs = 10000)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(vulkanServerExe) || !File.Exists(vulkanServerExe))
                return Array.Empty<GpuInfo>();
            string key = vulkanServerExe + "|" + File.GetLastWriteTimeUtc(vulkanServerExe).Ticks;
            lock (CacheLock)
            {
                if (_cacheKey == key) return _cache;
            }
            var devices = ListDevices(vulkanServerExe, timeoutMs, visibleIndex: null);
            lock (CacheLock)
            {
                _cacheKey = key;
                _cache = devices;
            }
            return devices;
        }
        catch
        {
            // a missing vulkan-1.dll (no GPU driver) makes the process fail to start: that simply means "no GPU"
            return Array.Empty<GpuInfo>();
        }
    }

    /// <summary>
    /// v8.1.2: the GGML_VK_VISIBLE_DEVICES value that selects `device`. --list-devices numbers only the devices ggml keeps (GPUs
    /// it supports, one per physical GPU), while the variable indexes every Vulkan physical device; the two differ when the
    /// driver exposes a CPU renderer, an unsupported adapter or the same GPU twice ahead of it, and the engine then ran on
    /// another adapter. Checked by listing with the variable set (one extra probe, cached). Falls back to the listed index.
    /// </summary>
    public static int ResolveVisibleIndex(string? vulkanServerExe, GpuInfo device, int timeoutMs = 10000)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(vulkanServerExe) || !File.Exists(vulkanServerExe)) return device.Index;
            string key = vulkanServerExe + "|" + File.GetLastWriteTimeUtc(vulkanServerExe).Ticks + "|" + device.Index + "|" + device.Name;
            lock (CacheLock)
            {
                if (VisibleCache.TryGetValue(key, out int cached)) return cached;
            }
            int found = device.Index;
            foreach (int i in new[] { device.Index }.Concat(Enumerable.Range(0, 8).Where(i => i != device.Index)))
            {
                var one = ListDevices(vulkanServerExe, timeoutMs, i);
                if (one.Count == 1 && one[0].Name == device.Name && one[0].TotalMib == device.TotalMib)
                {
                    found = i;
                    break;
                }
            }
            lock (CacheLock) VisibleCache[key] = found;
            return found;
        }
        catch
        {
            return device.Index;
        }
    }

    private static IReadOnlyList<GpuInfo> ListDevices(string exe, int timeoutMs, int? visibleIndex)
    {
        var psi = new ProcessStartInfo(exe, "--list-devices")
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = Path.GetDirectoryName(exe) ?? "",
        };
        psi.Environment.Remove("GGML_VK_VISIBLE_DEVICES");
        if (visibleIndex is int v) psi.Environment["GGML_VK_VISIBLE_DEVICES"] = v.ToString(CultureInfo.InvariantCulture);
        using var p = Process.Start(psi);
        if (p == null) return Array.Empty<GpuInfo>();
        var stdout = p.StandardOutput.ReadToEndAsync();
        var stderr = p.StandardError.ReadToEndAsync();
        if (!p.WaitForExit(timeoutMs))
        {
            try { p.Kill(true); } catch { }
            return Array.Empty<GpuInfo>();
        }
        return ParseListDevices(stdout.Result + "\n" + stderr.Result);
    }
}
