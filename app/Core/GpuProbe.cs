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
            var psi = new ProcessStartInfo(vulkanServerExe, "--list-devices")
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                WorkingDirectory = Path.GetDirectoryName(vulkanServerExe) ?? "",
            };
            using var p = Process.Start(psi);
            if (p == null) return Array.Empty<GpuInfo>();
            var stdout = p.StandardOutput.ReadToEndAsync();
            var stderr = p.StandardError.ReadToEndAsync();
            if (!p.WaitForExit(timeoutMs))
            {
                try { p.Kill(true); } catch { }
                return Array.Empty<GpuInfo>();
            }
            var devices = ParseListDevices(stdout.Result + "\n" + stderr.Result);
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
}
