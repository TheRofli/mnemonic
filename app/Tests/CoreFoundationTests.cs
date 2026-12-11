using System.Diagnostics;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

public sealed class CoreFoundationTests
{
    [Fact]
    public void AppSettings_LoadCorruptJson_RecoversDefaults()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"mnemo_cfg_{Guid.NewGuid():N}.json");
        try
        {
            File.WriteAllText(tmp, "{ not valid json !!!");
            var cfg = AppSettings.Load(tmp);
            Assert.Equal(11435, cfg.ApiPort);
            Assert.Equal("lossless", cfg.Mode);
            Assert.Equal(4096, cfg.ContextSize);
            Assert.True(cfg.MinimizeToTray);
            Assert.True(cfg.MnemoKvEnabled);
            Assert.Equal(0.20, cfg.MnemoKvRamFraction);
            Assert.False(cfg.SetupCompleted);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void AppSettings_SaveAndReload_RoundTripsAndClampsInvalidPort()
    {
        var tmp = Path.Combine(Path.GetTempPath(), $"mnemo_cfg_{Guid.NewGuid():N}.json");
        try
        {
            var cfg = new AppSettings
            {
                ModelsDir = @"D:\Модели\mnemonic",
                SelectedModelId = "minicpm5",
                RamTargetGib = 5.5,
                Mode = "balanced",
                ContextSize = 8192,
                ApiPort = 99999,
            };
            cfg.Save(tmp);

            var loaded = AppSettings.Load(tmp);
            Assert.Equal(@"D:\Модели\mnemonic", loaded.ModelsDir);
            Assert.Equal("minicpm5", loaded.SelectedModelId);
            Assert.Equal(5.5, loaded.RamTargetGib);
            Assert.Equal("balanced", loaded.Mode);
            Assert.Equal(8192, loaded.ContextSize);
            Assert.Equal(11435, loaded.ApiPort);
            Assert.Equal(11435, AppSettings.ValidatePort(0));
            Assert.Equal(8080, AppSettings.ValidatePort(8080));
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    [Fact]
    public void HardwareProbe_MapSmbiosMemoryType_MapsDdrGenerations()
    {
        Assert.Equal("DDR4", HardwareProbe.MapSmbiosMemoryType(26));
        Assert.Equal("DDR5", HardwareProbe.MapSmbiosMemoryType(34));
        Assert.Equal("DDR3", HardwareProbe.MapSmbiosMemoryType(24));
        Assert.Equal("DDR", HardwareProbe.MapSmbiosMemoryType(0));
        Assert.Equal("DDR", HardwareProbe.MapSmbiosMemoryType(99));
    }

    [Fact]
    public void HardwareProbe_LiveProbe_DetectsCpuAndRam()
    {
        var info = HardwareProbe.Probe(@"D:\Research\moe-ssd-cpu");
        Assert.False(string.IsNullOrWhiteSpace(info.CpuName));
        Assert.True(info.PhysicalCores >= 2);
        Assert.True(info.LogicalCores >= info.PhysicalCores);
        Assert.True(info.TotalRamGib >= 4.0);
        Assert.True(info.AvailRamGib > 0.1);
        Assert.True(info.DdrSpeedMhz >= 0);
        Assert.True(info.ModelsDriveFreeGib > 0.1);
    }

    [Fact]
    public void Win32JobObject_Dispose_TerminatesAssignedChildProcess()
    {
        using var proc = Process.Start(new ProcessStartInfo
        {
            FileName = "cmd.exe",
            Arguments = "/c ping -n 30 127.0.0.1 >nul",
            CreateNoWindow = true,
            UseShellExecute = false,
        });
        Assert.NotNull(proc);
        try
        {
            using (var job = new Win32JobObject())
            {
                job.AssignProcess(proc);
                Assert.False(proc.HasExited);
            }
            Assert.True(proc.WaitForExit(3000), "Child process was not killed when Job Object closed.");
        }
        finally
        {
            if (!proc.HasExited) proc.Kill(entireProcessTree: true);
        }
    }
}
