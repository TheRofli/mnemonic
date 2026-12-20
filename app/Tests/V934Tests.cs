using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v9.3.4: NemoChonk-Nano-95B in v9.3.3 loaded, then the VRAM guard read weights the GPU backend leaves in host memory as a
/// spill, saved a VRAM cap and relaunched with mnemo-kv, which aborts on this architecture.
/// </summary>
public sealed class V934Tests
{
    [Fact]
    public void MnemoKv_OnlyOnTheArchitecturesItWasValidatedOn()
    {
        var (info, _) = ModelCatalog.BuildPreviewGgufInfo(ModelCatalog.FindSpec("minicpm5")!, assumeE5: true, quant: "q3");
        Assert.True(info.SupportsMnemoKv);
        Assert.False((info with { Arch = "nemochonk" }).SupportsMnemoKv);
    }

    [Fact]
    public void VramGuard_ReadsWhereTheEngineReallyPutTheWeights()
    {
        // the measured launch: plan 7799 MiB VRAM + 44843 MiB host; engine 4379 MiB Vulkan0 + 46512 MiB Vulkan_Host;
        // Windows counted 5758 MiB dedicated and 46776 MiB shared
        (double, double)? mem = (5757.8, 46775.6);
        Assert.True(GpuMemoryProbe.Spilled(mem, 7799, 44843));
        var (est, host) = GpuMemoryProbe.AdjustForEngineBuffers(7799, 44843, 46512);
        Assert.Equal(6130, est);
        Assert.Equal(46512, host);
        Assert.False(GpuMemoryProbe.Spilled(mem, est, host));
        // nothing reported, or no more than planned: the plan as it was
        Assert.Equal((7799, 44843), GpuMemoryProbe.AdjustForEngineBuffers(7799, 44843, 0));
    }

    [Fact]
    public void HostBuffers_AreToldFromVram()
    {
        Assert.True(EngineManager.IsHostBuffer("Vulkan_Host"));
        Assert.True(EngineManager.IsHostBuffer("Vulkan0_Sysmem"));
        Assert.True(EngineManager.IsHostBuffer("CPU_Mapped"));
        Assert.False(EngineManager.IsHostBuffer("Vulkan0"));
    }

    [Fact]
    public void LearnedVramCap_FromAnotherVersion_IsMeasuredAgain()
    {
        var s = new AppSettings { GpuVramCapMib = 5629, GpuVramCapUtc = DateTime.UtcNow, GpuVramCapVersion = "" };
        s.Normalize();
        Assert.Equal(0, s.GpuVramCapMib);
        var t = new AppSettings { GpuVramCapMib = 5629, GpuVramCapUtc = DateTime.UtcNow, GpuVramCapVersion = AppSettings.AppVersion };
        t.Normalize();
        Assert.Equal(5629, t.GpuVramCapMib);
    }
}
