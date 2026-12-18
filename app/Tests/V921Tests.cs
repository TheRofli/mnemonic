using System.IO;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v9.2.1: a "turbo" saved by an older version opens as Fast (balanced), so the Fast label, the speed line and the chart all
/// describe the plan that runs.
/// </summary>
public sealed class V921Tests
{
    [Theory]
    [InlineData("turbo", "balanced")]
    [InlineData("TURBO", "balanced")]
    [InlineData("balanced", "balanced")]
    [InlineData("Balanced", "balanced")]
    [InlineData("lossless", "lossless")]
    [InlineData(null, "lossless")]
    [InlineData("", "lossless")]
    [InlineData("fast", "lossless")]
    public void UserMode_Has_Two_Modes(string? stored, string expected)
    {
        Assert.Equal(expected, AppSettings.ValidateUserMode(stored));
    }

    [Fact]
    public void Planner_Keeps_Turbo()
    {
        Assert.Equal("turbo", AppSettings.ValidateMode("turbo"));
    }

    [Fact]
    public void Stored_Turbo_Opens_As_Fast_Everywhere()
    {
        string dir = Path.Combine(Path.GetTempPath(), "mnemonic-v921-" + Path.GetRandomFileName());
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "settings.json");
            File.WriteAllText(path, """
            {
              "SelectedModelId": "mneme1",
              "Mode": "turbo",
              "ModelProfiles": {
                "safe:mneme1": { "Quant": "q3", "RamTargetGib": 0, "Mode": "turbo", "ContextSize": 32768 },
                "overload:qwen4": { "Quant": "q3", "RamTargetGib": 0, "Mode": "turbo", "ContextSize": 131072 },
                "safe:minicpm5": { "Quant": "q3", "RamTargetGib": 0, "Mode": "lossless", "ContextSize": 65536 }
              }
            }
            """);
            var s = AppSettings.Load(path);
            Assert.Equal("balanced", s.Mode);
            Assert.Equal("balanced", s.GetProfile("mneme1", false)!.Mode);
            Assert.Equal("balanced", s.GetProfile("qwen4", true)!.Mode);
            Assert.Equal("lossless", s.GetProfile("minicpm5", false)!.Mode);
        }
        finally
        {
            try { Directory.Delete(dir, true); } catch { }
        }
    }
}
