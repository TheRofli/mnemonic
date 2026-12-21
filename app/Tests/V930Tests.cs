using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>
/// v9.3: one mode (Exact) while Fast is off, and the Hub tab (Hugging Face search, quants with their fit, resume).
/// </summary>
public sealed class V930Tests
{
    private static string Root => Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..");

    [Theory]
    [InlineData("balanced")]
    [InlineData("turbo")]
    [InlineData("lossless")]
    [InlineData(null)]
    [InlineData("garbage")]
    public void Every_Mode_Runs_Exact_While_Fast_Is_Off(string? mode)
    {
        Assert.False(AppSettings.FastModeAvailable);
        Assert.Equal("lossless", AppSettings.EffectiveMode(mode));
    }

    [Fact]
    public void Mode_Switch_Starts_Hidden_And_Follows_The_Bridge()
    {
        string html = File.ReadAllText(Path.Combine(Root, "wwwroot", "index.html"));
        string js = File.ReadAllText(Path.Combine(Root, "wwwroot", "app.js"));
        Assert.Contains("class=\"m3-connected-group hidden\" id=\"mode-group\"", html);
        Assert.Contains("msg.fastModeAvailable !== true", js);
    }

    [Fact]
    public void Config_Names_The_Engine()
    {
        Assert.Equal("v9.4.2", AppSettings.AppVersion);
        Assert.Equal("mnemonic (engine) 1.0.4", AppSettings.EngineName);
        string html = File.ReadAllText(Path.Combine(Root, "wwwroot", "index.html"));
        string js = File.ReadAllText(Path.Combine(Root, "wwwroot", "app.js"));
        Assert.Contains("id=\"cfg-engine-ver\"", html);
        Assert.Contains("msg.engineName", js);
    }

    [Fact]
    public void Hub_Tab_Is_Wired()
    {
        string html = File.ReadAllText(Path.Combine(Root, "wwwroot", "index.html"));
        string js = File.ReadAllText(Path.Combine(Root, "wwwroot", "app.js"));
        Assert.Contains("id=\"tab-hub\"", html);
        Assert.Contains("id=\"panel-hub\"", html);
        Assert.Contains("src=\"hf.js?v=", html);
        Assert.Contains("\"hub\"", js);
        Assert.True(File.Exists(Path.Combine(Root, "wwwroot", "hf.js")));
    }

    private const string SearchJson = """
    [
      {"_id":"x","id":"unsloth/Qwen3-30B-A3B-GGUF","likes":512,"downloads":123456,"tags":["gguf","qwen3_moe"],"lastModified":"2026-11-02T10:00:00.000Z","gated":false},
      {"id":"meta-llama/Llama-4-GGUF","likes":9,"downloads":10,"gated":"manual"},
      {"likes":1}
    ]
    """;

    [Fact]
    public void Search_Results_Parse_And_Skip_Entries_Without_An_Id()
    {
        var r = HfHubClient.ParseSearch(SearchJson);
        Assert.Equal(2, r.Count);
        Assert.Equal("unsloth/Qwen3-30B-A3B-GGUF", r[0].Id);
        Assert.Equal(123456, r[0].Downloads);
        Assert.False(r[0].Gated);
        Assert.True(r[1].Gated);
    }

    private const string RepoJson = """
    {
      "id":"unsloth/Qwen3-30B-A3B-GGUF",
      "gated":false,
      "tags":["gguf","license:apache-2.0"],
      "gguf":{"total":30532122624,"architecture":"qwen3moe"},
      "siblings":[
        {"rfilename":"README.md","size":4000},
        {"rfilename":"Qwen3-30B-A3B-Q4_K_M.gguf","size":18556688384,"lfs":{"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","size":18556688384}},
        {"rfilename":"Qwen3-30B-A3B-UD-Q2_K_XL.gguf","size":11800000000},
        {"rfilename":"BF16/Qwen3-30B-A3B-BF16-00001-of-00002.gguf","size":49000000000},
        {"rfilename":"BF16/Qwen3-30B-A3B-BF16-00002-of-00002.gguf","size":12000000000},
        {"rfilename":"Q8_0/Qwen3-30B-A3B-Q8_0-00001-of-00002.gguf","size":30000000000},
        {"rfilename":"mmproj-F16.gguf","size":900000000},
        {"rfilename":"imatrix_unsloth.gguf","size":100000}
      ]
    }
    """;

    private static readonly HfHost Pc = new(TotalRamGib: 80, AvailRamGib: 60, VramMib: 12288, FreeDiskGib: 400);

    [Fact]
    public void Repo_Groups_Split_Parts_Drops_Incomplete_Sets_And_Keeps_Sidecars_Apart()
    {
        var info = HfHubClient.ParseRepo(RepoJson, Pc, null);
        Assert.Equal("qwen3moe", info.Architecture);
        Assert.Equal("apache-2.0", info.License);
        Assert.True(info.IsMoe);
        // Q2, Q4 and the 2-part BF16; the Q8_0 set lacks part 2, so it is not offered
        Assert.Equal(new[] { "UD-Q2_K_XL", "Q4_K_M", "BF16" }, info.Quants.Select(q => q.Label).ToArray());
        var bf16 = info.Quants.Single(q => q.Label == "BF16");
        Assert.Equal(2, bf16.Files.Count);
        Assert.Equal(61000000000L, bf16.TotalBytes);
        Assert.Equal("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", info.Quants.Single(q => q.Label == "Q4_K_M").Files[0].Sha256);
        Assert.Equal(2, info.Sidecars.Count);
        Assert.DoesNotContain(info.Quants, q => q.Key.Contains("mmproj"));
    }

    [Fact]
    public void Fit_Follows_Vram_Ram_Ssd_And_Disk()
    {
        const long G = 1L << 30;
        Assert.Equal("gpu", HfHubClient.FitOf(8 * G, Pc, moe: false).Fit);
        Assert.Equal("overload", HfHubClient.FitOf(40 * G, Pc, moe: false).Fit);
        // no usable GPU: a model that fits RAM runs on the CPU
        var noGpu = Pc with { VramMib = 0 };
        Assert.Equal("ram", HfHubClient.FitOf(40 * G, noGpu, moe: false).Fit);
        // a MoE past RAM streams its experts from the SSD; a dense model that large does not run
        Assert.Equal("ssd", HfHubClient.FitOf(120 * G, Pc, moe: true).Fit);
        Assert.Equal("too_big", HfHubClient.FitOf(120 * G, Pc, moe: false).Fit);
        Assert.Equal("no_disk", HfHubClient.FitOf(120 * G, Pc with { FreeDiskGib = 50 }, moe: true).Fit);
    }

    [Theory]
    [InlineData("unsloth/Qwen3-30B-A3B-GGUF", true)]
    [InlineData("a/b", true)]
    [InlineData("../etc", false)]
    [InlineData("owner/../x", false)]
    [InlineData("noslash", false)]
    [InlineData("a/b/c", false)]
    [InlineData("", false)]
    public void Repo_Ids_Are_Checked_Before_Any_Request(string id, bool ok) =>
        Assert.Equal(ok, HfHubClient.IsValidRepoId(id));

    [Fact]
    public void Download_Urls_Escape_Each_Segment_And_Local_Paths_Stay_Under_Hf()
    {
        Assert.Equal("https://huggingface.co/a/b/resolve/main/BF16/x%20y.gguf", HfHubClient.ResolveUrl("a/b", "BF16/x y.gguf"));
        string local = HfHubClient.LocalPath(@"D:\models", "a/b", new HfFile("BF16/x.gguf", 1, null));
        Assert.Equal(Path.Combine(@"D:\models", "hf", "a", "b", "x.gguf"), local);
    }

    [Theory]
    [InlineData("Qwen3-30B-A3B-Q4_K_M.gguf", "Q4_K_M")]
    [InlineData("Qwen3-30B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL")]
    [InlineData("gemma-4-27b-it-IQ4_XS.gguf", "IQ4_XS")]
    [InlineData("model-Q8_0.gguf", "Q8_0")]
    [InlineData("gpt-oss-120b-MXFP4.gguf", "MXFP4")]
    [InlineData("phi-5-bf16.gguf", "BF16")]
    public void Quant_Labels_Come_From_File_Names(string file, string label) =>
        Assert.Equal(label, HfHubClient.QuantLabelOf(file));
}
