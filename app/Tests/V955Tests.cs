using System.Text.Json;
using Mnemonic.App.Core;
using Mnemonic.App.Tray;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v9.5.5: Control lists every GGUF in the models folder, not only what the app itself put there.</summary>
public sealed class V955Tests : IDisposable
{
    private static readonly string[] Ids = { "qwen4", "mneme1" };
    private readonly string _root = Path.Combine(Path.GetTempPath(), "mnemo_v955_" + Guid.NewGuid().ToString("N"));

    public void Dispose() { try { Directory.Delete(_root, true); } catch { } }

    private string Put(string rel, long mib = 60, string magic = "GGUF")
    {
        string p = Path.Combine(_root, rel);
        Directory.CreateDirectory(Path.GetDirectoryName(p)!);
        using var s = File.Create(p);
        s.Write(System.Text.Encoding.ASCII.GetBytes(magic));
        s.SetLength(mib << 20);
        return p;
    }

    [Fact]
    public void FindsWholeFiles_AndCompleteSplits_InAnyFolder()
    {
        string q2 = Put(@"hf\unsloth\NemoChonk-GGUF\NemoChonk-UD-Q2_K_XL.gguf");
        string q4 = Put(@"qwen4-ud\UD-Q4_K_XL\Qwen4-UD-Q4_K_XL-00001-of-00002.gguf", 1);   // a small first part, as some repos have
        Put(@"qwen4-ud\UD-Q4_K_XL\Qwen4-UD-Q4_K_XL-00002-of-00002.gguf");
        string flat = Put("my-model.gguf");
        Assert.Equal(new[] { flat, q2, q4 }, LocalGgufs.Find(_root, Ids));
        Assert.Equal("Qwen4-UD-Q4_K_XL", LocalGgufs.DisplayName(q4));
        Assert.Equal("NemoChonk-UD-Q2_K_XL", LocalGgufs.DisplayName(q2));
        Assert.Equal(0.1, LocalGgufs.SizeGib(q4), 1);
    }

    [Fact]
    public void LeavesOut_WhatDoesNotRunOnItsOwn()
    {
        Put(@"half\Half-00001-of-00002.gguf");                    // the second part is missing
        Put(@"half2\Late-00002-of-00002.gguf");
        Put(@"side\mtp-NemoChonk-Q8_0.gguf"); Put(@"side\mmproj-F16.gguf"); Put(@"side\x.imatrix.gguf"); Put(@"side\Nanbeige-DFlash2-Q8_0.gguf");
        Put(@"small\tiny.gguf", 1); Put(@"other\not-a-gguf.gguf", 60, "PK  "); Put(@"dl\Part.gguf.part");
        Put(@"_prompt_cache\a.gguf"); Put(@".cache\b.gguf");
        Put(@"qwen4\qwen4_e6_q3k.gguf");                          // the catalog's own folder
        Assert.Empty(LocalGgufs.Find(_root, Ids));
        Assert.Empty(LocalGgufs.Find(Path.Combine(_root, "nowhere"), Ids));
        Assert.Empty(LocalGgufs.Find("", Ids));
    }

    [Fact]
    public void AddedAndFound_AreListedOnce_AndOnlyWhenOnDisk()
    {
        string a = Put(@"hf\o\r\A.gguf"), b = Put(@"hf\o\r\B.gguf");
        Assert.Equal(new[] { b, a }, LocalGgufs.Merge(new[] { b, Path.Combine(_root, "gone.gguf") }, new[] { a, b.ToUpperInvariant() }));
    }

    [Fact]
    public void WhenTheSelectedFileIsGone_TheQuantBesideItTakesOver()
    {
        string q2 = Put(@"hf\unsloth\N\N-UD-Q2_K_XL.gguf"), other = Put("a.gguf");
        string gone = Path.Combine(_root, @"hf\unsloth\N\N-UD-Q4_K_XL-00001-of-00002.gguf");
        Assert.Equal(q2, LocalGgufs.Replacement(gone, new[] { other, q2 }, Ids));
        Assert.Equal("qwen4", LocalGgufs.Replacement(Path.Combine(_root, @"x\gone.gguf"), new[] { other, q2 }, Ids));
        Assert.Equal(other, LocalGgufs.Replacement(Path.Combine(_root, @"x\gone.gguf"), new[] { other, q2 }, Array.Empty<string>()));
        Assert.Null(LocalGgufs.Replacement(q2, new[] { other }, Ids));
        Assert.Null(LocalGgufs.Replacement("mneme1", new[] { other }, Ids));   // a curated model that is not downloaded stays selected
    }

    [Fact]
    public async Task TheBridge_SendsTheFoundModels_SelectsTheOneLeft_AndSeesNewFiles()
    {
        string q2 = Put(@"hf\unsloth\N\N-UD-Q2_K_XL.gguf");
        string gone = Path.Combine(_root, @"hf\unsloth\N\N-UD-Q4_K_XL-00001-of-00002.gguf");
        string settingsPath = Path.Combine(_root, "settings.json");
        var settings = AppSettings.Load(settingsPath);
        settings.ModelsDir = _root;
        settings.SelectedModelId = gone;
        settings.CustomGgufPaths.Add(gone);
        var sent = new List<string>();
        using var engine = new EngineManager();
        using var chat = new ChatSessionService();
        using var b = new BridgeController(settings, settingsPath, _root, Array.Empty<string>(), engine, chat, new ModelDownloader(),
            postToUi: json => sent.Add(json), requestWindowAction: (_, _) => { }, pickFolderDialog: () => null, pickGgufDialog: () => null,
            saveJsonDialog: (_, _) => { }, copyClipboard: _ => { });
        await b.HandleMessageAsync("{\"cmd\":\"get_state\"}");
        Assert.Equal(q2, settings.SelectedModelId);
        Assert.Equal(new[] { q2 }, Models(sent));

        string fresh = Put("Fresh-Q4_K_M.gguf");
        sent.Clear();
        await b.HandleMessageAsync("{\"cmd\":\"scan_models\"}");
        Assert.Equal(new[] { fresh, q2 }, Models(sent));
        sent.Clear();
        await b.HandleMessageAsync("{\"cmd\":\"scan_models\"}");
        Assert.DoesNotContain(sent, s => s.Contains("\"event\":\"state\""));   // nothing new: nothing is sent
    }

    [Fact]
    public void ThePage_AsksWhenControlOrTheHubOpens()
    {
        string js = File.ReadAllText(Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "wwwroot", "app.js")));
        Assert.Contains("if (tab === \"ctrl\" || tab === \"hub\") post({ cmd: \"scan_models\" });", js);
    }

    private static string[] Models(List<string> sent)
    {
        using var d = JsonDocument.Parse(sent.Last(s => s.Contains("\"event\":\"state\"")));
        return d.RootElement.GetProperty("customModels").EnumerateArray().Select(m => m.GetProperty("path").GetString()!).ToArray();
    }
}
