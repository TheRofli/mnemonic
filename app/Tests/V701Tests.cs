using System.Net;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

/// <summary>v7.0.1: per-quant delete, stop & discard partial downloads, clean E5/E6 Q3 cleanup, direct HF Q3 when auto-optimize is off, and model ordering.</summary>
public sealed class V701Tests
{
    private static byte[] MakeSyntheticGgufBytes()
    {
        string tmp = Path.Combine(Path.GetTempPath(), "mnemo_syn_" + Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            ModelPlanningTests.WriteSyntheticGguf(tmp);
            return File.ReadAllBytes(tmp);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    private sealed class DummyGgufHandler : HttpMessageHandler
    {
        private readonly byte[] _payload = MakeSyntheticGgufBytes();
        public List<string> RequestedUrls { get; } = new();
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            RequestedUrls.Add(request.RequestUri!.ToString());
            var resp = new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(_payload) };
            resp.Content.Headers.ContentLength = _payload.Length;
            return Task.FromResult(resp);
        }
    }

    [Fact]
    public void CuratedModelOrder_IsQwen4_Mneme1_MiniCpm5_Flint11()
    {
        Assert.Equal(
            new[] { "qwen4", "mneme1", "minicpm5", "flint11" },
            ModelCatalog.CuratedModels.Select(m => m.Id).ToArray());
    }

    [Fact]
    public void DeleteQuantFiles_DeletesOnlySelectedQuant_AndPreservesOther()
    {
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v701_del_" + Guid.NewGuid().ToString("N"));
        string dir = Path.Combine(root, "mneme1");
        Directory.CreateDirectory(dir);
        try
        {
            var spec = ModelCatalog.FindSpec("mneme1")!;
            byte[] gguf = MakeSyntheticGgufBytes();
            string q4 = Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf");
            string q3 = Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf");
            File.WriteAllBytes(q4, gguf);
            File.WriteAllBytes(q3, gguf);

            // Delete Q4 only -> Q3 must remain intact
            var (del1, kept1) = ModelDownloader.DeleteQuantFiles(spec, root, "q4");
            Assert.True(del1);
            Assert.True(kept1);
            Assert.False(File.Exists(q4));
            Assert.True(File.Exists(q3));
            Assert.True(Directory.Exists(dir));

            // Delete Q3 -> now nothing remains, whole folder cleaned up
            var (del2, kept2) = ModelDownloader.DeleteQuantFiles(spec, root, "q3");
            Assert.True(del2);
            Assert.False(kept2);
            Assert.False(Directory.Exists(dir));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void DiscardPartialDownloads_RemovesPartsAndOrphanedSplits_WithoutTouchingInstalledQuant()
    {
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v701_part_" + Guid.NewGuid().ToString("N"));
        string dir = Path.Combine(root, "qwen4");
        Directory.CreateDirectory(dir);
        try
        {
            var spec = ModelCatalog.FindSpec("qwen4")!;
            byte[] gguf = MakeSyntheticGgufBytes();
            // Installed E6 Q3 splits
            string q3s1 = Path.Combine(dir, "qwen4_e6_q3k-00001-of-00002.gguf");
            string q3s2 = Path.Combine(dir, "qwen4_e6_q3k-00002-of-00002.gguf");
            File.WriteAllBytes(q3s1, gguf);
            File.WriteAllBytes(q3s2, gguf);

            // Partial Q4 download: split1 finished, split2 paused as .part
            string q4s1 = Path.Combine(dir, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
            string q4s2Part = Path.Combine(dir, "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf.part");
            File.WriteAllBytes(q4s1, new byte[4096]);
            File.WriteAllBytes(q4s2Part, new byte[2048]);

            long freed = ModelDownloader.DiscardPartialDownloads(spec, root);
            Assert.Equal(6144, freed);
            Assert.False(File.Exists(q4s1));
            Assert.False(File.Exists(q4s2Part));
            Assert.True(File.Exists(q3s1));
            Assert.True(File.Exists(q3s2));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public async Task DownloadQ3_WithAutoOptimizeOn_AndNoPriorQ4_DeletesTemporaryQ4AfterBuild()
    {
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v701_q3clean_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var spec = ModelCatalog.FindSpec("mneme1")!;
            var handler = new DummyGgufHandler();
            using var http = new HttpClient(handler);
            var dl = new ModelDownloader(
                http: http,
                freeSpaceProvider: _ => 100L * 1024 * 1024 * 1024,
                quantizeRunner: (_, args, _, _) =>
                {
                    // Simulate llama-quantize writing valid GGUF to tmp output path (args[^3] = tmp, args[^2] = COPY)
                    string outPath = args[^3];
                    ModelPlanningTests.WriteSyntheticGguf(outPath);
                    return Task.FromResult(0);
                });

            await dl.DownloadAndOptimizeAsync(
                spec, root, "quantize.exe", optimizeE5: true, threads: 4,
                new Progress<DownloadProgress>(), CancellationToken.None, targetQuant: "q3");

            string dir = Path.Combine(root, "mneme1");
            Assert.True(File.Exists(Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf")));
            Assert.False(File.Exists(Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q4_K_M.gguf")));
            Assert.False(File.Exists(Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf")));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public async Task DownloadQ3_WithAutoOptimizeOff_DownloadsDirectHfQ3_ForMneme1()
    {
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v701_q3raw_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var spec = ModelCatalog.FindSpec("mneme1")!;
            var handler = new DummyGgufHandler();
            using var http = new HttpClient(handler);
            bool quantizeCalled = false;
            var dl = new ModelDownloader(
                http: http,
                freeSpaceProvider: _ => 100L * 1024 * 1024 * 1024,
                quantizeRunner: (_, _, _, _) => { quantizeCalled = true; return Task.FromResult(0); });

            await dl.DownloadAndOptimizeAsync(
                spec, root, "quantize.exe", optimizeE5: false, threads: 4,
                new Progress<DownloadProgress>(), CancellationToken.None, targetQuant: "q3");

            Assert.False(quantizeCalled);
            Assert.Single(handler.RequestedUrls);
            Assert.Contains("Q3_K_M.gguf", handler.RequestedUrls[0]);
            Assert.True(File.Exists(Path.Combine(root, "mneme1", "mneme-1-15B-A2.5B-preview-Q3_K_M.gguf")));
            Assert.False(File.Exists(Path.Combine(root, "mneme1", "mneme-1-15B-A2.5B-preview-Q4_K_M.gguf")));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public async Task BuildQ3_WhenQ4AlreadyExists_SkipsDownloadAndKeepsQ4Intact()
    {
        string root = Path.Combine(Path.GetTempPath(), "mnemo_v701_keepq4_" + Guid.NewGuid().ToString("N"));
        string dir = Path.Combine(root, "mneme1");
        Directory.CreateDirectory(dir);
        try
        {
            var spec = ModelCatalog.FindSpec("mneme1")!;
            string q4 = Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q4_K_exps.gguf");
            ModelPlanningTests.WriteSyntheticGguf(q4);

            var handler = new DummyGgufHandler();
            using var http = new HttpClient(handler);
            var dl = new ModelDownloader(
                http: http,
                freeSpaceProvider: _ => 100L * 1024 * 1024 * 1024,
                quantizeRunner: (_, args, _, _) =>
                {
                    ModelPlanningTests.WriteSyntheticGguf(args[^3]);
                    return Task.FromResult(0);
                });

            await dl.DownloadAndOptimizeAsync(
                spec, root, "quantize.exe", optimizeE5: true, threads: 4,
                new Progress<DownloadProgress>(), CancellationToken.None, targetQuant: "q3");

            Assert.Empty(handler.RequestedUrls);
            Assert.True(File.Exists(q4));
            Assert.True(File.Exists(Path.Combine(dir, "mneme-1-15B-A2.5B-preview-Q3_K_exps.gguf")));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    [Fact]
    public void UiHasAutoOptimizeWarningAndDiscardDownloadWiring()
    {
        string appDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string html = File.ReadAllText(Path.Combine(appDir, "wwwroot", "index.html"));
        string js = File.ReadAllText(Path.Combine(appDir, "wwwroot", "app.js"));
        Assert.Contains("cfg-e5-warn", html);
        Assert.Contains("Not recommended", html);
        Assert.Contains("discard_download", js);
        Assert.Contains("deletePartial: true", js);
    }
}
