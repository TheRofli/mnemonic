using System.Net;
using System.Net.Http.Headers;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

public sealed class ModelDownloaderTests
{
    private sealed class RangeMockHandler : HttpMessageHandler
    {
        private readonly byte[] _payload;
        public long? LastRequestedRangeFrom { get; private set; }
        public int CallCount { get; private set; }

        public RangeMockHandler(byte[] payload) => _payload = payload;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            CallCount++;
            var range = request.Headers.Range?.Ranges.FirstOrDefault();
            if (range?.From is long from && from > 0)
            {
                LastRequestedRangeFrom = from;
                if (from >= _payload.Length)
                {
                    return Task.FromResult(new HttpResponseMessage(HttpStatusCode.RequestedRangeNotSatisfiable));
                }
                var slice = _payload[(int)from..];
                var resp = new HttpResponseMessage(HttpStatusCode.PartialContent)
                {
                    Content = new ByteArrayContent(slice),
                };
                resp.Content.Headers.ContentRange = new ContentRangeHeaderValue(from, _payload.Length - 1, _payload.Length);
                resp.Content.Headers.ContentLength = slice.Length;
                return Task.FromResult(resp);
            }

            var full = new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(_payload),
            };
            full.Content.Headers.ContentLength = _payload.Length;
            return Task.FromResult(full);
        }
    }

    private static CatalogModelSpec MakeSingleFileSpec(string id, byte[] payload, bool supportsE5 = true) =>
        new(
            Id: id,
            DisplayName: "Test Model",
            Badge: "TEST",
            Subtitle: "Test",
            Arch: "minicpm5_moe",
            DownloadGib: 0.001,
            FinalDiskGib: 0.001,
            PeakDiskGib: 0.002,
            SupportsE5: supportsE5,
            E5Description: "E5 test",
            Files: new[]
            {
                new CatalogModelFile("main", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", "https://example.invalid/model.gguf", payload.Length),
            }
        );

    [Fact]
    public async Task DownloadFile_RangeResume_AssemblesExactBytesAndDeletesPart()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"mnemo_dl_{Guid.NewGuid():N}");
        try
        {
            var payload = new byte[128 * 1024];
            new Random(42).NextBytes(payload);
            var handler = new RangeMockHandler(payload);
            using var http = new HttpClient(handler);

            string modelDir = Path.Combine(dir, "minicpm5");
            Directory.CreateDirectory(modelDir);
            string partPath = Path.Combine(modelDir, "MiniCPM5-15B-A2.5B-Q4_K_M.gguf.part");
            await File.WriteAllBytesAsync(partPath, payload[..40960]);

            var spec = MakeSingleFileSpec("minicpm5", payload, supportsE5: false);
            var dl = new ModelDownloader(http, freeSpaceProvider: _ => 50L * 1024 * 1024 * 1024);
            var reports = new List<DownloadProgress>();
            await dl.DownloadAndOptimizeAsync(spec, dir, "quantize.exe", optimizeE5: false, threads: 4,
                new Progress<DownloadProgress>(p => reports.Add(p)), CancellationToken.None);

            Assert.Equal(40960, handler.LastRequestedRangeFrom);
            string finalPath = Path.Combine(modelDir, "MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
            Assert.True(File.Exists(finalPath));
            Assert.False(File.Exists(partPath));
            Assert.Equal(payload, await File.ReadAllBytesAsync(finalPath));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task Download_InsufficientFreeSpace_ThrowsBeforeHttpCall()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"mnemo_dl_{Guid.NewGuid():N}");
        try
        {
            var payload = new byte[1024];
            var handler = new RangeMockHandler(payload);
            using var http = new HttpClient(handler);

            var spec = ModelCatalog.FindSpec("minicpm5")!; // needs ~16.5 GiB peak with E5
            var dl = new ModelDownloader(http, freeSpaceProvider: _ => 1L * 1024 * 1024 * 1024);

            var ex = await Assert.ThrowsAsync<IOException>(() =>
                dl.DownloadAndOptimizeAsync(spec, dir, "quantize.exe", optimizeE5: true, threads: 4,
                    new Progress<DownloadProgress>(), CancellationToken.None));

            Assert.Contains("GiB", ex.Message);
            Assert.Equal(0, handler.CallCount);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task Download_FailedQuantize_PreservesOriginalGguf()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"mnemo_dl_{Guid.NewGuid():N}");
        try
        {
            string tmpGguf = Path.Combine(dir, "seed.gguf");
            ModelPlanningTests.WriteSyntheticGguf(tmpGguf);
            var payload = await File.ReadAllBytesAsync(tmpGguf);
            File.Delete(tmpGguf);

            var handler = new RangeMockHandler(payload);
            using var http = new HttpClient(handler);
            var spec = MakeSingleFileSpec("minicpm5", payload, supportsE5: true);

            var dl = new ModelDownloader(
                http,
                freeSpaceProvider: _ => 50L * 1024 * 1024 * 1024,
                quantizeRunner: (_, _, _, _) => Task.FromResult(1)); // simulated quantize failure

            await dl.DownloadAndOptimizeAsync(spec, dir, "quantize.exe", optimizeE5: true, threads: 4,
                new Progress<DownloadProgress>(), CancellationToken.None);

            string origPath = Path.Combine(dir, "minicpm5", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
            string optPath = Path.Combine(dir, "minicpm5", "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf");
            Assert.True(File.Exists(origPath), "Original GGUF must be preserved when E5 quantize fails.");
            Assert.False(File.Exists(optPath));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task Download_SuccessfulQuantizeAndValidHeader_SwapsAndDeletesOriginal()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"mnemo_dl_{Guid.NewGuid():N}");
        try
        {
            string tmpGguf = Path.Combine(dir, "seed.gguf");
            ModelPlanningTests.WriteSyntheticGguf(tmpGguf);
            var payload = await File.ReadAllBytesAsync(tmpGguf);
            File.Delete(tmpGguf);

            var handler = new RangeMockHandler(payload);
            using var http = new HttpClient(handler);
            var spec = MakeSingleFileSpec("minicpm5", payload, supportsE5: true);

            var dl = new ModelDownloader(
                http,
                freeSpaceProvider: _ => 50L * 1024 * 1024 * 1024,
                quantizeRunner: (_, args, env, _) =>
                {
                    // Find destination .tmp.gguf in args and write a valid synthetic GGUF to it
                    Assert.Equal("1", env["LLAMA_QUANT_NO_MMAP"]);
                    string dst = args.First(a => a.EndsWith(".e5tmp.gguf", StringComparison.OrdinalIgnoreCase));
                    ModelPlanningTests.WriteSyntheticGguf(dst, name: "MiniCPM5-C2");
                    return Task.FromResult(0);
                });

            await dl.DownloadAndOptimizeAsync(spec, dir, "quantize.exe", optimizeE5: true, threads: 4,
                new Progress<DownloadProgress>(), CancellationToken.None);

            string origPath = Path.Combine(dir, "minicpm5", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
            string optPath = Path.Combine(dir, "minicpm5", "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf");
            Assert.True(File.Exists(optPath));
            Assert.False(File.Exists(origPath), "Original GGUF should be cleaned up after verified E5 swap.");
            Assert.Equal("MiniCPM5-C2", GgufInspector.Inspect(optPath).Name);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public async Task Download_CancelledMidE5Quantize_CleansTempFileAndPreservesOriginal()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"mnemo_dl_{Guid.NewGuid():N}");
        try
        {
            string tmpGguf = Path.Combine(dir, "seed.gguf");
            ModelPlanningTests.WriteSyntheticGguf(tmpGguf);
            var payload = await File.ReadAllBytesAsync(tmpGguf);
            File.Delete(tmpGguf);

            using var http = new HttpClient(new RangeMockHandler(payload));
            var spec = MakeSingleFileSpec("minicpm5", payload, supportsE5: true);
            using var cts = new CancellationTokenSource();

            var dl = new ModelDownloader(
                http,
                freeSpaceProvider: _ => 50L * 1024 * 1024 * 1024,
                quantizeRunner: (_, args, _, _) =>
                {
                    string dst = args.First(a => a.EndsWith(".e5tmp.gguf", StringComparison.OrdinalIgnoreCase));
                    File.WriteAllBytes(dst, new byte[] { 1, 2, 3, 4 }); // partial corrupt output
                    throw new OperationCanceledException();
                });

            await Assert.ThrowsAsync<OperationCanceledException>(() =>
                dl.DownloadAndOptimizeAsync(spec, dir, "quantize.exe", optimizeE5: true, threads: 4,
                    new Progress<DownloadProgress>(), cts.Token));

            string origPath = Path.Combine(dir, "minicpm5", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
            string tmpOut = Path.Combine(dir, "minicpm5", "MiniCPM5-15B-A2.5B-Q4_K_exps.e5tmp.gguf");
            Assert.True(File.Exists(origPath));
            Assert.False(File.Exists(tmpOut), "Cancelled E5 temp file must be deleted.");
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    private sealed class TruncatedEofHandler : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            // Server advertises 10000 bytes Content-Length, but stream ends cleanly after 100 bytes
            var stream = new MemoryStream(new byte[100]);
            var content = new StreamContent(stream);
            content.Headers.ContentLength = 10000;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = content });
        }
    }

    [Fact]
    public async Task Download_TruncatedCleanEof_LeavesPartFileAndThrowsIOException()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"mnemo_dl_{Guid.NewGuid():N}");
        try
        {
            using var http = new HttpClient(new TruncatedEofHandler());
            var spec = MakeSingleFileSpec("minicpm5", new byte[10000], supportsE5: false);
            var dl = new ModelDownloader(http, freeSpaceProvider: _ => 50L * 1024 * 1024 * 1024);

            await Assert.ThrowsAsync<IOException>(() =>
                dl.DownloadAndOptimizeAsync(spec, dir, "quantize.exe", optimizeE5: false, threads: 4,
                    new Progress<DownloadProgress>(), CancellationToken.None));

            string finalPath = Path.Combine(dir, "minicpm5", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
            string partPath = finalPath + ".part";
            Assert.False(File.Exists(finalPath), "Truncated stream must NOT be moved to final .gguf");
            Assert.True(File.Exists(partPath), "Partial bytes must remain in .part for resume");
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }
}
