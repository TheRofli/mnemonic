using System.Net;
using System.Net.Sockets;
using System.Text;
using Mnemonic.App.Core;
using Xunit;

namespace Mnemonic.Tests;

public sealed class EngineAndChatTests
{
    private sealed class SseMockHandler : HttpMessageHandler
    {
        private readonly string _sseBody;

        public SseMockHandler(string sseBody) => _sseBody = sseBody;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            var resp = new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(_sseBody, Encoding.UTF8, "text/event-stream"),
            };
            return Task.FromResult(resp);
        }
    }

    [Fact]
    public void UiJitterMonitor_ComputeStats_ComputesPercentilesAndDrops()
    {
        var stats = UiJitterMonitor.ComputeStats(new[] { 5.0, 5.1, 6.0, 17.2, 22.0 });
        Assert.Equal(5, stats.NTicks);
        Assert.Equal(6.0, stats.P50Ms);
        Assert.Equal(22.0, stats.MaxMs);
        Assert.Equal(2, stats.Over16Ms);
        Assert.True(stats.P99Ms >= 17.2);
    }

    [Fact]
    public void EngineManager_TryParseLiveLine_ParsesV541Format()
    {
        const string line = "[moe-ssd LIVE] toks=64.0 hit_pf=91.4% main_hit=74.2% wait=8.35ms ssd=12.4MiB/t";
        Assert.True(EngineManager.TryParseLiveLine(line, out double hitPf, out double waitMs, out double ssdMib));
        Assert.Equal(91.4, hitPf, 2);
        Assert.Equal(8.35, waitMs, 2);
        Assert.Equal(12.4, ssdMib, 2);
        Assert.False(EngineManager.TryParseLiveLine("unrelated stderr line", out _, out _, out _));
    }

    [Fact]
    public void EngineManager_TryParseTimings_ParsesLlamaCliOutput()
    {
        const string txt = "done\n[ Prompt: 245.3 t/s | Generation: 20.14 t/s ]\nExiting...";
        Assert.True(EngineManager.TryParseTimings(txt, out double promptTps, out double genTps));
        Assert.Equal(245.3, promptTps, 2);
        Assert.Equal(20.14, genTps, 2);
    }

    [Fact]
    public void EngineManager_IsPortAvailable_DetectsOccupiedPort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int occupiedPort = ((IPEndPoint)listener.LocalEndpoint).Port;
        Assert.False(EngineManager.IsPortAvailable(occupiedPort));
    }

    [Fact]
    public void ChatSessionService_ParseSseLines_HandlesContentReasoningMalformedAndDone()
    {
        var lines = new[]
        {
            "",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan \"}}],\"timings\":{\"predicted_per_second\":18.42}}",
            "data: {broken json",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}",
            "data: [DONE]",
        };

        var parsed = ChatSessionService.ParseSseLines(lines).ToList();
        Assert.Equal(4, parsed.Count);
        Assert.Equal("plan ", parsed[0].Reasoning);
        Assert.Equal(18.4, parsed[0].ServerTps);
        Assert.Null(parsed[0].Content);
        Assert.Equal("Hello", parsed[1].Content);
        Assert.Equal(" world", parsed[2].Content);
        Assert.True(parsed[3].Done);
    }

    [Fact]
    public async Task ChatSessionService_SendAsync_StreamsFromMockServerAndRetainsHistory()
    {
        var sse = string.Join("\n", new[]
        {
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step1\"}}]}",
            "",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hi \"}}]}",
            "",
            "data: {\"choices\":[{\"delta\":{\"content\":\"there!\"}}]}",
            "",
            "data: [DONE]",
            "",
        });

        using var http = new HttpClient(new SseMockHandler(sse));
        var svc = new ChatSessionService(http);
        var deltas = new List<ChatDeltaEvent>();
        svc.DeltaReceived += d => deltas.Add(d);

        await svc.SendAsync("Say hi", "You are helpful.", 11435, "MiniCPM5");

        Assert.False(svc.IsGenerating);
        Assert.Equal(2, svc.Messages.Count);
        Assert.Equal("user", svc.Messages[0].Role);
        Assert.Equal("Say hi", svc.Messages[0].Content);
        Assert.Equal("assistant", svc.Messages[1].Role);
        Assert.Equal("Hi there!", svc.Messages[1].Content);
        Assert.Equal("step1", svc.Messages[1].Reasoning);
        Assert.False(svc.Messages[1].IsStreaming);
        Assert.Contains(deltas, d => d.Done);
    }

    [Fact]
    public async Task EngineManager_RunBenchmarkAsync_ThrowsOnNonZeroExitInsteadOfReportingZeroTps()
    {
        var tmpDir = Path.Combine(Path.GetTempPath(), $"mnemo_bnc_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tmpDir);
        try
        {
            // cmd.exe /c exit 1 via a real failing binary (cmd.exe with bad args fails fast)
            string fakeCli = Path.Combine(Environment.SystemDirectory, "where.exe"); // exits non-zero on bogus llama flags!
            var host = new HardwareInfo("Test CPU", 6, 12, 16, 10, 30, "DDR4", 3200, @"D:\", 100, false);
            var info = new GgufModelInfo(
                Path: Path.Combine(tmpDir, "m.gguf"), SplitFiles: new[] { Path.Combine(tmpDir, "m.gguf") },
                Arch: "minicpm5_moe", Name: "Fake", NLayer: 1, NEmbd: 64, NExperts: 2, KTrain: 1, FfnExpDim: 64,
                NKvHeads: 1, HeadDim: 64, TotalBytes: 1000, RoutedBytes: 500, DenseBytes: 500, LazyBytes: 0,
                BlkNextnBytes: 0, ActiveBytesPerTok: 500, HasRouterBias: false, HasAttnNorm: true, KvQ84kBytes: 1000);
            // v8.1.2: the benchmark runs llama-server (the chat engine), so the failing binary stands in for the server
            var plan = RunPlanCalculator.Compute(info, host, 4.0, "lossless", 4096, null, tmpDir) with { BinaryServerPath = fakeCli };

            using var mgr = new EngineManager();
            await Assert.ThrowsAsync<InvalidOperationException>(() =>
                mgr.RunBenchmarkAsync(plan, 32, "hello", null, CancellationToken.None));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }
}
