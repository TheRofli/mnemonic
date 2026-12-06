using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Mnemonic.App.Core;

public sealed record UiJitterStats(
    int NTicks,
    double P50Ms,
    double P99Ms,
    double MaxMs,
    int Over16Ms
);

public sealed class UiJitterMonitor : IDisposable
{
    private readonly List<double> _deltas = new();
    private CancellationTokenSource? _cts;
    private Thread? _thread;

    public void Start()
    {
        Stop();
        _deltas.Clear();
        _cts = new CancellationTokenSource();
        var token = _cts.Token;
        _thread = new Thread(() => RunLoop(token))
        {
            IsBackground = true,
            Name = "MnemonicUiJitterSampler",
        };
        _thread.Start();
    }

    public UiJitterStats Stop()
    {
        if (_cts != null)
        {
            _cts.Cancel();
            _thread?.Join(2000);
            _cts.Dispose();
            _cts = null;
            _thread = null;
        }
        return ComputeStats(_deltas);
    }

    public static UiJitterStats ComputeStats(IReadOnlyList<double> deltasMs)
    {
        if (deltasMs == null || deltasMs.Count == 0)
        {
            return new UiJitterStats(0, 0.0, 0.0, 0.0, 0);
        }
        var sorted = deltasMs.OrderBy(x => x).ToArray();
        int n = sorted.Length;
        double p50 = sorted[(int)(0.50 * (n - 1))];
        double p99 = sorted[(int)(0.99 * (n - 1))];
        double max = sorted[n - 1];
        int over = sorted.Count(x => x > 16.6);
        return new UiJitterStats(
            NTicks: n,
            P50Ms: Math.Round(p50, 2),
            P99Ms: Math.Round(p99, 2),
            MaxMs: Math.Round(max, 2),
            Over16Ms: over
        );
    }

    private void RunLoop(CancellationToken ct)
    {
        timeBeginPeriod(1);
        try
        {
            var sw = new Stopwatch();
            while (!ct.IsCancellationRequested)
            {
                sw.Restart();
                Thread.Sleep(5);
                sw.Stop();
                _deltas.Add(sw.Elapsed.TotalMilliseconds);
            }
        }
        finally
        {
            timeEndPeriod(1);
        }
    }

    public void Dispose() => Stop();

    [DllImport("winmm.dll")]
    private static extern uint timeBeginPeriod(uint uPeriod);

    [DllImport("winmm.dll")]
    private static extern uint timeEndPeriod(uint uPeriod);
}
