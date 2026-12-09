using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace Mnemonic.App.Core;

/// <summary>
/// GPU IdleBoost (v6.7): GPU Assist borrows the GPU only while it is not needed for anything else.
/// While a fullscreen game/3D app runs, or the user is working in another app (input within the last
/// <see cref="IdleBoost.IdleThresholdMs"/>), the engine is told to stop streaming weights through the GPU
/// (POST /mnemo/gpu {"enabled":false}): its GPU compute buffers are freed at once and prompts run on the CPU.
/// After the idle threshold, or while the user is in mnemonic's own window (chatting), the GPU is used again.
/// The switch happens between two engine batches, so a request in flight never breaks; it just changes device.
/// </summary>
public static class GpuIdleBoost
{
    public const int PollMs = 250;

    [DllImport("shell32.dll")]
    private static extern int SHQueryUserNotificationState(out int state);

    [DllImport("user32.dll")]
    private static extern IntPtr GetForegroundWindow();

    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint processId);

    // QUERY_USER_NOTIFICATION_STATE: 2 = QUNS_BUSY (fullscreen app), 3 = QUNS_RUNNING_D3D_FULL_SCREEN, 4 = presentation mode,
    // 7 = QUNS_APP (fullscreen store app)
    public static bool IsFullscreenState(int state) => state is 2 or 3 or 4 or 7;

    public static bool FullscreenAppRunning()
    {
        try
        {
            return SHQueryUserNotificationState(out int s) == 0 && IsFullscreenState(s);
        }
        catch
        {
            return false;
        }
    }

    public static bool ForegroundIsThisApp()
    {
        try
        {
            IntPtr h = GetForegroundWindow();
            if (h == IntPtr.Zero) return false;
            GetWindowThreadProcessId(h, out uint pid);
            return pid == (uint)Environment.ProcessId;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>Pure decision function (unit-tested).</summary>
    public static bool ShouldUseGpu(bool gpuIdleBoost, bool fullscreenApp, bool foregroundIsThisApp, long idleMs,
        int thresholdMs = IdleBoost.IdleThresholdMs)
    {
        if (!gpuIdleBoost) return true;              // the user gave the GPU to mnemonic for good
        if (fullscreenApp) return false;             // a game / fullscreen 3D app owns the GPU
        return foregroundIsThisApp || idleMs >= thresholdMs;
    }

    public static async Task RunAsync(Process proc, int port, Func<bool> gpuIdleBoost, Action<bool>? onChange,
        HttpClient http, CancellationToken ct)
    {
        bool? applied = null; // the engine starts with weight streaming on
        int failures = 0;
        try
        {
            while (!ct.IsCancellationRequested)
            {
                if (proc.HasExited) return;
                bool want = ShouldUseGpu(gpuIdleBoost(), FullscreenAppRunning(), ForegroundIsThisApp(), IdleBoost.UserIdleMs());
                if (applied != want)
                {
                    try
                    {
                        using var content = new StringContent(want ? "{\"enabled\":true}" : "{\"enabled\":false}", Encoding.UTF8, "application/json");
                        using var resp = await http.PostAsync($"http://127.0.0.1:{port}/mnemo/gpu", content, ct).ConfigureAwait(false);
                        if (resp.IsSuccessStatusCode)
                        {
                            applied = want;
                            failures = 0;
                            onChange?.Invoke(want);
                        }
                        else if (++failures >= 3)
                        {
                            return; // an engine without the GPU gate: nothing to steer
                        }
                    }
                    catch (OperationCanceledException)
                    {
                        return;
                    }
                    catch
                    {
                        if (++failures >= 20) return;
                    }
                }
                await Task.Delay(PollMs, ct).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
        }
    }
}
