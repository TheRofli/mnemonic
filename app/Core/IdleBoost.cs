using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Mnemonic.App.Core;

/// <summary>
/// Idle-aware boost for the zero-lag process policy (v6.6).
/// The zero-lag policy (EngineManager.ApplyZeroLagProcessPolicy) keeps the engine on the upper half of the cores and in
/// EcoQoS so the desktop never stutters while the user works. UI lag only matters while someone is using the PC; when
/// there has been no keyboard/mouse input for <see cref="IdleThresholdMs"/> (typically: the user is waiting for an agent
/// to finish), the engine gets every core and full clocks. The first input restores the zero-lag policy within one poll.
/// Batch threads (-tb) are sized to the narrow mask, so neither state oversubscribes the CPUs.
/// Toggle: CFG -> IdleBoost (on by default). MNEMONIC_IDLE_BOOST=0 disables it entirely.
/// </summary>
public static class IdleBoost
{
    public const int IdleThresholdMs = 4000;
    public const int PollMs = 150;

    [StructLayout(LayoutKind.Sequential)]
    private struct LASTINPUTINFO
    {
        public uint cbSize;
        public uint dwTime;
    }

    [DllImport("user32.dll")]
    private static extern bool GetLastInputInfo(ref LASTINPUTINFO plii);

    public static bool EnabledByEnvironment =>
        !string.Equals(Environment.GetEnvironmentVariable("MNEMONIC_IDLE_BOOST"), "0", StringComparison.Ordinal);

    /// <summary>Milliseconds since the last keyboard/mouse input in this session (0 if unknown).</summary>
    public static long UserIdleMs()
    {
        try
        {
            var li = new LASTINPUTINFO { cbSize = (uint)Marshal.SizeOf<LASTINPUTINFO>() };
            if (!GetLastInputInfo(ref li)) return 0;
            return unchecked((uint)Environment.TickCount - li.dwTime);
        }
        catch
        {
            return 0;
        }
    }

    /// <summary>Pure decision function (unit-tested): boost only after a full idle threshold, drop it on any input.</summary>
    public static bool ShouldBoost(long idleMs, int thresholdMs = IdleThresholdMs) => idleMs >= thresholdMs;

    public static nint FullMask(int logicalCores) =>
        logicalCores >= 64 ? unchecked((nint)ulong.MaxValue) : unchecked((nint)((1UL << Math.Max(1, logicalCores)) - 1UL));

    public static async Task RunAsync(Process proc, EngineRunPlan plan, Func<bool> enabled, Action<bool>? onChange, CancellationToken ct)
    {
        if (!EnabledByEnvironment) return;
        nint narrow = HardwareProbe.ComputeBackgroundAffinityMask(plan.Host.PhysicalCores, plan.Host.LogicalCores, plan.Threads);
        if (narrow == 0) return; // no zero-lag mask on this CPU: nothing to lift
        nint full = FullMask(plan.Host.LogicalCores);
        bool boosted = false;
        try
        {
            while (!ct.IsCancellationRequested)
            {
                if (proc.HasExited) return;
                bool want = enabled() && ShouldBoost(UserIdleMs());   // switched off in CFG -> back to zero-lag at once
                if (want != boosted)
                {
                    try
                    {
                        proc.ProcessorAffinity = want ? full : narrow;
                        Win32JobObject.SetEcoQoS(proc, enabled: !want);
                        boosted = want;
                        onChange?.Invoke(boosted);
                    }
                    catch { }
                }
                await Task.Delay(PollMs, ct).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) { }
        catch { }
        finally
        {
            if (boosted)
            {
                try { if (!proc.HasExited) { proc.ProcessorAffinity = narrow; Win32JobObject.SetEcoQoS(proc, enabled: true); } } catch { }
            }
        }
    }
}
