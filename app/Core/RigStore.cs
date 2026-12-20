using System.Text.Json;

namespace Mnemonic.App.Core;

/// <summary>
/// v9.0 Analyze system: the last measured calibration of this machine (rig.json next to settings.json). The planner reads the
/// measured RAM bandwidth from it instead of guessing it from the DDR speed (a 16 GB DDR4-2933 laptop measured 12 GB/s where
/// the guess said 28).
/// </summary>
public static class RigStore
{
    private static readonly object Gate = new();
    private static RigCalibration? _current;
    private static bool _loaded;

    public static string DefaultPath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "mnemonic", "rig.json");

    /// <summary>Overrides the file location (tests).</summary>
    public static string? PathOverride { get; set; }

    private static string FilePath => PathOverride ?? DefaultPath;

    public static RigCalibration? Current
    {
        get
        {
            lock (Gate)
            {
                if (!_loaded)
                {
                    _loaded = true;
                    _current = TryLoad(FilePath);
                }
                return _current;
            }
        }
    }

    /// <summary>Replaces the calibration in memory (and on disk unless <paramref name="persist"/> is false).</summary>
    public static void Set(RigCalibration? rig, bool persist = true)
    {
        lock (Gate)
        {
            _current = rig;
            _loaded = true;
        }
        if (!persist || rig == null) return;
        try
        {
            string path = FilePath;
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            string tmp = path + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(rig, new JsonSerializerOptions { WriteIndented = true }));
            File.Move(tmp, path, overwrite: true);
        }
        catch { /* a calibration that could not be saved still serves this session */ }
    }

    public static void Reset()
    {
        lock (Gate)
        {
            _current = null;
            _loaded = false;
        }
    }

    public static RigCalibration? TryLoad(string path)
    {
        try
        {
            if (!File.Exists(path)) return null;
            return JsonSerializer.Deserialize<RigCalibration>(File.ReadAllText(path));
        }
        catch
        {
            return null;
        }
    }

    /// <summary>Best measured read bandwidth with ordinary scheduling (GB/s), or 0 when this machine was not analyzed.</summary>
    public static double MeasuredRamGbs(RigCalibration? rig)
    {
        if (rig?.RamBandwidth == null) return 0.0;
        // v9.3.3: a reading above what the memory can deliver is a broken one (330.6 GB/s on dual-channel DDR4-2933, whose
        // peak is 46.9): it is skipped, also in a calibration saved by an older version
        double peak = RigCalibrator.TheoreticalPeakGbs(rig.Modules, rig.ChannelsGuess);
        double best = 0.0;
        foreach (var p in rig.RamBandwidth)
        {
            if (p.EcoQoS || (peak > 0 && p.GBps > peak * RigCalibrator.PeakTolerance)) continue;
            if (p.GBps > best) best = p.GBps;
        }
        return best;
    }
}
