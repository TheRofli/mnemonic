using System.Text.Json;

namespace Mnemonic.App.Core;

public sealed class AppSettings
{
    public const int DefaultApiPort = 11435;
    public const int DefaultContextSize = 4096;

    public string ModelsDir { get; set; } = "";
    public string SelectedModelId { get; set; } = "minicpm5";
    public double RamTargetGib { get; set; } = 0.0; // 0 = auto
    public string Mode { get; set; } = "lossless"; // "lossless" | "balanced"
    public int ContextSize { get; set; } = DefaultContextSize;
    public int ApiPort { get; set; } = DefaultApiPort;
    public bool MinimizeToTray { get; set; } = true;
    public bool StartMinimized { get; set; } = true;
    public int? ThreadsOverride { get; set; } = null;
    public List<string> CustomGgufPaths { get; set; } = new();
    public bool MnemeKvEnabled { get; set; } = false; // Reserved extension point for future mneme-kv integration

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
    };

    public static int ValidatePort(int port) =>
        (port >= 1024 && port <= 65535) ? port : DefaultApiPort;

    public static string ValidateMode(string? mode) =>
        string.Equals(mode, "balanced", StringComparison.OrdinalIgnoreCase) ? "balanced" : "lossless";

    public static int ValidateContextSize(int ctx) =>
        (ctx >= 512 && ctx <= 131072) ? ctx : DefaultContextSize;

    public void Normalize()
    {
        ApiPort = ValidatePort(ApiPort);
        Mode = ValidateMode(Mode);
        ContextSize = ValidateContextSize(ContextSize);
        if (RamTargetGib < 0 || double.IsNaN(RamTargetGib) || double.IsInfinity(RamTargetGib))
        {
            RamTargetGib = 0.0;
        }
        SelectedModelId = string.IsNullOrWhiteSpace(SelectedModelId) ? "minicpm5" : SelectedModelId.Trim();
        CustomGgufPaths ??= new List<string>();
        CustomGgufPaths = CustomGgufPaths.Where(p => !string.IsNullOrWhiteSpace(p)).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        MnemeKvEnabled = false; // v1 non-goal: keep reserved flag off
    }

    public static AppSettings Load(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                var json = File.ReadAllText(path);
                var cfg = JsonSerializer.Deserialize<AppSettings>(json, JsonOpts);
                if (cfg != null)
                {
                    cfg.Normalize();
                    return cfg;
                }
            }
        }
        catch
        {
            // Recover cleanly to defaults on corrupt/truncated JSON
        }
        var def = new AppSettings();
        def.Normalize();
        return def;
    }

    public void Save(string path)
    {
        Normalize();
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }
        var tmp = path + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(this, JsonOpts));
        File.Move(tmp, path, overwrite: true);
    }
}
