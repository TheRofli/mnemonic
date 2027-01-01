using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Mnemonic.App.Core;

/// <summary>
/// v9.6: what a launch plan is asked to do differently from the planner's rules. Every value left at its default keeps the plan's
/// own. None of them changes the weights or the answers: a draft is checked by the model itself, the rest is placement and batches.
/// </summary>
public sealed record PlanOverrides(
    string? Draft = null,      // "ngram" (no draft model), "mtp" (the model's own draft block), "file" (a drafter next to it); null = the plan's
    int DraftN = 0,            // tokens drafted per step
    int Ubatch = 0,            // prompt batch
    int Threads = 0,
    bool Fit = false)          // none of mnemonic's own placement: llama.cpp fits the model into the free memory itself
{
    [JsonIgnore] public bool IsEmpty => Draft == null && DraftN == 0 && Ubatch == 0 && Threads == 0 && !Fit;
}

/// <summary>One measured launch plan: generation and prompt speed, and the length of a usual turn.</summary>
public sealed record TuneMeasure(string Name, double GenTps, double PromptTps, double TurnSec, string Note = "");

/// <summary>v9.6: what this PC measured for one model: the planner's own plan, and the best change to it, if one was found.</summary>
public sealed record Recipe(
    string Key,
    string Model,
    PlanOverrides? Overrides,
    TuneMeasure? Base,         // the planner's own plan
    TuneMeasure? Best,         // the plan with Overrides (equal to Base when nothing beat it)
    IReadOnlyList<TuneMeasure>? Tried = null,
    string Date = "",
    bool Tuned = false);       // the tuner ran to its end; false: only a benchmark's measurement

/// <summary>
/// v9.6: the recipes of this PC (recipes.json next to settings.json), keyed by the model file, the hardware, the engine and the
/// mode. Another card, driver-visible VRAM size, engine or context is another key, so an old recipe is never applied silently.
/// </summary>
public sealed class RecipeStore
{
    private const int MaxRecipes = 200;
    private readonly object _gate = new();
    private readonly string? _path;
    private readonly Dictionary<string, Recipe> _items = new(StringComparer.Ordinal);

    public static string DefaultPath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "mnemonic", "recipes.json");

    /// <param name="path">null: in memory only.</param>
    public RecipeStore(string? path)
    {
        _path = path;
        if (path == null || !File.Exists(path)) return;
        try
        {
            foreach (var r in JsonSerializer.Deserialize<List<Recipe>>(File.ReadAllText(path)) ?? new())
                if (!string.IsNullOrEmpty(r.Key)) _items[r.Key] = r;
        }
        catch { /* an unreadable file is started again; the planner's rules need none of it */ }
    }

    /// <summary>The key of a model on this PC with this engine, mode and context.</summary>
    public static string KeyOf(GgufModelInfo info, HardwareInfo host, GpuInfo? gpu, string engineVersion, bool overload, int ctx)
    {
        string model = info.Fingerprint.Length > 0 ? info.Fingerprint : $"{info.Arch}-{info.TotalBytes}";
        string raw = string.Join('|', model, host.CpuName, Math.Round(host.TotalRamGib), gpu?.Name ?? "no gpu", (gpu?.TotalMib ?? 0) / 256,
            engineVersion, overload ? "overload" : "safe", ctx);
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(raw)))[..20];
    }

    public Recipe? Find(string key) { lock (_gate) return _items.GetValueOrDefault(key); }

    /// <summary>A tuned recipe, or a benchmark's numbers: these never replace what the tuner found.</summary>
    public void Put(Recipe r)
    {
        lock (_gate)
        {
            if (!r.Tuned && _items.TryGetValue(r.Key, out var old) && old.Tuned)
                r = old with { Best = r.Best ?? old.Best, Date = r.Date };
            _items[r.Key] = r;
            Save();
        }
    }

    public bool Remove(string key)
    {
        lock (_gate)
        {
            if (!_items.Remove(key)) return false;
            Save();
            return true;
        }
    }

    private void Save()
    {
        if (_path == null) return;
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
            var keep = _items.Values.OrderByDescending(r => r.Date, StringComparer.Ordinal).Take(MaxRecipes).ToList();
            string tmp = _path + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(keep, new JsonSerializerOptions
            {
                WriteIndented = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            }));
            File.Move(tmp, _path, overwrite: true);
        }
        catch { /* a recipe that could not be saved still serves this session */ }
    }
}
