using System.Text.Json;

namespace Mnemonic.App.Core;

/// <summary>
/// v9.2.2: one model's chat sampling as the user set it. A model without an entry chats with its own recommended sampling
/// (general.sampling.* in its GGUF), and a model that gives none with the app-wide values.
/// </summary>
public sealed class ChatSamplingPreset
{
    public double Temperature { get; set; } = 0.60;
    public double TopP { get; set; } = 0.95;
    public double MinP { get; set; } = 0.05;
    public int TopK { get; set; } = 0; // 0 = the engine's default
    public double RepeatPenalty { get; set; } = 1.00;

    public ChatSamplingPreset Clone() => (ChatSamplingPreset)MemberwiseClone();

    public void Normalize()
    {
        Temperature = AppSettings.ValidateChatTemperature(Temperature);
        TopP = AppSettings.ValidateChatTopP(TopP);
        MinP = AppSettings.ValidateChatMinP(MinP);
        TopK = AppSettings.ValidateChatTopK(TopK);
        RepeatPenalty = AppSettings.ValidateChatRepeatPenalty(RepeatPenalty);
    }
}

public sealed class ModelProfile
{
    public string? Quant { get; set; }
    public double RamTargetGib { get; set; }
    public double OverloadRamGib { get; set; } // v9.4.4: OVERLOAD's RAM slider (0 = the planner's choice)
    public int? OverloadVramCapMib { get; set; } // v9.8.1: OVERLOAD's VRAM slider (0 = the whole card, null = from before this version)
    public string? Mode { get; set; }
    public int ContextSize { get; set; }
    public bool? GpuEnabled { get; set; }
    public int? GpuPreset { get; set; }

    public void Normalize(string modelId)
    {
        if (!string.IsNullOrWhiteSpace(Quant))
        {
            string v = AppSettings.ValidateQuant(Quant);
            bool isDenseGpu = string.Equals(modelId, "nanbeige43", StringComparison.OrdinalIgnoreCase);
            Quant = isDenseGpu ? (v is "gpu" or "cpu" ? v : "gpu") : (v is "q2" or "q3" or "q4" ? v : "q4");
        }
        else
        {
            Quant = null;
        }
        if (RamTargetGib < 0 || double.IsNaN(RamTargetGib) || double.IsInfinity(RamTargetGib))
        {
            RamTargetGib = 0.0;
        }
        if (OverloadRamGib < 0 || double.IsNaN(OverloadRamGib) || double.IsInfinity(OverloadRamGib))
        {
            OverloadRamGib = 0.0;
        }
        if (OverloadVramCapMib is < 0 or > 1 << 20)
        {
            OverloadVramCapMib = 0;
        }
        if (!string.IsNullOrWhiteSpace(Mode))
        {
            Mode = AppSettings.ValidateUserMode(Mode);
        }
        else
        {
            Mode = null;
        }
        if (ContextSize != 0)
        {
            ContextSize = AppSettings.ValidateContextSize(ContextSize);
        }
        if (GpuPreset.HasValue)
        {
            GpuPreset = AppSettings.ValidateGpuPreset(GpuPreset.Value);
        }
    }
}

public sealed class AppSettings
{
    public const string AppVersion = "v9.8.1";
    // the engine the app ships: our core (expert cache, layer hybrid, mnemo-kv, MTP drafting) on llama.cpp
    public const string EngineName = "mnemonic (engine) 1.0.7";
    /// <summary>v9.3.1: the upstream llama.cpp commit the engine is built on, and its date.</summary>
    public const string EngineBase = "llama.cpp 752103e95";
    public const string EngineBaseDate = "2026-12-18";
    public const string GitHubRepo = "TheRofli/mnemonic";
    public const int DefaultApiPort = 11435;
    public const int DefaultContextSize = 4096;

    public string ModelsDir { get; set; } = "";
    public string SelectedModelId { get; set; } = "minicpm5";
    public double RamTargetGib { get; set; } = 0.0; // 0 = auto
    public string Mode { get; set; } = "lossless"; // "lossless" | "balanced" | "turbo"
    public int ContextSize { get; set; } = DefaultContextSize;
    public int ApiPort { get; set; } = DefaultApiPort;
    public bool AutoE5 { get; set; } = true;
    public bool IdleBoost { get; set; } = true; // lift the zero-lag core mask + EcoQoS while the PC is idle
    public bool GpuEnabled { get; set; } = false; // GPU Assist (Vulkan): off by default, the CPU path stays the reference
    public int GpuVramMb { get; set; } = 0; // v6.7 VRAM slider (no longer used since the v6.8 presets)
    public int GpuPreset { get; set; } = 1; // GPU Assist preset: 0 lite, 1 prompt, 2 generation, 3 max
    public int GpuVramCapMib { get; set; } = 0; // VRAM the engine really got on this PC when it last overflowed (0 = none)
    public DateTime GpuVramCapUtc { get; set; } = DateTime.MinValue; // the cap is re-measured after a day
    public string GpuVramCapVersion { get; set; } = ""; // v9.3.4: the app version that learned the cap
    public bool GpuIdleBoost { get; set; } = true; // GPU IdleBoost: give the VRAM back while the user is at the PC
    public Dictionary<string, string> ModelQuants { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public bool MinimizeToTray { get; set; } = true;
    public bool StartMinimized { get; set; } = true;
    public int? ThreadsOverride { get; set; } = null;
    public List<string> CustomGgufPaths { get; set; } = new();

    /// <summary>v9.6: models (with the engine version and the mode) that start only with llama.cpp's own placement.</summary>
    public HashSet<string> PlainModels { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    public bool MnemoKvEnabled { get; set; } = true;
    public double MnemoKvRamFraction { get; set; } = 0.20; // 0.20 = 20% RAM / 80% NVMe; 1.0 = Pure-RAM Sparse
    public bool SetupCompleted { get; set; } = false;
    public string Theme { get; set; } = "classic"; // "classic" | "vibe"
    public bool OverloadMode { get; set; } = false; // v8.0 OVERLOAD: lift 16 GB VRAM/RAM ceilings while keeping all mnemonic optimizations ON
    public string SecondaryModelsDir { get; set; } = ""; // Phase 0 Dual-NVMe LLAMA_SPLIT_PATH_MAP secondary drive root
    public double AccelBudgetGib { get; set; } = 16.0; // v9.2.0 second-drive accelerator: GiB of experts copied there at most
    public Dictionary<string, ModelProfile> ModelProfiles { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    // v9.7: tune a model for this PC right after its download (about four minutes, can be stopped)
    public bool AutoTune { get; set; } = true;
    // v9.0 OVERLOAD VRAM slider: the most VRAM the model may take in OVERLOAD (0 = all the card can give)
    public int OverloadVramCapMib { get; set; } = 0;
    // v9.4.4 OVERLOAD RAM slider: the RAM the model may take in OVERLOAD (0 = the planner's choice); the rest of its experts
    // are read from the SSD, which the SSD slider shows. Kept per model in its OVERLOAD profile.
    public double OverloadRamGib { get; set; } = 0.0;

    // v8.0.8: Code-safe chat sampling defaults (rep=1.00, code-safe DRY, optional reasoning budget OFF by default)
    public double ChatTemperature { get; set; } = 0.60;
    public double ChatTopP { get; set; } = 0.95;
    public double ChatMinP { get; set; } = 0.05;
    public double ChatRepeatPenalty { get; set; } = 1.00;
    public bool ChatAntiLoop { get; set; } = true;
    // v8.1.1: ban CJK tokens unless the user writes CJK (MiniCPM/Qwen/Nanbeige bases drift into Chinese)
    public bool ChatBlockCjk { get; set; } = true;
    public int ChatReasoningBudget { get; set; } = 0; // 0 = Off / unlimited (opt-in cap for <think> tokens)
    public string ChatSystemPrompt { get; set; } = "You are a concise, technically accurate assistant.";
    // v9.2.2: the user's own sampling per model (absent: the model's recommended sampling, see EffectiveChatSampling)
    public Dictionary<string, ChatSamplingPreset> ChatSamplingByModel { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// v9.2.2: the sampling a model chats with: the user's own for it, else what its GGUF recommends (general.sampling.*:
    /// mneme-1 T 1.0 / top-p 0.95, its card adds min-p 0; Qwen4 and Qwen3.8 T 1.0 / top-p 0.95 / top-k 20; Nanbeige4.3
    /// T 0.6 / top-p 0.95 / top-k 20), else the app-wide values. Before v9.2.2 every model chatted with T 0.6 / min-p 0.05,
    /// whatever its authors recommend.
    /// </summary>
    public ChatSamplingPreset EffectiveChatSampling(string? modelId, GgufModelInfo? info, out string source)
    {
        if (!string.IsNullOrWhiteSpace(modelId) && ChatSamplingByModel != null
            && ChatSamplingByModel.TryGetValue(modelId, out var own) && own != null)
        {
            source = "custom";
            var c = own.Clone();
            c.Normalize();
            return c;
        }
        var rec = RecommendedChatSampling(info);
        if (rec != null)
        {
            source = "model";
            return rec;
        }
        source = "app";
        return new ChatSamplingPreset
        {
            Temperature = ChatTemperature, TopP = ChatTopP, MinP = ChatMinP, TopK = 0, RepeatPenalty = ChatRepeatPenalty,
        };
    }

    /// <summary>The model's own recommended sampling from its GGUF (null when it gives no temperature).</summary>
    public static ChatSamplingPreset? RecommendedChatSampling(GgufModelInfo? info)
    {
        if (info == null || !(info.SamplingTemp > 0)) return null;
        var p = new ChatSamplingPreset
        {
            Temperature = info.SamplingTemp,
            TopP = info.SamplingTopP > 0 ? info.SamplingTopP : 0.95,
            TopK = info.SamplingTopK > 0 ? info.SamplingTopK : 0,
            MinP = 0.0, // the recommendations come with top-p / top-k and no min-p (mneme-1's card: min-p 0)
            RepeatPenalty = 1.00,
        };
        p.Normalize();
        return p;
    }

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
    };

    /// <summary>v9.2: the second-drive accelerator's budget, 2-256 GiB.</summary>
    public static double ValidateAccelBudget(double gib) => double.IsFinite(gib) ? Math.Clamp(gib, 2.0, 256.0) : 16.0;

    public static int ValidatePort(int port) =>
        (port >= 1024 && port <= 65535) ? port : DefaultApiPort;

    /// <summary>The planner's modes: lossless, balanced and turbo (the engine still offers all three).</summary>
    public static string ValidateMode(string? mode) =>
        string.Equals(mode, "turbo", StringComparison.OrdinalIgnoreCase) ? "turbo"
        : (string.Equals(mode, "balanced", StringComparison.OrdinalIgnoreCase) ? "balanced" : "lossless");

    /// <summary>
    /// v9.2.1: the app's two modes, Exact (lossless) and Fast (balanced). Turbo has had no button since v9.0, but a "turbo" saved
    /// by an older version kept running Turbo under the Fast label (mneme-1 Q3 at 32K: Fast "~1% loss, ~34.4 t/s" while the
    /// chart and the speed line showed Turbo's 37.6), so a stored or sent "turbo" opens as Fast.
    /// </summary>
    public static string ValidateUserMode(string? mode) =>
        string.Equals(ValidateMode(mode), "lossless", StringComparison.Ordinal) ? "lossless" : "balanced";

    /// <summary>
    /// v9.3 Mnemonic (Engine): the app runs one mode, Exact. Fast (expert tail-skip, the faster KV cache in OVERLOAD) stays in
    /// the planner and its tests and comes back with the engine work: true brings the button back. The saved mode is kept as
    /// it is, so a user's Fast returns with it.
    /// </summary>
    public const bool FastModeAvailable = false;

    /// <summary>The mode the plans run in: the saved mode while Fast is offered, Exact otherwise.</summary>
    public static string EffectiveMode(string? mode) => FastModeAvailable ? ValidateUserMode(mode) : "lossless";

    public static int ValidateContextSize(int ctx) =>
        (ctx >= 512 && ctx <= 262144) ? ctx : DefaultContextSize;

    public static int ValidateGpuVramMb(int mb) =>
        mb <= 0 ? 0 : Math.Clamp(mb, 128, 262144);

    public static int ValidateGpuPreset(int preset) => preset is >= 0 and <= 3 ? preset : 1;

    /// <summary>The measured VRAM cap while it is fresh (one day), else 0.</summary>
    public int ActiveGpuVramCapMib(DateTime nowUtc) =>
        GpuVramCapMib > 0 && nowUtc - GpuVramCapUtc < TimeSpan.FromDays(1) ? GpuVramCapMib : 0;

    public static double ValidateMnemoKvRamFraction(double frac) =>
        (double.IsNaN(frac) || double.IsInfinity(frac)) ? 0.20 : Math.Round(Math.Clamp(frac, 0.10, 1.0), 2);

    public static double ValidateChatTemperature(double t) =>
        (double.IsNaN(t) || double.IsInfinity(t)) ? 0.60 : Math.Round(Math.Clamp(t, 0.0, 2.0), 2);

    public static double ValidateChatTopP(double p) =>
        (double.IsNaN(p) || double.IsInfinity(p)) ? 0.95 : Math.Round(Math.Clamp(p, 0.05, 1.0), 2);

    public static double ValidateChatMinP(double p) =>
        (double.IsNaN(p) || double.IsInfinity(p)) ? 0.05 : Math.Round(Math.Clamp(p, 0.0, 0.50), 2);

    public static int ValidateChatTopK(int k) => Math.Clamp(k, 0, 200);

    public static double ValidateChatRepeatPenalty(double r) =>
        (double.IsNaN(r) || double.IsInfinity(r)) ? 1.00 : Math.Round(Math.Clamp(r, 1.0, 1.50), 2);

    public static int ValidateChatReasoningBudget(int b) =>
        b <= 0 ? 0 : Math.Clamp(b, 256, 32768);

    public static string SuggestedDefaultModelsDir()
    {
        try
        {
            var d = new DriveInfo(@"D:\");
            if (d.IsReady && d.DriveType == DriveType.Fixed)
            {
                return @"D:\mnemonic-models";
            }
        }
        catch { }
        return Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "mnemonic", "models");
    }

    public static string ValidateTheme(string? theme) =>
        string.Equals(theme, "vibe", StringComparison.OrdinalIgnoreCase) ? "vibe" : "classic";

    public static string ProfileScopeKey(string modelId, bool overload) =>
        (overload ? "overload:" : "safe:") + (modelId ?? "").Trim();

    public ModelProfile? GetProfile(string modelId, bool overload)
    {
        if (string.IsNullOrWhiteSpace(modelId) || ModelProfiles == null) return null;
        return ModelProfiles.TryGetValue(ProfileScopeKey(modelId, overload), out var p) ? p : null;
    }

    public ModelProfile GetOrCreateProfile(string modelId, bool overload)
    {
        ModelProfiles ??= new Dictionary<string, ModelProfile>(StringComparer.OrdinalIgnoreCase);
        string key = ProfileScopeKey(modelId, overload);
        if (!ModelProfiles.TryGetValue(key, out var p) || p == null)
        {
            p = new ModelProfile();
            ModelProfiles[key] = p;
        }
        return p;
    }

    public static string ValidateQuant(string? q) =>
        string.Equals(q, "q3", StringComparison.OrdinalIgnoreCase) ? "q3"
        : string.Equals(q, "q2", StringComparison.OrdinalIgnoreCase) ? "q2" // v9.1: Qwen3.8-Flash-Next UD-Q2_K_XL
        : string.Equals(q, "gpu", StringComparison.OrdinalIgnoreCase) ? "gpu"
        : string.Equals(q, "cpu", StringComparison.OrdinalIgnoreCase) ? "cpu"
        : "q4";

    public string GetModelQuant(string modelId)
    {
        bool isDenseGpu = string.Equals(modelId, "nanbeige43", StringComparison.OrdinalIgnoreCase);
        if (ModelQuants != null && ModelQuants.TryGetValue(modelId, out var q))
        {
            string v = ValidateQuant(q);
            if (isDenseGpu) return v is "gpu" or "cpu" ? v : "gpu";
            return v is "q2" or "q3" or "q4" ? v : "q4";
        }
        return isDenseGpu ? "gpu" : "q4";
    }

    public void Normalize()
    {
        ApiPort = ValidatePort(ApiPort);
        Mode = ValidateUserMode(Mode);
        ContextSize = ValidateContextSize(ContextSize);
        MnemoKvRamFraction = ValidateMnemoKvRamFraction(MnemoKvRamFraction);
        GpuVramMb = ValidateGpuVramMb(GpuVramMb);
        GpuPreset = ValidateGpuPreset(GpuPreset);
        if (GpuVramCapMib < 0) GpuVramCapMib = 0;
        // v9.3.4: a cap learned by another version is measured again (v9.3.3 saved one from a spill that was not one)
        if (GpuVramCapMib > 0 && GpuVramCapVersion != AppVersion)
        {
            GpuVramCapMib = 0;
            GpuVramCapUtc = DateTime.MinValue;
        }
        if (RamTargetGib < 0 || double.IsNaN(RamTargetGib) || double.IsInfinity(RamTargetGib))
        {
            RamTargetGib = 0.0;
        }
        if (OverloadRamGib < 0 || double.IsNaN(OverloadRamGib) || double.IsInfinity(OverloadRamGib))
        {
            OverloadRamGib = 0.0;
        }
        Theme = ValidateTheme(Theme);
        ChatTemperature = ValidateChatTemperature(ChatTemperature);
        ChatTopP = ValidateChatTopP(ChatTopP);
        ChatMinP = ValidateChatMinP(ChatMinP);
        ChatRepeatPenalty = ValidateChatRepeatPenalty(ChatRepeatPenalty);
        ChatReasoningBudget = ValidateChatReasoningBudget(ChatReasoningBudget);
        ChatSystemPrompt ??= "You are a concise, technically accurate assistant.";
        var sampNorm = new Dictionary<string, ChatSamplingPreset>(StringComparer.OrdinalIgnoreCase);
        foreach (var kv in ChatSamplingByModel ?? new())
        {
            if (string.IsNullOrWhiteSpace(kv.Key) || kv.Value == null) continue;
            kv.Value.Normalize();
            sampNorm[kv.Key.Trim()] = kv.Value;
        }
        ChatSamplingByModel = sampNorm;
        SecondaryModelsDir = string.IsNullOrWhiteSpace(SecondaryModelsDir) ? "" : SecondaryModelsDir.Trim();
        SelectedModelId = string.IsNullOrWhiteSpace(SelectedModelId) ? "minicpm5" : SelectedModelId.Trim();
        // v6.9 removed LFM2.5 and v8.0 removed Flint v1.1 from the curated list: migrate cleanly to minicpm5
        if (string.Equals(SelectedModelId, "lfm25", StringComparison.OrdinalIgnoreCase)
            || string.Equals(SelectedModelId, "flint11", StringComparison.OrdinalIgnoreCase))
        {
            SelectedModelId = "minicpm5";
        }
        CustomGgufPaths ??= new List<string>();
        PlainModels = new HashSet<string>((PlainModels ?? new()).Where(p => !string.IsNullOrWhiteSpace(p)).TakeLast(100), StringComparer.OrdinalIgnoreCase);
        CustomGgufPaths = CustomGgufPaths.Where(p => !string.IsNullOrWhiteSpace(p)).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
        var normQ = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (ModelQuants != null)
        {
            foreach (var kv in ModelQuants)
            {
                if (!string.IsNullOrWhiteSpace(kv.Key)) normQ[kv.Key.Trim()] = ValidateQuant(kv.Value);
            }
        }
        ModelQuants = normQ;
        var normP = new Dictionary<string, ModelProfile>(StringComparer.OrdinalIgnoreCase);
        if (ModelProfiles != null)
        {
            foreach (var kv in ModelProfiles)
            {
                if (string.IsNullOrWhiteSpace(kv.Key) || kv.Value == null) continue;
                string rawKey = kv.Key.Trim();
                bool hasScope = rawKey.StartsWith("safe:", StringComparison.OrdinalIgnoreCase)
                    || rawKey.StartsWith("overload:", StringComparison.OrdinalIgnoreCase);
                string scopedKey = hasScope
                    ? (rawKey.StartsWith("overload:", StringComparison.OrdinalIgnoreCase)
                        ? "overload:" + rawKey["overload:".Length..].Trim()
                        : "safe:" + rawKey["safe:".Length..].Trim())
                    : "safe:" + rawKey;
                string modelPart = scopedKey[(scopedKey.IndexOf(':') + 1)..];
                if (string.IsNullOrWhiteSpace(modelPart)) continue;
                kv.Value.Normalize(modelPart);
                normP[scopedKey] = kv.Value;
            }
        }
        ModelProfiles = normP;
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
                    cfg.MigrateLegacyKeys(json);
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

    /// <summary>
    /// v6.9 renamed mneme-kv to mnemo-kv. Settings written before keep their KV choices under the old keys: read them when
    /// the new ones are absent (the next save writes the new keys only).
    /// </summary>
    private void MigrateLegacyKeys(string json)
    {
        try
        {
            using var doc = JsonDocument.Parse(json);
            var props = doc.RootElement.EnumerateObject().ToDictionary(p => p.Name, p => p.Value, StringComparer.OrdinalIgnoreCase);
            if (!props.ContainsKey(nameof(MnemoKvEnabled)) && props.TryGetValue(LegacyKvPrefix + "KvEnabled", out var en)
                && en.ValueKind is JsonValueKind.True or JsonValueKind.False)
            {
                MnemoKvEnabled = en.GetBoolean();
            }
            if (!props.ContainsKey(nameof(MnemoKvRamFraction)) && props.TryGetValue(LegacyKvPrefix + "KvRamFraction", out var fr)
                && fr.ValueKind == JsonValueKind.Number)
            {
                MnemoKvRamFraction = fr.GetDouble();
            }
            // v8.0.8 migration: upgrade the old v8.0.2-v8.0.7 default ChatRepeatPenalty=1.05 (which caused CJK/tool drift
            // on long Python code in bilingual models) cleanly to 1.00 while preserving any custom user override.
            if (!props.ContainsKey(nameof(ChatReasoningBudget)) && Math.Abs(ChatRepeatPenalty - 1.05) < 0.001)
            {
                ChatRepeatPenalty = 1.00;
            }
        }
        catch (JsonException) { }
    }

    /// <summary>The pre-v6.9 settings prefix of the KV options ("MnemeKvEnabled", "MnemeKvRamFraction").</summary>
    public const string LegacyKvPrefix = "Mneme";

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
