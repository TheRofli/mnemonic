using System.Globalization;
using System.Text.Json;
using Mnemonic.App.Core;

namespace Mnemonic.App.Tray;

/// <summary>v9.7: "Tune for this PC": measures a few launch plans of the selected model and keeps the fastest (Core/AutoTuner).</summary>
public sealed partial class BridgeController
{
    private RecipeStore? _recipes;
    private RecipeStore Recipes => _recipes ??= new RecipeStore(Path.Combine(Path.GetDirectoryName(Path.GetFullPath(_settingsPath)) ?? ".", "recipes.json"));
    private (int Step, int Of, double Best, string Model)? _tuning;
    private volatile bool _tuneOn;    // from the first moment of a tuning on, before it has a step to show

    /// <summary>The recipe key of a model in the mode and context shown now.</summary>
    private string RecipeKeyOf(GgufModelInfo info, GpuInfo? gpu, int ctx)
    {
        string exe = RunPlanCalculator.ResolveAnyVulkanServer(_engineDir);
        if (!File.Exists(exe)) exe = Path.Combine(_engineDir, "llama-server-clang.exe");
        return RecipeStore.KeyOf(info, _hardware, gpu, EngineCapabilities.VersionOf(exe), _settings.OverloadMode, ctx);
    }

    private Recipe? RecipeFor(EngineRunPlan? plan) =>
        plan is not { IsInstalled: true } ? null : Recipes.Find(RecipeKeyOf(plan.Info, GetLiveGpuInfo(), plan.ContextSize));

    /// <summary>The two texts of a tuning run, cut to what the model reads in a few seconds, after a short warm-up.</summary>
    private static string[] TuneTexts(EngineRunPlan plan)
    {
        double pp = Math.Max(5.0, plan.Gpu is { Enabled: true } g ? g.EstPrefillTps : plan.Gpu?.EstCpuPrefillTps > 0 ? plan.Gpu.EstCpuPrefillTps : 30.0);
        int chars = (int)Math.Clamp(pp * 4.0 * 3.3, 900, 5200);
        static string Text(string name)
        {
            using var s = typeof(BridgeController).Assembly.GetManifestResourceStream("Mnemonic.App.Assets." + name);
            if (s == null) return "";
            using var r = new StreamReader(s);
            return r.ReadToEnd();
        }
        string prose = Text("tune_prose.txt"), code = Text("tune_code.txt");
        string Cut(string t) => t.Length > chars ? t[..chars] : t;
        return new[]
        {
            DefaultBenchPrompt,
            // the reply shares nothing with the notes: drafts that copy the prompt would make this PC look faster than a chat is
            "Notes to keep for later:\n" + (prose.Length > 0 ? Cut(prose) : string.Join("\n", BenchPrompts)) +
                "\n\nFirst something else: explain how a refrigerator moves heat from a cold place to a warm one, in several paragraphs.",
            "Refactor this C# code and explain each step:\n" + (code.Length > 0 ? Cut(code) : BenchPrompts[1]),
        };
    }

    private async Task HandleTuneAsync(string? modelId, bool auto = false)
    {
        modelId ??= _settings.SelectedModelId;
        CancellationTokenSource cts;
        lock (_benchLock)
        {
            if (_isBenchmarking) return;
            _isBenchmarking = true;
            _tuneOn = true;
            _benchLog.Clear();
            cts = _benchCts = new CancellationTokenSource();
        }
        HoldMemory(engineRuns: _engine.Current.State is "ready" or "loading");
        void Log(string line)
        {
            lock (_benchLock) _benchLog.Add(line);
            PostObject(new { @event = "bench_progress", running = true, line });
        }
        void Step(int step, int of, double best, string model)
        {
            _tuning = (step, of, best, model);
            PostObject(new { @event = "tune", running = true, step, of, best, model, auto });
        }
        string summary = "";
        bool kept = false;
        try
        {
            int ctx = _settings.ContextSize;
            // v9.8.1: a model that is not the selected one is tuned with its own RAM target, not with the selected model's
            double ram = string.Equals(modelId, _settings.SelectedModelId, StringComparison.OrdinalIgnoreCase)
                ? _settings.RamTargetGib : _settings.GetProfile(modelId, _settings.OverloadMode)?.RamTargetGib ?? 0.0;
            EngineRunPlan? PlanWith(PlanOverrides? o) => BuildPlanFor(modelId, ram, _settings.Mode, ctx, tune: o, useRecipe: false);
            var plan = await Task.Run(() => PlanWith(null), cts.Token).ConfigureAwait(false);
            if (plan == null) { summary = "Install or select a local model before tuning."; PushToast("error", summary); return; }
            string key = RecipeKeyOf(plan.Info, GetLiveGpuInfo(), ctx);
            string[] texts = TuneTexts(plan);
            int gen = (int)Math.Clamp(Math.Max(1.0, plan.EstimatedTokPerSec) * 3.0, 32, 128);
            Log($"Tuning {plan.Info.Name} for this PC: about {AutoTuner.DefaultBudget.TotalMinutes:F0} minutes. Keep the PC free of other heavy work.");
            Step(1, 1, 0, plan.Info.Name);
            var tuner = new AutoTuner(async (p, ct) =>
            {
                var b = await _engine.RunBenchmarkAsync(p, gen, texts[0], null, ct, runs: 2, runPrompts: texts).ConfigureAwait(false);
                return new TuneProbe(b.Replies ?? Array.Empty<BenchRun>(), b.LoadSec, b.SpilledMib);
            }, PlanWith, Log);
            var res = await tuner.RunAsync(key, AutoTuner.DefaultBudget, (s, of, best) => Step(s, of, best, plan.Info.Name), cts.Token).ConfigureAwait(false);
            summary = res.Summary;
            if (res.Recipe != null)
            {
                Recipes.Put(res.Recipe);
                kept = res.Recipe.Overrides != null;
            }
            Log(summary);
            PushToast(res.Recipe == null ? "error" : "ok", kept ? $"Tuned: {summary}" : summary);
        }
        catch (OperationCanceledException) { summary = "Tuning stopped, the planner's plan stays."; }
        catch (Exception ex) { summary = $"Tuning failed: {ex.Message}"; PushToast("error", summary); }
        finally
        {
            await ReleaseMemoryAsync().ConfigureAwait(false);
            _tuning = null;
            lock (_benchLock)
            {
                _isBenchmarking = _tuneOn = false;
                if (summary.Length > 0) _benchLog.Add(summary);
                if (_benchCts == cts) _benchCts = null;
            }
            cts.Dispose();
            PostObject(new { @event = "bench_progress", running = false, line = summary });
            PostObject(new { @event = "tune", running = false, summary, kept, auto });
            PushFullState();
        }
    }

    /// <summary>A model that has just been downloaded is tuned at once, unless a chat, a benchmark or another download runs, or the PC is busy.</summary>
    private bool TuneAfterDownload(string path)
    {
        if (!_settings.AutoTune || _isBenchmarking || _engine.Current.State is not ("stopped" or "error")) return false;
        if (_hfDownloads.Count > 1 || _activeDownloads.Count > 0 || GpuIdleBoost.FullscreenAppRunning() || EngineManager.CpuBusyPct(1500) > 25.0) return false;
        _ = Task.Run(() => HandleTuneAsync(path, auto: true));
        return true;
    }

    /// <summary>The user starts a model while a tuning runs: the tuning gives way, two engines never share the PC.</summary>
    private async Task EndTuningAsync()
    {
        if (!_tuneOn) return;
        try { _benchCts?.Cancel(); } catch (ObjectDisposedException) { }
        for (int i = 0; i < 300 && _tuneOn; i++) await Task.Delay(100).ConfigureAwait(false);
    }

    private void HandleTuneReset()
    {
        var r = RecipeFor(_shownPlan);
        if (r == null || !Recipes.Remove(r.Key)) return;
        PushToast("ok", "Tuning forgotten: the planner's own plan is back.");
        PushFullState();
    }

    /// <summary>What the page shows of the recipe in use.</summary>
    private static object? SerializeRecipe(Recipe? r) => r == null ? null : new
    {
        tuned = r.Tuned,
        changed = r.Overrides is { IsEmpty: false },
        name = r.Best?.Name ?? "",
        genTps = r.Best?.GenTps ?? 0.0,
        promptTps = r.Best?.PromptTps ?? 0.0,
        baseGenTps = r.Base?.GenTps ?? 0.0,
        basePromptTps = r.Base?.PromptTps ?? 0.0,
        date = r.Date,
        tried = (r.Tried ?? Array.Empty<TuneMeasure>()).Select(t => new { name = t.Name, genTps = t.GenTps, promptTps = t.PromptTps, turnSec = t.TurnSec, note = t.Note }).ToList(),
    };
}
