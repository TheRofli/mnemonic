using System.Diagnostics;
using System.Globalization;

namespace Mnemonic.App.Core;

/// <summary>What one start of the engine gave: the replies to the tuner's texts, in order, and how long it took to load.</summary>
public sealed record TuneProbe(IReadOnlyList<BenchRun> Runs, double LoadSec, double SpilledMib = 0.0);

public sealed record TuneCandidate(string Name, PlanOverrides Overrides);

/// <summary>The end of a tuning: a recipe to keep, or why there is none.</summary>
public sealed record TuneResult(Recipe? Recipe, string Summary, double Gain = 1.0);

/// <summary>
/// v9.6: tries a few launch plans of one model on this PC and keeps the fastest. The planner's rules pick the plan for any model;
/// what they cannot know is measured here: whether the model's own draft block pays, with how many tokens, and which threads and
/// batch suit this PC. A plan is judged by the length of a usual turn (2,000 prompt tokens and a 256-token reply), on two texts
/// after a warm-up, and replaces the planner's only when it wins on both by 3% and wins again in a second start of each. Nothing
/// here changes the weights, the KV precision or the answers.
/// </summary>
public sealed class AutoTuner
{
    public const double MinGain = 1.03;
    public static readonly TimeSpan DefaultBudget = TimeSpan.FromMinutes(4);

    /// <summary>A plan that puts this much more into shared memory than the planner's own overfills the card, whatever the speed of the moment.</summary>
    public const double MaxSpillMib = 512.0;

    private readonly Func<EngineRunPlan, CancellationToken, Task<TuneProbe>> _probe;
    private readonly Func<PlanOverrides?, EngineRunPlan?> _plan;
    private readonly Action<string> _log;
    private readonly Func<TimeSpan> _clock;

    public AutoTuner(Func<EngineRunPlan, CancellationToken, Task<TuneProbe>> probe, Func<PlanOverrides?, EngineRunPlan?> plan, Action<string> log,
        Func<TimeSpan>? clock = null)
    {
        _probe = probe;
        _plan = plan;
        _log = log;
        var sw = Stopwatch.StartNew();
        _clock = clock ?? (() => sw.Elapsed);
    }

    /// <summary>Seconds of a usual turn at these speeds.</summary>
    public static double TurnSec(double promptTps, double genTps) =>
        promptTps > 0 && genTps > 0 ? 2000.0 / promptTps + 256.0 / genTps : double.PositiveInfinity;

    /// <summary>What is worth trying for this model and plan, the likeliest gain first.</summary>
    public static List<TuneCandidate> CandidatesFor(EngineRunPlan plan)
    {
        var info = plan.Info;
        var list = new List<TuneCandidate>();
        void Add(string name, PlanOverrides o) => list.Add(new(name, o));
        bool partly = plan.Gpu is { Enabled: true, PartialDense: true } || plan.GpuMode == "off";
        if (plan is { DraftPath.Length: > 0, SelfMtp: false } && plan.DraftSpecType is "draft-mtp" or "draft-dflash2")
        {
            // a drafter next to the model: fewer tokens a step when they are often wrong, or its memory for the model's own layers
            int n = plan.DraftPMin > 0.0 ? 0 : plan.DraftNMax;      // a gated draft finds its own length
            bool block = plan.DraftSpecType == "draft-dflash2";
            foreach (int k in block ? new[] { n / 2, n / 4 } : new[] { n - 1, n + 1 })
                if (k > 0 && n > 0) Add($"its drafter, {k} {(k == 1 ? "token" : "tokens")}", new(Draft: "file", DraftN: k));
            Add("no draft model", new(Draft: "ngram"));
        }
        else if (RunPlanCalculator.MtpAvailable(info))
        {
            if (!plan.SelfMtp)
            {
                Add("own draft, 2 tokens", new(Draft: "mtp", DraftN: 2));
                if (partly) Add("own draft, 3 tokens", new(Draft: "mtp", DraftN: 3));
                else Add("own draft, 1 token", new(Draft: "mtp", DraftN: 1));
            }
            else
            {
                Add("no draft model", new(Draft: "ngram"));
                Add(plan.DraftNMax == 2 ? "own draft, 3 tokens" : "own draft, 2 tokens", new(Draft: "mtp", DraftN: plan.DraftNMax == 2 ? 3 : 2));
            }
        }
        if (partly || plan.PoolMb > 0)
        {
            // the blocks on the CPU follow the memory channels more than the cores: one step to each side
            int cores = Math.Max(2, plan.Host.PhysicalCores);
            foreach (int t in new[] { Math.Min(cores, plan.Threads + 2), Math.Max(2, plan.Threads - 1) })
                if (t != plan.Threads) Add($"{t} threads", new(Threads: t));
        }
        // the yardstick: what the model does here with llama.cpp's own placement. A tuned model is never slower than that.
        if (plan is { Plain: false, Overload: true, Gpu.Enabled: true }) Add("llama.cpp's own split", new(Fit: true));
        return list;
    }

    public async Task<TuneResult> RunAsync(string key, TimeSpan budget, Action<int, int, double>? onProgress, CancellationToken ct)
    {
        var start = _clock();
        TimeSpan Spent() => _clock() - start;
        var basePlan = _plan(null);
        if (basePlan == null) return new(null, "No plan for this model.");
        var tried = new List<TuneMeasure>();
        string model = basePlan.Info.Name;

        double? ownSpill = null;    // some shared memory is normal: the input embeddings, weights the card cannot take
        async Task<(TuneMeasure M, double[] Turns)?> Measure(string name, EngineRunPlan plan)
        {
            try
            {
                var p = await _probe(plan, ct).ConfigureAwait(false);
                if (p.Runs.Count == 0) throw new InvalidOperationException("no replies");
                double[] turns = p.Runs.Select(r => TurnSec(r.PromptTps, r.GenTps)).ToArray();
                ownSpill ??= p.SpilledMib;
                bool left = !plan.Plain && p.SpilledMib > ownSpill + MaxSpillMib;
                var m = new TuneMeasure(name, Math.Round(Mean(p.Runs.Select(r => r.GenTps)), 1), Math.Round(Mean(p.Runs.Select(r => r.PromptTps)), 0),
                    Math.Round(turns.Average(), 2), left ? "left the card's memory" : "");
                tried.Add(m);
                _log(string.Create(CultureInfo.InvariantCulture, $"  {name}: {m.GenTps:F1} tok/s, prompt {m.PromptTps:F0}, a usual turn {m.TurnSec:F1} s{(m.Note == "" ? "" : " (" + m.Note + ")")}"));
                return m.Note == "" ? (m, turns) : null;
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex)
            {
                tried.Add(new(name, 0, 0, 0, "did not run"));
                _log($"  {name}: did not run ({ex.Message})");
                return null;
            }
        }
        // as much text as both replies together in their time: one fast reply does not hide a slow one
        static double Mean(IEnumerable<double> tps) => tps.All(x => x > 0) ? tps.Count() / tps.Sum(x => 1.0 / x) : 0.0;
        static bool Wins(double[] a, double[] b) => a.Length == b.Length && a.Zip(b).All(x => x.First * MinGain <= x.Second);

        var candidates = CandidatesFor(basePlan);
        // v9.8.2: a candidate the planner answers with a plan already measured (no room for the draft block) is not run again
        static string Print(EngineRunPlan p) => string.Join(' ', p.BuildServerArgs("", 0)) + "|" + string.Join(';', p.EnvVars.OrderBy(e => e.Key, StringComparer.Ordinal).Select(e => e.Key + "=" + e.Value));
        var measured = new HashSet<string>(StringComparer.Ordinal) { Print(basePlan) };
        onProgress?.Invoke(1, candidates.Count + 1, 0);
        var first = await Measure("the planner's plan", basePlan).ConfigureAwait(false);
        PlanOverrides? plainBase = null;
        if (first == null)
        {
            // any model should run: what does not start with our placement gets llama.cpp's, and that is the plan to beat
            var plain = basePlan.Plain ? null : _plan(new(Fit: true));
            if (plain is { Plain: true }) first = await Measure("llama.cpp's own split", plain).ConfigureAwait(false);
            if (first == null) return new(null, "The model did not run, with the planner's plan or with llama.cpp's own.");
            plainBase = new(Fit: true);
            basePlan = plain!;
            candidates.Clear();
        }
        double oneStart = Math.Max(1.0, Spent().TotalSeconds);

        (TuneCandidate C, EngineRunPlan Plan, TuneMeasure M, double[] Turns)? best = null;
        PlanOverrides merged = new();
        for (int i = 0; i < candidates.Count; i++)
        {
            ct.ThrowIfCancellationRequested();
            // the winner and the planner's plan are started once more at the end: that time is kept
            if (Spent().TotalSeconds + oneStart * (best == null ? 1.0 : 3.0) > budget.TotalSeconds) { _log("  out of time, the rest is skipped"); break; }
            var c = candidates[i];
            // what won so far stays: threads are judged with the draft already chosen
            var o = Merge(merged, c.Overrides);
            var plan = _plan(o);
            if (plan == null || !measured.Add(Print(plan))) continue;
            onProgress?.Invoke(i + 2, candidates.Count + 1, best?.M.GenTps ?? first.Value.M.GenTps);
            var r = await Measure(c.Name, plan).ConfigureAwait(false);
            if (r == null) continue;
            if (Wins(r.Value.Turns, best?.Turns ?? first!.Value.Turns))
            {
                best = (c with { Overrides = o }, plan, r.Value.M, r.Value.Turns);
                merged = o;
            }
        }
        string date = DateTime.UtcNow.ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture);
        Recipe Keep(PlanOverrides? o, TuneMeasure b, TuneMeasure m) => new(key, model, o, b, m, tried, date, true);
        if (plainBase != null)
            return new(Keep(plainBase, first.Value.M, first.Value.M), "The model runs with llama.cpp's own split: the planner's plan did not start.");
        if (best == null)
            return new(Keep(null, first.Value.M, first.Value.M), "The planner's plan is already the fastest of those tried.");

        // a second start of both, the other way round
        var again = await Measure(best.Value.C.Name + ", again", best.Value.Plan).ConfigureAwait(false);
        var baseAgain = again == null ? null : await Measure("the planner's plan, again", basePlan).ConfigureAwait(false);
        if (again == null || baseAgain == null || !Wins(again.Value.Turns, baseAgain.Value.Turns))
            return new(Keep(null, first.Value.M, first.Value.M), "No plan was faster twice: the planner's stays.");
        double gain = baseAgain.Value.M.TurnSec / again.Value.M.TurnSec;
        var m2 = again.Value.M with { Name = best.Value.C.Name };
        return new(Keep(best.Value.C.Overrides, baseAgain.Value.M with { Name = "the planner's plan" }, m2), string.Create(CultureInfo.InvariantCulture,
            $"{best.Value.C.Name}: {baseAgain.Value.M.GenTps:F1} -> {m2.GenTps:F1} tok/s, a usual turn {baseAgain.Value.M.TurnSec:F1} -> {m2.TurnSec:F1} s"), gain);
    }

    private static PlanOverrides Merge(PlanOverrides a, PlanOverrides b) => b.Fit ? b : new(
        b.Draft ?? a.Draft, b.Draft != null ? b.DraftN : a.DraftN, b.Ubatch > 0 ? b.Ubatch : a.Ubatch, b.Threads > 0 ? b.Threads : a.Threads);
}
