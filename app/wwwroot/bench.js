// mnemonic v9.3.1 Bench: the header says what will be tested (model, mode, context, GPU, forecast), the last run is set
// against the planner's forecast, and the last runs on this PC are kept as a chart. app.js runs the benchmark itself.
// Safe DOM APIs only (no innerHTML).

const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const $ = (id) => document.getElementById(id);

const KEY = "mnemonic.bench.history";
const post = (payload) => { if (window.chrome?.webview) window.chrome.webview.postMessage(JSON.stringify(payload)); };
const st = { tuning: null, busy: false, settings: null, plan: null, catalog: [], custom: [], last: null, forecastAtRun: 0, iconFor: "" };

function loadHistory() {
  try { const h = JSON.parse(localStorage.getItem(KEY) || "[]"); return Array.isArray(h) ? h : []; } catch { return []; }
}
function saveHistory(h) {
  try { localStorage.setItem(KEY, JSON.stringify(h.slice(-12))); } catch { /* storage off */ }
}

function modelName() {
  const id = st.settings?.selectedModelId || "";
  const c = st.catalog.find((m) => m.id === id);
  if (c) return c.displayName;
  const cm = st.custom.find((m) => m.id === id);
  return cm ? cm.displayName : (st.plan?.info?.name || "Selected model");
}

function renderHero() {
  const id = st.settings?.selectedModelId || "";
  $("bench-hero-model").textContent = modelName();
  if (st.iconFor !== id) {
    st.iconFor = id;
    const box = $("bench-hero-icon");
    box.replaceChildren();
    try { const e = window.mnemonicEmblem?.(id, 60, true, !!st.settings?.overloadMode); if (e) box.append(e); } catch { /* none */ }
  }
  const plan = $("bench-hero-plan");
  plan.replaceChildren();
  const p = st.plan;
  const s = st.settings || {};
  const chip = (text, cls) => plan.append(el("span", `bench-chip${cls ? ` ${cls}` : ""}`, text));
  chip(s.overloadMode ? "OVERLOAD" : "Safe 16 GB", "is-mode");
  const ctx = p?.contextSize || s.contextSize || 0;
  if (ctx) chip(`${Math.round(ctx / 1024)}K context`);
  const g = p?.gpu;
  if (g?.enabled) chip(g.mode === "mec" ? `Expert cache \u00b7 ${(g.estVramMib / 1024).toFixed(1)} GB VRAM` : `GPU \u00b7 ${(g.estVramMib / 1024).toFixed(1)} GB VRAM`);
  else chip("CPU only");
  if (p?.ramTargetGib) chip(`${p.ramTargetGib.toFixed(1)} GB RAM`);
  const fc = forecastAt(forecastOf(p), 0);
  if (fc > 0) chip(`forecast ~${fc.toFixed(fc >= 20 ? 0 : 1)} tok/s`);
}

/** v9.7: tune this model for this PC: what it does, how far it is, or what it found. */
function renderTune() {
  const host = $("tune-strip");
  if (!host) return;
  host.replaceChildren();
  const r = st.plan?.recipe, t = st.tuning;
  const text = el("div", "tune-text");
  const btn = (label, cmd, cls, off) => {
    const b = el("button", `m3-btn m3-tonal-pill btn-sm${cls ? ` ${cls}` : ""}`, label);
    b.type = "button";
    b.disabled = !!off;
    b.addEventListener("click", () => post({ cmd, modelId: st.settings?.selectedModelId }));
    return b;
  };
  host.classList.toggle("is-live", !!t);
  if (t) {
    text.append(el("b", "", `Tuning ${t.step} of ${t.of}`), el("span", "", t.best > 0 ? `best so far ${t.best.toFixed(t.best >= 20 ? 0 : 1)} tok/s` : "measuring the planner's own plan"));
    host.append(text, btn("Skip", "cancel_benchmark", "btn-danger-soft"));
    return;
  }
  const noModel = !st.plan || st.plan.isInstalled === false;
  if (r?.changed) {
    text.append(el("b", "", "Tuned for this PC"), el("span", "", `${r.name}: ${r.baseGenTps.toFixed(1)} \u2192 ${r.genTps.toFixed(1)} tok/s, prompt ${Math.round(r.basePromptTps)} \u2192 ${Math.round(r.promptTps)}`));
    host.append(text, btn("Tune again", "tune", "", st.busy), btn("Forget", "tune_reset", "", st.busy));
  } else if (r?.tuned) {
    text.append(el("b", "", "Tuned for this PC"), el("span", "", `the planner's own plan was the fastest of ${r.tried.length || 1} tried`));
    host.append(text, btn("Tune again", "tune", "", st.busy));
  } else {
    text.append(el("b", "", "Tune for this PC"), el("span", "", "tries a few launch plans of this model for about 4 minutes and keeps the fastest; the answers stay the same"));
    host.append(text, btn("Tune", "tune", "primary-tint", st.busy || noModel));
  }
}

/** The plan's forecast: in a new chat and with the whole context filled. */
function forecastOf(p) {
  if (!(p?.estimatedTokPerSec > 0)) return null;
  return { base: Math.max(p.estimatedBaseTokPerSec || 0, p.estimatedTokPerSec), full: p.estimatedTokPerSec, ctx: p.contextSize || 4096 };
}

/** The forecast at a context depth: a token's time grows evenly from the one to the other. */
function forecastAt(f, depth) {
  if (!f) return 0;
  const a = 1000 / f.base, b = 1000 / f.full;
  return 1000 / (a + (b - a) * Math.min(1, Math.max(0, depth || 0) / f.ctx));
}

/** Forecast against the median of the runs, with their range. */
function renderVs() {
  const host = $("bench-vs");
  host.replaceChildren();
  const r = st.last;
  if (!r || !(r.genTps > 0)) return;
  const fc = forecastAt(st.forecastAtRun, r.depthTokens);
  const max = Math.max(r.genTpsMax || 0, r.genTps, fc) * 1.08;
  const row = (label, value, cls, range) => {
    const line = el("div", "bvs-row");
    const tr = el("div", "bvs-track");
    const f = el("div", `bvs-fill ${cls}`);
    f.style.width = `${Math.min(100, (100 * value) / max).toFixed(1)}%`;
    tr.append(f);
    if (range && r.runs > 1 && r.genTpsMax > r.genTpsMin) {
      const rg = el("div", "bvs-range");
      rg.style.left = `${((100 * r.genTpsMin) / max).toFixed(1)}%`;
      rg.style.width = `${((100 * (r.genTpsMax - r.genTpsMin)) / max).toFixed(1)}%`;
      rg.title = `runs from ${r.genTpsMin.toFixed(1)} to ${r.genTpsMax.toFixed(1)} tok/s`;
      tr.append(rg);
    }
    line.append(el("span", "", label), tr, el("span", "bvs-v", `${value.toFixed(1)} tok/s`));
    host.append(line);
  };
  row("Measured", r.genTps, "is-me", true);
  if (fc > 0) {
    row("Forecast", fc, "is-fc", false);
    const d = (100 * (r.genTps - fc)) / fc;
    host.append(el("div", "bvs-note", `${d >= 0 ? "+" : ""}${d.toFixed(0)}% against the planner's forecast for this plan`));
  }
}

function renderHistory() {
  const host = $("bench-history");
  if (!host) return;
  host.replaceChildren();
  const head = el("div", "bh-head");
  head.append(el("span", "m3-card-title", "Your last runs"), el("span", "rx-sub mono", "generation, tok/s"));
  host.append(head);
  const h = loadHistory();
  if (!h.length) {
    host.append(el("div", "bh-empty", "Each benchmark you run is kept here, so you can compare models, modes and settings on this PC."));
    return;
  }
  const max = Math.max(...h.map((x) => x.gen || 0), 1);
  const chart = el("div", "bh-chart");
  for (const x of h.slice(-8)) {
    const col = el("div", "bh-col");
    col.title = `${x.model} \u00b7 ${x.ov ? "OVERLOAD" : "Safe"} \u00b7 ${x.ctxK}K \u00b7 ${x.gen.toFixed(1)} tok/s, prompt ${Math.round(x.prompt || 0)} tok/s \u00b7 ${new Date(x.at).toLocaleString()}`;
    const bar = el("div", `bh-bar${x.ov ? " is-ov" : ""}`);
    bar.style.height = `${Math.max(3, (100 * x.gen) / max * 0.82).toFixed(1)}%`;
    col.append(el("span", "bh-val", x.gen >= 20 ? x.gen.toFixed(0) : x.gen.toFixed(1)), bar, el("span", "bh-lbl", x.short || x.model));
    chart.append(col);
  }
  host.append(chart);
  const lg = el("div", "bh-legend");
  const a = el("span"); a.append(el("i"), document.createTextNode("Safe"));
  const b = el("span"); const bi = el("i"); bi.className = "is-ov"; b.append(bi, document.createTextNode("OVERLOAD"));
  lg.append(a, b);
  host.append(lg);
}

function shortName(n) {
  return (n || "").replace(/\s*\(.*\)\s*$/, "").replace(/-Preview$/i, "").slice(0, 16);
}

function addResult(r) {
  if (!r || !(r.genTps > 0)) return;
  const h = loadHistory();
  const key = r.rawJson ? String(r.rawJson.length) + ":" + r.genTps : String(r.genTps);
  if (h.length && h[h.length - 1].key === key) return;
  h.push({
    key, at: Date.now(), model: r.modelName || modelName(), short: shortName(r.modelName || modelName()),
    ov: !!st.settings?.overloadMode, ctxK: Math.round((st.plan?.contextSize || st.settings?.contextSize || 0) / 1024),
    gen: r.genTps, prompt: r.promptTps, forecast: forecastAt(forecastOf(st.plan), r.depthTokens),
  });
  saveHistory(h);
}

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    let msg;
    try { msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data; } catch { return; }
    if (msg.event === "state") {
      st.settings = msg.settings || st.settings;
      st.plan = msg.plan || null;
      st.catalog = msg.catalog || [];
      st.custom = msg.customModels || [];
      st.busy = !!msg.isBenchmarking;
      st.tuning = msg.tuning || null;
      renderTune();
      if (msg.lastBench && !st.last) { st.last = msg.lastBench; st.forecastAtRun = forecastOf(st.plan); }
      renderHero();
      renderVs();
      renderHistory();
    } else if (msg.event === "tune") {
      st.tuning = msg.running ? { step: msg.step, of: msg.of, best: msg.best } : null;
      st.busy = !!msg.running;
      renderTune();
    } else if (msg.event === "plan" || msg.event === "gpu") {
      if (msg.plan) { st.plan = msg.plan; renderHero(); renderTune(); }
    } else if (msg.event === "bench_progress" && msg.running) {
      st.forecastAtRun = forecastOf(st.plan);
    } else if (msg.event === "bench_result") {
      st.last = msg.data;
      if (!st.forecastAtRun) st.forecastAtRun = forecastOf(st.plan);
      addResult(msg.data);
      renderVs();
      renderHistory();
    }
  });
}
renderHistory();
renderTune();
