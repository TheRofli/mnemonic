// mnemonic v9.0.5 Control stage: on big windows (>= 1440 x 820) the Control tab becomes a stage. The model ring runs across
// the top (app.js), the hero takes the left, and the right shows this model's forecast speed at every context the
// selector offers (a point per context; click one to pick it) and where the model runs: GPU, RAM, SSD.
const root = document.documentElement;
const SVG_NS = "http://www.w3.org/2000/svg";
const STAGE_MIN_W = 1440;
const STAGE_MIN_H = 820;

// the run palettes of app.js (line colour of the selected model)
const LINE_COLORS = {
  qwen4: ["#8f98ff", "#4f46e5"],
  "qwen38-flash-next": ["#c4a5ff", "#7c3aed"],
  mneme1: ["#ffb347", "#ff5c00"],
  minicpm5: ["#45e6ff", "#007bff"],
  nanbeige43: ["#4cf5b0", "#0ea874"],
  default: ["#2ee6c5", "#0ea5e9"],
};

const st = { plan: null, curve: [], hardware: null, settings: null, modelId: "", engine: "stopped" };
let lastDrawnModel = "";
let raf = 0;

function el(tag, attrs = {}, text) {
  const e = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text !== undefined) e.textContent = text;
  return e;
}

function applyStage() {
  const on = window.innerWidth >= STAGE_MIN_W && window.innerHeight >= STAGE_MIN_H;
  if (root.classList.contains("stage") !== on) {
    root.classList.toggle("stage", on);
    lastDrawnModel = "";
    // app.js re-measures its sliding thumbs and lays the ring out again
    window.dispatchEvent(new Event("resize"));
  }
  schedule();
}

function schedule() {
  if (raf) return;
  raf = requestAnimationFrame(() => { raf = 0; render(); });
}

function ctxLabel(c) {
  return c >= 1024 ? `${Math.round(c / 1024)}K` : String(c);
}

function niceStep(max) {
  for (const s of [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500]) {
    if (max / s <= 4.2) return s;
  }
  return 1000;
}

// monotone cubic (Fritsch-Carlson): the line never overshoots between two forecasts
function monotonePath(pts) {
  const n = pts.length;
  if (n < 2) return "";
  const dx = [], dy = [], m = [];
  for (let i = 0; i < n - 1; i++) {
    dx.push(pts[i + 1][0] - pts[i][0]);
    dy.push(pts[i + 1][1] - pts[i][1]);
    m.push(dy[i] / dx[i]);
  }
  const t = [m[0]];
  for (let i = 1; i < n - 1; i++) t.push(m[i - 1] * m[i] <= 0 ? 0 : (m[i - 1] + m[i]) / 2);
  t.push(m[n - 2]);
  for (let i = 0; i < n - 1; i++) {
    if (m[i] === 0) { t[i] = 0; t[i + 1] = 0; continue; }
    const a = t[i] / m[i], b = t[i + 1] / m[i], h = a * a + b * b;
    if (h > 9) { const k = 3 / Math.sqrt(h); t[i] = k * a * m[i]; t[i + 1] = k * b * m[i]; }
  }
  let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < n - 1; i++) {
    const h = dx[i] / 3;
    d += ` C${(pts[i][0] + h).toFixed(1)},${(pts[i][1] + t[i] * h).toFixed(1)} ${(pts[i + 1][0] - h).toFixed(1)},${(pts[i + 1][1] - t[i + 1] * h).toFixed(1)} ${pts[i + 1][0].toFixed(1)},${pts[i + 1][1].toFixed(1)}`;
  }
  return d;
}

function pickContext(ctx) {
  const btn = document.querySelector(`#ctx-track .ctx-btn[data-ctx="${ctx}"]`);
  if (btn) btn.click();
}

/** v9.5.4: the memory the red line's speed takes: RAM, VRAM, or both. */
function missingMemory(p) {
  if (!p) return "";
  const gb = (x) => `${Math.max(0.1, Math.ceil(x * 10) / 10).toFixed(1)} GB`;
  const ram = p.cacheRamNeedGib > 0 ? gb(p.cacheRamNeedGib - p.cacheRamFreeGib) : "";
  if (p.freeTokPerSec > 0) return `${ram} more free RAM and ${gb((p.freeVramNeedMib - p.vramFreeMib) / 1024)} more VRAM`;
  if (p.vramTokPerSec > (p.cacheTokPerSec || 0)) return `${gb((p.vramNeedMib - p.vramFreeMib) / 1024)} more free VRAM`;
  return ram ? `${ram} more free RAM` : "";
}

function renderChart(host) {
  const curve = (st.curve || []).filter((p) => p.tps > 0);
  host.replaceChildren();
  if (curve.length < 2) {
    const empty = document.createElement("div");
    empty.className = "si-empty";
    empty.textContent = "Select a model to see its speed at each context.";
    host.append(empty);
    return;
  }
  const W = host.clientWidth, H = host.clientHeight;
  if (W < 120 || H < 120) return;
  const id = (st.modelId || "").toLowerCase();
  const [c1, c2] = LINE_COLORS[id] || LINE_COLORS.default;
  const selCtx = st.plan?.contextSize || 4096;
  let sel = 0;
  curve.forEach((p, i) => { if (Math.abs(Math.log2(p.ctx / selCtx)) < Math.abs(Math.log2(curve[sel].ctx / selCtx))) sel = i; });

  const padL = 44, padR = 34, padT = 64, padB = 30;
  const maxV = Math.max(...curve.map((p) => Math.max(p.tps, p.cacheTps || 0)));
  const step = niceStep(maxV * 1.12);
  const top = Math.ceil((maxV * 1.12) / step) * step;
  const xs = (i) => padL + (curve.length === 1 ? 0 : (i * (W - padL - padR)) / (curve.length - 1));
  const ys = (v) => padT + (1 - v / top) * (H - padT - padB);
  const pts = curve.map((p, i) => [xs(i), ys(p.tps)]);

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Forecast generation speed at each context" });
  const defs = el("defs");
  const gid = `si-grad-${id || "x"}`;
  const area = el("linearGradient", { id: `${gid}-a`, x1: 0, y1: 0, x2: 0, y2: 1 });
  area.append(el("stop", { offset: "0%", "stop-color": c1, "stop-opacity": 0.32 }), el("stop", { offset: "100%", "stop-color": c1, "stop-opacity": 0 }));
  const line = el("linearGradient", { id: `${gid}-l`, x1: 0, y1: 0, x2: 1, y2: 0 });
  line.append(el("stop", { offset: "0%", "stop-color": c1 }), el("stop", { offset: "100%", "stop-color": c2 }));
  const glow = el("filter", { id: `${gid}-g`, x: "-20%", y: "-40%", width: "140%", height: "180%" });
  glow.append(el("feGaussianBlur", { stdDeviation: 6 }));
  defs.append(area, line, glow);
  svg.append(defs);

  const grid = el("g", { class: "si-grid" });
  for (let v = 0; v <= top + 0.001; v += step) {
    const y = ys(v);
    grid.append(el("line", { x1: padL, x2: W - padR + 10, y1: y, y2: y }));
    grid.append(el("text", { x: padL - 10, y: y + 4, "text-anchor": "end" }, String(v)));
  }
  svg.append(grid);

  const d = monotonePath(pts);
  const base = ys(0);
  svg.append(el("path", { d: `${d} L${pts[pts.length - 1][0].toFixed(1)},${base} L${pts[0][0].toFixed(1)},${base} Z`, fill: `url(#${gid}-a)` }));
  svg.append(el("path", { d, class: "si-line", stroke: c1, "stroke-width": 6, opacity: 0.55, filter: `url(#${gid}-g)` }));
  const path = el("path", { d, class: "si-line", stroke: `url(#${gid}-l)` });
  svg.append(path);

  // v9.5.3: the speed of the expert cache where only the free RAM is missing
  const cachePts = curve.map((p, i) => (p.cacheTps > p.tps ? [xs(i), ys(p.cacheTps)] : null)).filter(Boolean);
  if (cachePts.length > 1) svg.append(el("path", { d: monotonePath(cachePts), class: "si-cache-line" }));
  const what = missingMemory(st.plan);
  if (curve[sel].cacheTps > curve[sel].tps && what) {
    const x = xs(sel), y = ys(curve[sel].cacheTps);
    const text = `${curve[sel].cacheTps.toFixed(1)} with ${what}`;
    const half = text.length * 3.4;   // 13px text: keep it inside the chart
    const tx = Math.max(padL + half, Math.min(W - 4 - half, x));
    svg.append(el("circle", { class: "si-cache-dot", cx: x, cy: y, r: 5 }));
    // above the line over the label's whole width (the line falls to the right)
    const lineAt = (px) => {
      const f = Math.max(0, Math.min(curve.length - 1, (px - padL) / Math.max(1, xs(1) - xs(0)))), i = Math.min(curve.length - 2, Math.floor(f));
      return ys(curve[i].cacheTps || 0) + (f - i) * (ys(curve[i + 1].cacheTps || 0) - ys(curve[i].cacheTps || 0));
    };
    svg.append(el("text", { class: "si-cache-val", x: tx, y: Math.min(y - 4, lineAt(tx - half), lineAt(tx + half)) - 10, "text-anchor": "middle" }, text));
  }

  curve.forEach((p, i) => {
    const [x, y] = pts[i];
    svg.append(el("text", { class: "si-xlbl", x, y: H - 6, "text-anchor": "middle" }, ctxLabel(p.ctx)));
    const g = el("g", { class: `si-node${i === sel ? " sel" : ""}`, tabindex: 0, role: "button",
      "aria-label": `${ctxLabel(p.ctx)} context: ${p.tps.toFixed(1)} tokens per second` });
    if (i === sel) {
      g.append(el("line", { x1: x, x2: x, y1: y + 10, y2: base, stroke: c1, "stroke-opacity": 0.35, "stroke-dasharray": "3 5" }));
      g.append(el("circle", { class: "halo", cx: x, cy: y, r: 16, fill: c1, "fill-opacity": 0.22 }));
    }
    g.append(el("circle", { class: "dot", cx: x, cy: y, r: i === sel ? 8 : 5.5, fill: i === sel ? "#ffffff" : c1 }));
    // the label sits above the point; the last points get it on their left so it stays inside the chart
    const anchor = i === curve.length - 1 ? "end" : i === 0 ? "start" : "middle";
    if (i === sel) {
      const ty = Math.max(30, y - 28);
      const tx = anchor === "end" ? x + 8 : anchor === "start" ? x - 8 : x;
      const val = el("text", { class: "val", x: tx, y: ty, "text-anchor": anchor });
      val.append(document.createTextNode(p.tps.toFixed(1)));
      const unit = el("tspan", { class: "unit", dx: 6 }, "tok/s");
      unit.setAttribute("style", "font-size:13px;font-weight:500;fill:rgba(255,255,255,0.72)");
      val.append(unit);
      g.append(val);
      if (p.promptTps > 0) {
        g.append(el("text", { class: "sub", x: tx, y: ty + 18, "text-anchor": anchor },
          `reads prompts at ${Math.round(p.promptTps).toLocaleString("en-US")} tok/s`));
      }
    } else {
      g.append(el("text", { class: "val", x, y: y - 14, "text-anchor": anchor }, p.tps.toFixed(1)));
    }
    g.addEventListener("click", () => pickContext(p.ctx));
    g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickContext(p.ctx); } });
    svg.append(g);
  });

  host.append(svg);
  // one orchestrated moment: the line draws itself when another model takes the stage
  const key = `${id}|${st.plan?.overload ? 1 : 0}`;
  if (key !== lastDrawnModel && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const len = path.getTotalLength();
    path.style.setProperty("--len", String(len));
    path.style.strokeDasharray = String(len);
    path.classList.add("draw");
  }
  lastDrawnModel = key;
}

// value = [bold part, plain part], built from DOM nodes (no markup strings)
// v9.5.4: others = what other programs hold of it, drawn from the right end; short = it costs the plan speed (red)
function lane(host, name, used, cap, value, c1, c2, others = 0, short = false) {
  const lbl = document.createElement("span");
  lbl.className = "si-lane-lbl";
  lbl.textContent = name;
  const bar = document.createElement("div");
  bar.className = "si-lane-bar";
  const fill = document.createElement("div");
  fill.className = "si-lane-fill";
  fill.style.width = `${cap > 0 ? Math.max(0, Math.min(100, (100 * used) / cap)) : 0}%`;
  fill.style.background = `linear-gradient(90deg, ${c1}, ${c2})`;
  bar.append(fill);
  if (others > 0 && cap > 0) {
    const busy = document.createElement("div");
    busy.className = `si-lane-busy${short ? " is-short" : ""}`;
    busy.style.width = `${Math.min(100, (100 * others) / cap).toFixed(1)}%`;
    bar.append(busy);
    bar.title = `${others.toFixed(1)} GB of ${cap.toFixed(1)} held by other programs and Windows`;
  }
  const val = document.createElement("span");
  val.className = "si-lane-val";
  const [strong, plain] = value;
  if (strong) { const b = document.createElement("b"); b.textContent = strong; val.append(b); }
  if (plain) val.append(document.createTextNode(plain));
  if (short && others > 0) {
    const red = document.createElement("span");
    red.className = "si-lane-short";
    red.textContent = ` \u00b7 ${others.toFixed(1)} GB held`;
    val.append(red);
  }
  host.append(lbl, bar, val);
}

function renderLanes(host) {
  host.replaceChildren();
  const p = st.plan;
  if (!p) return;
  const id = (st.modelId || "").toLowerCase();
  const [c1, c2] = LINE_COLORS[id] || LINE_COLORS.default;
  const g = p.gpu;
  const gpuOn = !!(g && g.enabled && g.estVramMib > 0);
  const vram = gpuOn ? g.estVramMib / 1024 : 0;
  const vramCap = g && g.totalMib > 0 ? g.totalMib / 1024 : 0;
  lane(host, "GPU", vram, vramCap,
    gpuOn ? [vram.toFixed(1), ` of ${vramCap.toFixed(1)} GB`] : ["", vramCap > 0 ? "not used" : "no GPU found"], c1, c2,
    p.vramFreeMib > 0 ? vramCap - p.vramFreeMib / 1024 : 0, !!p.vramHeld);
  const ramCap = st.hardware?.totalRamGib || 0;
  const ram = Math.max(0, p.ramTargetGib || 0);
  // the free RAM is read while no engine runs: a running one would count its own model
  const idle = st.engine === "stopped" || st.engine === "error";
  const ramFree = st.hardware?.availRamGib || 0;
  lane(host, "RAM", ram, ramCap, [ram.toFixed(1), ` of ${ramCap.toFixed(1)} GB`], c1, c2,
    p.overload && idle && ramFree > 0 ? ramCap - ramFree : 0, p.cacheRamNeedGib > 0 || ram > ramFree + 0.5);
  const streams = p.isMoe && p.poolMb > 0 && p.cachePct < 99.5;
  const coldPct = streams ? 100 - p.cachePct : 0;
  lane(host, "SSD", coldPct, 100,
    streams ? [`${coldPct.toFixed(0)}%`, " of the experts read on demand"] : ["", "not read while it generates"], c1, c2);
}

function render() {
  const host = document.getElementById("stage-insight");
  if (!host || !root.classList.contains("stage")) return;
  const panel = document.getElementById("panel-ctrl");
  if (panel && !panel.classList.contains("active")) return;
  renderChart(document.getElementById("si-chart"));
  renderLanes(document.getElementById("si-lanes"));
}

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    let msg;
    try { msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data; } catch { return; }
    if (!msg || !msg.event) return;
    if (msg.event === "state") {
      st.hardware = msg.hardware || st.hardware;
      st.settings = msg.settings || st.settings;
      st.modelId = msg.settings?.selectedModelId || st.modelId;
      st.engine = msg.engine?.state || st.engine;
    } else if (msg.event === "plan" && msg.modelId) {
      st.modelId = msg.modelId;
    }
    if ("plan" in msg && (msg.event === "state" || msg.event === "plan" || msg.event === "gpu")) st.plan = msg.plan;
    if (msg.event === "engine_status" && msg.data?.state && msg.data.state !== st.engine) { st.engine = msg.data.state; schedule(); }
    if (Array.isArray(msg.ctxCurve)) st.curve = msg.ctxCurve;
    if (msg.event === "state" || msg.event === "plan" || msg.event === "gpu") schedule();
  });
}

// the Control tab may become visible after a tab switch: draw then
document.addEventListener("click", (e) => { if (e.target.closest?.(".nav-tab")) setTimeout(schedule, 30); });
window.addEventListener("resize", applyStage);
// the chart is drawn in pixels of its box: draw it again whenever the box changes size (layout settling, the deck growing)
if (typeof ResizeObserver === "function") {
  const chartHost = document.getElementById("si-chart");
  let lastW = 0, lastH = 0;
  if (chartHost) new ResizeObserver((entries) => {
    const r = entries[0]?.contentRect;
    if (!r || (Math.abs(r.width - lastW) < 1 && Math.abs(r.height - lastH) < 1)) return;
    lastW = r.width; lastH = r.height;
    schedule();
  }).observe(chartHost);
}
applyStage();
