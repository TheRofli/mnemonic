// mnemonic v9.1 Rig: live sensors (CPU, RAM, VRAM, GPU once a second while the tab is visible), where a token's time goes
// in the expert cache, and the learned expert map of the selected model. Built with createElement and textContent only.

const post = (payload) => {
  if (window.chrome?.webview) window.chrome.webview.postMessage(JSON.stringify(payload));
};
const SVG = "http://www.w3.org/2000/svg";
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const sv = (tag, attrs) => {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
  return n;
};

const HISTORY = 90;
const st = { rig: null, live: [], liveOn: false, totalVramMib: 0, engine: "stopped" };

const METRICS = [
  { key: "cpu", label: "CPU", tint: "#5ad1ff", unit: "%", max: () => 100, val: (s) => s.cpuPct },
  { key: "ram", label: "RAM", tint: "#7cf2b0", unit: "GB", max: (s) => s.ramTotalGib || 1, val: (s) => s.ramUsedGib },
  { key: "vram", label: "VRAM", tint: "#b28cff", unit: "GB", max: () => (st.totalVramMib || 12288) / 1024, val: (s) => s.vramUsedMib / 1024 },
  { key: "gpu", label: "GPU load", tint: "#ffc46b", unit: "%", max: () => 100, val: (s) => s.gpuPct },
];

function spark(values, max, tint) {
  const w = 160, h = 34;
  const s = sv("svg", { viewBox: `0 0 ${w} ${h}`, class: "rx-spark", preserveAspectRatio: "none", "aria-hidden": "true" });
  if (values.length < 2) return s;
  const step = w / (HISTORY - 1);
  const x0 = w - (values.length - 1) * step;
  const pts = values.map((v, i) => `${(x0 + i * step).toFixed(1)},${(h - 2 - (Math.min(v, max) / max) * (h - 4)).toFixed(1)}`);
  s.append(sv("polygon", { points: `${x0.toFixed(1)},${h} ${pts.join(" ")} ${w},${h}`, fill: tint, "fill-opacity": "0.14" }));
  s.append(sv("polyline", { points: pts.join(" "), fill: "none", stroke: tint, "stroke-width": "1.6", "stroke-linejoin": "round" }));
  return s;
}

function renderLive() {
  const host = document.getElementById("rig-live");
  if (!host) return;
  const last = st.live[st.live.length - 1];
  const head = el("div", "rx-head");
  head.append(el("span", "rx-title", "Live"),
    el("span", "rx-sub mono", st.engine === "ready" ? "engine running" : st.engine === "loading" ? "engine loading" : "engine idle"));
  const row = el("div", "rx-live-row");
  for (const m of METRICS) {
    const card = el("div", "rx-metric");
    card.style.setProperty("--tint", m.tint);
    const top = el("div", "rx-metric-top");
    top.append(el("span", "rx-metric-label", m.label));
    const v = last ? m.val(last) : null;
    const max = last ? m.max(last) : 1;
    const big = el("span", "rx-metric-val mono", v == null ? "\u2013" : (m.unit === "%" ? v.toFixed(0) : v.toFixed(1)));
    const unit = el("span", "rx-metric-unit", m.unit === "%" ? "%" : `/ ${max.toFixed(0)} ${m.unit}`);
    const vals = el("div", "rx-metric-vals");
    vals.append(big, unit);
    card.append(top, vals, spark(st.live.map((s) => m.val(s)), max, m.tint));
    row.append(card);
  }
  host.replaceChildren(head, row);
}

const SPLIT = [
  { key: "denseMs", label: "Dense weights", tint: "#5ad1ff", hint: "attention, delta-net, shared experts and the LM head, read from VRAM" },
  { key: "bankMs", label: "Experts in VRAM", tint: "#7cf2b0", hint: "the picked experts found in the VRAM banks" },
  { key: "missMs", label: "Experts over PCIe", tint: "#b28cff", hint: "the picked experts read from pinned RAM by the GPU" },
  { key: "cpuMs", label: "Experts on the CPU", tint: "#ff8f8f", hint: "the last layers' experts, computed in RAM (shared GPU memory full)" },
  { key: "kvMs", label: "Context (KV)", tint: "#ffc46b", hint: "the attention cache scan at this context" },
  { key: "opsMs", label: "Small kernels", tint: "#8a93a8", hint: "norms, routing and the other short GPU steps of every layer" },
];

function renderSplit() {
  const host = document.getElementById("rig-split");
  if (!host) return;
  const t = st.rig?.timeSplit;
  const head = el("div", "rx-head");
  head.append(el("span", "rx-title", "Where a token goes"));
  if (!t) {
    head.append(el("span", "rx-sub mono", "OVERLOAD expert cache only"));
    host.replaceChildren(head, el("div", "rx-empty", "Select a MoE model in OVERLOAD: the plan then splits each token's time between VRAM, PCIe and the CPU."));
    return;
  }
  head.append(el("span", "rx-sub mono", `${t.totalMs.toFixed(1)} ms \u00b7 ${(1000 / t.totalMs).toFixed(1)} tok/s forecast`));
  const bar = el("div", "rx-split-bar");
  const legend = el("div", "rx-split-legend");
  for (const p of SPLIT) {
    const ms = t[p.key] || 0;
    if (ms <= 0.005) continue;
    const seg = el("div", "rx-split-seg");
    seg.style.flexGrow = String(ms);
    seg.style.background = p.tint;
    seg.title = `${p.label}: ${ms.toFixed(2)} ms \u2014 ${p.hint}`;
    bar.append(seg);
    const li = el("div", "rx-split-item");
    const dot = el("span", "rx-dot");
    dot.style.background = p.tint;
    li.append(dot, el("span", "rx-split-name", p.label), el("span", "rx-split-ms mono", `${ms.toFixed(1)} ms`));
    li.title = p.hint;
    legend.append(li);
  }
  const facts = el("div", "rx-facts mono");
  facts.append(el("span", null, `${Math.round((t.hitRate || 0) * 100)}% of expert picks from VRAM`),
    el("span", null, `${(t.cacheMib / 1024).toFixed(1)} GB of banks`),
    el("span", null, t.cpuLayers > 0 ? `${t.cpuLayers} layers on the CPU` : "every layer on the GPU"));
  // the biggest part, in words, and what would shrink it
  const ADVICE = {
    denseMs: "Dense weights take the most time: every token reads them from VRAM, so the GPU's memory speed sets this part.",
    bankMs: "Experts in VRAM take the most time: this is the fast path, limited by the GPU's memory speed.",
    missMs: "Experts over PCIe take the most time: a higher VRAM cap holds more experts in the banks and shrinks this part.",
    cpuMs: "The CPU layers take the most time: their experts do not fit the shared GPU memory (half of RAM); more RAM moves them to the GPU.",
    kvMs: "The context takes the most time: a shorter context, or mnemo-kv, shrinks this part.",
    opsMs: "Small kernels take the most time: a fixed cost of every layer.",
  };
  let top = null;
  for (const p of SPLIT) if ((t[p.key] || 0) > (top ? t[top] : 0)) top = p.key;
  const advice = el("div", "rx-advice", top ? ADVICE[top] : "");
  host.replaceChildren(head, bar, legend, facts, advice);
}

function mapColor(v) {
  // dark slate to cyan to white-violet, by use (0..255, square-root scaled by the backend)
  const t = v / 255;
  const r = Math.round(18 + t * t * 200 + t * 20);
  const g = Math.round(22 + t * 190);
  const b = Math.round(36 + t * 210);
  return `rgb(${Math.min(255, r)},${Math.min(255, g)},${Math.min(255, b)})`;
}

function renderMap() {
  const host = document.getElementById("rig-map");
  if (!host) return;
  const m = st.rig?.expertMap;
  const head = el("div", "rx-head");
  head.append(el("span", "rx-title", "Expert map"));
  if (!m || !Array.isArray(m.rows) || !m.rows.length) {
    head.append(el("span", "rx-sub mono", "no profile yet"));
    host.replaceChildren(head, el("div", "rx-empty", "The expert cache learns which experts your chats use and saves it every 512 tokens; the map appears after the first long answer."));
    return;
  }
  head.append(el("span", "rx-sub mono", `${m.layers} layers \u00d7 ${m.experts} experts \u00b7 ${m.learned ? "learned from your chats" : "starting profile"}`));
  const wrap = el("div", "rx-map-wrap");
  const cv = el("canvas", "rx-map");
  const rows = m.rows.length, cols = m.columns;
  cv.width = cols * 4;
  cv.height = rows * 4;
  cv.setAttribute("role", "img");
  cv.setAttribute("aria-label", `Expert use per layer, sorted: ${Math.round((m.bankShare || 0) * 100)}% of each layer's experts fit the VRAM banks`);
  const ctx = cv.getContext("2d");
  if (ctx) {
    const cpuFrom = rows - (m.cpuLayers || 0);
    for (let r = 0; r < rows; r++) {
      const row = m.rows[r];
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = mapColor(row[c] || 0);
        ctx.globalAlpha = r >= cpuFrom ? 0.45 : 1;
        ctx.fillRect(c * 4, r * 4, 4, 3);
      }
    }
    ctx.globalAlpha = 1;
  }
  wrap.append(cv);
  const bankX = Math.max(0, Math.min(1, m.bankShare || 0));
  const line = el("div", "rx-map-bank");
  line.style.left = `${(bankX * 100).toFixed(1)}%`;
  line.append(el("span", "rx-map-bank-label mono", `VRAM banks ${Math.round(bankX * 100)}%`));
  wrap.append(line);
  const axis = el("div", "rx-map-axis mono");
  axis.append(el("span", null, "most used"), el("span", null, "experts of each layer, sorted by use \u2192"), el("span", null, "least used"));
  host.replaceChildren(head, wrap, axis);
}

function render() {
  renderLive();
  renderSplit();
  renderMap();
}

function setLive(on) {
  if (on === st.liveOn) return;
  st.liveOn = on;
  post({ cmd: "rig_live", on });
}

const panel = document.getElementById("panel-rig");
if (panel) {
  const obs = new MutationObserver(() => setLive(panel.classList.contains("active") && !document.hidden));
  obs.observe(panel, { attributes: true, attributeFilter: ["class"] });
  document.addEventListener("visibilitychange", () => setLive(panel.classList.contains("active") && !document.hidden));
}

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    let msg;
    try { msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data; } catch { return; }
    if (msg.event === "state") {
      st.rig = msg.rig || st.rig;
      st.totalVramMib = msg.gpuDevice?.totalMib || st.totalVramMib;
      st.engine = msg.engine?.state || st.engine;
      renderSplit();
      renderMap();
    } else if (msg.event === "gpu") {
      if (msg.rig) st.rig = msg.rig;
      st.totalVramMib = msg.gpuDevice?.totalMib || st.totalVramMib;
      renderSplit();
      renderMap();
    } else if (msg.event === "rig_live" && msg.data) {
      st.live.push(msg.data);
      if (st.live.length > HISTORY) st.live.shift();
      st.engine = msg.engine || st.engine;
      renderLive();
    } else if (msg.event === "engine_status" && msg.data) {
      st.engine = msg.data.state || st.engine;
    }
  });
}
render();
