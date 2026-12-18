// mnemonic v9.0 Rig: the machine passport (CPU, memory, GPU, drives, power) with glass icons, what Analyze system measured,
// and advice. Safe DOM APIs only (no innerHTML).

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

let gradSeq = 0;
/** Glass icon: a tinted translucent body, a bright rim and a soft top highlight. */
export function glassIcon(kind, size = 44) {
  const id = `g${++gradSeq}`;
  const tint = { cpu: "#5ad1ff", ram: "#7cf2b0", gpu: "#b28cff", ssd: "#ffc46b", power: "#ff8f8f", igpu: "#8fb7ff" }[kind] || "#9aa4ff";
  const s = sv("svg", { viewBox: "0 0 48 48", width: size, height: size, class: "glass-ico", "aria-hidden": "true" });
  const defs = sv("defs");
  const body = sv("linearGradient", { id: `${id}b`, x1: "0", y1: "0", x2: "1", y2: "1" });
  body.append(sv("stop", { offset: "0", "stop-color": tint, "stop-opacity": "0.42" }),
    sv("stop", { offset: "1", "stop-color": tint, "stop-opacity": "0.10" }));
  const rim = sv("linearGradient", { id: `${id}r`, x1: "0", y1: "0", x2: "0", y2: "1" });
  rim.append(sv("stop", { offset: "0", "stop-color": "#ffffff", "stop-opacity": "0.75" }),
    sv("stop", { offset: "1", "stop-color": tint, "stop-opacity": "0.35" }));
  const hi = sv("linearGradient", { id: `${id}h`, x1: "0", y1: "0", x2: "0", y2: "1" });
  hi.append(sv("stop", { offset: "0", "stop-color": "#ffffff", "stop-opacity": "0.55" }),
    sv("stop", { offset: "1", "stop-color": "#ffffff", "stop-opacity": "0" }));
  defs.append(body, rim, hi);
  s.append(defs);
  const fill = `url(#${id}b)`;
  const stroke = `url(#${id}r)`;
  const line = { stroke: tint, "stroke-opacity": "0.9", "stroke-width": "1.6", "stroke-linecap": "round", fill: "none" };
  const add = (n) => { s.append(n); return n; };
  if (kind === "cpu") {
    for (let i = 0; i < 4; i++) {
      const p = 15 + i * 6;
      add(sv("line", { x1: p, y1: 6, x2: p, y2: 11, ...line }));
      add(sv("line", { x1: p, y1: 37, x2: p, y2: 42, ...line }));
      add(sv("line", { x1: 6, y1: p, x2: 11, y2: p, ...line }));
      add(sv("line", { x1: 37, y1: p, x2: 42, y2: p, ...line }));
    }
    add(sv("rect", { x: 11, y: 11, width: 26, height: 26, rx: 6, fill, stroke, "stroke-width": "1.4" }));
    add(sv("rect", { x: 18, y: 18, width: 12, height: 12, rx: 2.5, fill: tint, "fill-opacity": "0.35", stroke: tint, "stroke-width": "1.2" }));
  } else if (kind === "ram") {
    add(sv("rect", { x: 5, y: 14, width: 38, height: 18, rx: 4, fill, stroke, "stroke-width": "1.4" }));
    for (let i = 0; i < 4; i++) add(sv("rect", { x: 9 + i * 8.5, y: 18, width: 6, height: 9, rx: 1.4, fill: tint, "fill-opacity": "0.38" }));
    for (let i = 0; i < 9; i++) add(sv("line", { x1: 8 + i * 4, y1: 32, x2: 8 + i * 4, y2: 36, ...line }));
  } else if (kind === "gpu" || kind === "igpu") {
    add(sv("rect", { x: 4, y: 12, width: 40, height: 22, rx: 5, fill, stroke, "stroke-width": "1.4" }));
    add(sv("circle", { cx: 17, cy: 23, r: 7, fill: "none", stroke: tint, "stroke-width": "1.5" }));
    add(sv("circle", { cx: 17, cy: 23, r: 2, fill: tint }));
    add(sv("rect", { x: 28, y: 18, width: 11, height: 10, rx: 2, fill: tint, "fill-opacity": "0.3", stroke: tint, "stroke-width": "1" }));
    add(sv("line", { x1: 10, y1: 34, x2: 10, y2: 38, ...line }));
    add(sv("line", { x1: 16, y1: 34, x2: 30, y2: 34, ...line }));
  } else if (kind === "ssd") {
    add(sv("rect", { x: 5, y: 16, width: 38, height: 16, rx: 3.5, fill, stroke, "stroke-width": "1.4" }));
    add(sv("rect", { x: 11, y: 20, width: 9, height: 8, rx: 1.5, fill: tint, "fill-opacity": "0.38" }));
    add(sv("rect", { x: 23, y: 20, width: 9, height: 8, rx: 1.5, fill: tint, "fill-opacity": "0.38" }));
    add(sv("circle", { cx: 38, cy: 24, r: 2, fill: "none", stroke: tint, "stroke-width": "1.3" }));
  } else {
    add(sv("circle", { cx: 24, cy: 24, r: 18, fill, stroke, "stroke-width": "1.4" }));
    add(sv("path", { d: "M26 10 L16 26 H23 L21 38 L32 21 H25 Z", fill: tint, "fill-opacity": "0.85" }));
  }
  add(sv("ellipse", { cx: 24, cy: 12, rx: 15, ry: 4.5, fill: `url(#${id}h)` }));
  return s;
}

const st = { hw: null, rig: null, cal: null, gpu: null, analyzing: false, log: [] };

function fmtGb(x) { return x >= 100 ? x.toFixed(0) : x.toFixed(1); }

function tile(kind, title, main, sub, measured) {
  const t = el("div", "pp-tile");
  const ic = el("div", "pp-ico");
  ic.append(glassIcon(kind, 40));
  const tx = el("div", "pp-text");
  tx.append(el("div", "pp-title", title), el("div", "pp-main", main));
  if (sub) tx.append(el("div", "pp-sub mono", sub));
  const m = el("div", `pp-meas mono${measured ? "" : " pp-meas-none"}`, measured || "not measured");
  tx.append(m);
  t.append(ic, tx);
  return t;
}

function advice() {
  const out = [];
  const c = st.cal;
  const hw = st.hw;
  const g = st.gpu;
  if (!c) {
    out.push({ lvl: "info", text: "Run Analyze system once: the planner then forecasts from what this machine measures, not from its DDR label." });
  } else {
    const bw = Math.max(0, ...(c.ramBandwidth || []).filter((p) => !p.ecoQoS).map((p) => p.gBps || p.GBps || 0));
    if (c.channelsGuess === 1) out.push({ lvl: "warn", text: "Memory runs single-channel: a second matching stick roughly doubles CPU-side speed." });
    if (bw > 0 && bw < 18) out.push({ lvl: "warn", text: `RAM reads ${fmtGb(bw)} GB/s: CPU-side experts will be slow; keep the experts in VRAM (OVERLOAD) or pick a Q3 model.` });
    if ((c.powerSource || "").toLowerCase().includes("battery")) out.push({ lvl: "warn", text: "On battery: plug in, Windows throttles the CPU and the GPU." });
    if (c.powerPlan && !/high|ultimate|performance/i.test(c.powerPlan)) out.push({ lvl: "info", text: `Power plan "${c.powerPlan}": High performance keeps the cores from parking during generation.` });
    const eco = (c.ramBandwidth || []).find((p) => p.ecoQoS);
    if (c.computeGflops1TEco > 0 && c.computeGflops1T > 0 && c.computeGflops1TEco < c.computeGflops1T * 0.8) {
      out.push({ lvl: "info", text: "Windows EcoQoS slows background compute here; mnemonic keeps the engine out of it." });
    }
    for (const d of (c.ssd || []).filter((x) => x.blockKib === 2048 && x.queueDepth === 8)) {
      if (d.mBps > 0 && d.mBps < 1500) out.push({ lvl: "warn", text: `${d.drive} reads ${d.mBps.toFixed(0)} MB/s: too slow to stream experts; keep models that fit in RAM there.` });
    }
    void eco;
  }
  if (g && g.totalMib >= 8000) out.push({ lvl: "good", text: `${(g.totalMib / 1024).toFixed(0)} GB of VRAM: OVERLOAD keeps the hottest experts of every layer on the GPU (exact).` });
  else if (g && g.totalMib >= 3800) out.push({ lvl: "info", text: "4-6 GB of VRAM: GENERATE puts attention and the KV cache on the GPU, the experts stay in RAM." });
  if (hw && hw.totalRamGib < 24) out.push({ lvl: "info", text: "Under 24 GB of RAM: Q3 models leave room for the context; 35B models stream part of their experts from the SSD." });
  return out;
}

function render() {
  const host = document.getElementById("rig-passport");
  if (!host) return;
  const hw = st.hw || {};
  const c = st.cal;
  const g = st.gpu;
  const tiles = el("div", "pp-tiles");
  const cpuShort = (hw.cpuName || "CPU").replace(/\s+\d+-Core.*$/i, "").replace(/\(R\)|\(TM\)/g, "");
  const gfl = c?.computeGflops1T ? `${c.computeGflops1T.toFixed(0)} GFLOPS / core` : null;
  tiles.append(tile("cpu", "Processor", cpuShort, `${hw.physicalCores || "?"} cores / ${hw.logicalCores || "?"} threads`, gfl));
  const bw = c ? Math.max(0, ...(c.ramBandwidth || []).filter((p) => !p.ecoQoS).map((p) => p.gBps || 0)) : 0;
  const ch = c?.channelsGuess ? ` · ${c.channelsGuess}ch` : "";
  tiles.append(tile("ram", "Memory", `${(hw.totalRamGib || 0).toFixed(0)} GB ${hw.ddrGeneration || ""}`,
    `${hw.ddrSpeedMhz || "?"} MT/s${ch} · ${(hw.availRamGib || 0).toFixed(0)} GB free`, bw > 0 ? `${fmtGb(bw)} GB/s read` : null));
  if (g) {
    const short = (g.name || "GPU").replace(/^NVIDIA\s+GeForce\s+/i, "").replace(/^AMD\s+Radeon\s+/i, "");
    tiles.append(tile(g.isIntegrated ? "igpu" : "gpu", g.isIntegrated ? "Integrated GPU" : "Graphics", short,
      `${(g.totalMib / 1024).toFixed(1)} GB VRAM · ${(g.freeMib / 1024).toFixed(1)} GB free`, "Vulkan"));
  } else {
    tiles.append(tile("gpu", "Graphics", "No Vulkan GPU", "CPU only", null));
  }
  const reads = (c?.ssd || []).filter((x) => x.blockKib === 2048 && x.queueDepth === 8);
  const drives = Array.isArray(hw.drives) ? hw.drives : [];
  const nv = drives.filter((d) => (d.mediaType || "").toUpperCase() === "NVME").length;
  tiles.append(tile("ssd", "Storage", `${drives.length || 1} drive${drives.length === 1 ? "" : "s"}${nv ? ` · ${nv} NVMe` : ""}`,
    drives.map((d) => `${d.root} ${d.freeGib.toFixed(0)} GB free`).join(" · ")
      + (st.rig?.accel ? ` · ${st.rig.accel.drive} ${st.rig.accel.sparse ? "accelerator" : "mirror"} ${st.rig.accel.gib.toFixed(1)} GB` : ""),
    reads.length ? reads.map((r) => `${r.drive} ${(r.mBps / 1000).toFixed(1)} GB/s`).join(" · ") : null));
  tiles.append(tile("power", "Power", c?.powerSource || "AC", c?.powerPlan || "", c ? `analyzed ${new Date(c.timestampUtc).toLocaleDateString()}` : null));

  const head = el("div", "pp-head");
  const ttl = el("div", "pp-head-title", "Machine passport");
  const btn = el("button", "m3-btn m3-tonal-pill primary-tint btn-sm", st.analyzing ? "Analyzing…" : (c ? "Analyze again" : "Analyze system"));
  btn.type = "button";
  btn.id = "btn-analyze-system";
  btn.disabled = st.analyzing;
  btn.addEventListener("click", () => {
    st.analyzing = true;
    st.log = [];
    render();
    post({ cmd: "analyze_system" });
  });
  head.append(ttl, btn);

  const adv = el("div", "pp-advice");
  for (const a of advice()) adv.append(el("div", `pp-adv pp-adv-${a.lvl}`, a.text));
  const log = el("div", `pp-log mono${st.analyzing || st.log.length ? "" : " hidden"}`, st.log.slice(-1)[0] || "");
  host.classList.toggle("analyzing", st.analyzing);
  host.replaceChildren(head, tiles, log, adv);
}

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    try {
      const msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data;
      if (msg.event === "state") {
        st.hw = msg.hardware || st.hw;
        st.cal = msg.rigCalibration || st.cal;
        st.gpu = msg.gpuDevice || st.gpu;
        st.rig = msg.rig || st.rig;
        st.analyzing = !!msg.isAnalyzing;
        render();
      } else if (msg.event === "gpu") {
        st.gpu = msg.gpuDevice || st.gpu;
        render();
      } else if (msg.event === "analyze_progress") {
        st.analyzing = !!msg.running;
        if (msg.line) st.log.push(msg.line);
        render();
      } else if (msg.event === "analyze_done") {
        st.cal = msg.rigCalibration || st.cal;
        st.analyzing = false;
        render();
      }
    } catch { /* not ours */ }
  });
}
render();
