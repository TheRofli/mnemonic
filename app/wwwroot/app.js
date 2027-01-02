// mnemonic v9.8.1 — Seamless Liquid Glass × Summer Vibe × Google Material 3 Expressive
// Zero external dependencies, safe DOM APIs only, full C# WebView2 bridge integration.

const post = (payload) => {
  if (window.chrome?.webview) {
    window.chrome.webview.postMessage(JSON.stringify(payload));
  }
};

const $ = (id) => document.getElementById(id);

const state = {
  hardware: null,
  rig: null,
  settings: null,
  defaultModelsDir: "D:\\mnemonic-models",
  catalog: [],
  customModels: [],
  plan: null,
  gpuDevice: null,
  gpuProbed: false,
  engine: null,
  messages: [],
  isGenerating: false,
  lastBench: null,
  lastUpdate: null,
  downloads: {},
  confirmDeleteKey: null,
  confirmDeleteTimer: null,
  activeTab: "ctrl",
  sliderDebounce: null,
  toastTimer: null,
  wizardHydrated: false,
  wizardDismissing: false,
  wizardKvTier: "0.20",
  openThinkingIds: new Set(),
  ramValue: 5.5,
  ramMin: 2.0,
  ramMax: 8.5,
  ramNeed: 0,
  ramLocked: false,
  lastRenderedOverload: null,
};

const MODEL_RUN_PALETTES = {
  qwen4:      { core: "#6d78ff", mid: "#3b42f6", outer: "#261280", ray: "rgba(130, 155, 255, 0.62)" },
  mneme1:     { core: "#ffaa2e", mid: "#ff5c00", outer: "#7a1fa2", ray: "rgba(255, 185, 70, 0.68)" },
  minicpm5:   { core: "#24e5ff", mid: "#007bff", outer: "#0a2472", ray: "rgba(65, 235, 255, 0.64)" },
  nanbeige43: { core: "#34f5a8", mid: "#0ea874", outer: "#064e3b", ray: "rgba(85, 255, 190, 0.62)" },
  "qwen38-flash-next": { core: "#b48cff", mid: "#7c3aed", outer: "#2e1065", ray: "rgba(190, 150, 255, 0.62)" },
  default:    { core: "#2ee6c5", mid: "#0ea5e9", outer: "#1e3a8a", ray: "rgba(65, 240, 220, 0.62)" },
};

// ==================== IDLE ANIMATION PAUSE (0% CPU/GPU WHEN BLURRED/HIDDEN) ====================

function syncSvgAnimations(paused) {
  document.querySelectorAll("svg").forEach((svg) => {
    try {
      if (paused && typeof svg.pauseAnimations === "function") svg.pauseAnimations();
      else if (!paused && typeof svg.unpauseAnimations === "function") svg.unpauseAnimations();
    } catch {}
  });
}

function syncWindowBlurClass() {
  const paused = document.hidden || (typeof document.hasFocus === "function" && !document.hasFocus());
  document.documentElement.classList.toggle("window-blurred", paused);
  syncSvgAnimations(paused);
}

window.addEventListener("blur", () => {
  document.documentElement.classList.add("window-blurred");
  syncSvgAnimations(true);
});
window.addEventListener("focus", () => {
  document.documentElement.classList.remove("window-blurred");
  syncSvgAnimations(false);
});
document.addEventListener("visibilitychange", syncWindowBlurClass);

// ==================== M3 POINTER RIPPLE DELEGATOR ====================

document.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const target = e.target.closest(".m3-btn");
  if (!target || target.disabled) return;
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const rect = target.getBoundingClientRect();
  const size = Math.max(rect.width, rect.height);
  const ripple = document.createElement("span");
  ripple.className = "m3-ripple";
  ripple.style.width = `${size}px`;
  ripple.style.height = `${size}px`;
  ripple.style.left = `${e.clientX - rect.left - size / 2}px`;
  ripple.style.top = `${e.clientY - rect.top - size / 2}px`;
  target.appendChild(ripple);
  setTimeout(() => ripple.remove(), 540);
});

// ==================== FREE-FLOATING LIQUID GLASS SCULPTURES (PURE SAFE SVG DOM) ====================

const SVG_NS = "http://www.w3.org/2000/svg";
let svgUidSeq = 0;

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function makeShimmerGrad(id, stops, dur = "5.5s") {
  const g = svgEl("linearGradient", { id, x1: "-30%", y1: "-20%", x2: "130%", y2: "120%" });
  for (const [off, col, op] of stops) {
    const st = svgEl("stop", { offset: off, "stop-color": col });
    if (op !== undefined) st.setAttribute("stop-opacity", String(op));
    g.append(st);
  }
  g.append(
    svgEl("animate", { attributeName: "x1", values: "-35%;25%;-35%", dur, repeatCount: "indefinite" }),
    svgEl("animate", { attributeName: "y1", values: "-25%;20%;-25%", dur, repeatCount: "indefinite" }),
    svgEl("animate", { attributeName: "x2", values: "125%;75%;125%", dur, repeatCount: "indefinite" })
  );
  return g;
}

function makeGlassGlowFilter(id, stdDev = 2.3) {
  const f = svgEl("filter", { id, x: "-35%", y: "-35%", width: "170%", height: "170%" });
  f.append(
    svgEl("feGaussianBlur", { in: "SourceGraphic", stdDeviation: stdDev, result: "blur" }),
    svgEl("feColorMatrix", { in: "blur", type: "saturate", values: "1.42", result: "sat" })
  );
  const m = svgEl("feMerge");
  m.append(svgEl("feMergeNode", { in: "sat" }), svgEl("feMergeNode", { in: "SourceGraphic" }));
  f.append(m);
  return f;
}

// v9.3.1: the Hub draws the same emblems (hf.js is a module of its own)
window.mnemonicEmblem = (id, size, floating, overload) => createLiquidGlassEmblem(id, size, floating, overload);
window.mnemonicSelectedModel = () => state.settings?.selectedModelId || "";

const GLASS_PNG_ICONS = {
  mneme1: "icons/mneme1.png?v=9.8.1",
  minicpm5: "icons/minicpm5.png?v=9.8.1",
  nanbeige43: "icons/nanbeige43.png?v=9.8.1",
  "mnemonic-safe": "icons/mnemonic-safe.png?v=9.8.1",
  "mnemonic-overload": "icons/mnemonic-overload.png?v=9.8.1",
};

// Preload all sculpted glass PNGs so OVERLOAD toggle and disc scrolling never flash a blank frame.
const _preloadedGlassImages = Object.values(GLASS_PNG_ICONS).map((src) => {
  const pre = new Image();
  pre.src = src;
  return pre;
});

function createLiquidGlassEmblem(rawId, size = 56, floating = true, isOverload = false) {
  const id = (rawId || "").toLowerCase();
  const wrap = document.createElement("div");
  wrap.className = floating ? "glass-float-anim" : "";

  // Thick 3D sculpted Nano Banana liquid-glass PNG emblems (mneme-1, MiniCPM5, Nanbeige, mnemonic Safe & OVERLOAD)
  const pngKey = id === "mnemonic" ? (isOverload ? "mnemonic-overload" : "mnemonic-safe") : id;
  if (GLASS_PNG_ICONS[pngKey]) {
    const img = document.createElement("img");
    img.className = "glass-img-icon";
    img.src = GLASS_PNG_ICONS[pngKey];
    img.width = size;
    img.height = size;
    img.alt = "";
    img.decoding = "sync";
    wrap.append(img);
    return wrap;
  }

  const uid = `lg_${id || "custom"}_${++svgUidSeq}`;
  const svg = svgEl("svg", { viewBox: "0 0 64 64", width: size, height: size, style: "overflow:visible", "aria-hidden": "true" });
  const defs = svgEl("defs");

  const sheen = svgEl("linearGradient", { id: `${uid}_sh`, x1: "-40%", y1: "0%", x2: "140%", y2: "100%" });
  sheen.append(
    svgEl("stop", { offset: "0%", "stop-color": "#ffffff", "stop-opacity": "0" }),
    svgEl("stop", { offset: "38%", "stop-color": "#ffffff", "stop-opacity": "0.14" }),
    svgEl("stop", { offset: "50%", "stop-color": "#ffffff", "stop-opacity": "0.60" }),
    svgEl("stop", { offset: "62%", "stop-color": "#ffffff", "stop-opacity": "0.10" }),
    svgEl("stop", { offset: "100%", "stop-color": "#ffffff", "stop-opacity": "0" }),
    svgEl("animateTransform", { attributeName: "gradientTransform", type: "translate", values: "-0.7 -0.4; 0.7 0.4; -0.7 -0.4", dur: "5.2s", repeatCount: "indefinite" })
  );
  defs.append(sheen, makeGlassGlowFilter(`${uid}_glow`, 2.2));

  if (id === "qwen4" || id.startsWith("qwen38")) {
    // Official Qwen 3-blade hexagonal pinwheel — luminous sapphire-violet liquid glass
    const qPath = "M19.713 2.825h-5.907c0-.251-.066-.503-.196-.728L12.819.728A1.46 1.46 0 0 0 11.559 0h-1.58c-.52 0-1 .275-1.26.728l-2.42 4.19a1.45 1.45 0 0 0 0 1.453l.791 1.37c.26.448.74.727 1.26.727h11.36c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451l-.79-1.37a1.46 1.46 0 0 0-1.26-.728zM.195 9.905l2.951 5.115a1.46 1.46 0 0 0-.531.531l-.791 1.37a1.45 1.45 0 0 0 0 1.452l.79 1.37c.26.448.74.727 1.26.727h4.84c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451L5.086 7.083a1.46 1.46 0 0 0-1.26-.728h-1.58c-.52 0-1 .276-1.26.728l-.79 1.37a1.45 1.45 0 0 0 0 1.452m15.888 13.367 2.951-5.115c.217.125.469.196.728.196h1.582c.52 0 1-.275 1.26-.728l.79-1.37a1.45 1.45 0 0 0 0-1.451l-2.42-4.191a1.46 1.46 0 0 0-1.259-.728h-1.582c-.52 0-1 .276-1.259.728l-5.678 9.838a1.45 1.45 0 0 0 0 1.452l.79 1.37c.26.448.74.727 1.26.727h1.582c.52 0 1-.275 1.26-.728z";
    const g1 = makeShimmerGrad(`${uid}_q`, [
      ["0%", "#c8ccff", 0.94],
      ["35%", "#7b78ff", 0.88],
      ["70%", "#5c4dff", 0.90],
      ["100%", "#38bdf8", 0.92],
    ], "5.4s");
    defs.append(g1);
    svg.append(defs);

    const g = svgEl("g", { filter: `url(#${uid}_glow)`, transform: "translate(5, 5) scale(2.26)" });
    g.append(
      svgEl("path", { d: qPath, fill: `url(#${uid}_q)`, "fill-opacity": "0.86" }),
      svgEl("path", { d: qPath, fill: `url(#${uid}_sh)`, "fill-opacity": "0.75" }),
      svgEl("path", { d: qPath, fill: "none", stroke: "#ffffff", "stroke-width": "0.42", "stroke-opacity": "0.72" })
    );
    svg.append(g);
    wrap.append(svg);
    return wrap;
  }

  // Custom Local GGUF: free-floating holographic isometric crystal prism
  const gC = makeShimmerGrad(`${uid}_gc`, [
    ["0%", "#a5f3fc", 0.95],
    ["50%", "#2ee6c5", 0.88],
    ["100%", "#fbbf24", 0.90],
  ], "5.2s");
  defs.append(gC);
  svg.append(defs);
  const g = svgEl("g", { filter: `url(#${uid}_glow)` });
  g.append(
    svgEl("polygon", { points: "32,8 54,20 32,32 10,20", fill: `url(#${uid}_gc)`, "fill-opacity": "0.88", stroke: "#ffffff", "stroke-width": "0.9", "stroke-opacity": "0.65" }),
    svgEl("polygon", { points: "10,20 32,32 32,56 10,44", fill: "#2ee6c5", "fill-opacity": "0.46", stroke: "#ffffff", "stroke-width": "0.8", "stroke-opacity": "0.52" }),
    svgEl("polygon", { points: "54,20 32,32 32,56 54,44", fill: "#ffb800", "fill-opacity": "0.52", stroke: "#ffffff", "stroke-width": "0.8", "stroke-opacity": "0.52" }),
    svgEl("polygon", { points: "32,8 54,20 32,56 10,20", fill: `url(#${uid}_sh)`, opacity: "0.48" })
  );
  svg.append(g);
  wrap.append(svg);
  return wrap;
}

// ==================== SEAMLESS CHROME, THEME, OVERLOAD WAVE & SLIDING NAV ====================

$("drag-zone").addEventListener("mousedown", (e) => {
  if (e.button === 0 && !e.target.closest("button")) {
    post({ cmd: "window_action", action: "drag" });
  }
});

$("btn-min").addEventListener("click", () => post({ cmd: "window_action", action: "minimize" }));
$("btn-close").addEventListener("click", () => post({ cmd: "window_action", action: "hide" }));
$("btn-quit").addEventListener("click", () => post({ cmd: "window_action", action: "quit" }));

function renderBrandEmblem(ov, animateWave = false) {
  const wrap = $("brand-logo");
  if (state.lastRenderedOverload !== ov) {
    state.lastRenderedOverload = ov;
    wrap.replaceChildren(createLiquidGlassEmblem("mnemonic", 34, false, ov));
  }
  if (animateWave) {
    const wave = $("mnemo-wave");
    wave.classList.remove("sweeping");
    wrap.classList.remove("spinning-kick");
    void wave.offsetWidth;
    wave.classList.add("sweeping");
    wrap.classList.add("spinning-kick");
  }
}

function applyThemeAndOverload(animateOverloadWave = false) {
  const s = state.settings;
  if (!s) return;
  const theme = s.theme === "vibe" ? "vibe" : "classic";
  const ov = !!s.overloadMode;
  document.documentElement.dataset.theme = theme;
  document.documentElement.dataset.overload = ov ? "true" : "false";

  $("brand-hint").textContent = ov ? "OVERLOAD" : "16GB SAFE";
  $("chk-overload").checked = ov;
  renderBrandEmblem(ov, animateOverloadWave);

  $("btn-theme-classic").classList.toggle("active", theme === "classic");
  $("btn-theme-vibe").classList.toggle("active", theme === "vibe");
}

function toggleOverload(next) {
  if (state.settings) state.settings.overloadMode = next;
  applyThemeAndOverload(true);
  post({ cmd: "set_overload", overload: next });
}

$("btn-mnemonic-mode").addEventListener("click", () => toggleOverload(!(state.settings?.overloadMode)));
$("chk-overload").addEventListener("change", () => toggleOverload($("chk-overload").checked));

document.querySelectorAll("[data-theme-pick]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const t = btn.dataset.themePick === "vibe" ? "vibe" : "classic";
    if (state.settings) state.settings.theme = t;
    applyThemeAndOverload(false);
    post({ cmd: "set_theme", theme: t });
  });
});

function syncThumb(containerSelector, activeSelector, thumbId) {
  const active = document.querySelector(`${containerSelector} ${activeSelector}`);
  const th = $(thumbId);
  if (!active || !th) return;
  if (thumbId === "nav-indicator" && document.documentElement.classList.contains("wide")) {
    // v9.0 side rail on wide windows: the tabs stack vertically
    th.style.width = "";
    th.style.height = `${active.offsetHeight}px`;
    th.style.transform = `translateY(${active.offsetTop}px)`;
    return;
  }
  th.style.height = "";
  th.style.width = `${active.offsetWidth}px`;
  th.style.transform = `translateX(${active.offsetLeft}px)`;
}

let autoFitTimer = null;
function requestWindowAutoFit() {
  clearTimeout(autoFitTimer);
  autoFitTimer = setTimeout(() => {
    if (!["ctrl", "rig", "cfg"].includes(state.activeTab)) return;
    // Ignore transient DPI transition frames where viewport hasn't settled to >=940x590 yet
    if (window.innerWidth < 940 || window.innerHeight < 590) return;
    const panel = document.querySelector(".tab-panel.active");
    if (!panel) return;
    const target = state.activeTab === "ctrl" ? document.querySelector(".hero-column") : panel;
    if (!target) return;
    const extraW = Math.max(0, Math.ceil(target.scrollWidth - target.clientWidth));
    const extraH = Math.max(0, Math.ceil(target.scrollHeight - target.clientHeight));
    if (extraW > 2 || extraH > 2) {
      const needW = Math.ceil(window.innerWidth + extraW + 14);
      const needH = Math.ceil(window.innerHeight + extraH + 14);
      post({ cmd: "window_action", action: "ensure_fit", tab: `${needW},${needH}` });
    }
  }, 110);
}

function updateNavIndicator() {
  syncThumb("#top-nav", ".nav-tab.active", "nav-indicator");
}

window.addEventListener("resize", () => {
  updateNavIndicator();
  if (state.activeTab === "ctrl") {
    syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb");
    syncThumb("#ctx-track", ".ctx-btn.active", "ctx-thumb");
    updateSplitSliderVisual();
  }
});

function switchTab(tab) {
  // v9.1: the Models tab is gone (select, quant and download live on Control's orbit; Rig compares every model)
  if (tab === "models") tab = "ctrl";
  if (!["ctrl", "chat", "hub", "bench", "rig", "cfg"].includes(tab)) tab = "ctrl";
  state.activeTab = tab;
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tab}`);
  });
  updateNavIndicator();
  requestWindowAutoFit();
  if (tab === "ctrl" || tab === "hub") post({ cmd: "scan_models" });
  if (tab === "ctrl") {
    requestAnimationFrame(() => {
      syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb");
      syncThumb("#ctx-track", ".ctx-btn.active", "ctx-thumb");
      updateSplitSliderVisual();
    });
  } else if (tab === "hub") {
    window.mnemonicHub?.onHubShown();
    $("hub-query")?.focus();
  } else if (tab === "rig") {
    renderRigTab();
  } else if (tab === "chat") {
    scrollChatToBottom();
    $("chat-input").focus();
  }
}

document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

window.addEventListener("resize", () => {
  updateNavIndicator();
  requestWindowAutoFit();
  syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb");
  syncThumb("#ctx-track", ".ctx-btn.active", "ctx-thumb");
  updateSplitSliderVisual();
});

// v9.0.5: the context and quant tracks change width without a window resize (the stage layout, the OVERLOAD VRAM row
// appearing): keep their sliding thumbs on the selected button
if (typeof ResizeObserver === "function") {
  const thumbRo = new ResizeObserver(() => {
    syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb");
    syncThumb("#ctx-track", ".ctx-btn.active", "ctx-thumb");
    updateSplitSliderVisual();
  });
  ["ctx-track", "quant-seg", "m3-slider"].forEach((id) => { const n = $(id); if (n) thumbRo.observe(n); });
}

// ==================== INFINITE CIRCULAR ROTARY MODEL DISC ====================

const DISC_OFFSETS = [-3, -2, -1, 0, 1, 2, 3];
const disc = {
  items: [],
  pos: 0,
  vel: 0,
  target: null,
  dragging: false,
  dragMoved: false,
  pointerCaptured: false,
  startY: 0,
  lastY: 0,
  lastTime: 0,
  rafId: 0,
  slotNodes: [],
  commitTimer: null,
  lastCommittedId: null,
};

function mod(n, m) {
  return m <= 0 ? 0 : ((n % m) + m) % m;
}

// v9.0.5 Control stage (big windows, stage.js): the ring runs left to right across the top
function discHorizontal() {
  return document.documentElement.classList.contains("stage");
}
// v9.1: the ring's spacing follows the names it shows: the widest front item (full name) beside the widest side item
// (short name, at the side's 0.9 scale) plus a gap, so a label never runs under its neighbour's emblem
let discMeasureCtx = null;
let discSpCache = { key: "", sp: 260 };
function discTextW(text, px) {
  if (!discMeasureCtx) discMeasureCtx = document.createElement("canvas").getContext("2d");
  discMeasureCtx.font = `600 ${px}px "Segoe UI Variable Display", "Segoe UI Variable", "Segoe UI", system-ui, sans-serif`;
  return discMeasureCtx.measureText(text || "").width;
}
function discShortName(name) {
  return (name || "").replace(/\s*\([^)]*\)\s*$/, "") || name || "";
}
function discSpacingX() {
  const items = disc.items || [];
  const key = items.map((it) => it.displayName).join("|");
  if (key !== discSpCache.key) {
    const metaW = discTextW("Download \u00b7 105.5 GB", 11.5);
    let full = 0, short = 0;
    for (const it of items) {
      full = Math.max(full, discTextW(it.displayName, 15.5));
      short = Math.max(short, discTextW(discShortName(it.displayName), 14));
    }
    // an item is 340 px wide in the stage (styles.css): 28 of padding, the 48 px emblem and its 14 px gap leave 250 for text
    const TEXT_MAX = 250, ICON = 48 + 14;
    const front = ICON * 1.06 + Math.min(TEXT_MAX, Math.max(full, metaW));
    const side = ICON + Math.min(TEXT_MAX, Math.max(short, metaW));
    discSpCache = { key, sp: Math.round(Math.max(190, Math.min(340, (front + side * 0.9) / 2 + 30))), front: Math.ceil(front + 36) };
  }
  return discSpCache.sp;
}
function discAxis(e) {
  return discHorizontal() ? e.clientX : e.clientY;
}
let discTextAvailW = 0;          // width of a vertical-ring label, read once per window size
const discNameW = new Map();
function discNameTooWide(name, slot) {
  if (!discTextAvailW) discTextAvailW = slot.title.parentElement?.clientWidth || 0;
  if (!discTextAvailW) return slot.el.classList.contains("fit-short");   // hidden: keep what it was
  let w = discNameW.get(name);
  if (w === undefined) { w = discTextW(name, 14); discNameW.set(name, w); }
  return w > discTextAvailW - 2;
}
let discResizeRaf = 0;
function discRelayout() {
  discTextAvailW = 0;
  if (discResizeRaf) return;
  discResizeRaf = requestAnimationFrame(() => { discResizeRaf = 0; renderDiscFrame(); });
}
window.addEventListener("resize", discRelayout);
// the ring also re-measures when its panel comes back into view (a hidden Control tab has no widths to read)
if (window.ResizeObserver && document.getElementById("disc-viewport")) {
  new ResizeObserver(discRelayout).observe(document.getElementById("disc-viewport"));
}

// v9.3.1: Control lists the models on this PC (and one being downloaded); the rest live in the Hub's Saved list.
// With nothing downloaded yet it shows the catalog, so a first start is not empty.
function catalogOnDisk(m) {
  return !!(m.isInstalled || m.hasQ4Base || m.hasQ3 || m.hasQ2 || m.isDownloading ||
    (state.downloads && state.downloads[m.id] && /downloading|optimizing/.test(state.downloads[m.id].stage || "")));
}
function getAllDiscItems() {
  const out = [];
  const cat = state.catalog || [];
  const local = cat.filter(catalogOnDisk);
  const shown = local.length > 0 || (state.customModels || []).length > 0 ? local : cat;
  for (const m of shown) {
    out.push({ kind: "catalog", id: m.id, displayName: m.displayName, data: m });
  }
  for (const cm of state.customModels || []) {
    out.push({ kind: "custom", id: cm.id, displayName: cm.displayName, data: cm });
  }
  return out;
}

function initDisc() {
  const container = $("disc-slots");
  container.replaceChildren();
  disc.slotNodes = DISC_OFFSETS.map((offset) => {
    const slot = document.createElement("div");
    slot.className = "disc-item";
    slot.dataset.offset = String(offset);

    const logo = document.createElement("div");
    logo.className = "disc-logo";

    const info = document.createElement("div");
    info.className = "disc-text";

    const title = document.createElement("div");
    title.className = "disc-name";

    const meta = document.createElement("div");
    meta.className = "disc-sub";

    info.append(title, meta);
    slot.append(logo, info);

    slot.addEventListener("click", () => {
      if (disc.dragMoved) return;
      const base = Math.round(disc.pos);
      const clickPos = base + offset;
      disc.target = clickPos;
      disc.vel = 0;
      startDiscLoop();
      scheduleDiscCommit(clickPos, true);
    });

    container.appendChild(slot);
    return { el: slot, logo, title, meta, offset, renderedKey: "" };
  });

  const vp = $("disc-viewport");

  vp.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || disc.items.length === 0) return;
    clearTimeout(disc.commitTimer);
    disc.dragging = true;
    disc.dragMoved = false;
    disc.pointerCaptured = false;
    disc.target = null;
    disc.vel = 0;
    disc.startY = discAxis(e);
    disc.lastY = discAxis(e);
    disc.lastTime = performance.now();
  });

  vp.addEventListener("pointermove", (e) => {
    if (!disc.dragging) return;
    const now = performance.now();
    const dy = discAxis(e) - disc.lastY;
    if (!disc.dragMoved && Math.abs(discAxis(e) - disc.startY) > 3) {
      disc.dragMoved = true;
      disc.pointerCaptured = true;
      vp.classList.add("dragging");
      try { vp.setPointerCapture(e.pointerId); } catch {}
      startDiscLoop();
    }
    if (!disc.dragMoved) return;
    const dt = Math.max(8, now - disc.lastTime);
    const deltaItems = -dy / (discHorizontal() ? discSpacingX() : 84);
    disc.pos += deltaItems;
    disc.vel = deltaItems * (16 / dt);
    disc.lastY = discAxis(e);
    disc.lastTime = now;
    renderDiscFrame();
  });

  const endDrag = (e) => {
    if (!disc.dragging) return;
    disc.dragging = false;
    vp.classList.remove("dragging");
    if (disc.pointerCaptured) {
      disc.pointerCaptured = false;
      try { vp.releasePointerCapture(e.pointerId); } catch {}
      startDiscLoop();
    }
  };
  vp.addEventListener("pointerup", endDrag);
  vp.addEventListener("pointercancel", endDrag);

  vp.addEventListener("wheel", (e) => {
    if (disc.items.length === 0) return;
    e.preventDefault();
    const dir = e.deltaY > 0 ? 1 : -1;
    const cur = disc.target !== null ? disc.target : Math.round(disc.pos);
    disc.target = cur + dir;
    disc.vel = 0;
    startDiscLoop();
    scheduleDiscCommit(disc.target, false);
  }, { passive: false });

  vp.addEventListener("keydown", (e) => {
    if (disc.items.length === 0) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const dir = e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : -1;
      const cur = disc.target !== null ? disc.target : Math.round(disc.pos);
      disc.target = cur + dir;
      disc.vel = 0;
      startDiscLoop();
      scheduleDiscCommit(disc.target, false);
    }
  });
}

function scheduleDiscCommit(targetPos, immediate) {
  const n = disc.items.length;
  if (n === 0) return;
  const idx = mod(Math.round(targetPos), n);
  const item = disc.items[idx];
  if (!item) return;

  clearTimeout(disc.commitTimer);
  const commit = () => {
    if (item.id !== state.settings?.selectedModelId || item.id !== disc.lastCommittedId) {
      clearTimeout(state.sliderDebounce);
      disc.lastCommittedId = item.id;
      if (state.settings) state.settings.selectedModelId = item.id;
      post({ cmd: "select_model", modelId: item.id });
    }
  };
  if (immediate) commit();
  else disc.commitTimer = setTimeout(commit, 130);
}

function startDiscLoop() {
  if (disc.rafId) return;
  const tick = () => {
    disc.rafId = 0;
    if (disc.dragging) {
      renderDiscFrame();
      disc.rafId = requestAnimationFrame(tick);
      return;
    }
    if (disc.target !== null) {
      const err = disc.target - disc.pos;
      disc.pos += err * 0.22;
      if (Math.abs(err) < 0.002) {
        disc.pos = disc.target;
        disc.target = null;
        renderDiscFrame();
        scheduleDiscCommit(disc.pos, true);
        return;
      }
      renderDiscFrame();
      disc.rafId = requestAnimationFrame(tick);
      return;
    }
    if (Math.abs(disc.vel) > 0.012) {
      disc.pos += disc.vel;
      disc.vel *= 0.91;
      renderDiscFrame();
      disc.rafId = requestAnimationFrame(tick);
      return;
    }
    const snap = Math.round(disc.pos);
    const err = snap - disc.pos;
    if (Math.abs(err) >= 0.002) {
      disc.vel = 0;
      disc.pos += err * 0.20;
      renderDiscFrame();
      disc.rafId = requestAnimationFrame(tick);
    } else {
      disc.pos = snap;
      disc.vel = 0;
      renderDiscFrame();
      scheduleDiscCommit(snap, true);
    }
  };
  disc.rafId = requestAnimationFrame(tick);
}

function renderDiscFrame() {
  const n = disc.items.length;
  if (n === 0) return;

  const base = Math.round(disc.pos);
  const horiz = discHorizontal();
  const spX = horiz ? discSpacingX() : 0;
  if (horiz) {
    const vpEl = $("disc-viewport");
    vpEl?.style.setProperty("--disc-sp", `${spX}px`);
    if (discSpCache.front) vpEl?.style.setProperty("--disc-front-w", `${Math.max(240, Math.min(360, discSpCache.front))}px`);
  }
  const eng = state.engine;
  const engLive = eng && (eng.state === "ready" || eng.state === "loading");
  const liveId = engLive ? (eng.modelId || "").toLowerCase() : "";
  const port = eng?.port || state.settings?.apiPort || 11435;

  for (const s of disc.slotNodes) {
    const virtualIdx = base + s.offset;
    const dist = virtualIdx - disc.pos;
    const absD = Math.abs(dist);
    const item = disc.items[mod(virtualIdx, n)];

    // vertical ring on the left, or (stage) a shallow arc across the top whose ends rise away from the front
    const y = horiz ? -Math.min(dist * dist * 7, 30) : dist * 84;
    const x = horiz ? dist * spX : 16 - Math.min(dist * dist * 8.5, 34);
    const scale = horiz ? Math.max(0.74, 1 - absD * 0.1) : Math.max(0.72, 1 - absD * 0.12);
    // v9.3.1: two on each side at most, and with few models no model twice (an even count gets its extra one on the right)
    const sideL = Math.min(2, Math.floor((n - 1) / 2)), sideR = Math.min(2, Math.ceil((n - 1) / 2));
    const lim = dist < 0 ? sideL : sideR;
    const edgeFade = absD <= lim ? 1 : Math.max(0, Math.min(1, (lim + 0.6 - absD) / 0.6));
    const opacity = edgeFade * Math.max(0, 1 - Math.pow(absD / (horiz ? 3.1 : 2.55), horiz ? 1.7 : 1.55));

    s.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${scale.toFixed(3)})`;
    s.el.style.opacity = opacity.toFixed(3);
    s.el.style.pointerEvents = opacity > 0.2 ? "auto" : "none";
    s.el.classList.toggle("is-center", absD < 0.45);
    // the vertical ring (small windows) is one column wide: a name longer than it is shown by its short form
    s.el.classList.toggle("fit-short", !horiz && discNameTooWide(item.displayName, s));

    const m = item.data;
    const isLiveThis = liveId && item.id.toLowerCase() === liveId;
    const dl = item.kind === "catalog" ? state.downloads[m.id] : null;
    const dlTag = dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5")
      ? `dl:${dl.stage}:${dl.bytesTotal > 0 ? Math.round((100 * dl.bytesDone) / dl.bytesTotal) : 0}`
      : "";
    const key = `${item.id}|${m.quant || ""}|${m.isInstalled ? 1 : 0}|${m.isOptimizedE5 ? 1 : 0}|${m.partialBytes || 0}|${dlTag}|${isLiveThis ? 1 : 0}`;

    if (s.renderedKey !== key) {
      s.renderedKey = key;
      s.logo.replaceChildren(createLiquidGlassEmblem(item.id, 46, true));
      // v9.1: the stage ring shows its side items by their short name ("Qwen3.8-Flash-Next", not "... (125B)"), the
      // front one in full, so a long name no longer runs under its neighbour's emblem
      const full = document.createElement("span");
      full.className = "dn-full";
      full.textContent = item.displayName;
      const short = document.createElement("span");
      short.className = "dn-short";
      short.textContent = discShortName(item.displayName);
      s.title.replaceChildren(full, short);
      s.title.title = item.displayName;
      s.meta.replaceChildren();

      const st = document.createElement("span");
      if (isLiveThis) {
        st.className = "st-ready";
        st.textContent = eng.state === "loading" ? "Loading..." : `Live \u00b7 :${port}`;
      } else if (item.kind === "custom") {
        st.className = "st-ready";
        st.textContent = m && m.sizeGib > 0 ? `Local GGUF \u00b7 ${m.sizeGib.toFixed(1)} GB` : "Local GGUF";
      } else if (dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5")) {
        const pct = dl.bytesTotal > 0 ? Math.min(100, (100 * dl.bytesDone) / dl.bytesTotal) : 0;
        st.className = "st-dl";
        st.textContent = dl.stage === "optimizing_e5" ? "Optimizing E5/E6..." : `Downloading ${pct.toFixed(0)}%`;
      } else if (m.isInstalled) {
        st.className = "st-ready";
        st.textContent = `Ready \u00b7 ${m.sizeGib.toFixed(1)} GB`;
      } else {
        const dlGib = (m.quant === "q3" && m.hasDirectQ3 && m.q3DownloadGib > 0) ? m.q3DownloadGib : (m.quant === "q2" && m.hasDirectQ2 && m.q2DownloadGib > 0) ? m.q2DownloadGib : m.downloadGib;
        st.className = "st-dl";
        st.textContent = m.partialBytes > 0
          ? `Resume ${(m.partialBytes / 1073741824).toFixed(1)}G`
          : `Download \u00b7 ${dlGib.toFixed(1)} GB`;
      }
      s.meta.appendChild(st);
    }
  }
}

function syncDiscToSelectedModel() {
  disc.items = getAllDiscItems();
  const n = disc.items.length;
  if (n === 0) return;

  const selId = state.settings?.selectedModelId || "minicpm5";
  const wantIdx = disc.items.findIndex((it) => it.id.toLowerCase() === selId.toLowerCase());
  // v9.3.1: the selected model was deleted (it left Control): select the first model that is here
  if (wantIdx < 0 && !disc.dragging && disc.lastAutoSelect !== disc.items[0].id) {
    disc.lastAutoSelect = disc.items[0].id;
    post({ cmd: "select_model", modelId: disc.items[0].id });
  }
  if (wantIdx >= 0 && !disc.dragging) {
    const animatingToSame = disc.target !== null && mod(Math.round(disc.target), n) === wantIdx;
    const curIdx = mod(Math.round(disc.pos), n);
    if (!animatingToSame && curIdx !== wantIdx) {
      let delta = wantIdx - curIdx;
      if (delta > n / 2) delta -= n;
      if (delta < -n / 2) delta += n;
      disc.pos = Math.round(disc.pos) + delta;
      disc.target = null;
      disc.vel = 0;
    }
    disc.lastCommittedId = disc.items[wantIdx].id;
  }
  for (const s of disc.slotNodes) s.renderedKey = "";
  renderDiscFrame();
}

// ==================== TOAST & KV HELPERS ====================

function showToast(level, message) {
  const el = $("toast");
  el.textContent = message;
  el.className = `toast ${level || "ok"}`;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.add("hidden"), 4500);
}

function normalizeKvTierValue(enabled, frac) {
  if (!enabled) return "0.00";
  const n = Number(frac);
  if (!Number.isFinite(n) || n <= 0) return "0.00";
  if (n >= 0.90) return "1.00";
  if (n >= 0.28) return "0.35";
  return "0.20";
}

function formatKvTierShort(tierVal) {
  if (tierVal === "0.00") return "Off";
  if (tierVal === "1.00") return "Pure-RAM Sparse";
  if (tierVal === "0.35") return "35/65";
  return "20/80";
}

function formatWizKvHint(tierVal) {
  if (tierVal === "0.00") return "Stock llama.cpp Q8_0 KV at all contexts (mnemo-kv off)";
  if (tierVal === "1.00") return "4K compact RAM KV \u00b7 Pure-RAM Sparse at \u226516K (0 SSD I/O)";
  return `4K compact RAM KV \u00b7 mnemo-kv ${formatKvTierShort(tierVal)} at \u226516K`;
}

// ==================== M3 EXPRESSIVE SPLIT-TRACK RAM SLIDER ====================

const sliderEl = $("m3-slider");
let draggingSlider = false;

/** v9.5.3: the right end of the track: the RAM the expert cache needs, when the free RAM is too little for it. */
function ramTrackEnd() { return state.ramNeed > state.ramMax ? state.ramNeed : state.ramMax; }
/** The missing part has one stop, its end: anything short of it runs the same plan as the whole model in RAM. */
function snapRam(raw) {
  if (state.ramNeed > state.ramMax && raw > state.ramMax) return raw > (state.ramMax + state.ramNeed) / 2 ? state.ramNeed : state.ramMax;
  return Math.max(state.ramMin, Math.min(state.ramMax, Math.round(raw * 10) / 10));
}

function updateSplitSliderVisual() {
  const hw = state.hardware;
  const totalRam = hw ? hw.totalRamGib : 16.0;
  const locked = state.ramLocked || (state.ramMax - state.ramMin < 0.05);
  sliderEl.classList.toggle("locked", locked);
  sliderEl.setAttribute("aria-valuemin", state.ramMin.toFixed(1));
  sliderEl.setAttribute("aria-valuemax", ramTrackEnd().toFixed(1));
  sliderEl.setAttribute("aria-valuenow", state.ramValue.toFixed(1));

  const end = ramTrackEnd();
  const hasShort = !locked && end > state.ramMax;
  const inShort = hasShort && state.ramValue > state.ramMax + 0.05;
  sliderEl.classList.toggle("has-short", hasShort);
  sliderEl.classList.toggle("in-short", inShort);
  $("sl-short").classList.toggle("hidden", !hasShort);
  if (!locked) {
    const pct = Math.max(0, Math.min(1, (state.ramValue - state.ramMin) / Math.max(0.05, end - state.ramMin)));
    const w = sliderEl.clientWidth || 500;
    const shortPx = hasShort ? (w * (end - state.ramMax)) / Math.max(0.05, end - state.ramMin) : 0;
    const px = Math.max(6, Math.min(w - 6, pct * w));
    const gap = 8;
    $("sl-active").style.width = `${Math.max(0, (inShort ? w - shortPx + 4 : px) - gap)}px`;
    $("sl-inactive").style.width = `${Math.max(0, w - px - gap - (hasShort ? shortPx + 4 : 0))}px`;
    $("sl-inactive").style.right = hasShort ? `${shortPx + 4}px` : "0";
    // the dashed part starts after the handle when the handle stands at the end of the model
    if (hasShort) $("sl-short").style.width = `${Math.max(0, inShort ? shortPx : Math.min(shortPx, w - px - gap))}px`;
    $("sl-handle").style.left = `${px}px`;
    const tip = $("sl-tip");
    tip.style.left = `${px}px`;
    const asked = inShort ? state.plan?.cacheRamNeedGib || state.ramValue : state.ramValue;
    tip.textContent = inShort ? `${asked.toFixed(1)} GB \u00b7 not enough free` : `${asked.toFixed(1)} GB`;
  }

  const readout = $("ram-readout");
  const isOverload = !!state.plan?.overload;
  readout.classList.toggle("is-short", inShort);
  const titleEl = $("ram-title");
  // v9.4.4: OVERLOAD has its own RAM slider; the planner only chooses until the user moves one
  if (titleEl) titleEl.textContent = isOverload ? (locked ? "Auto Allocation (OVERLOAD)" : "RAM for the model") : "RAM Allocation";
  if (inShort) {
    readout.replaceChildren(
      document.createTextNode(`${state.plan.cacheRamNeedGib.toFixed(1)} GB needed `),
      Object.assign(document.createElement("span"), { textContent: `/ ${state.plan.cacheRamFreeGib.toFixed(1)} GB free` })
    );
  } else if (isOverload && state.plan && !locked) {
    readout.replaceChildren(
      document.createTextNode(`${state.ramValue.toFixed(1)} GB `),
      Object.assign(document.createElement("span"), { textContent: `/ ${totalRam.toFixed(1)} GB` })
    );
  } else if (isOverload && state.plan) {
    const g = state.plan.gpu;
    const vramTxt = g && g.enabled && g.estVramMib > 0 ? `${formatVram(g.estVramMib)} VRAM + ` : "";
    readout.replaceChildren(
      document.createTextNode(`${vramTxt}${state.ramValue.toFixed(1)} GB RAM `),
      Object.assign(document.createElement("span"), { textContent: `/ ${totalRam.toFixed(1)} GB` })
    );
  } else {
    readout.replaceChildren(
      document.createTextNode(locked ? `Fixed ${state.ramValue.toFixed(1)} GB ` : `${state.ramValue.toFixed(1)} GB `),
      Object.assign(document.createElement("span"), { textContent: `/ ${totalRam.toFixed(1)} GB` })
    );
  }
}

function emitSliderPlan(val) {
  const targetModelId = state.settings?.selectedModelId;
  const targetMode = state.settings?.mode || "lossless";
  const targetCtx = state.settings?.contextSize || 4096;
  state.ramValue = val;
  updateSplitSliderVisual();
  clearTimeout(state.sliderDebounce);
  if (state.plan?.overload) {
    // v9.4.4: the SSD slider follows the RAM slider while it moves; the plan comes back with the new state
    window.dispatchEvent(new CustomEvent("mn-ov-ram", { detail: val }));
    state.sliderDebounce = setTimeout(() => {
      if (!targetModelId || targetModelId !== state.settings?.selectedModelId) return;
      post({ cmd: "set_overload_ram", gib: val > state.ramMax ? Math.max(val, state.plan?.cacheRamNeedGib || 0) : val });
    }, 250);
    return;
  }
  state.sliderDebounce = setTimeout(() => {
    if (!targetModelId || targetModelId !== state.settings?.selectedModelId) return;
    post({
      cmd: "compute_plan",
      modelId: targetModelId,
      ramTargetGib: val,
      mode: targetMode,
      ctxSize: targetCtx,
    });
  }, 60);
}

function setSliderFromClientX(cx) {
  if (state.ramLocked || state.ramMax - state.ramMin < 0.05) return;
  const r = sliderEl.getBoundingClientRect();
  const pct = Math.max(0, Math.min(1, (cx - r.left) / Math.max(1, r.width)));
  emitSliderPlan(snapRam(state.ramMin + pct * (ramTrackEnd() - state.ramMin)));
}

sliderEl.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || state.ramLocked || state.ramMax - state.ramMin < 0.05) return;
  draggingSlider = true;
  sliderEl.classList.add("dragging");
  try { sliderEl.setPointerCapture(e.pointerId); } catch {}
  setSliderFromClientX(e.clientX);
});
sliderEl.addEventListener("pointermove", (e) => {
  if (draggingSlider) setSliderFromClientX(e.clientX);
});
const endSliderDrag = (e) => {
  if (!draggingSlider) return;
  draggingSlider = false;
  sliderEl.classList.remove("dragging");
  try { sliderEl.releasePointerCapture(e.pointerId); } catch {}
};
sliderEl.addEventListener("pointerup", endSliderDrag);
sliderEl.addEventListener("pointercancel", endSliderDrag);
sliderEl.addEventListener("keydown", (e) => {
  if (state.ramLocked || state.ramMax - state.ramMin < 0.05) return;
  if (e.key === "ArrowRight" || e.key === "ArrowUp") {
    e.preventDefault();
    emitSliderPlan(state.ramValue >= state.ramMax - 0.01 ? ramTrackEnd() : Math.min(state.ramMax, Math.round((state.ramValue + 0.2) * 10) / 10));
  } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
    e.preventDefault();
    emitSliderPlan(state.ramValue > state.ramMax ? state.ramMax : Math.max(state.ramMin, Math.round((state.ramValue - 0.2) * 10) / 10));
  }
});

// v9.4.4: the SSD slider (vram.js) is the other side of the RAM slider: RAM = the whole model - SSD
window.addEventListener("mn-ov-ram-preview", (e) => {
  if (draggingSlider || !state.plan?.overload) return;
  state.ramValue = Math.max(state.ramMin, Math.min(state.ramMax, Number(e.detail) || state.ramValue));
  updateSplitSliderVisual();
});

// v9.5.3: a program closed (or opened) while the page is up changes what OVERLOAD can plan
setInterval(() => {
  if (document.visibilityState !== "visible" || draggingSlider || !state.plan?.overload || !state.plan.isMoe) return;
  if ((state.engine?.state || "stopped") !== "stopped" && state.engine?.state !== "error") return;
  post({ cmd: "check_ram" });
}, 4000);

// ==================== CONTROLS WIRING ====================

$("btn-pick-dir").addEventListener("click", () => post({ cmd: "pick_models_dir" }));
$("btn-default-dir").addEventListener("click", () => post({ cmd: "reset_default_models_dir" }));
$("btn-open-dir").addEventListener("click", () => post({ cmd: "open_models_folder" }));
$("btn-pick-sec-dir").addEventListener("click", () => post({ cmd: "pick_secondary_models_dir" }));
$("btn-rig-pick-sec").addEventListener("click", () => post({ cmd: "pick_secondary_models_dir" }));
$("btn-about-engine").addEventListener("click", () => post({ cmd: "open_url", url: "https://github.com/TheRofli/mnemonic/tree/main/engine" }));
$("btn-about-repo").addEventListener("click", () => post({ cmd: "open_url", url: "https://github.com/TheRofli/mnemonic" }));
$("btn-clear-sec-dir").addEventListener("click", () => post({ cmd: "clear_secondary_models_dir" }));
if ($("btn-mirror-model")) $("btn-mirror-model").addEventListener("click", () => post({ cmd: "mirror_model_to_secondary" }));
if ($("btn-remove-sec-copy")) $("btn-remove-sec-copy").addEventListener("click", () => post({ cmd: "remove_secondary_copy" }));
// v9.2: the second-drive accelerator's budget (GB of experts at most)
if ($("cfg-accel-gb")) $("cfg-accel-gb").addEventListener("change", () => {
  const gb = parseFloat($("cfg-accel-gb").value);
  if (!Number.isFinite(gb) || gb < 2 || gb > 256) { showToast("warn", "The accelerator budget is 2 to 256 GB."); return; }
  post({ cmd: "save_settings", accelBudgetGib: gb });
});
$("btn-add-gguf").addEventListener("click", () => post({ cmd: "add_custom_gguf" }));

$("btn-wiz-pick-dir").addEventListener("click", () => post({ cmd: "pick_models_dir" }));
$("btn-wiz-default-dir").addEventListener("click", () => post({ cmd: "reset_default_models_dir" }));

$("wiz-kv-seg").addEventListener("click", (e) => {
  const b = e.target.closest(".cfg-seg-btn");
  if (!b) return;
  state.wizardKvTier = b.dataset.kv;
  document.querySelectorAll("#wiz-kv-seg .cfg-seg-btn").forEach((x) => x.classList.toggle("selected", x === b));
  $("wiz-kv-hint").textContent = formatWizKvHint(state.wizardKvTier);
});

$("btn-wiz-init").addEventListener("click", () => {
  const btn = $("btn-wiz-init");
  if (btn.disabled) return;
  btn.disabled = true;
  const tierVal = parseFloat(state.wizardKvTier);
  const kvEnabled = Number.isFinite(tierVal) && tierVal > 0;
  const payload = {
    cmd: "complete_setup",
    modelsDir: state.settings?.modelsDir || state.defaultModelsDir,
    mnemoKvEnabled: kvEnabled,
    mnemoKvRamFraction: kvEnabled ? tierVal : 0.20,
    autoE5: $("wiz-chk-e5").checked,
  };
  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced) {
    post(payload);
    return;
  }
  $("wiz-init-progress").classList.remove("hidden");
  $("wiz-btn-icon").textContent = "\u2713";
  $("wiz-btn-text").textContent = "Calibrating...";
  $("wiz-hero-status").textContent = "VERIFYING NVMe DIRECT I/O & ZERO-LAG LOCK...";
  $("wiz-init-bar").style.width = "48%";
  setTimeout(() => {
    $("wiz-hero-status").textContent = "CALIBRATION COMPLETE \u00b7 LAUNCHING PANEL";
    $("wiz-init-bar").style.width = "100%";
  }, 240);
  setTimeout(() => post(payload), 460);
});

$("chk-e5").addEventListener("change", () => {
  const on = $("chk-e5").checked;
  if (state.settings) state.settings.autoE5 = on;
  $("cfg-e5-warn").classList.toggle("hidden", on);
  post({ cmd: "save_settings", autoE5: on });
  if (!on) {
    showToast("warn", "Not recommended: without E5/E6 optimization, speed drops 10–25% and RAM usage grows.");
  }
  renderHeroModel();
  renderEngineStatus();
});

$("chk-idle-boost").addEventListener("change", () => {
  post({ cmd: "save_settings", idleBoost: $("chk-idle-boost").checked });
});

$("chk-gpu").addEventListener("change", () => {
  const on = $("chk-gpu").checked;
  if (state.settings) state.settings.gpuEnabled = on;
  post({ cmd: "save_settings", gpuEnabled: on });
  if (on) showToast("ok", "GPU Assist on — pick a preset below (applies on next engine start).");
});

$("chk-auto-tune").addEventListener("change", () => post({ cmd: "save_settings", autoTune: $("chk-auto-tune").checked }));
$("plan-tuned-pill").addEventListener("click", () => switchTab("bench"));
$("chk-gpu-idle").addEventListener("change", () => {
  post({ cmd: "save_settings", gpuIdleBoost: $("chk-gpu-idle").checked });
});

// Inline 1-Click Quant Switch (NO dropdown boxes!)
$("quant-seg").addEventListener("click", (e) => {
  const btn = e.target.closest(".quant-seg-btn");
  if (!btn || btn.disabled) return;
  const selId = state.settings?.selectedModelId;
  if (!selId) return;
  post({ cmd: "set_model_quant", id: selId, quant: btn.dataset.q });
});

// Inline 1-Click Context Track (Control + Chat synced!)
function applyContextChoice(ctxSize) {
  if (state.settings) state.settings.contextSize = ctxSize;
  syncContextTracks(ctxSize);
  post({ cmd: "save_settings", ctxSize });
}

function syncContextTracks(ctxSize) {
  document.querySelectorAll("#ctx-track .ctx-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.ctx) === ctxSize);
  });
  document.querySelectorAll("#chat-ctx-pills .chat-ctx-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.ctx) === ctxSize);
  });
  requestAnimationFrame(() => syncThumb("#ctx-track", ".ctx-btn.active", "ctx-thumb"));
}

$("ctx-track").addEventListener("click", (e) => {
  const b = e.target.closest(".ctx-btn");
  if (!b) return;
  applyContextChoice(Number(b.dataset.ctx) || 4096);
});

$("chat-ctx-pills").addEventListener("click", (e) => {
  const b = e.target.closest(".chat-ctx-btn");
  if (!b) return;
  applyContextChoice(Number(b.dataset.ctx) || 4096);
});

$("hero-gpu-chip").addEventListener("click", () => {
  const p = state.plan;
  const selId = state.settings?.selectedModelId;
  if (!selId || !p || !p.gpu || !p.gpu.available) return;
  post({ cmd: "set_model_gpu", modelId: selId, gpuEnabled: !p.gpu.enabled });
});

const GPU_PRESET_TITLES = ["PROMPT", "PROMPT", "GENERATE", "GENERATE"];
const GPU_PILL_SHORT = ["PROMPT", "PROMPT", "GEN", "GEN"];
const KV_LABELS = { f16: "KV 16-bit", q8_0: "KV 8-bit", "q8_0/q4_0": "KV 8/4-bit", k8v4: "GPU sparse KV" };

function formatVram(mib) {
  return mib >= 1000 ? `~${(mib / 1024).toFixed(1)} GB` : `~${Math.round(mib)} MB`;
}

/** v9.6: models without experts: how many of their blocks the card holds (Nanbeige's 22 blocks run twice). */
function partBlocks(p) { return !p.isMoe && p.gpu?.denseLayers > 0; }
function blocksOnGpu(p) {
  return partBlocks(p) ? `${p.gpu.denseLayers} of ${p.nLayer} layers` : p.arch === "nanbeige" ? "22L" : `All ${p.nLayer} layers`;
}
function gpuBlocksNote(p) {
  return p.arch === "nanbeige" ? "22\u00d72 Looped in VRAM" : partBlocks(p) ? `${Math.round(100 * p.gpu.denseLayers / p.nLayer)}% of the model on the GPU` : "100% in VRAM";
}

$("btn-reset-gpu-cap").addEventListener("click", () => post({ cmd: "clear_gpu_cap" }));

$("gpu-presets").addEventListener("click", (e) => {
  const btn = e.target.closest(".gpu-preset");
  if (!btn || btn.disabled) return;
  const idx = parseInt(btn.dataset.preset, 10);
  if (!Number.isFinite(idx)) return;
  if (state.settings) state.settings.gpuPreset = idx;
  post({ cmd: "save_settings", gpuPreset: idx });
});

$("cfg-kv-seg").addEventListener("click", (e) => {
  const btn = e.target.closest(".cfg-seg-btn");
  if (!btn || btn.disabled) return;
  const val = parseFloat(btn.dataset.kv);
  if (!Number.isFinite(val) || val <= 0) {
    post({ cmd: "save_settings", mnemoKvEnabled: false });
  } else {
    post({ cmd: "save_settings", mnemoKvEnabled: true, mnemoKvRamFraction: val });
  }
});

$("btn-save-port").addEventListener("click", () => {
  const port = parseInt($("cfg-port").value, 10);
  if (!Number.isFinite(port) || port < 1024 || port > 65535) {
    showToast("warn", "Port must be between 1024 and 65535.");
    return;
  }
  post({ cmd: "save_settings", apiPort: port });
  showToast("ok", `API port set to :${port} (restart engine to apply).`);
});

$("btn-copy-api").addEventListener("click", () => {
  const port = state.settings?.apiPort || 11435;
  post({ cmd: "copy_text", text: `http://127.0.0.1:${port}/v1` });
});

$("btn-check-updates").addEventListener("click", () => {
  $("btn-check-updates").disabled = true;
  $("cfg-update-status").textContent = "Checking github.com/TheRofli/mnemonic/releases...";
  post({ cmd: "check_updates" });
});

$("btn-install-update").addEventListener("click", () => {
  $("btn-install-update").disabled = true;
  $("cfg-update-prog").classList.remove("hidden");
  post({ cmd: "install_update" });
});

$("btn-open-release").addEventListener("click", () => {
  if (state.lastUpdate?.releaseUrl) {
    post({ cmd: "open_url", url: state.lastUpdate.releaseUrl });
  }
});

document.querySelectorAll(".mode-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    const mode = btn.dataset.mode;
    if (state.settings) state.settings.mode = mode;
    updateModeButtons(mode, state.plan);
    post({
      cmd: "compute_plan",
      modelId: state.settings?.selectedModelId,
      ramTargetGib: state.ramValue || 0,
      mode,
      ctxSize: state.settings?.contextSize || 4096,
    });
  });
});

// Hero Fixed-Circle FAB State Machine (STOP / DOWNLOAD / RESUME / BUILD Q3 / SWITCH / LAUNCH)
$("hero-fab").addEventListener("click", () => {
  const selId = state.settings?.selectedModelId;
  const cat = (state.catalog || []).find((m) => m.id === selId);
  const st = state.engine?.state || "stopped";
  const isRunning = st === "ready" || st === "loading";
  const isSameRunning = isRunning && (state.engine?.modelId || "").toLowerCase() === (selId || "").toLowerCase();

  if (isSameRunning) {
    post({ cmd: "stop_engine" });
    return;
  }
  if (cat && !cat.isInstalled) {
    post({ cmd: "download_model", id: cat.id, optimizeE5: $("chk-e5").checked, quant: cat.quant || "q4" });
    return;
  }
  const launchPayload = {
    modelId: selId,
    ramTargetGib: state.ramValue || 0,
    mode: state.settings?.mode || "lossless",
    ctxSize: state.settings?.contextSize || 4096,
  };
  if (isRunning) {
    post({ cmd: "switch_model", ...launchPayload });
  } else {
    post({ cmd: "start_engine", ...launchPayload });
  }
});

$("hero-dl-pause").addEventListener("click", () => {
  const selId = state.settings?.selectedModelId;
  if (selId) post({ cmd: "cancel_download", id: selId, deletePartial: false });
});

function armOrConfirmDelete(key, onConfirm) {
  if (state.confirmDeleteKey === key) {
    clearTimeout(state.confirmDeleteTimer);
    state.confirmDeleteKey = null;
    onConfirm();
    renderHeroModel();
  } else {
    state.confirmDeleteKey = key;
    clearTimeout(state.confirmDeleteTimer);
    state.confirmDeleteTimer = setTimeout(() => {
      state.confirmDeleteKey = null;
      renderHeroModel();
    }, 3000);
    renderHeroModel();
  }
}

$("hero-dl-discard").addEventListener("click", () => {
  const selId = state.settings?.selectedModelId;
  if (!selId) return;
  armOrConfirmDelete(`cancel:${selId}`, () => {
    post({ cmd: "cancel_download", id: selId, deletePartial: true });
  });
});

$("hero-del-btn").addEventListener("click", () => {
  const selId = state.settings?.selectedModelId;
  const cat = (state.catalog || []).find((m) => m.id === selId);
  if (!cat) return;
  if (cat.isInstalled) {
    armOrConfirmDelete(`del:${cat.id}:${cat.quant || "q4"}`, () => {
      post({ cmd: "delete_model", id: cat.id, quant: cat.quant || "q4" });
    });
  } else if (cat.partialBytes > 0) {
    armOrConfirmDelete(`part:${cat.id}`, () => {
      post({ cmd: "discard_download", id: cat.id });
    });
  }
});

// ==================== CHAT & BENCH WIRING ====================

// v9.2.2: a slider at 0 is a value (min-p 0 is what mneme-1, Qwen4 and Qwen3.8 recommend), not a missing one
function numOr(id, def) {
  const v = parseFloat($(id).value);
  return Number.isFinite(v) ? v : def;
}

function readSamplingUi() {
  const thinkEl = $("chat-think-cap");
  return {
    temperature: numOr("chat-temp", 0.6),
    topP: numOr("chat-topp", 0.95),
    minP: numOr("chat-minp", 0.05),
    repeatPenalty: numOr("chat-rep", 1.00),
    antiLoop: !!$("chk-chat-antiloop").checked,
    blockCjk: $("chk-chat-blockcjk") ? !!$("chk-chat-blockcjk").checked : true,
    reasoningBudget: thinkEl ? (parseInt(thinkEl.value, 10) || 0) : 0,
  };
}

function updateSamplingBadges() {
  const s = readSamplingUi();
  $("chat-temp-val").textContent = s.temperature.toFixed(2);
  $("chat-topp-val").textContent = s.topP.toFixed(2);
  $("chat-minp-val").textContent = s.minP.toFixed(2);
  $("chat-rep-val").textContent = s.repeatPenalty.toFixed(2);
  const thinkTag = s.reasoningBudget > 0 ? ` \u00b7 think ${Math.round(s.reasoningBudget / 1024)}K` : "";
  // v9.2.2: the sampling is the chatting model's own: its recommended one ("model") or the user's ("custom")
  const cs = state.chatSampling;
  const topK = cs && cs.topK > 0 ? ` \u00b7 top-k ${cs.topK}` : "";
  const src = cs ? (cs.source === "model" ? " \u00b7 model" : cs.source === "custom" ? " \u00b7 custom" : "") : "";
  $("chat-samp-pill").textContent = `T ${s.temperature.toFixed(2)}${topK} \u00b7 minP ${s.minP.toFixed(2)} \u00b7 rep ${s.repeatPenalty.toFixed(2)} \u00b7 ${s.antiLoop ? "DRY ON" : "DRY OFF"}${thinkTag}${src}`;
  const mb = $("btn-samp-model");
  if (mb) mb.classList.toggle("active", !!cs && cs.source === "model");
}

let sampSaveTimer = null;
function scheduleSaveSampling() {
  updateSamplingBadges();
  clearTimeout(sampSaveTimer);
  sampSaveTimer = setTimeout(() => {
    const s = readSamplingUi();
    post({
      cmd: "save_settings",
      chatTemperature: s.temperature,
      chatTopP: s.topP,
      chatMinP: s.minP,
      chatRepeatPenalty: s.repeatPenalty,
      chatAntiLoop: s.antiLoop,
      chatBlockCjk: s.blockCjk,
      chatReasoningBudget: s.reasoningBudget,
      chatSystemPrompt: $("sys-prompt").value || "",
    });
  }, 220);
}

function applySamplingPreset(temp, topP, minP, rep, antiLoop) {
  $("chat-temp").value = String(temp);
  $("chat-topp").value = String(topP);
  $("chat-minp").value = String(minP);
  $("chat-rep").value = String(rep);
  $("chk-chat-antiloop").checked = !!antiLoop;
  scheduleSaveSampling();
}

function hydrateChatSamplingFromSettings() {
  const cfg = state.settings;
  if (!cfg) return;
  // v9.2.2: the four sampling sliders show the chatting model's own sampling (state.chatSampling), not one for all models
  const cs = state.chatSampling;
  const src = cs || { temperature: cfg.chatTemperature, topP: cfg.chatTopP, minP: cfg.chatMinP, repeatPenalty: cfg.chatRepeatPenalty };
  if (typeof src.temperature === "number") $("chat-temp").value = String(src.temperature);
  if (typeof src.topP === "number") $("chat-topp").value = String(src.topP);
  if (typeof src.minP === "number") $("chat-minp").value = String(src.minP);
  if (typeof src.repeatPenalty === "number") $("chat-rep").value = String(src.repeatPenalty);
  if (typeof cfg.chatAntiLoop === "boolean") $("chk-chat-antiloop").checked = cfg.chatAntiLoop;
  if (typeof cfg.chatBlockCjk === "boolean" && $("chk-chat-blockcjk")) $("chk-chat-blockcjk").checked = cfg.chatBlockCjk;
  if (typeof cfg.chatReasoningBudget === "number" && $("chat-think-cap")) {
    $("chat-think-cap").value = String(cfg.chatReasoningBudget);
  }
  if (typeof cfg.chatSystemPrompt === "string" && document.activeElement !== $("sys-prompt")) {
    $("sys-prompt").value = cfg.chatSystemPrompt;
  }
  updateSamplingBadges();
}

$("btn-sys-toggle").addEventListener("click", () => $("sys-drawer").classList.toggle("hidden"));
$("chat-samp-pill").addEventListener("click", () => $("sys-drawer").classList.toggle("hidden"));
$("btn-samp-code").addEventListener("click", () => applySamplingPreset(0.25, 0.90, 0.08, 1.00, true));
$("btn-samp-balanced").addEventListener("click", () => applySamplingPreset(0.60, 0.95, 0.05, 1.00, true));
if ($("btn-samp-model")) $("btn-samp-model").addEventListener("click", () => post({ cmd: "reset_chat_sampling" }));
$("btn-samp-creative").addEventListener("click", () => applySamplingPreset(0.85, 0.95, 0.04, 1.02, true));
for (const id of ["chat-temp", "chat-topp", "chat-minp", "chat-rep"]) {
  $(id).addEventListener("input", scheduleSaveSampling);
}
$("chk-chat-antiloop").addEventListener("change", scheduleSaveSampling);
if ($("chk-chat-blockcjk")) $("chk-chat-blockcjk").addEventListener("change", scheduleSaveSampling);
if ($("chat-think-cap")) $("chat-think-cap").addEventListener("change", scheduleSaveSampling);
$("sys-prompt").addEventListener("change", scheduleSaveSampling);

$("btn-chat-clear").addEventListener("click", () => post({ cmd: "chat_clear" }));
$("btn-chat-stop").addEventListener("click", () => post({ cmd: "chat_stop" }));

function sendChat() {
  const input = $("chat-input");
  const text = input.value.trim();
  if (!text) return;
  if (state.engine?.state !== "ready") {
    showToast("warn", "Launch a model on Control before sending a message.");
    return;
  }
  input.value = "";
  const s = readSamplingUi();
  post({
    cmd: "chat_send",
    text,
    systemPrompt: $("sys-prompt").value || "",
    temperature: s.temperature,
    topP: s.topP,
    minP: s.minP,
    repeatPenalty: s.repeatPenalty,
    antiLoop: s.antiLoop,
    blockCjk: s.blockCjk,
    reasoningBudget: s.reasoningBudget,
  });
}

$("btn-chat-send").addEventListener("click", sendChat);
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendChat();
  }
});

$("btn-run-bench").addEventListener("click", () => {
  $("bench-log").textContent = "Launching standardized n=256 benchmark...\n";
  $("btn-run-bench").disabled = true;
  $("btn-cancel-bench").classList.remove("hidden");
  $("bench-wavy").classList.remove("hidden");
  post({
    cmd: "run_benchmark",
    modelId: state.settings?.selectedModelId,
    ramTargetGib: state.ramValue || 0,
    mode: state.settings?.mode || "lossless",
    tokens: 256,
  });
});

$("btn-cancel-bench").addEventListener("click", () => post({ cmd: "cancel_benchmark" }));
$("btn-copy-md").addEventListener("click", () => {
  if (state.lastBench?.markdownRow) post({ cmd: "copy_text", text: state.lastBench.markdownRow });
});
$("btn-save-json").addEventListener("click", () => post({ cmd: "save_bench_json" }));

// ==================== RENDERERS ====================

function renderAll() {
  applyThemeAndOverload(false);
  renderSetupWizard();
  renderHardware();
  syncDiscToSelectedModel();
  renderHeroModel();
  renderPlan();
  renderRigTab();
  renderSettingsTab();
  hydrateChatSamplingFromSettings();
  renderEngineStatus();
  if (state.chatDirty !== false) {
    renderChatMessages();
    state.chatDirty = false;
  } else {
    $("btn-chat-stop").classList.toggle("hidden", !state.isGenerating);
  }
  if (state.lastBench) renderBenchResult(state.lastBench);
  if (state.lastUpdate) renderUpdateStatus(state.lastUpdate);
  requestAnimationFrame(updateNavIndicator);
}

function renderRigTab() {
  // v9.3.1: Rig speaks of this PC only (the Hub says how each model runs here); this draws its storage card
  const r = state.rig;
  if (!r) return;
  const drives = Array.isArray(r.drives) ? r.drives : [];
  const cal = state.rigCalibration;
  const speedOf = (root) => {
    const hits = (cal?.ssd || []).filter((x) => (x.drive || "").toUpperCase() === (root || "").toUpperCase());
    return hits.length ? Math.max(...hits.map((x) => x.mBps || 0)) : 0;
  };
  const maxSpeed = Math.max(3500, ...drives.map((d) => speedOf(d.root)));
  $("rig-storage-sum").textContent = drives.length >= 2
    ? `${drives.length} drives \u00b7 ${r.totalFreeGib.toFixed(0)} GB free`
    : `${r.totalFreeGib.toFixed(0)} GB free`;

  const drivesRow = $("rig-drives-row");
  drivesRow.replaceChildren();
  const mk = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
  for (const d of drives) {
    const chip = mk("div", "rig-drive-chip" + (d.isPrimaryModels || d.isSecondaryModels ? " is-models" : ""));
    const top = mk("div", "rig-drive-top");
    const role = d.isPrimaryModels ? "models" : (d.isSecondaryModels ? "2nd SSD" : "");
    const nm = mk("span", "rig-drive-name mono", d.label ? `${d.root} ${d.label}` : d.root);
    const tags = mk("span", "rig-drive-tags");
    if (role) tags.append(mk("span", "rig-drive-role", role));
    tags.append(mk("span", "rig-drive-media mono", d.mediaType || "SSD"));
    top.append(nm, tags);

    const usedPct = d.totalGib > 0 ? Math.max(2, Math.min(100, ((d.totalGib - d.freeGib) / d.totalGib) * 100)) : 50;
    const fillRow = mk("div", "rig-drive-line");
    fillRow.append(mk("span", "rig-drive-k", "Used"));
    const bar = mk("div", "rig-drive-bar");
    const fill = mk("div", "rig-drive-fill" + (usedPct > 92 ? " is-full" : ""));
    fill.style.width = `${usedPct.toFixed(0)}%`;
    bar.append(fill);
    fillRow.append(bar, mk("span", "rig-drive-v mono", `${d.freeGib.toFixed(0)} GB free`));

    const sp = speedOf(d.root);
    const spRow = mk("div", "rig-drive-line");
    spRow.append(mk("span", "rig-drive-k", "Read"));
    const sbar = mk("div", "rig-drive-bar rig-drive-speed");
    const sfill = mk("div", "rig-drive-fill");
    sfill.style.width = sp > 0 ? `${Math.max(3, Math.min(100, (sp / maxSpeed) * 100)).toFixed(0)}%` : "0%";
    sbar.append(sfill);
    spRow.append(sbar, mk("span", "rig-drive-v mono", sp > 0 ? `${(sp / 1000).toFixed(1)} GB/s` : "not measured"));
    chip.title = `${d.root} ${d.mediaType || ""}: ${d.freeGib.toFixed(0)} of ${d.totalGib.toFixed(0)} GB free${sp > 0 ? `, reads ${(sp / 1000).toFixed(2)} GB/s (Analyze system)` : ""}`;
    chip.append(top, fillRow, spRow);
    drivesRow.append(chip);
  }
  const dual = !!state.settings?.secondaryModelsDir;
  $("rig-storage-note").textContent = dual
    ? "Model files load from both SSDs."
    : drives.length >= 2 ? "A second SSD can share the reads of big models." : "";
  const pick = $("btn-rig-pick-sec");
  pick.textContent = dual ? "Change 2nd SSD" : "Set 2nd SSD";
  pick.classList.toggle("hidden", drives.length < 2 && !dual);
}

function renderSetupWizard() {
  const s = state.settings;
  const hw = state.hardware;
  const overlay = $("setup-overlay");
  const shell = $("app-shell");
  if (!s || !overlay || !shell) return;

  if (s.setupCompleted) {
    if (!overlay.hidden && !state.wizardDismissing) {
      state.wizardDismissing = true;
      overlay.setAttribute("data-closing", "");
      setTimeout(() => {
        overlay.removeAttribute("data-closing");
        overlay.hidden = true;
        shell.classList.remove("setup-active");
        state.wizardDismissing = false;
        $("btn-wiz-init").disabled = false;
        $("wiz-btn-icon").textContent = "\u25B6";
        $("wiz-btn-text").textContent = "Initialize mnemonic";
        $("wiz-init-progress").classList.add("hidden");
        $("wiz-init-bar").style.width = "0%";
      }, 280);
    } else if (!state.wizardDismissing) {
      overlay.hidden = true;
      shell.classList.remove("setup-active");
    }
    return;
  }

  state.wizardDismissing = false;
  overlay.removeAttribute("data-closing");
  overlay.hidden = false;
  shell.classList.add("setup-active");
  $("btn-wiz-init").disabled = false;

  if (hw) {
    const tNarrow = hw.physicalCores <= 4 ? 2 : (hw.physicalCores <= 8 ? 3 : 4);
    const tStd = hw.physicalCores <= 4 ? 2 : (hw.physicalCores <= 8 ? 4 : 5);
    const recThreads = tNarrow === tStd ? `${tNarrow}T` : `${tNarrow}–${tStd}T`;
    const ddrStr = hw.ddrSpeedMhz > 0 ? `${hw.ddrGeneration}-${hw.ddrSpeedMhz}` : hw.ddrGeneration;
    const estBw = hw.ddrGeneration.toUpperCase().includes("DDR5")
      ? Math.min(88, Math.max(42, 56 * ((hw.ddrSpeedMhz || 5600) / 5600)))
      : Math.min(44, Math.max(18, 30.5 * ((hw.ddrSpeedMhz || 3200) / 3200)));

    $("wiz-threads-pill").textContent = `${recThreads} ZERO-LAG`;
    $("wiz-cpu").textContent = hw.cpuName;
    $("wiz-cores").textContent = `${hw.physicalCores}C / ${hw.logicalCores}T \u00b7 ${recThreads} locked`;
    $("wiz-ram").textContent = `${hw.availRamGib.toFixed(1)} / ${hw.totalRamGib.toFixed(1)} GiB free`;
    $("wiz-ddr").textContent = `${ddrStr} (~${estBw.toFixed(0)} GB/s)`;
    $("wiz-drive-free").textContent = `${hw.modelsDriveRoot} \u00b7 ${hw.modelsDriveFreeGib.toFixed(1)} GiB free`;
    $("wiz-c-warn").classList.toggle("hidden", !hw.isSystemDriveLowSpace);
    $("wiz-hero-status").textContent = `${ddrStr} \u00b7 ${hw.physicalCores}C VERIFIED \u00b7 READY TO INITIALIZE`;
  }

  const curDir = s.modelsDir || state.defaultModelsDir;
  $("wiz-models-dir").textContent = curDir;
  $("btn-wiz-default-dir").classList.toggle(
    "hidden",
    curDir.replace(/\\+$/, "").toLowerCase() === state.defaultModelsDir.replace(/\\+$/, "").toLowerCase()
  );

  if (!state.wizardHydrated) {
    const tierVal = normalizeKvTierValue(s.mnemoKvEnabled !== false, s.mnemoKvRamFraction);
    state.wizardKvTier = tierVal;
    document.querySelectorAll("#wiz-kv-seg .cfg-seg-btn").forEach((b) => {
      b.classList.toggle("selected", b.dataset.kv === tierVal);
    });
    $("wiz-kv-hint").textContent = formatWizKvHint(tierVal);
    $("wiz-chk-e5").checked = s.autoE5 !== false;
    state.wizardHydrated = true;
  }
}

function renderHardware() {
  const hw = state.hardware;
  if (!hw) return;
  const shortCpu = (hw.cpuName || "CPU").replace(/\s+Processor$/i, "").replace(/\s+\d+-Core$/i, "");
  $("hw-cpu").textContent = `${shortCpu} (${hw.physicalCores}C)`;
  $("hw-ram").textContent = `${hw.availRamGib.toFixed(0)}/${hw.totalRamGib.toFixed(0)}G free`;
  $("c-drive-warn").classList.toggle("hidden", !hw.isSystemDriveLowSpace);
}

function makeTrashSvg() {
  const ic = svgEl("svg", { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "2", "stroke-linecap": "round", "stroke-linejoin": "round" });
  ic.append(
    svgEl("polyline", { points: "3 6 5 6 21 6" }),
    svgEl("path", { d: "M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" })
  );
  return ic;
}

function renderHeroModel() {
  const selId = state.settings?.selectedModelId || "minicpm5";
  const cat = (state.catalog || []).find((m) => m.id.toLowerCase() === selId.toLowerCase());
  const custom = !cat ? (state.customModels || []).find((c) => c.id.toLowerCase() === selId.toLowerCase()) : null;

  $("hero-logo").replaceChildren(createLiquidGlassEmblem(selId, 74, true));
  $("hero-title").textContent = cat ? cat.displayName : (custom ? custom.displayName : (state.plan?.modelName || "Select a model"));
  $("hero-desc").textContent = cat
    ? cat.subtitle
    : (custom ? custom.path : "Drag the circular disc or add a local GGUF in Settings");

  const optTag = $("hero-opt-tag");
  if (cat && cat.isOptimizedE5) {
    optTag.textContent = (cat.id === "mneme1" && cat.quant === "q3") ? "IMATRIX" : (cat.quant === "q3" ? "E6" : "E5");
    optTag.classList.remove("hidden");
  } else if (cat && cat.isDenseGpu && cat.hasDraft) {
    optTag.textContent = "DFLASH2";
    optTag.classList.remove("hidden");
  } else {
    optTag.classList.add("hidden");
  }

  // Inline 1-Click Quant Switch (hidden for local GGUFs and for Nanbeige in OVERLOAD where GPU is automatic)
  const qSeg = $("quant-seg");
  qSeg.classList.remove("hidden");
  if (!cat || (cat.isDenseGpu && state.settings?.overloadMode)) {
    qSeg.classList.add("is-vacant");
  } else {
    qSeg.classList.remove("is-vacant");
    const q0 = $("q-btn-0");
    const q1 = $("q-btn-1");
    // v9.1: a third quant where the catalog has one (Qwen3.8-Flash-Next UD-Q2_K_XL: the expert cache fits)
    const q2 = $("q-btn-2");
    const hasQ2 = !cat.isDenseGpu && !!cat.hasDirectQ2;
    q2.classList.toggle("hidden", !hasQ2);
    q2.classList.toggle("active", hasQ2 && cat.quant === "q2");
    if (cat.isDenseGpu) {
      const gpuOn = cat.quant === "gpu" && cat.gpuReadyForDense;
      q0.dataset.q = "gpu";
      q0.textContent = cat.gpuReadyForDense ? "GPU \u00b7 DF2" : "GPU (4G+)";
      q0.disabled = !cat.gpuReadyForDense;
      q0.classList.toggle("active", gpuOn);
      q1.dataset.q = "cpu";
      q1.textContent = "CPU \u00b7 0G";
      q1.disabled = false;
      q1.classList.toggle("active", !gpuOn);
    } else {
      // Qwen3.8-Flash-Next ships as published (Unsloth Dynamic), no E5/E6 requantization
      const asPublished = String(cat.id).startsWith("qwen38");
      q0.dataset.q = "q4";
      q0.textContent = asPublished ? "UD-Q4" : ((state.settings?.autoE5 !== false) ? "Q4 \u00b7 E5" : "Q4");
      q0.disabled = false;
      q0.classList.toggle("active", cat.quant !== "q3" && cat.quant !== "q2");
      q1.dataset.q = "q3";
      q1.textContent = cat.id === "mneme1"
        ? "Q3 \u00b7 imx"
        : asPublished ? "UD-Q3" : ((state.settings?.autoE5 !== false) ? "Q3 \u00b7 E6" : "Q3");
      q1.disabled = false;
      q1.classList.toggle("active", cat.quant === "q3");
      // v9.3.1: the Hub downloads any quant, so the switch offers the quants on disk; before any is, all of them
      const anyOnDisk = !!(cat.hasQ4Base || cat.hasQ3 || cat.hasQ2);
      const show = anyOnDisk
        ? { q4: !!cat.hasQ4Base, q3: !!cat.hasQ3, q2: hasQ2 && !!cat.hasQ2 }
        : { q4: true, q3: true, q2: hasQ2 };
      q0.classList.toggle("hidden", !show.q4);
      q1.classList.toggle("hidden", !show.q3);
      q2.classList.toggle("hidden", !show.q2);
      qSeg.classList.toggle("is-vacant", (show.q4 ? 1 : 0) + (show.q3 ? 1 : 0) + (show.q2 ? 1 : 0) <= 1);
    }
    void qSeg.offsetWidth;
    syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb");
    requestAnimationFrame(() => syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb"));
  }

  // Active Download / Optimization Wavy Bar
  const dl = cat ? state.downloads[cat.id] : null;
  const dlActive = !!(dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5"));
  $("hero-dl-wrap").classList.toggle("hidden", !dlActive);
  if (dlActive) {
    const pct = dl.bytesTotal > 0 ? Math.min(100, (100 * dl.bytesDone) / dl.bytesTotal) : 0;
    $("hero-dl-bar").style.width = `${dl.stage === "optimizing_e5" ? 100 : pct.toFixed(1)}%`;
    $("hero-dl-text").textContent = dl.stage === "optimizing_e5"
      ? (dl.message || "Optimizing E5/E6...")
      : `File ${dl.fileIndex}/${dl.fileCount} \u00b7 ${pct.toFixed(1)}% \u00b7 ${dl.megabytesPerSec.toFixed(1)} MB/s`;
    const armCancel = state.confirmDeleteKey === `cancel:${cat.id}`;
    $("hero-dl-discard").textContent = armCancel ? "Sure?" : "Del";
  }

  // Circular Trash Button (2-click safety)
  const delBtn = $("hero-del-btn");
  if (cat && !dlActive && cat.isInstalled) {
    delBtn.classList.remove("hidden");
    const qLbl = (cat.quant || "q4").toUpperCase();
    const otherExists = cat.quant === "q3" ? !!cat.hasQ4Base : !!cat.hasQ3;
    const otherLbl = cat.quant === "q3" ? "Q4" : "Q3";
    const armed = state.confirmDeleteKey === `del:${cat.id}:${cat.quant || "q4"}`;
    delBtn.classList.toggle("armed", armed);
    if (armed) {
      delBtn.textContent = "Delete?";
    } else {
      delBtn.replaceChildren(makeTrashSvg());
    }
    delBtn.title = armed
      ? `Click again to delete ${qLbl}`
      : (otherExists ? `Delete ${qLbl} only (${otherLbl} stays intact)` : `Delete ${qLbl} model files`);
  } else if (cat && !dlActive && cat.partialBytes > 0) {
    delBtn.classList.remove("hidden");
    const armed = state.confirmDeleteKey === `part:${cat.id}`;
    delBtn.classList.toggle("armed", armed);
    if (armed) {
      delBtn.textContent = "Delete?";
    } else {
      delBtn.replaceChildren(makeTrashSvg());
    }
    delBtn.title = armed
      ? "Click again to delete partial download"
      : `Delete partial download (${(cat.partialBytes / 1073741824).toFixed(1)} GB)`;
  } else {
    delBtn.classList.add("hidden");
    delBtn.classList.remove("armed");
  }
}

function renderGpuToggle(s, p) {
  const g = p && p.gpu;
  const dev = state.gpuDevice;
  const row = $("row-gpu");
  const chk = $("chk-gpu");
  let lock = "";
  if (!state.gpuProbed) lock = "DETECTING GPU\u2026";
  else if (g && !g.available) lock = g.lockReason || "NO VULKAN GPU";
  else if (!g && !dev) lock = "NO VULKAN GPU";
  const isOverload = !!s.overloadMode;
  const locked = lock !== "" || isOverload;
  const effectiveGpuOn = lock === "" && (isOverload ? !!dev : (g ? !!g.enabled : !!s.gpuEnabled));
  chk.disabled = locked;
  chk.checked = effectiveGpuOn;
  row.classList.toggle("cfg-hazard", lock !== "");
  const rawName = (g && g.deviceName) || (dev && dev.name) || "";
  const shortName = rawName.replace(/^NVIDIA\s+GeForce\s+/i, "").replace(/^AMD\s+Radeon\s+/i, "");
  const total = (g && g.totalMib) || (dev && dev.totalMib) || 0;
  $("gpu-name").textContent = lock !== ""
    ? `LOCKED \u00b7 ${lock}`
    : (isOverload
      ? (shortName ? `${shortName} \u00b7 AUTO OVERLOAD` : "AUTO OVERLOAD")
      : (shortName ? `${shortName} \u00b7 ${(total / 1024).toFixed(0)}G` : ""));
  const idle = $("chk-gpu-idle");
  idle.checked = s.gpuIdleBoost !== false;
  $("chk-auto-tune").checked = s.autoTune !== false;
  idle.disabled = lock !== "" || !effectiveGpuOn;
  $("row-gpu-idle").classList.toggle("cfg-hazard", idle.disabled);
}

function renderGpuBudget(p) {
  const g = p && p.gpu;
  const s = state.settings || {};
  const on = !!(g && g.available && g.enabled);
  const presets = (g && Array.isArray(g.presets)) ? g.presets : [];
  const sel = g && g.available ? (on ? g.preset : (s.gpuPreset ?? 1)) : -1;

  // Per-model GPU glass toggle on Hero Transport Dock (hidden for Nanbeige & hidden in OVERLOAD where GPU is auto-full)
  const heroGpuChip = $("hero-gpu-chip");
  heroGpuChip.classList.remove("hidden");
  if (!p || p.arch === "nanbeige" || p.overload || !g || !g.available) {
    heroGpuChip.classList.add("is-vacant");   // v9.3.1: keeps its place, so the delete button does not move
  } else {
    heroGpuChip.classList.remove("is-vacant");
    heroGpuChip.classList.toggle("is-on", on);
    const pShort = GPU_PILL_SHORT[g.preset] || "GPU";
    const vCompact = g.estVramMib >= 1000 ? `${(g.estVramMib / 1024).toFixed(1)}G` : `${Math.round(g.estVramMib)}M`;
    $("hero-gpu-chip-lbl").textContent = on
      ? (g.mode === "fit"
        ? `Auto split \u00b7 ${vCompact}`
        : g.mode === "mec"
        ? `Expert cache \u00b7 ${vCompact}`
        : g.mode === "hybrid" && g.gpuExpertLayers > 0
        ? `Hybrid ${g.gpuExpertLayers}L \u00b7 ${vCompact}`
        : `${pShort} \u00b7 ${formatVram(g.estVramMib)}`)
      : "CPU Only";
    const capNote = g.capMib > 0 ? ` \u00b7 VRAM cap ~${(g.capMib / 1024).toFixed(1)} GB (reset in Settings)` : "";
    heroGpuChip.title = on
      ? `GPU Assist ${GPU_PRESET_TITLES[g.preset] || "ON"} (${formatVram(g.estVramMib)} VRAM) — click to switch to CPU Only${capNote}`
      : "GPU Assist OFF for this model — click to enable";
  }

  // Config 2 streamlined GPU presets: PROMPT (weight streaming, index 1/0) and GENERATE (full MAX budget, index 3/2)
  const box = $("gpu-presets");
  box.replaceChildren();
  box.classList.toggle("hidden", !(g && g.available));
  const promptItem = presets.find((x) => x.index === 1 && x.available)
    || presets.find((x) => x.index === 0 && x.available)
    || presets.find((x) => x.index === 1)
    || presets[0];
  const genItem = presets.find((x) => x.index === 3 && x.available)
    || presets.find((x) => x.index === 2 && x.available)
    || presets.find((x) => x.index === 3)
    || presets[presets.length - 1];
  const cpuDecode = promptItem && promptItem.available ? promptItem.decodeTps : 0;
  const twoChoices = [];
  if (promptItem) twoChoices.push({ label: "PROMPT", item: promptItem, targetIdx: promptItem.index === 0 ? 0 : 1, active: !p.overload && sel <= 1 });
  if (genItem) twoChoices.push({ label: "GENERATE", item: genItem, targetIdx: 3, active: !!p.overload || sel >= 2 });

  twoChoices.forEach(({ label, item: x, targetIdx, active }) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "gpu-preset";
    b.dataset.preset = String(targetIdx);
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(active));
    b.classList.toggle("active", active);
    b.classList.toggle("locked", !x.available);
    b.disabled = !x.available || !!p.overload;
    const size = document.createElement("span");
    size.className = "gp-size mono";
    size.textContent = x.available ? formatVram(x.vramMib) : formatVram(x.vramMib).replace("~", "\u2264");
    const title = document.createElement("span");
    title.className = "gp-title";
    title.textContent = label;
    const eff = document.createElement("span");
    eff.className = "gp-eff mono";
    if (!x.available) eff.textContent = x.lockReason || "LOCKED";
    else if (x.mode === "stream") eff.textContent = `prompt ~${Math.round(x.promptTps)} t/s`;
    else if (x.mode === "mec") eff.textContent = Number(x.cacheMib) > 0 ? `Cache ${(x.cacheMib / 1024).toFixed(1)}G \u00b7 ~${x.decodeTps.toFixed(0)} t/s` : `Expert cache \u00b7 ~${x.decodeTps.toFixed(0)} t/s`;
    else if (x.mode === "hybrid" && x.expertLayers > 0) eff.textContent = `Hybrid ${x.expertLayers}L \u00b7 ~${x.decodeTps.toFixed(0)} t/s`;
    else eff.textContent = `gen ~${x.decodeTps.toFixed(1)} t/s`;
    const kvLabel = KV_LABELS[x.kvType] || "KV";
    b.title = p.overload
      ? "OVERLOAD automatically uses full GPU VRAM"
      : (x.mode === "stream"
        ? `Prompt streamed through GPU (ub ${x.ubatch}); generation stays on CPU`
        : (x.mode === "mec"
          ? `OVERLOAD Expert cache: dense + ${kvLabel} + the hottest experts (${(x.cacheMib / 1024).toFixed(1)} GB) in VRAM, the rest read from RAM over PCIe; exact`
          : x.mode === "hybrid"
          ? `OVERLOAD Hybrid: dense + ${kvLabel} + ${x.expertLayers} routed MoE layers in VRAM`
          : (x.kvOnGpu === false
            ? (x.kvGpuSparse ? "Dense weights + mnemo-kv C4 GPU sparse attention in VRAM" : "Dense weights in VRAM; KV served by mnemo-kv in RAM/NVMe")
            : `Dense weights + ${kvLabel} cache in VRAM`)));
    b.append(size, title, eff);
    box.appendChild(b);
  });

  const fc = $("gpu-forecast");
  const resetCapBtn = $("btn-reset-gpu-cap");
  if (!g || !g.available) {
    fc.textContent = g && g.lockReason ? `LOCKED \u00b7 ${g.lockReason}` : "";
    resetCapBtn.classList.toggle("hidden", !(g && g.capMib > 0));
  } else {
    const cur = presets.find((x) => x.index === sel) || null;
    const promptTps = cur ? cur.promptTps : g.estPrefillTps;
    const decodeTps = cur ? cur.decodeTps : 0;
    const cpuPrompt = Math.round(g.estCpuPrefillTps);
    const resident = cur && cur.mode !== "stream";
    const gen = resident
      ? `GEN ~${decodeTps.toFixed(1)} tok/s (CPU ~${cpuDecode.toFixed(1)}) \u00b7 ${KV_LABELS[cur.kvType] || "KV"}`
      : "GEN on CPU";
    const cap = g.capMib > 0 ? ` \u00b7 limit ~${(g.capMib / 1024).toFixed(1)} GB` : "";
    fc.textContent = `${on ? "" : "OFF \u00b7 "}PROMPT ~${Math.round(promptTps)} t/s (CPU ~${cpuPrompt}) \u00b7 ${gen}${cap}`;
    resetCapBtn.classList.toggle("hidden", !(g.capMib > 0));
  }

  // Right metric cell (Prompt GPU vs Desktop Smoothness — zero truncation!)
  const lagKey = $("ui-lag-key");
  const lagVal = $("ui-lag-val");
  if (on) {
    const cur = presets.find((x) => x.index === g.preset);
    lagKey.textContent = "Prompt (GPU) \u00b7 Zero-Lag";
    lagVal.textContent = `~${Math.round(cur ? cur.promptTps : g.estPrefillTps)} tok/s`;
    lagVal.className = "metric-val good";
  } else {
    lagKey.textContent = "Desktop Smoothness";
    lagVal.textContent = "Zero-Lag \u00b7 0 drops";
    lagVal.className = "metric-val good";
  }
}

function renderSettingsTab() {
  const hw = state.hardware;
  const s = state.settings;
  const p = state.plan;
  if (!s) return;

  $("cfg-models-dir").textContent = s.modelsDir || state.defaultModelsDir;
  $("btn-default-dir").title = `Use ${state.defaultModelsDir}`;
  const secDir = s.secondaryModelsDir || "";
  const mirrorOn = !!(p && p.envVars && p.envVars.LLAMA_MOE_SSD_MIRROR_DIR);
  $("cfg-secondary-dir").textContent = secDir
    ? (mirrorOn ? `${secDir} · mirror active (half the SSD reads)` : secDir)
    : "Not set (single NVMe)";
  $("btn-clear-sec-dir").classList.toggle("hidden", !secDir);
  if ($("btn-mirror-model")) $("btn-mirror-model").classList.toggle("hidden", !secDir || mirrorOn);
  const copy = state.rig?.accel;
  if ($("btn-remove-sec-copy")) $("btn-remove-sec-copy").classList.toggle("hidden", !secDir || !copy);
  if (secDir && copy) {
    $("cfg-secondary-dir").textContent = `${secDir} \u00b7 ${copy.sparse ? "accelerator" : "mirror"} ${copy.gib.toFixed(1)} GB` + (mirrorOn ? " \u00b7 in use" : "");
  }
  const accelEl = $("cfg-accel-gb");
  if (accelEl) {
    accelEl.classList.toggle("hidden", !secDir);
    if (document.activeElement !== accelEl) accelEl.value = String(Math.round(s.accelBudgetGib || 16));
  }

  if (hw) {
    $("cfg-drive-free").textContent = `${hw.modelsDriveRoot} \u00b7 ${hw.modelsDriveFreeGib.toFixed(1)} GiB free`;
  }
  const autoE5On = s.autoE5 !== false;
  $("chk-e5").checked = autoE5On;
  $("cfg-e5-warn").classList.toggle("hidden", autoE5On);
  $("chk-idle-boost").checked = s.idleBoost !== false;
  renderGpuToggle(s, p);

  const ctx = s.contextSize || 4096;
  syncContextTracks(ctx);

  const kvSupported = !p || p.mnemoKvSupported !== false;
  const tierVal = normalizeKvTierValue(s.mnemoKvEnabled !== false, s.mnemoKvRamFraction);
  const tierShort = formatKvTierShort(tierVal);
  const ctxK = Math.round(ctx / 1024);

  document.querySelectorAll("#cfg-kv-seg .cfg-seg-btn").forEach((b) => {
    b.disabled = !kvSupported;
    b.classList.toggle("selected", b.dataset.kv === tierVal);
  });

  const kvBadge = $("cfg-kv-badge");
  const isQsa = p && p.arch === "qwen4exp";
  if (!kvSupported) {
    kvBadge.className = "pill pill-amber mono";
    kvBadge.textContent = "NATIVE QSA";
    $("cfg-kv-savings").textContent = p
      ? `${ctxK}K \u00b7 NATIVE QSA active (${p.kvBytesGib.toFixed(2)} GiB KV) — trained sparse attention`
      : "NATIVE QSA — trained sparse attention natively";
  } else if (tierVal === "0.00") {
    kvBadge.className = "pill pill-amber mono";
    kvBadge.textContent = "STOCK KV";
    $("cfg-kv-savings").textContent = p
      ? `${ctxK}K Stock Q8_0 KV: ${p.stockKvBytesGib.toFixed(2)} GiB (mnemo-kv Off)`
      : `${ctxK}K Stock llama.cpp Q8_0 KV (mnemo-kv Off)`;
  } else if (ctx < 16384 && p && p.mnemoKvActive && (p.mnemoKvRamFraction || 0) >= 0.99) {
    kvBadge.className = "pill pill-green mono";
    kvBadge.textContent = "K8V4 RAM";
    $("cfg-kv-savings").textContent = `${ctxK}K Pure-RAM K8V4 (v5.2): ${p.kvBytesGib.toFixed(2)} GiB \u00b7 0 SSD I/O`;
  } else if (ctx < 16384) {
    kvBadge.className = "pill pill-cyan mono";
    kvBadge.textContent = isQsa ? "QSA AUTO \u226516K" : "AUTO \u226516K";
    $("cfg-kv-savings").textContent = `${ctxK}K compact RAM KV \u00b7 mnemo-kv v5.2 K8V4 (${tierShort}) auto-activates at \u226516K`;
  } else {
    kvBadge.className = "pill pill-green mono";
    kvBadge.textContent = isQsa ? `QSA K8V4 ${tierShort}` : (tierVal === "1.00" ? "K8V4 RAM" : `K8V4 ${tierShort}`);
    if (p && p.mnemoKvActive) {
      if (tierVal === "1.00") {
        $("cfg-kv-savings").textContent = `${ctxK}K Pure-RAM K8V4: ${p.kvBytesGib.toFixed(2)} GiB (stock Q8_0: ${p.stockKvBytesGib.toFixed(2)} GiB \u00b7 0 SSD)`;
      } else {
        const saved = Math.max(0, p.stockKvBytesGib - p.kvBytesGib);
        $("cfg-kv-savings").textContent = `${ctxK}K K8V4 KV RAM: ${p.kvBytesGib.toFixed(2)} GiB vs stock ${p.stockKvBytesGib.toFixed(2)} GiB (saved ${saved.toFixed(2)} GiB)`;
      }
    } else {
      $("cfg-kv-savings").textContent = `${ctxK}K: mnemo-kv v5.2 K8V4 ${tierShort} active (constant RAM 32K–256K)`;
    }
  }

  const port = s.apiPort || 11435;
  $("cfg-port").value = String(port);
  $("cfg-api-url").textContent = `http://127.0.0.1:${port}/v1`;
}

function updateModeButtons(mode, plan) {
  const canBal = !plan || plan.balancedSupported !== false;
  const canTur = canBal && (!plan || plan.turboSupported !== false);
  const llSub = $("mode-lossless-sub");
  const balBtn = $("mode-balanced");
  const balSub = $("mode-balanced-sub");
  const turBtn = $("mode-turbo");
  const turSub = $("mode-turbo-sub");

  const llTps = plan && plan.estimatedLosslessTokPerSec > 0 ? ` \u00b7 ~${plan.estimatedLosslessTokPerSec.toFixed(1)} t/s` : "";
  const balTps = plan && plan.estimatedBalancedTokPerSec > 0 ? ` \u00b7 ~${plan.estimatedBalancedTokPerSec.toFixed(1)} t/s` : "";
  const turTps = plan && plan.estimatedTurboTokPerSec > 0 ? ` \u00b7 ~${plan.estimatedTurboTokPerSec.toFixed(1)} t/s` : "";

  // v9.0: two modes, Exact (lossless) and Fast (Balanced tail-skip); a Turbo setting kept from earlier versions shows as Fast
  llSub.textContent = `bit-exact${llTps}`;
  balBtn.disabled = !canBal;
  turBtn.disabled = !canTur;

  if (!canBal) {
    $("mode-lossless").classList.add("active");
    balBtn.classList.remove("active");
    turBtn.classList.remove("active");
    const exactLbl = plan?.gpu?.mode === "hybrid" || plan?.gpu?.mode === "mec" ? "Exact on GPU" : "Lossless only";
    balSub.textContent = exactLbl;
    turSub.textContent = exactLbl;
  } else {
    const effMode = (mode === "turbo" && !canTur) ? "balanced" : mode;
    $("mode-lossless").classList.toggle("active", effMode !== "balanced" && effMode !== "turbo");
    balBtn.classList.toggle("active", effMode === "balanced" || effMode === "turbo");
    turBtn.classList.toggle("active", effMode === "turbo");
    // v9.2.3: in OVERLOAD's MAX Fast is the fastest KV cache (exact expert routing), not the expert tail-skip
    const kvBits = { "f16": "16-bit", "q8_0": "8-bit", "q8_0/q4_0": "8/4-bit" };
    if (plan && plan.balancedKvType) balSub.textContent = `KV ${kvBits[plan.balancedKvType] || plan.balancedKvType}${balTps}`;
    else if (plan && plan.arch === "nanbeige") balSub.textContent = `C4 + safe${balTps}`;
    else if (plan && plan.arch === "qwen4exp") balSub.textContent = `<1% loss${balTps}`;
    else balSub.textContent = `~1% loss${balTps}`;

    if (!canTur) {
      const minG = plan && plan.turboMinRamGib > 0 ? plan.turboMinRamGib.toFixed(1) : "4.5";
      turSub.textContent = `Need \u2265 ${minG}G RAM`;
    } else if (plan && plan.arch === "nanbeige") {
      turSub.textContent = `Fast C4${turTps}`;
    } else {
      turSub.textContent = `Fast${turTps}`;
    }
  }
}

function renderPlan() {
  const p = state.plan;
  const hw = state.hardware;
  if (!p || !hw) {
    $("host-tps").textContent = "--";
    $("kv-mode-val").textContent = "--";
    $("plan-preview-pill").classList.add("hidden");
    updateModeButtons("lossless", null);
    renderGpuBudget(null);
    return;
  }

  state.ramMin = p.ramMinGib;
  state.ramMax = p.overload && p.ramSliderMaxGib > 0 ? p.ramSliderMaxGib : p.ramMaxGib;
  // v9.5.3: the expert cache waits for free RAM: the track goes on to what it needs (at least 6% of it, to be seen and grabbed)
  state.ramNeed = p.overload && p.cacheRamNeedGib > 0
    ? Math.max(p.cacheRamNeedGib, state.ramMax + 0.06 * (state.ramMax - state.ramMin)) : 0;
  state.ramValue = state.ramNeed > 0 && p.ramAskedGib > 0 ? state.ramNeed : p.ramTargetGib;
  state.ramLocked = !!p.ramLocked || (state.ramMax - state.ramMin < 0.05);
  $("plan-preview-pill").classList.toggle("hidden", p.isInstalled !== false);

  if (state.ramLocked) {
    const inGpu = p.gpu && p.gpu.enabled && (p.gpu.mode === "dense" || p.gpu.mode === "hybrid" || p.gpu.mode === "mec");
    if (p.overload) {
      if (p.gpu && p.gpu.mode === "fit") {
        $("sl-locked-title").textContent = `llama.cpp's own split \u00b7 ${formatVram(p.gpu.estVramMib)} VRAM + RAM`;
        $("sl-locked-sub").textContent = "Our plan did not start or was slower";
        $("ram-min-lbl").textContent = "llama.cpp -fit";
        $("ram-break").textContent = "As much on the GPU as fits";
        $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
      } else if (p.gpu && p.gpu.mode === "mec") {
        const cacheGib = Number(p.gpu.cacheMib) > 0 ? `${(p.gpu.cacheMib / 1024).toFixed(1)} GB ` : "";
    $("sl-locked-title").textContent = `OVERLOAD Auto \u00b7 Expert cache ${cacheGib}VRAM (${formatVram(p.gpu.estVramMib)}) + ${p.ramTargetGib.toFixed(1)} GB RAM`;
        $("sl-locked-sub").textContent = "Zero SSD I/O \u00b7 exact";
        $("ram-min-lbl").textContent = "Hot experts on GPU";
        $("ram-break").textContent = "Auto max VRAM + pinned RAM";
        $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
      } else if (p.gpu && p.gpu.mode === "hybrid" && p.gpu.gpuExpertLayers >= p.gpu.moeLayers) {
        $("sl-locked-title").textContent = `OVERLOAD Auto \u00b7 100% in VRAM (${formatVram(p.gpu.estVramMib)})`;
        $("sl-locked-sub").textContent = "Zero SSD I/O";
        $("ram-min-lbl").textContent = "100% in VRAM";
        $("ram-break").textContent = "Auto max VRAM + RAM";
        $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
      } else if (p.gpu && p.gpu.mode === "hybrid" && p.gpu.gpuExpertLayers > 0) {
        $("sl-locked-title").textContent = `OVERLOAD Auto \u00b7 ${p.gpu.gpuExpertLayers}/${p.gpu.moeLayers}L VRAM (${formatVram(p.gpu.estVramMib)}) + ${p.ramTargetGib.toFixed(1)} GB RAM`;
        $("sl-locked-sub").textContent = "Zero SSD I/O";
        $("ram-min-lbl").textContent = `${p.gpu.gpuExpertLayers}/${p.gpu.moeLayers}L on GPU`;
        $("ram-break").textContent = "Auto max VRAM + 88% free RAM";
        $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
      } else if (!p.isMoe) {
        $("sl-locked-title").textContent = inGpu
          ? (p.gpu.kvOnGpu && !partBlocks(p)
            ? `OVERLOAD Auto \u00b7 ${blocksOnGpu(p)} + KV in VRAM (${formatVram(p.gpu.estVramMib)})`
            : `OVERLOAD Auto \u00b7 ${blocksOnGpu(p)} in VRAM (${formatVram(p.gpu.estVramMib)}) + ${p.ramTargetGib.toFixed(1)} GB RAM`)
          : `OVERLOAD Auto \u00b7 Pure CPU (${p.ramTargetGib.toFixed(1)} GB RAM)`;
        $("sl-locked-sub").textContent = inGpu
          ? (partBlocks(p) ? "The rest on the CPU" : p.gpu.kvOnGpu ? "Full VRAM KV" : (p.gpu.kvGpuSparse ? "C4 GPU Sparse" : "Zero SSD I/O"))
          : "Zero SSD I/O";
        $("ram-min-lbl").textContent = inGpu ? gpuBlocksNote(p) : "Pure CPU kq256";
        $("ram-break").textContent = inGpu
          ? (p.gpu.kvOnGpu ? `KV in VRAM (${(p.gpu.kvType || "q8_0").toUpperCase()})` : (p.gpu.kvGpuSparse ? "C4 GPU KV active" : "KV in RAM"))
          : "The whole model in RAM";
        $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
      } else {
        const pctStr = p.poolMb <= 0 ? "100% in RAM" : `${p.cachePct.toFixed(0)}% hot MoE`;
        $("sl-locked-title").textContent = inGpu
          ? `OVERLOAD Auto \u00b7 Dense VRAM (${formatVram(p.gpu.estVramMib)}) + ${p.ramTargetGib.toFixed(1)} GB RAM`
          : `OVERLOAD Auto \u00b7 ${p.ramTargetGib.toFixed(1)} GB RAM (${pctStr})`;
        $("sl-locked-sub").textContent = p.poolMb <= 0 ? "Zero SSD I/O" : "NVMe SSD overflow";
        $("ram-min-lbl").textContent = inGpu ? "Dense on GPU" : "Pure CPU";
        $("ram-break").textContent = `Auto max hardware (${pctStr})`;
        $("ram-plateau-lbl").textContent = p.poolMb <= 0 ? "0 GB SSD I/O" : "Direct I/O NVMe";
      }
    } else if (p.gpu && p.gpu.mode === "hybrid" && p.gpu.gpuExpertLayers >= p.gpu.moeLayers) {
      $("sl-locked-title").textContent = `100% resident in VRAM (${p.ramTargetGib.toFixed(1)} GB fixed)`;
      $("sl-locked-sub").textContent = "Zero SSD I/O";
      $("ram-min-lbl").textContent = "100% in VRAM";
      $("ram-break").textContent = "GPU Hybrid";
      $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
    } else {
      const gpuLockTag = (!inGpu && p.gpu && !p.gpu.available && p.gpu.lockReason) ? ` (${p.gpu.lockReason})` : "";
      $("sl-locked-title").textContent = inGpu
        ? `${blocksOnGpu(p)} on the GPU (${formatVram(p.gpu.estVramMib)}) \u00b7 ${p.ramTargetGib.toFixed(1)} GB RAM`
        : `Pure CPU dense${gpuLockTag} \u00b7 ${p.ramTargetGib.toFixed(1)} GB fixed`;
      $("sl-locked-sub").textContent = inGpu
        ? (partBlocks(p) ? "The rest on the CPU" : p.gpu.kvOnGpu ? "Full VRAM KV" : (p.gpu.kvGpuSparse ? "C4 GPU Sparse" : "No SSD streaming"))
        : "No SSD streaming";
      $("ram-min-lbl").textContent = inGpu ? gpuBlocksNote(p) : "Pure CPU kq256";
      $("ram-break").textContent = inGpu
        ? (p.gpu.kvOnGpu ? `KV in VRAM (${(p.gpu.kvType || "q8_0").toUpperCase()})` : (p.gpu.kvGpuSparse ? "C4 GPU KV active" : "KV in RAM"))
        : "The whole model in RAM";
      $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
    }
  } else {
    const denseG = Math.min(p.fixedBytesGib, p.ramTargetGib);
    const cacheG = Math.max(0, p.ramTargetGib - denseG);
    const pctStr = p.poolMb <= 0 ? "100%" : `${p.cachePct.toFixed(0)}%`;
    $("ram-min-lbl").textContent = `${p.ramMinGib.toFixed(1)} GB min`;
    $("ram-break").textContent = `Dense+KV ${denseG.toFixed(1)}G \u00b7 Hot MoE ${cacheG.toFixed(1)}G (${pctStr})`;
    $("ram-plateau-lbl").textContent = `${p.ramMaxGib.toFixed(1)} GB all-in-RAM`;
  }

  // v9.3.3: what more memory would buy (a 16 GB laptop with other programs open held 22% of MiniCPM5's experts in RAM and
  // spent a quarter of each token waiting for the SSD)
  const needGib = p.ramMaxGib - p.ramTargetGib;
  $("ram-break").title = (p.isMoe && p.poolMb > 0 && needGib > 0.3)
    ? `${p.cachePct.toFixed(0)}% of the experts are in RAM; the rest is read from the SSD. ${needGib.toFixed(1)} GB more ` +
      `for the model holds all of them: close other programs and raise the RAM slider, then start the model again.`
    : "";

  const shortGib = p.cacheRamNeedGib > 0 ? Math.max(0.1, Math.ceil((p.cacheRamNeedGib - p.cacheRamFreeGib) * 10) / 10) : 0;
  $("ram-break").classList.toggle("is-short", shortGib > 0);
  $("ram-plateau-lbl").classList.toggle("is-short", shortGib > 0);
  if (shortGib > 0) {
    // v9.5.4: only together with the VRAM other programs hold
    const alsoGb = p.freeTokPerSec > 0 && p.cacheTokPerSec >= p.freeTokPerSec ? Math.max(0.1, Math.ceil((p.freeVramNeedMib - p.vramFreeMib) / 102.4) / 10) : 0;
    $("ram-break").textContent = alsoGb > 0
      ? `Free ${shortGib.toFixed(1)} GB RAM and ${alsoGb.toFixed(1)} GB VRAM for ~${p.cacheTokPerSec.toFixed(0)} tok/s`
      : `Free ${shortGib.toFixed(1)} GB more RAM for ~${p.cacheTokPerSec.toFixed(0)} tok/s`;
    $("ram-plateau-lbl").textContent = `expert cache ${p.cacheRamNeedGib.toFixed(1)} GB`;
    $("ram-break").title = `The expert cache keeps every expert in RAM the GPU reads directly. It needs ${p.cacheRamNeedGib.toFixed(1)} GB of free RAM; ` +
      `${p.cacheRamFreeGib.toFixed(1)} GB is free now. Close programs that hold memory (browsers, WSL, virtual machines): the plan changes by itself.`;
  }

  updateModeButtons(p.mode, p);
  renderTunedPill();

  const baseTps = p.estimatedBaseTokPerSec > 0 ? p.estimatedBaseTokPerSec : p.estimatedTokPerSec;
  const kvPen = Math.max(0, p.estimatedKvPenaltyTokPerSec || 0);
  const ctxK = Math.round((p.contextSize || 4096) / 1024);

  $("net-speed-key").textContent = `Speed (0 \u2192 ${ctxK}K)`;
  $("host-tps").textContent = kvPen > 0.05
    ? `${baseTps.toFixed(1)} \u2192 ${p.estimatedTokPerSec.toFixed(1)} t/s`
    : `~${p.estimatedTokPerSec.toFixed(1)} tok/s`;

  $("kv-cost-key").textContent = kvPen > 0.05
    ? `KV Cache \u00b7 -${kvPen.toFixed(1)} t/s`
    : "KV Cache \u00b7 0.0 drop";

  const kvVal = $("kv-mode-val");
  if (p.gpu && p.gpu.enabled && p.gpu.kvOnGpu) {
    const kvLbl = KV_LABELS[p.gpu.kvType] || "VRAM KV";
    kvVal.textContent = `VRAM ${kvLbl.replace(/^KV\s+/i, "")}`;
    kvVal.className = "metric-val good";
  } else if (p.mnemoKvActive) {
    const pct = Math.round((p.mnemoKvRamFraction || 0.20) * 100);
    kvVal.textContent = (p.gpu && p.gpu.enabled && p.gpu.kvGpuSparse)
      ? "mnemo-kv C4 GPU"
      : (pct >= 99 ? "mnemo-kv RAM" : `mnemo-kv ${pct}/${100 - pct}`);
    kvVal.className = "metric-val";
  } else if (ctxK >= 16) {
    kvVal.textContent = "Stock Q8_0 KV";
    kvVal.className = "metric-val danger";
  } else {
    kvVal.textContent = "Compact RAM KV";
    kvVal.className = "metric-val";
  }

  syncContextTracks(state.settings?.contextSize || 4096);
  renderGpuBudget(p);
  requestAnimationFrame(updateSplitSliderVisual);
}

/** v9.7: the plan follows what this PC measured, or a tuning runs now. */
function renderTunedPill() {
  const pill = $("plan-tuned-pill"), t = state.tuning, r = state.plan?.recipe;
  pill.classList.toggle("hidden", !t && !r?.changed);
  pill.classList.toggle("is-live", !!t);
  pill.textContent = t ? `Tuning ${t.step} of ${t.of}` : "Tuned for this PC";
  pill.title = t ? "Trying launch plans of this model. Open Bench to follow or skip it"
    : r?.changed ? `${r.name}: ${r.baseGenTps.toFixed(0)} \u2192 ${r.genTps.toFixed(0)} tok/s measured here. Open Bench for the details` : "";
}

function renderEngineStatus() {
  const e = state.engine;
  if (!e) return;
  const st = e.state || "stopped";
  const isRunning = st === "ready" || st === "loading";
  const selId = state.settings?.selectedModelId || "";
  const isSameRunning = isRunning && (e.modelId || "").toLowerCase() === selId.toLowerCase();
  const cat = (state.catalog || []).find((m) => m.id.toLowerCase() === selId.toLowerCase());
  const needsDownload = !!(cat && !cat.isInstalled);
  const activeDl = needsDownload ? state.downloads[cat.id] : null;
  const port = e.port || state.settings?.apiPort || 11435;

  // Dramatic full-stage living aura shift when Running!
  document.documentElement.dataset.running = isRunning ? "true" : "false";
  const runKey = ((isRunning ? e.modelId : selId) || "").toLowerCase();
  const pal = MODEL_RUN_PALETTES[runKey] || MODEL_RUN_PALETTES.default;
  document.documentElement.style.setProperty("--run-core", pal.core);
  document.documentElement.style.setProperty("--run-mid", pal.mid);
  document.documentElement.style.setProperty("--run-outer", pal.outer);
  document.documentElement.style.setProperty("--run-ray", pal.ray);

  // Kicker line (live status OR zero-lag threads)
  const tCount = state.plan?.threads || 4;
  if (isSameRunning) {
    const warming = st === "loading" && /warming/i.test(e.lastLogLine || "");
    $("hero-kicker").textContent = st === "loading"
      ? (warming ? `Warming GPU \u00b7 :${port}` : `Loading engine \u00b7 :${port}`)
      : `Live on :${port} \u00b7 Zero-Lag -t ${tCount}`;
  } else if (state.settings?.overloadMode) {
    const g = state.plan?.gpu;
    const gpuTag = g && g.enabled
      ? (g.mode === "fit"
        ? `llama.cpp split (${formatVram(g.estVramMib)})`
        : g.mode === "mec"
        ? `Expert cache (${formatVram(g.estVramMib)})`
        : g.mode === "hybrid" && g.gpuExpertLayers > 0
        ? `Hybrid ${g.gpuExpertLayers}L (${formatVram(g.estVramMib)})`
        : `GPU ${formatVram(g.estVramMib)}`)
      : "Full RAM CPU";
    $("hero-kicker").textContent = `OVERLOAD \u00b7 ${gpuTag} \u00b7 -t ${tCount}`;
  } else {
    $("hero-kicker").textContent = `Zero-Lag -t ${tCount}`;
  }

  // Fixed 62x62 Circular Hero FAB State Machine (NEVER stretches or pushes neighbors!)
  const fab = $("hero-fab");
  const fSvg = $("fab-svg");
  const fCap = $("fab-cap");
  fab.classList.remove("is-running-this", "is-switch");
  fab.disabled = (!isRunning && !state.plan && !needsDownload) || !!activeDl;

  if (isSameRunning) {
    fab.classList.add("is-running-this");
    fSvg.replaceChildren(
      svgEl("rect", { x: 6.5, y: 5.5, width: 4, height: 13, rx: 1.6 }),
      svgEl("rect", { x: 13.5, y: 5.5, width: 4, height: 13, rx: 1.6 })
    );
    const warming = st === "loading" && /warming/i.test(e.lastLogLine || "");
    fCap.textContent = st === "loading"
      ? (warming ? "WARMING GPU..." : "LOADING...")
      : `Running \u00b7 :${port}`;
    fab.title = "Stop engine";
  } else if (activeDl) {
    const pct = activeDl.bytesTotal > 0 ? Math.min(100, (100 * activeDl.bytesDone) / activeDl.bytesTotal) : 0;
    fSvg.replaceChildren(svgEl("path", { d: "M12 4v11m0 0l-4.5-4.5M12 15l4.5-4.5M5 19h14", fill: "none", stroke: "currentColor", "stroke-width": "2.4", "stroke-linecap": "round", "stroke-linejoin": "round" }));
    fCap.textContent = activeDl.stage === "optimizing_e5" ? "Optimizing..." : `${pct.toFixed(0)}%`;
    fab.title = "Downloading...";
  } else if (needsDownload) {
    const dlGib = (cat.quant === "q3" && cat.hasDirectQ3 && cat.q3DownloadGib > 0) ? cat.q3DownloadGib : (cat.quant === "q2" && cat.hasDirectQ2 && cat.q2DownloadGib > 0) ? cat.q2DownloadGib : cat.downloadGib;
    fSvg.replaceChildren(svgEl("path", { d: "M12 4v11m0 0l-4.5-4.5M12 15l4.5-4.5M5 19h14", fill: "none", stroke: "currentColor", "stroke-width": "2.4", "stroke-linecap": "round", "stroke-linejoin": "round" }));
    if (cat.quant === "q3" && cat.hasQ4Base && cat.id !== "mneme1") fCap.textContent = "Build Q3";
    else if (cat.partialBytes > 0) fCap.textContent = `Resume ${(cat.partialBytes / 1073741824).toFixed(1)}/${dlGib.toFixed(1)}G`;
    else fCap.textContent = `Download \u00b7 ${dlGib.toFixed(1)} GB`;
    fab.title = fCap.textContent;
  } else if (isRunning) {
    fab.classList.add("is-switch");
    fSvg.replaceChildren(svgEl("path", { d: "M7 16V4m0 0L3 8m4-4l4 4M17 8v12m0 0l4-4m-4 4l-4-4", fill: "none", stroke: "currentColor", "stroke-width": "2.2", "stroke-linecap": "round", "stroke-linejoin": "round" }));
    fCap.textContent = `Switch from ${e.modelName || e.modelId || "active"}`;
    fab.title = "Switch running model";
  } else {
    fSvg.replaceChildren(svgEl("path", { d: "M8 5.14v14l11-7-11-7z" }));
    fCap.textContent = cat && cat.isInstalled ? `Ready \u00b7 ${cat.sizeGib.toFixed(1)} GB` : "Ready to launch";
    fab.title = "Launch engine";
  }

  $("chat-dot").className = `status-dot ${st}`;
  $("chat-model-name").textContent = st === "ready"
    ? `${e.modelName} \u00b7 WS ${e.peakWsGib.toFixed(2)} GiB`
    : (st === "loading" ? `Loading ${e.modelName}...` : "Engine stopped — launch on Control");

  const live = $("live-strip");
  live.classList.toggle("hidden", !isRunning);
  if (isRunning) {
    $("live-ws").textContent = `WS: ${e.currentWsGib.toFixed(2)}G (peak ${e.peakWsGib.toFixed(2)}G)`;
    $("live-hit").textContent = e.liveHitPfPct > 0 ? `hit+pf: ${e.liveHitPfPct.toFixed(1)}%` : "hit+pf: warm...";
    $("live-wait").textContent = e.liveWaitMs > 0 ? `wait: ${e.liveWaitMs.toFixed(1)} ms` : "wait: --";
    $("live-status-text").textContent = `${st.toUpperCase()} :${port}`;
  }

  renderDiscFrame();
}

// ==================== UPDATER RELEASE NOTES RENDERER (SAFE DOM) ====================

function appendReleaseInline(parent, text) {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(text)) !== null) {
    if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    const tok = m[0];
    if (tok.startsWith("**") && tok.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.className = "upd-bold";
      strong.textContent = tok.slice(2, -2).replace(/`/g, "");
      parent.appendChild(strong);
    } else if (tok.startsWith("`") && tok.endsWith("`")) {
      const code = document.createElement("code");
      code.className = "upd-code";
      code.textContent = tok.slice(1, -1);
      parent.appendChild(code);
    } else if (tok.startsWith("[")) {
      const closeBracket = tok.indexOf("]");
      const label = closeBracket > 1 ? tok.slice(1, closeBracket) : tok;
      parent.appendChild(document.createTextNode(label));
    }
    last = m.index + tok.length;
  }
  if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
}

function renderReleaseNotesCard(box, titleText, notes) {
  box.replaceChildren();
  const head = document.createElement("div");
  head.className = "upd-head";
  head.textContent = titleText;
  box.appendChild(head);

  const lines = (notes || "").replace(/\r\n/g, "\n").split("\n");
  let inCode = false;
  let ul = null;
  const flushList = () => {
    if (ul) { box.appendChild(ul); ul = null; }
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("```")) { inCode = !inCode; continue; }
    if (inCode || !line) { flushList(); continue; }
    if (line.startsWith("|") || /^#\s+/.test(line)) { flushList(); continue; }
    if (/^#{2,3}\s+/.test(line)) {
      const heading = line.replace(/^#{2,3}\s+/, "").replace(/`/g, "");
      if (/which file|sha-?256|checksum/i.test(heading)) { flushList(); continue; }
      flushList();
      const sec = document.createElement("div");
      sec.className = "upd-sec";
      sec.textContent = heading.toUpperCase();
      box.appendChild(sec);
      continue;
    }
    if (/^[-*]\s+/.test(line)) {
      if (!ul) { ul = document.createElement("ul"); ul.className = "upd-list"; }
      const li = document.createElement("li");
      li.className = "upd-li";
      appendReleaseInline(li, line.replace(/^[-*]\s+/, ""));
      ul.appendChild(li);
      continue;
    }
    flushList();
    const p = document.createElement("div");
    p.className = "upd-p";
    appendReleaseInline(p, line);
    box.appendChild(p);
  }
  flushList();
}

function renderUpdateStatus(u) {
  $("btn-check-updates").disabled = false;
  if (!u) return;
  const box = $("cfg-update-status");
  if (u.error) {
    box.replaceChildren();
    box.textContent = `Check failed: ${u.error}`;
    $("btn-install-update").classList.add("hidden");
    $("btn-open-release").classList.remove("hidden");
    return;
  }
  if (u.updateAvailable) {
    const sizeMb = u.assetBytes > 0 ? ` (${(u.assetBytes / (1024 * 1024)).toFixed(1)} MB)` : "";
    renderReleaseNotesCard(box, `UPDATE READY: ${u.currentVersion} \u2192 ${u.latestVersion}${sizeMb}`, u.releaseNotes || "");
    $("btn-install-update").classList.toggle("hidden", !u.assetUrl);
    $("btn-install-update").disabled = false;
    $("btn-open-release").classList.remove("hidden");
  } else {
    box.replaceChildren();
    box.textContent = `Up to date (${u.currentVersion} == latest ${u.latestVersion}).`;
    $("btn-install-update").classList.add("hidden");
    $("btn-open-release").classList.remove("hidden");
  }
}

// ==================== SAFE MARKDOWN/CODE DOM BUILDER & CHAT ====================

function buildSafeRichContent(container, text) {
  container.replaceChildren();
  const src = (text || "").replace(/\r\n/g, "\n");
  const lines = src.split("\n");
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^```([a-zA-Z0-9_+-]*)\s*$/);
    if (fence) {
      const lang = fence[1] || "code";
      const codeLines = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      const codeText = codeLines.join("\n");

      const block = document.createElement("div");
      block.className = "code-block";
      const head = document.createElement("div");
      head.className = "code-head";
      const lbl = document.createElement("span");
      lbl.textContent = lang.toUpperCase();
      const copyBtn = document.createElement("button");
      copyBtn.className = "m3-btn m3-tonal-pill btn-xs";
      copyBtn.textContent = "Copy";
      copyBtn.addEventListener("click", () => post({ cmd: "copy_text", text: codeText }));
      head.append(lbl, copyBtn);

      const pre = document.createElement("pre");
      pre.className = "code-pre";
      pre.textContent = codeText;
      block.append(head, pre);
      container.appendChild(block);
      continue;
    }

    if (!line.trim()) { i++; continue; }

    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      const hr = document.createElement("hr");
      hr.className = "md-hr";
      container.appendChild(hr);
      i++;
      continue;
    }

    const hMatch = line.match(/^\s*(#{1,6})\s+(.*)$/);
    if (hMatch) {
      const lvl = Math.min(4, hMatch[1].length);
      const h = document.createElement("div");
      h.className = `md-h md-h${lvl}`;
      appendInlineText(h, hMatch[2].replace(/\s+#+\s*$/, ""));
      container.appendChild(h);
      i++;
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const bq = document.createElement("blockquote");
      bq.className = "md-quote";
      const qLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i++;
      }
      appendInlineText(bq, qLines.join("\n"));
      container.appendChild(bq);
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[i + 1])) {
      const splitRow = (r) => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const tbl = document.createElement("table");
      tbl.className = "md-table";
      const thead = document.createElement("thead");
      const htr = document.createElement("tr");
      for (const cell of splitRow(line)) {
        const th = document.createElement("th");
        appendInlineText(th, cell);
        htr.appendChild(th);
      }
      thead.appendChild(htr);
      tbl.appendChild(thead);
      i += 2;
      const tbody = document.createElement("tbody");
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const tr = document.createElement("tr");
        for (const cell of splitRow(lines[i])) {
          const td = document.createElement("td");
          appendInlineText(td, cell);
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
        i++;
      }
      tbl.appendChild(tbody);
      const wrap = document.createElement("div");
      wrap.className = "md-table-wrap";
      wrap.appendChild(tbl);
      container.appendChild(wrap);
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const ul = document.createElement("ul");
      ul.className = "md-list";
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        const li = document.createElement("li");
        appendInlineText(li, lines[i].replace(/^\s*[-*+]\s+/, ""));
        ul.appendChild(li);
        i++;
      }
      container.appendChild(ul);
      continue;
    }

    if (/^\s*\d+[.)]\s+/.test(line)) {
      const ol = document.createElement("ol");
      ol.className = "md-list";
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
        const li = document.createElement("li");
        appendInlineText(li, lines[i].replace(/^\s*\d+[.)]\s+/, ""));
        ol.appendChild(li);
        i++;
      }
      container.appendChild(ol);
      continue;
    }

    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^```/.test(lines[i]) &&
      !/^\s*#{1,6}\s+/.test(lines[i]) &&
      !/^\s*>\s?/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)]\s+/.test(lines[i]) &&
      !/^\s*([-*_])\1{2,}\s*$/.test(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[i + 1]))
    ) {
      pLines.push(lines[i]);
      i++;
    }
    const p = document.createElement("p");
    p.className = "md-p";
    appendInlineText(p, pLines.join("\n"));
    container.appendChild(p);
  }
}

function appendInlineText(container, chunk) {
  const tokenRe = /(`[^`\n]+`|\*\*[^*\n]+\*\*|__[^_\n]+__|~~[^~\n]+~~|\*(?!\s)[^*\n]+?(?<!\s)\*|\[[^\]]+\]\(https?:\/\/[^)\s]+\))/g;
  let last = 0;
  let m;
  while ((m = tokenRe.exec(chunk)) !== null) {
    if (m.index > last) container.appendChild(document.createTextNode(chunk.slice(last, m.index)));
    const tok = m[0];
    if (tok.startsWith("`") && tok.endsWith("`")) {
      const code = document.createElement("code");
      code.className = "inline-code";
      code.textContent = tok.slice(1, -1);
      container.appendChild(code);
    } else if ((tok.startsWith("**") && tok.endsWith("**")) || (tok.startsWith("__") && tok.endsWith("__"))) {
      const strong = document.createElement("strong");
      strong.textContent = tok.slice(2, -2);
      container.appendChild(strong);
    } else if (tok.startsWith("~~") && tok.endsWith("~~")) {
      const del = document.createElement("del");
      del.textContent = tok.slice(2, -2);
      container.appendChild(del);
    } else if (tok.startsWith("*") && tok.endsWith("*")) {
      const em = document.createElement("em");
      em.textContent = tok.slice(1, -1);
      container.appendChild(em);
    } else if (tok.startsWith("[")) {
      const mid = tok.indexOf("](");
      const label = tok.slice(1, mid);
      const url = tok.slice(mid + 2, -1);
      const a = document.createElement("a");
      a.className = "md-link";
      a.href = "#";
      a.textContent = label;
      a.title = url;
      a.addEventListener("click", (e) => {
        e.preventDefault();
        post({ cmd: "open_url", url });
      });
      container.appendChild(a);
    }
    last = m.index + tok.length;
  }
  if (last < chunk.length) container.appendChild(document.createTextNode(chunk.slice(last)));
}

function renderChatMessages() {
  const box = $("chat-messages");
  const msgs = state.messages || [];
  if (msgs.length === 0) {
    box.replaceChildren();
    $("btn-chat-stop").classList.add("hidden");
    return;
  }
  box.replaceChildren();
  for (const m of msgs) box.appendChild(createMessageNode(m));
  $("btn-chat-stop").classList.toggle("hidden", !state.isGenerating);
  scrollChatToBottom();
}

function createMessageNode(m) {
  const el = document.createElement("article");
  el.className = `msg ${m.role}`;
  el.dataset.id = m.id;

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  const roleLbl = document.createElement("span");
  roleLbl.textContent = m.role === "user" ? "YOU" : "mnemonic";
  const speedLbl = document.createElement("span");
  speedLbl.className = "msg-tps";
  speedLbl.textContent = m.tokPerSec > 0 ? `${m.tokPerSec.toFixed(1)} tok/s` : (m.isStreaming ? "streaming..." : "");
  meta.append(roleLbl, speedLbl);
  el.appendChild(meta);

  if (m.reasoning) {
    const det = document.createElement("details");
    det.className = "msg-reasoning";
    det.open = state.openThinkingIds.has(m.id);
    det.addEventListener("toggle", () => {
      if (det.open) state.openThinkingIds.add(m.id);
      else state.openThinkingIds.delete(m.id);
    });
    const sum = document.createElement("summary");
    sum.textContent = "THINKING TRACE";
    const rBody = document.createElement("div");
    rBody.className = "msg-reasoning-body";
    rBody.textContent = m.reasoning;
    det.append(sum, rBody);
    el.appendChild(det);
  }

  const body = document.createElement("div");
  body.className = "msg-body";
  buildSafeRichContent(body, m.content);
  el.appendChild(body);

  if (m.error) {
    const err = document.createElement("div");
    err.className = "msg-err";
    err.textContent = `Error: ${m.error}`;
    el.appendChild(err);
  }
  if (m.role === "assistant") {
    // v9.0: copy the answer, regenerate the last one
    const acts = document.createElement("div");
    acts.className = "msg-acts";
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "msg-act";
    copy.textContent = "Copy";
    copy.addEventListener("click", () => {
      const cur = (state.messages || []).find((x) => x.id === m.id);
      post({ cmd: "copy_text", text: (cur || m).content || "" });
    });
    const regen = document.createElement("button");
    regen.type = "button";
    regen.className = "msg-act msg-regen";
    regen.textContent = "Regenerate";
    regen.addEventListener("click", () => {
      if (state.isGenerating) return;
      post({ cmd: "chat_regenerate" });
    });
    acts.append(copy, regen);
    el.appendChild(acts);
  }
  el.classList.toggle("streaming", !!m.isStreaming);
  return el;
}

function updateMessageNodeInPlace(el, m) {
  el.classList.toggle("streaming", !!m.isStreaming);
  const speedLbl = el.querySelector(".msg-tps");
  if (speedLbl) {
    speedLbl.textContent = m.tokPerSec > 0 ? `${m.tokPerSec.toFixed(1)} tok/s` : (m.isStreaming ? "streaming..." : "");
  }
  const body = el.querySelector(".msg-body");
  if (m.reasoning) {
    let det = el.querySelector("details.msg-reasoning");
    if (!det) {
      det = document.createElement("details");
      det.className = "msg-reasoning";
      det.open = state.openThinkingIds.has(m.id);
      det.addEventListener("toggle", () => {
        if (det.open) state.openThinkingIds.add(m.id);
        else state.openThinkingIds.delete(m.id);
      });
      const sum = document.createElement("summary");
      sum.textContent = "THINKING TRACE";
      const rBody = document.createElement("div");
      rBody.className = "msg-reasoning-body";
      det.append(sum, rBody);
      el.insertBefore(det, body || null);
    }
    const rBody = det.querySelector(".msg-reasoning-body");
    if (rBody && rBody.textContent !== m.reasoning) rBody.textContent = m.reasoning;
  }
  if (body) {
    body.replaceChildren();
    buildSafeRichContent(body, m.content);
  }
  let err = el.querySelector(".msg-err");
  if (m.error) {
    if (!err) {
      err = document.createElement("div");
      err.className = "msg-err";
      el.appendChild(err);
    }
    err.textContent = `Error: ${m.error}`;
  } else if (err) {
    err.remove();
  }
}

function applyChatDelta(d) {
  let msg = state.messages.find((m) => m.id === d.messageId);
  if (!msg) {
    post({ cmd: "get_state" });
    return;
  }
  const box = $("chat-messages");
  const nearBottom = (box.scrollHeight - box.scrollTop - box.clientHeight) < 96;

  if (d.deltaText) msg.content += d.deltaText;
  if (d.reasoningDelta) msg.reasoning += d.reasoningDelta;
  if (d.tokPerSec > 0) msg.tokPerSec = d.tokPerSec;
  if (d.error) msg.error = d.error;
  msg.isStreaming = !d.done;
  state.isGenerating = !d.done;

  const existing = document.querySelector(`.msg[data-id="${d.messageId}"]`);
  if (existing) updateMessageNodeInPlace(existing, msg);
  else renderChatMessages();

  $("btn-chat-stop").classList.toggle("hidden", !state.isGenerating);
  const ws = state.engine?.peakWsGib ? ` \u00b7 WS ${state.engine.peakWsGib.toFixed(2)} GiB` : "";
  // v9.0 "why slow": a finished answer well under the plan's forecast says so, with the usual causes in the tooltip
  const fc = state.plan?.estimatedTokPerSec || 0;
  const slow = d.done && fc > 0 && msg.tokPerSec > 0 && msg.tokPerSec < fc * 0.6;
  $("chat-metrics").textContent = d.done
    ? `Done \u00b7 ${msg.tokPerSec.toFixed(1)} tok/s${ws}${slow ? ` \u00b7 below forecast ~${fc.toFixed(0)}` : ""}`
    : `Streaming \u00b7 ${msg.tokPerSec.toFixed(1)} tok/s${ws}`;
  $("chat-metrics").title = slow
    ? "Slower than planned: a long context (the KV scan grows), another app on the GPU or the CPU (games, browser video), " +
      "Windows moving VRAM to shared memory, the PC on battery, or the first answers while the expert cache warms up. " +
      "Bench measures it; Rig > Analyze system re-measures the machine."
    : "";
  if (nearBottom) scrollChatToBottom();
}

function scrollChatToBottom() {
  const box = $("chat-messages");
  box.scrollTop = box.scrollHeight;
}

function renderBenchResult(r) {
  $("bench-results-card").classList.remove("hidden");
  $("btn-run-bench").disabled = false;
  $("btn-cancel-bench").classList.add("hidden");
  $("bench-wavy").classList.add("hidden");
  // v9.0.3 Bench v2: median of the measured runs, their range, the warm-up run and the time to the first token
  // v9.3.1: a big number with its unit; the range, warm-up and first token on the line under it
  const big = (id, value, unit) => {
    const n = $(id);
    n.replaceChildren(document.createTextNode(value), Object.assign(document.createElement("small"), { textContent: ` ${unit}` }));
  };
  big("b-gen", r.genTps.toFixed(1), "tok/s");
  const range = r.runs > 1 ? `${r.genTpsMin.toFixed(1)}\u2013${r.genTpsMax.toFixed(1)}, median of ${r.runs}` : "one run";
  const warm = r.runs > 1 && r.firstRunGenTps > 0 ? ` \u00b7 warm-up ${r.firstRunGenTps.toFixed(1)}` : "";
  $("b-gen-sub").textContent = `${range}${warm}`;
  big("b-prompt", r.promptTps >= 100 ? r.promptTps.toFixed(0) : r.promptTps.toFixed(1), "tok/s");
  $("b-prompt-sub").textContent = r.ttftMs > 0 ? `first token in ${(r.ttftMs / 1000).toFixed(2)} s` : "";
  big("b-ws", r.peakWsGib.toFixed(1), "GiB");
  $("b-ws-sub").textContent = r.ramTargetGib > 0 ? `plan: ${r.ramTargetGib.toFixed(1)} GB` : "";
  big("b-ui", r.ui.maxMs.toFixed(1), "ms");
  $("b-ui-sub").textContent = r.ui.over16Ms > 0 ? `${r.ui.over16Ms} frames over 16.6 ms` : "no frame over 16.6 ms";
  $("b-moe-raw").textContent = (r.moeLines || []).join("\n") + `\n\n${r.markdownRow}`;
}

// ==================== BRIDGE LISTENER & BOOT ====================

renderBrandEmblem(false, false);
initDisc();
updateNavIndicator();

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    try {
      const msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data;
      switch (msg.event) {
        case "state":
          state.hardware = msg.hardware;
          state.rig = msg.rig || null;
          state.rigCalibration = msg.rigCalibration || state.rigCalibration || null;
          state.settings = msg.settings;
          state.chatSampling = msg.chatSampling || null;
          // v9.3: one mode (Exact) for now; the Exact/Fast switch comes back when the bridge offers Fast again
          $("mode-group").classList.toggle("hidden", msg.fastModeAvailable !== true);
          if (msg.defaultModelsDir) state.defaultModelsDir = msg.defaultModelsDir;
          state.catalog = msg.catalog || [];
          state.customModels = msg.customModels || [];
          state.plan = msg.plan;
          state.gpuDevice = msg.gpuDevice || null;
          state.gpuProbed = !!msg.gpuProbed;
          state.engine = msg.engine;
          // v9.1: the bridge sends the chat only when it changed; a settings change keeps the rendered messages
          if (Array.isArray(msg.messages)) {
            state.messages = msg.messages;
            state.chatDirty = true;
          }
          state.isGenerating = !!msg.isGenerating;
          state.downloads = msg.activeDownloads || {};
          state.lastBench = msg.lastBench || null;
          state.tuning = msg.tuning || null;
          state.lastUpdate = msg.lastUpdateCheck || null;
          if (msg.version) {
            $("cfg-cur-ver").textContent = msg.version;
            if (msg.engineName) $("cfg-engine-ver").textContent = msg.engineName;
          if (msg.engineInfo) {
            const ei = msg.engineInfo;
            $("cfg-about-ver").textContent = (ei.name || "").replace(/^mnemonic \(engine\)\s*/i, "") || "1.0.0";
            $("cfg-about-base").textContent = `${ei.base || "llama.cpp"}${ei.baseDate ? ` (${ei.baseDate})` : ""}`;
            const short = (f) => (f || "").replace(/^llama-server-?/, "").replace(/\.exe$/i, "").replace(/^$/, "cpu").replace("clang", "openmp");
            $("cfg-about-active").textContent = ei.active ? short(ei.active) : "no model selected";
            $("cfg-about-builds").textContent = Array.isArray(ei.builds) && ei.builds.length ? ei.builds.map(short).join(" \u00b7 ") : "none found";
          }
          }
          $("btn-run-bench").disabled = !!msg.isBenchmarking;
          $("btn-cancel-bench").classList.toggle("hidden", !msg.isBenchmarking);
          $("bench-wavy").classList.toggle("hidden", !msg.isBenchmarking);
          if (Array.isArray(msg.benchLog) && msg.benchLog.length > 0) {
            $("bench-log").textContent = msg.benchLog.join("\n") + "\n";
          }
          renderAll();
          requestWindowAutoFit();
          if (msg.initialTab && msg.initialTab !== state.activeTab) {
            switchTab(msg.initialTab);
          }
          break;
        case "switch_tab":
          switchTab(msg.tab);
          break;
        case "gpu":
          state.gpuProbed = !!msg.gpuProbed;
          state.gpuDevice = msg.gpuDevice || null;
          if (msg.plan) state.plan = msg.plan;
          if (msg.rig) state.rig = msg.rig;
          renderPlan();
          renderRigTab();
          renderSettingsTab();
          break;
        case "plan":
          state.plan = msg.plan;
          renderPlan();
          renderSettingsTab();
          renderEngineStatus();
          break;
        case "download_progress":
          state.downloads[msg.data.modelId] = msg.data;
          if (msg.data.stage === "done" || msg.data.stage === "cancelled" || msg.data.stage === "error") {
            delete state.downloads[msg.data.modelId];
          }
          renderDiscFrame();
          renderHeroModel();
          renderEngineStatus();
          break;
        case "engine_status":
          state.engine = msg.data;
          renderEngineStatus();
          break;
        case "chat_delta":
          applyChatDelta(msg.data);
          break;
        case "bench_progress":
          $("btn-run-bench").disabled = !!msg.running;
          $("btn-cancel-bench").classList.toggle("hidden", !msg.running);
          $("bench-wavy").classList.toggle("hidden", !msg.running);
          $("bench-log").textContent += `${msg.line}\n`;
          $("bench-log").scrollTop = $("bench-log").scrollHeight;
          break;
        case "tune":
          state.tuning = msg.running ? { step: msg.step, of: msg.of, best: msg.best, model: msg.model } : null;
          renderTunedPill();
          break;
        case "bench_result":
          state.lastBench = msg.data;
          renderBenchResult(msg.data);
          break;
        case "update_status":
          state.lastUpdate = msg.data;
          renderUpdateStatus(msg.data);
          break;
        case "update_progress":
          if (msg.data) {
            $("cfg-update-status").textContent = msg.data.message || "";
            if (msg.data.stage === "downloading" || msg.data.stage === "verifying" || msg.data.stage === "extracting" || msg.data.stage === "applying") {
              $("cfg-update-prog").classList.remove("hidden");
              $("cfg-update-bar").style.width = `${Math.max(5, Math.min(100, msg.data.percent || 0)).toFixed(0)}%`;
            } else if (msg.data.stage === "error") {
              $("btn-install-update").disabled = false;
              $("btn-check-updates").disabled = false;
            }
          }
          break;
        case "toast":
          if (msg.level === "error") {
            const wizBtn = $("btn-wiz-init");
            if (wizBtn) {
              wizBtn.disabled = false;
              $("wiz-btn-icon").textContent = "\u25B6";
              $("wiz-btn-text").textContent = "Initialize mnemonic";
              $("wiz-init-progress").classList.add("hidden");
              $("wiz-init-bar").style.width = "0%";
            }
          }
          showToast(msg.level, msg.message);
          break;
      }
    } catch (err) {
      console.error("Bridge parse error:", err);
    }
  });
}

// Initial hydration
post({ cmd: "get_state" });
