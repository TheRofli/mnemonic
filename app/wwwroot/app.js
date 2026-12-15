// mnemonic v8.0.0 — Seamless Liquid Glass × Yandex Vibe × Google Material 3 Expressive
// Zero external dependencies, safe DOM APIs only, full C# WebView2 bridge integration.

const post = (payload) => {
  if (window.chrome?.webview) {
    window.chrome.webview.postMessage(JSON.stringify(payload));
  }
};

const $ = (id) => document.getElementById(id);

const state = {
  hardware: null,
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
  ramLocked: false,
  lastRenderedOverload: null,
};

const MODEL_RUN_PALETTES = {
  qwen4:      { core: "#6d78ff", mid: "#3b42f6", outer: "#261280", ray: "rgba(130, 155, 255, 0.62)" },
  mneme1:     { core: "#ffaa2e", mid: "#ff5c00", outer: "#7a1fa2", ray: "rgba(255, 185, 70, 0.68)" },
  minicpm5:   { core: "#24e5ff", mid: "#007bff", outer: "#0a2472", ray: "rgba(65, 235, 255, 0.64)" },
  nanbeige43: { core: "#34f5a8", mid: "#0ea874", outer: "#064e3b", ray: "rgba(85, 255, 190, 0.62)" },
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

function createLiquidGlassEmblem(rawId, size = 56, floating = true, isOverload = false) {
  const id = (rawId || "").toLowerCase();
  const uid = `lg_${id || "custom"}_${++svgUidSeq}`;
  const wrap = document.createElement("div");
  wrap.className = floating ? "glass-float-anim" : "";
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

  if (id === "mnemonic") {
    // Zero-letter Johnny Mnemonic / Mnemosyne Neural Triquetra Prism:
    // Cool blue-green glass in 16GB Safe -> Aggressive blazing crimson-red glass in OVERLOAD!
    const stops = isOverload
      ? [["0%", "#ffb3ba", 0.98], ["35%", "#ff2a4d", 0.94], ["72%", "#e11d48", 0.94], ["100%", "#ff6b1a", 0.96]]
      : [["0%", "#7effea", 0.96], ["42%", "#17d9c4", 0.88], ["76%", "#0ea5e9", 0.90], ["100%", "#2563eb", 0.92]];
    const g1 = makeShimmerGrad(`${uid}_g1`, stops, isOverload ? "3.2s" : "4.8s");
    const gCore = svgEl("radialGradient", { id: `${uid}_core`, cx: "40%", cy: "35%", r: "65%" });
    if (isOverload) {
      gCore.append(
        svgEl("stop", { offset: "0%", "stop-color": "#fff7e0", "stop-opacity": "1" }),
        svgEl("stop", { offset: "48%", "stop-color": "#ff5252", "stop-opacity": "0.95" }),
        svgEl("stop", { offset: "100%", "stop-color": "#b91c1c", "stop-opacity": "0.85" })
      );
    } else {
      gCore.append(
        svgEl("stop", { offset: "0%", "stop-color": "#ffffff", "stop-opacity": "0.98" }),
        svgEl("stop", { offset: "55%", "stop-color": "#5ef7df", "stop-opacity": "0.90" }),
        svgEl("stop", { offset: "100%", "stop-color": "#0284c7", "stop-opacity": "0.75" })
      );
    }
    defs.append(g1, gCore);
    svg.append(defs);

    const g = svgEl("g", { filter: `url(#${uid}_glow)` });
    const lobePath = "M 32 7 C 45 7, 51 20, 42 31 C 37 37, 27 37, 22 31 C 13 20, 19 7, 32 7 Z";
    for (const deg of [0, 120, 240]) {
      const lg = svgEl("g", { transform: `rotate(${deg} 32 32)` });
      lg.append(
        svgEl("path", { d: lobePath, fill: `url(#${uid}_g1)`, "fill-opacity": isOverload ? "0.48" : "0.38", stroke: `url(#${uid}_g1)`, "stroke-width": "3.4", "stroke-linejoin": "round" }),
        svgEl("path", { d: lobePath, fill: `url(#${uid}_sh)`, "fill-opacity": "0.55" }),
        svgEl("path", { d: lobePath, fill: "none", stroke: "#ffffff", "stroke-width": "0.95", "stroke-opacity": "0.62" })
      );
      g.append(lg);
    }
    g.append(
      svgEl("polygon", { points: "32,21 41,32 32,43 23,32", fill: `url(#${uid}_core)`, stroke: "#ffffff", "stroke-width": "1.1", "stroke-opacity": "0.82" }),
      svgEl("polygon", { points: "32,21 41,32 32,32", fill: "#ffffff", opacity: "0.48" })
    );
    svg.append(g);
    wrap.append(svg);
    return wrap;
  }

  if (id === "qwen4") {
    // Official Qwen 3-blade hexagonal pinwheel — free-floating sapphire-violet liquid glass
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

  if (id === "mneme1") {
    // Official mneme-1 Jupiter + Orbiting Purple Moon Mneme — PURE SMOOTH LIQUID GLASS (no dashed ring!)
    const clipJ = svgEl("clipPath", { id: `${uid}_cj` });
    clipJ.append(svgEl("circle", { cx: 34, cy: 30, r: 23.5 }));

    const jBase = makeShimmerGrad(`${uid}_jb`, [
      ["0%", "#ffebaa", 0.95],
      ["40%", "#ffa338", 0.90],
      ["74%", "#e86e1c", 0.88],
      ["100%", "#6e2cc2", 0.94],
    ], "5.8s");

    const jBand = svgEl("linearGradient", { id: `${uid}_b1`, x1: "0%", y1: "0%", x2: "100%", y2: "100%" });
    jBand.append(
      svgEl("stop", { offset: "0%", "stop-color": "#7c3aed", "stop-opacity": "0.66" }),
      svgEl("stop", { offset: "100%", "stop-color": "#3b0d7a", "stop-opacity": "0.86" })
    );

    const jGlassDome = svgEl("radialGradient", { id: `${uid}_jr`, cx: "34%", cy: "24%", r: "72%" });
    jGlassDome.append(
      svgEl("stop", { offset: "0%", "stop-color": "#ffffff", "stop-opacity": "0.56" }),
      svgEl("stop", { offset: "54%", "stop-color": "#ffffff", "stop-opacity": "0.02" }),
      svgEl("stop", { offset: "100%", "stop-color": "#260852", "stop-opacity": "0.42" })
    );

    const moonGrad = svgEl("radialGradient", { id: `${uid}_mn`, cx: "76%", cy: "52%", r: "68%" });
    moonGrad.append(
      svgEl("stop", { offset: "0%", "stop-color": "#ffd27a", "stop-opacity": "0.96" }),
      svgEl("stop", { offset: "26%", "stop-color": "#6b28b8", "stop-opacity": "0.92" }),
      svgEl("stop", { offset: "72%", "stop-color": "#371269", "stop-opacity": "0.95" }),
      svgEl("stop", { offset: "100%", "stop-color": "#1e083d", "stop-opacity": "0.98" })
    );

    defs.append(clipJ, jBase, jBand, jGlassDome, moonGrad);
    svg.append(defs);

    const rootG = svgEl("g", { filter: `url(#${uid}_glow)` });
    const jGroup = svgEl("g", { "clip-path": `url(#${uid}_cj)` });
    jGroup.append(
      svgEl("circle", { cx: 34, cy: 30, r: 23.5, fill: `url(#${uid}_jb)` }),
      svgEl("path", { d: "M 6 13 Q 34 22 62 18 L 62 24.5 Q 34 28.5 6 19.5 Z", fill: `url(#${uid}_b1)`, opacity: "0.48" }),
      svgEl("path", { d: "M 6 28.5 Q 34 38 62 33.5 L 62 42 Q 34 46 6 36 Z", fill: `url(#${uid}_b1)`, opacity: "0.82" }),
      svgEl("path", { d: "M 8 43 Q 34 52 60 46 L 60 56 Q 34 60 8 52 Z", fill: `url(#${uid}_b1)`, opacity: "0.90" }),
      svgEl("path", { d: "M 6 20 Q 34 30 62 25 L 62 30.5 Q 34 35 6 26 Z", fill: "#fff4c9", opacity: "0.52" }),
      svgEl("circle", { cx: 34, cy: 30, r: 23.5, fill: `url(#${uid}_jr)` }),
      svgEl("circle", { cx: 34, cy: 30, r: 23.5, fill: `url(#${uid}_sh)`, opacity: "0.66" }),
      svgEl("ellipse", { cx: 25, cy: 16, rx: 10.5, ry: 4.5, fill: "#ffffff", opacity: "0.40", transform: "rotate(-22 25 16)" })
    );
    rootG.append(
      jGroup,
      svgEl("circle", { cx: 34, cy: 30, r: 23.2, fill: "none", stroke: "#ffffff", "stroke-width": "1.0", "stroke-opacity": "0.60" })
    );

    const moonG = svgEl("g");
    moonG.append(
      svgEl("circle", { cx: 16.5, cy: 46, r: 10, fill: `url(#${uid}_mn)` }),
      svgEl("circle", { cx: 16.5, cy: 46, r: 10, fill: `url(#${uid}_sh)`, opacity: "0.48" }),
      svgEl("path", { d: "M 18 36.4 A 9.8 9.8 0 0 1 20 55.2", fill: "none", stroke: "#ffd479", "stroke-width": "1.5", "stroke-linecap": "round", opacity: "0.92" }),
      svgEl("circle", { cx: 16.5, cy: 46, r: 9.7, fill: "none", stroke: "#ffffff", "stroke-width": "0.8", "stroke-opacity": "0.52" }),
      svgEl("ellipse", { cx: 13.5, cy: 41.5, rx: 3.4, ry: 1.6, fill: "#ffffff", opacity: "0.38", transform: "rotate(-28 13.5 41.5)" })
    );
    rootG.append(moonG);
    svg.append(rootG);
    wrap.append(svg);
    return wrap;
  }

  if (id === "minicpm5") {
    // Official OpenBMB 5-row staggered 10-brick matrix — free-floating cobalt + cyan glass prisms
    const gL = makeShimmerGrad(`${uid}_ml`, [["0%", "#60a5fa", 0.95], ["55%", "#2563eb", 0.90], ["100%", "#4f46e5", 0.92]], "5.0s");
    const gR = makeShimmerGrad(`${uid}_mr`, [["0%", "#a5f3fc", 0.96], ["50%", "#06d6f5", 0.90], ["100%", "#0284c7", 0.92]], "5.0s");
    defs.append(gL, gR);
    svg.append(defs);

    const g = svgEl("g", { filter: `url(#${uid}_glow)` });
    const rows = [
      { y: 6, x1: 6, x2: 28 },
      { y: 16.8, x1: 18, x2: 40 },
      { y: 27.6, x1: 6, x2: 28 },
      { y: 38.4, x1: 18, x2: 40 },
      { y: 49.2, x1: 6, x2: 28 },
    ];
    for (const r of rows) {
      g.append(
        svgEl("rect", { x: r.x1, y: r.y, width: 18.5, height: 8.4, rx: 2.8, fill: `url(#${uid}_ml)`, stroke: "#ffffff", "stroke-width": "0.65", "stroke-opacity": "0.52" }),
        svgEl("rect", { x: r.x2, y: r.y, width: 18.5, height: 8.4, rx: 2.8, fill: `url(#${uid}_mr)`, stroke: "#ffffff", "stroke-width": "0.65", "stroke-opacity": "0.58" }),
        svgEl("rect", { x: r.x1, y: r.y, width: 18.5, height: 8.4, rx: 2.8, fill: `url(#${uid}_sh)`, opacity: "0.55" }),
        svgEl("rect", { x: r.x2, y: r.y, width: 18.5, height: 8.4, rx: 2.8, fill: `url(#${uid}_sh)`, opacity: "0.60" })
      );
    }
    svg.append(g);
    wrap.append(svg);
    return wrap;
  }

  if (id === "nanbeige43") {
    // Official Nanbeige Pavilion — free-floating emerald-mint-jade liquid glass sculpture
    const gN = makeShimmerGrad(`${uid}_nb`, [
      ["0%", "#d1fae5", 0.96],
      ["45%", "#34d399", 0.90],
      ["80%", "#0d9488", 0.90],
      ["100%", "#22d3ee", 0.92],
    ], "5.3s");
    defs.append(gN);
    svg.append(defs);

    const g = svgEl("g", { filter: `url(#${uid}_glow)` });
    const shapes = [
      svgEl("path", { d: "M 16 10 Q 32 14 48 10 L 49 18.5 Q 32 22 15 18.5 Z" }),
      svgEl("path", { d: "M 5 24 Q 32 28.5 59 24 L 59 33 Q 32 37 5 33 Z" }),
      ...[10, 20, 30, 40, 50].map((px) => svgEl("rect", { x: px, y: 38.5, width: 6.2, height: 17, rx: 2.2 })),
    ];
    for (const sh of shapes) {
      const sh2 = sh.cloneNode();
      sh.setAttribute("fill", `url(#${uid}_nb)`);
      sh.setAttribute("stroke", "#ffffff");
      sh.setAttribute("stroke-width", "0.75");
      sh.setAttribute("stroke-opacity", "0.58");
      sh2.setAttribute("fill", `url(#${uid}_sh)`);
      sh2.setAttribute("opacity", "0.62");
      g.append(sh, sh2);
    }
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
  th.style.width = `${active.offsetWidth}px`;
  th.style.transform = `translateX(${active.offsetLeft}px)`;
}

function updateNavIndicator() {
  syncThumb("#top-nav", ".nav-tab.active", "nav-indicator");
}

function switchTab(tab) {
  if (!["ctrl", "chat", "bench", "cfg"].includes(tab)) tab = "ctrl";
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
  if (tab === "ctrl") {
    requestAnimationFrame(() => {
      syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb");
      syncThumb("#ctx-track", ".ctx-btn.active", "ctx-thumb");
      updateSplitSliderVisual();
    });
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
  syncThumb("#quant-seg", ".quant-seg-btn.active", "quant-thumb");
  syncThumb("#ctx-track", ".ctx-btn.active", "ctx-thumb");
  updateSplitSliderVisual();
});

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

function getAllDiscItems() {
  const out = [];
  for (const m of state.catalog || []) {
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
    disc.startY = e.clientY;
    disc.lastY = e.clientY;
    disc.lastTime = performance.now();
  });

  vp.addEventListener("pointermove", (e) => {
    if (!disc.dragging) return;
    const now = performance.now();
    const dy = e.clientY - disc.lastY;
    if (!disc.dragMoved && Math.abs(e.clientY - disc.startY) > 3) {
      disc.dragMoved = true;
      disc.pointerCaptured = true;
      vp.classList.add("dragging");
      try { vp.setPointerCapture(e.pointerId); } catch {}
      startDiscLoop();
    }
    if (!disc.dragMoved) return;
    const dt = Math.max(8, now - disc.lastTime);
    const deltaItems = -dy / 84;
    disc.pos += deltaItems;
    disc.vel = deltaItems * (16 / dt);
    disc.lastY = e.clientY;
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
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const dir = e.key === "ArrowDown" ? 1 : -1;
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
  const eng = state.engine;
  const engLive = eng && (eng.state === "ready" || eng.state === "loading");
  const liveId = engLive ? (eng.modelId || "").toLowerCase() : "";
  const port = eng?.port || state.settings?.apiPort || 11435;

  for (const s of disc.slotNodes) {
    const virtualIdx = base + s.offset;
    const dist = virtualIdx - disc.pos;
    const absD = Math.abs(dist);
    const item = disc.items[mod(virtualIdx, n)];

    const y = dist * 84;
    const x = 16 - Math.min(dist * dist * 8.5, 34);
    const scale = Math.max(0.72, 1 - absD * 0.12);
    const opacity = Math.max(0, 1 - Math.pow(absD / 2.55, 1.55));

    s.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${scale.toFixed(3)})`;
    s.el.style.opacity = opacity.toFixed(3);
    s.el.style.pointerEvents = opacity > 0.2 ? "auto" : "none";
    s.el.classList.toggle("is-center", absD < 0.45);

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
      s.title.textContent = item.displayName;
      s.meta.replaceChildren();

      const st = document.createElement("span");
      if (isLiveThis) {
        st.className = "st-ready";
        st.textContent = eng.state === "loading" ? "Loading..." : `Live \u00b7 :${port}`;
      } else if (item.kind === "custom") {
        st.className = "st-ready";
        st.textContent = "Local GGUF";
      } else if (dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5")) {
        const pct = dl.bytesTotal > 0 ? Math.min(100, (100 * dl.bytesDone) / dl.bytesTotal) : 0;
        st.className = "st-dl";
        st.textContent = dl.stage === "optimizing_e5" ? "Optimizing E5/E6..." : `Downloading ${pct.toFixed(0)}%`;
      } else if (m.isInstalled) {
        st.className = "st-ready";
        st.textContent = `Ready \u00b7 ${m.sizeGib.toFixed(1)} GB`;
      } else {
        const dlGib = (m.quant === "q3" && m.hasDirectQ3 && m.q3DownloadGib > 0) ? m.q3DownloadGib : m.downloadGib;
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

function updateSplitSliderVisual() {
  const hw = state.hardware;
  const totalRam = hw ? hw.totalRamGib : 16.0;
  const locked = state.ramLocked || (state.ramMax - state.ramMin < 0.05);
  sliderEl.classList.toggle("locked", locked);
  sliderEl.setAttribute("aria-valuemin", state.ramMin.toFixed(1));
  sliderEl.setAttribute("aria-valuemax", state.ramMax.toFixed(1));
  sliderEl.setAttribute("aria-valuenow", state.ramValue.toFixed(1));

  if (!locked) {
    const pct = Math.max(0, Math.min(1, (state.ramValue - state.ramMin) / Math.max(0.05, state.ramMax - state.ramMin)));
    const w = sliderEl.clientWidth || 500;
    const px = Math.max(6, Math.min(w - 6, pct * w));
    const gap = 8;
    $("sl-active").style.width = `${Math.max(0, px - gap)}px`;
    $("sl-inactive").style.width = `${Math.max(0, w - px - gap)}px`;
    $("sl-handle").style.left = `${px}px`;
    const tip = $("sl-tip");
    tip.style.left = `${px}px`;
    tip.textContent = `${state.ramValue.toFixed(1)} GB`;
  }

  const readout = $("ram-readout");
  readout.replaceChildren(
    document.createTextNode(locked ? `Fixed ${state.ramValue.toFixed(1)} GB ` : `${state.ramValue.toFixed(1)} GB `),
    Object.assign(document.createElement("span"), { textContent: `/ ${totalRam.toFixed(1)} GB` })
  );
}

function emitSliderPlan(val) {
  const targetModelId = state.settings?.selectedModelId;
  const targetMode = state.settings?.mode || "lossless";
  const targetCtx = state.settings?.contextSize || 4096;
  state.ramValue = val;
  updateSplitSliderVisual();
  clearTimeout(state.sliderDebounce);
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
  const raw = state.ramMin + pct * (state.ramMax - state.ramMin);
  const snapped = Math.round(raw * 10) / 10;
  emitSliderPlan(Math.max(state.ramMin, Math.min(state.ramMax, snapped)));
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
    emitSliderPlan(Math.min(state.ramMax, Math.round((state.ramValue + 0.2) * 10) / 10));
  } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
    e.preventDefault();
    emitSliderPlan(Math.max(state.ramMin, Math.round((state.ramValue - 0.2) * 10) / 10));
  }
});

// ==================== CONTROLS WIRING ====================

$("btn-pick-dir").addEventListener("click", () => post({ cmd: "pick_models_dir" }));
$("btn-default-dir").addEventListener("click", () => post({ cmd: "reset_default_models_dir" }));
$("btn-open-dir").addEventListener("click", () => post({ cmd: "open_models_folder" }));
$("btn-pick-sec-dir").addEventListener("click", () => post({ cmd: "pick_secondary_models_dir" }));
$("btn-clear-sec-dir").addEventListener("click", () => post({ cmd: "clear_secondary_models_dir" }));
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

const GPU_PRESET_TITLES = ["LITE", "PROMPT", "GENERATE", "MAX"];
const KV_LABELS = { f16: "KV 16-bit", q8_0: "KV 8-bit", "q8_0/q4_0": "KV 8/4-bit", k8v4: "GPU sparse KV" };

function formatVram(mib) {
  return mib >= 1000 ? `~${(mib / 1024).toFixed(1)} GB` : `~${Math.round(mib)} MB`;
}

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

$("btn-sys-toggle").addEventListener("click", () => $("sys-drawer").classList.toggle("hidden"));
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
  post({ cmd: "chat_send", text, systemPrompt: $("sys-prompt").value || "" });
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
  renderSettingsTab();
  renderEngineStatus();
  renderChatMessages();
  if (state.lastBench) renderBenchResult(state.lastBench);
  if (state.lastUpdate) renderUpdateStatus(state.lastUpdate);
  requestAnimationFrame(updateNavIndicator);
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
    : (custom ? custom.path : "Drag the circular disc or add a local GGUF in Config");

  const optTag = $("hero-opt-tag");
  if (cat && cat.isOptimizedE5) {
    optTag.textContent = cat.quant === "q3" ? "E6" : "E5";
    optTag.classList.remove("hidden");
  } else if (cat && cat.isDenseGpu && cat.hasDraft) {
    optTag.textContent = "DFLASH2";
    optTag.classList.remove("hidden");
  } else {
    optTag.classList.add("hidden");
  }

  // Inline 1-Click Quant Switch
  const qSeg = $("quant-seg");
  if (!cat) {
    qSeg.classList.add("hidden");
  } else {
    qSeg.classList.remove("hidden");
    const q0 = $("q-btn-0");
    const q1 = $("q-btn-1");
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
      q0.dataset.q = "q4";
      q0.textContent = (state.settings?.autoE5 !== false) ? "Q4 \u00b7 E5" : "Q4";
      q0.disabled = false;
      q0.classList.toggle("active", cat.quant !== "q3");
      q1.dataset.q = "q3";
      q1.textContent = (state.settings?.autoE5 !== false) ? "Q3 \u00b7 E6" : "Q3";
      q1.disabled = false;
      q1.classList.toggle("active", cat.quant === "q3");
    }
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
  const locked = lock !== "";
  const effectiveGpuOn = !locked && (g ? !!g.enabled : !!s.gpuEnabled);
  chk.disabled = locked;
  chk.checked = effectiveGpuOn;
  row.classList.toggle("cfg-hazard", locked);
  const name = (g && g.deviceName) || (dev && dev.name) || "";
  const total = (g && g.totalMib) || (dev && dev.totalMib) || 0;
  $("gpu-name").textContent = locked ? `LOCKED \u00b7 ${lock}` : (name ? `${name} \u00b7 ${(total / 1024).toFixed(0)} GB` : "");
  const idle = $("chk-gpu-idle");
  idle.checked = s.gpuIdleBoost !== false;
  idle.disabled = locked || !effectiveGpuOn;
  $("row-gpu-idle").classList.toggle("cfg-hazard", idle.disabled);
}

function renderGpuBudget(p) {
  const g = p && p.gpu;
  const s = state.settings || {};
  const on = !!(g && g.available && g.enabled);
  const presets = (g && Array.isArray(g.presets)) ? g.presets : [];
  const sel = g && g.available ? (on ? g.preset : (s.gpuPreset ?? 1)) : -1;

  // Per-model GPU glass toggle on Hero Transport Dock (hidden for Nanbeige)
  const heroGpuChip = $("hero-gpu-chip");
  if (!p || p.arch === "nanbeige" || !g || !g.available) {
    heroGpuChip.classList.add("hidden");
  } else {
    heroGpuChip.classList.remove("hidden");
    heroGpuChip.classList.toggle("is-on", on);
    $("hero-gpu-chip-lbl").textContent = on
      ? (g.mode === "hybrid" && g.gpuExpertLayers > 0
        ? `Hybrid ${g.gpuExpertLayers}L`
        : `GPU \u00b7 ${formatVram(g.estVramMib)}`)
      : "CPU Only";
  }

  // Config 4 GPU presets
  const box = $("gpu-presets");
  box.replaceChildren();
  box.classList.toggle("hidden", !(g && g.available));
  const cpuDecode = presets.length > 1 && presets[1].available ? presets[1].decodeTps : 0;
  presets.forEach((x) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "gpu-preset";
    b.dataset.preset = String(x.index);
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", String(x.index === sel));
    b.classList.toggle("active", x.index === sel);
    b.classList.toggle("locked", !x.available);
    b.disabled = !x.available;
    const size = document.createElement("span");
    size.className = "gp-size mono";
    size.textContent = x.available ? formatVram(x.vramMib) : formatVram(x.vramMib).replace("~", "\u2264");
    const title = document.createElement("span");
    title.className = "gp-title";
    title.textContent = GPU_PRESET_TITLES[x.index] || x.key;
    const eff = document.createElement("span");
    eff.className = "gp-eff mono";
    if (!x.available) eff.textContent = x.lockReason || "LOCKED";
    else if (x.mode === "stream") eff.textContent = `prompt ~${Math.round(x.promptTps)}`;
    else if (x.mode === "hybrid" && x.expertLayers > 0) eff.textContent = `${x.expertLayers}L \u00b7 ~${x.decodeTps.toFixed(0)} t/s`;
    else eff.textContent = `gen ~${x.decodeTps.toFixed(0)} t/s`;
    const kvLabel = KV_LABELS[x.kvType] || "KV";
    b.title = x.mode === "stream"
      ? `Prompt read through GPU (ub ${x.ubatch}); generation stays on CPU`
      : (x.mode === "hybrid"
        ? `OVERLOAD Hybrid: dense + ${kvLabel} + ${x.expertLayers} routed MoE layers in VRAM`
        : (x.kvOnGpu === false
          ? (x.kvGpuSparse ? "Dense weights + mnemo-kv C4 GPU sparse attention in VRAM" : "Dense weights in VRAM; KV served by mnemo-kv in RAM/NVMe")
          : `Dense weights + ${kvLabel} cache in VRAM`));
    b.append(size, title, eff);
    box.appendChild(b);
  });

  const fc = $("gpu-forecast");
  if (!g || !g.available) {
    fc.textContent = g && g.lockReason ? `LOCKED \u00b7 ${g.lockReason}` : "";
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
  $("cfg-secondary-dir").textContent = secDir || "Not set (single NVMe)";
  $("btn-clear-sec-dir").classList.toggle("hidden", !secDir);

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

  llSub.textContent = `0% loss${llTps}`;
  balBtn.disabled = !canBal;
  turBtn.disabled = !canTur;

  if (!canBal) {
    $("mode-lossless").classList.add("active");
    balBtn.classList.remove("active");
    turBtn.classList.remove("active");
    balSub.textContent = "Lossless only";
    turSub.textContent = "Lossless only";
  } else {
    const effMode = (mode === "turbo" && !canTur) ? "balanced" : mode;
    $("mode-lossless").classList.toggle("active", effMode !== "balanced" && effMode !== "turbo");
    balBtn.classList.toggle("active", effMode === "balanced");
    turBtn.classList.toggle("active", effMode === "turbo");
    if (plan && plan.arch === "nanbeige") balSub.textContent = `C4 + safe${balTps}`;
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
  state.ramMax = p.ramMaxGib;
  state.ramValue = p.ramTargetGib;
  state.ramLocked = !!p.ramLocked || (p.ramMaxGib - p.ramMinGib < 0.05);
  $("plan-preview-pill").classList.toggle("hidden", p.isInstalled !== false);

  if (state.ramLocked) {
    const inGpu = p.gpu && p.gpu.enabled && (p.gpu.mode === "dense" || p.gpu.mode === "hybrid");
    if (p.gpu && p.gpu.mode === "hybrid" && p.gpu.gpuExpertLayers >= p.gpu.moeLayers) {
      $("sl-locked-title").textContent = `OVERLOAD \u00b7 100% resident in VRAM (${p.ramTargetGib.toFixed(1)} GB fixed)`;
      $("sl-locked-sub").textContent = "Zero SSD I/O";
      $("ram-min-lbl").textContent = "100% in VRAM";
      $("ram-break").textContent = "OVERLOAD Hybrid";
      $("ram-plateau-lbl").textContent = "0 GB SSD I/O";
    } else {
      $("sl-locked-title").textContent = inGpu
        ? `All 22 layers resident in GPU \u00b7 ${p.ramTargetGib.toFixed(1)} GB fixed`
        : `Pure CPU dense \u00b7 ${p.ramTargetGib.toFixed(1)} GB fixed`;
      $("sl-locked-sub").textContent = "No SSD streaming";
      $("ram-min-lbl").textContent = inGpu ? "22\u00d72 Looped in VRAM" : "Pure CPU kq256";
      $("ram-break").textContent = inGpu
        ? (p.gpu.kvOnGpu ? "KV in VRAM" : (p.gpu.kvGpuSparse ? "C4 GPU KV active" : "KV in RAM"))
        : "Dense 3B in RAM";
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

  updateModeButtons(p.mode, p);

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
  if (p.mnemoKvActive) {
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
    $("hero-kicker").textContent = `OVERLOAD \u00b7 Zero-Lag -t ${tCount}`;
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
    const dlGib = (cat.quant === "q3" && cat.hasDirectQ3 && cat.q3DownloadGib > 0) ? cat.q3DownloadGib : cat.downloadGib;
    fSvg.replaceChildren(svgEl("path", { d: "M12 4v11m0 0l-4.5-4.5M12 15l4.5-4.5M5 19h14", fill: "none", stroke: "currentColor", "stroke-width": "2.4", "stroke-linecap": "round", "stroke-linejoin": "round" }));
    if (cat.quant === "q3" && cat.hasQ4Base) fCap.textContent = "Build Q3";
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
    box.replaceChildren($("chat-empty") || createEmptyPlaceholder());
    $("btn-chat-stop").classList.add("hidden");
    return;
  }
  box.replaceChildren();
  for (const m of msgs) box.appendChild(createMessageNode(m));
  $("btn-chat-stop").classList.toggle("hidden", !state.isGenerating);
  scrollChatToBottom();
}

function createEmptyPlaceholder() {
  const d = document.createElement("div");
  d.className = "chat-empty";
  d.id = "chat-empty";
  const t = document.createElement("div");
  t.className = "empty-title";
  t.textContent = "mnemonic Local Chat";
  const p = document.createElement("p");
  p.textContent = "Launch a model on Control, then chat directly here. Replies keep streaming even if you hide the window to tray.";
  d.append(t, p);
  return d;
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
  return el;
}

function updateMessageNodeInPlace(el, m) {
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
  $("chat-metrics").textContent = d.done
    ? `Done \u00b7 ${msg.tokPerSec.toFixed(1)} tok/s${ws}`
    : `Streaming \u00b7 ${msg.tokPerSec.toFixed(1)} tok/s${ws}`;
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
  $("b-gen").textContent = `${r.genTps.toFixed(2)} tok/s`;
  $("b-prompt").textContent = `${r.promptTps.toFixed(1)} tok/s`;
  $("b-ws").textContent = `${r.peakWsGib.toFixed(2)} GiB`;
  $("b-ui").textContent = `${r.ui.maxMs.toFixed(1)} ms (${r.ui.over16Ms} drops)`;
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
          state.settings = msg.settings;
          if (msg.defaultModelsDir) state.defaultModelsDir = msg.defaultModelsDir;
          state.catalog = msg.catalog || [];
          state.customModels = msg.customModels || [];
          state.plan = msg.plan;
          state.gpuDevice = msg.gpuDevice || null;
          state.gpuProbed = !!msg.gpuProbed;
          state.engine = msg.engine;
          state.messages = msg.messages || [];
          state.isGenerating = !!msg.isGenerating;
          state.downloads = msg.activeDownloads || {};
          state.lastBench = msg.lastBench || null;
          state.lastUpdate = msg.lastUpdateCheck || null;
          if (msg.version) {
            $("cfg-cur-ver").textContent = msg.version;
          }
          $("btn-run-bench").disabled = !!msg.isBenchmarking;
          $("btn-cancel-bench").classList.toggle("hidden", !msg.isBenchmarking);
          $("bench-wavy").classList.toggle("hidden", !msg.isBenchmarking);
          if (Array.isArray(msg.benchLog) && msg.benchLog.length > 0) {
            $("bench-log").textContent = msg.benchLog.join("\n") + "\n";
          }
          renderAll();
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
          renderPlan();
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
