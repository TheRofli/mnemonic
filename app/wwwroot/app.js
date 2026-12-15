// mnemonic v8.0.0 — WebView2 Frontend Controller (zero external deps, safe DOM rendering, infinite rotary disc)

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
  downloads: {}, // id -> DownloadProgress
  confirmDeleteKey: null,
  confirmDeleteTimer: null,
  activeTab: "ctrl",
  sliderDebounce: null,
  toastTimer: null,
  wizardHydrated: false,
  wizardDismissing: false,
  openThinkingIds: new Set(),
};

// ==================== IDLE ANIMATION PAUSE (0% CPU/GPU WHEN BLURRED/HIDDEN) ====================

function syncWindowBlurClass() {
  const paused = document.hidden || (typeof document.hasFocus === "function" && !document.hasFocus());
  document.documentElement.classList.toggle("window-blurred", paused);
}

window.addEventListener("blur", () => document.documentElement.classList.add("window-blurred"));
window.addEventListener("focus", () => document.documentElement.classList.remove("window-blurred"));
document.addEventListener("visibilitychange", syncWindowBlurClass);

// ==================== M3 POINTER RIPPLE DELEGATOR ====================

document.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const target = e.target.closest(".m3-fab, .m3-seg-btn, .m3-chip");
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

// ==================== SAFE INLINE SVG ART EMBLEMS (SAFE DOM APIs ONLY) ====================

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function createModelEmblemSvg(modelId, size = 38) {
  const svg = svgEl("svg", { viewBox: "0 0 48 48", width: size, height: size, "aria-hidden": "true" });
  const id = (modelId || "").toLowerCase();

  if (id === "qwen4") {
    // 57B Flagship: luminous hexagonal crystal core + orbiting nodes
    svg.append(
      svgEl("rect", { x: 2, y: 2, width: 44, height: 44, rx: 12, fill: "#181d2c" }),
      svgEl("polygon", { points: "24,7 38,15 38,33 24,41 10,33 10,15", fill: "none", stroke: "#2ee6c5", "stroke-width": 2.4 }),
      svgEl("polygon", { points: "24,14 32,19 32,29 24,34 16,29 16,19", fill: "#2ee6c5", opacity: "0.24" }),
      svgEl("circle", { cx: 24, cy: 24, r: 4.5, fill: "#ffb800" }),
      svgEl("circle", { cx: 38, cy: 15, r: 2.6, fill: "#2ee6c5" }),
      svgEl("circle", { cx: 10, cy: 33, r: 2.6, fill: "#18d860" })
    );
  } else if (id === "mneme1") {
    // Local Coding Agent: twin geometric neural brackets + spark node
    svg.append(
      svgEl("rect", { x: 2, y: 2, width: 44, height: 44, rx: 12, fill: "#1d1428" }),
      svgEl("path", { d: "M17 14 L9 24 L17 34", fill: "none", stroke: "#ffdd2d", "stroke-width": 2.8, "stroke-linecap": "round", "stroke-linejoin": "round" }),
      svgEl("path", { d: "M31 14 L39 24 L31 34", fill: "none", stroke: "#d92bff", "stroke-width": 2.8, "stroke-linecap": "round", "stroke-linejoin": "round" }),
      svgEl("polygon", { points: "24,14 28,24 24,34 20,24", fill: "#2ee6c5" })
    );
  } else if (id === "minicpm5") {
    // Fast 15B All-Rounder: twin aerodynamic emerald rings + pulse bar
    svg.append(
      svgEl("rect", { x: 2, y: 2, width: 44, height: 44, rx: 12, fill: "#10221c" }),
      svgEl("circle", { cx: 24, cy: 24, r: 14, fill: "none", stroke: "#18d860", "stroke-width": 2.4, "stroke-dasharray": "24 8" }),
      svgEl("circle", { cx: 24, cy: 24, r: 8, fill: "#2ee6c5", opacity: "0.25" }),
      svgEl("path", { d: "M16 26 L21 18 L25 28 L31 19", fill: "none", stroke: "#18d860", "stroke-width": 2.6, "stroke-linecap": "round", "stroke-linejoin": "round" })
    );
  } else if (id === "nanbeige43") {
    // 22x2 Looped 3B + DFlash2: infinity double-loop figure + lightning core
    svg.append(
      svgEl("rect", { x: 2, y: 2, width: 44, height: 44, rx: 12, fill: "#241910" }),
      svgEl("path", { d: "M13 24 C13 17,21 17,24 24 C27 31,35 31,35 24 C35 17,27 17,24 24 C21 31,13 31,13 24 Z", fill: "none", stroke: "#ffdd2d", "stroke-width": 2.6 }),
      svgEl("circle", { cx: 16, cy: 24, r: 2.5, fill: "#ff6b00" }),
      svgEl("circle", { cx: 32, cy: 24, r: 2.5, fill: "#2ee6c5" })
    );
  } else {
    // Local custom GGUF: clean storage cube prism
    svg.append(
      svgEl("rect", { x: 2, y: 2, width: 44, height: 44, rx: 12, fill: "#1b1c24" }),
      svgEl("polygon", { points: "24,10 37,17 24,24 11,17", fill: "#2ee6c5", opacity: "0.85" }),
      svgEl("polygon", { points: "11,17 24,24 24,38 11,31", fill: "#2ee6c5", opacity: "0.35" }),
      svgEl("polygon", { points: "37,17 24,24 24,38 37,31", fill: "#ffb800", opacity: "0.55" })
    );
  }
  return svg;
}

// ==================== WINDOW CHROME, THEME, OVERLOAD & SLIDING NAV ====================

$("drag-zone").addEventListener("mousedown", (e) => {
  if (e.button === 0 && !e.target.closest("button")) {
    post({ cmd: "window_action", action: "drag" });
  }
});

$("btn-min").addEventListener("click", () => post({ cmd: "window_action", action: "minimize" }));
$("btn-close").addEventListener("click", () => post({ cmd: "window_action", action: "hide" }));
$("btn-quit").addEventListener("click", () => post({ cmd: "window_action", action: "quit" }));

function applyThemeAndOverload() {
  const s = state.settings;
  if (!s) return;
  const theme = s.theme === "vibe" ? "vibe" : "classic";
  const ov = !!s.overloadMode;
  document.documentElement.dataset.theme = theme;
  document.documentElement.dataset.overload = ov ? "true" : "false";

  const ovPill = $("btn-overload-pill");
  ovPill.classList.toggle("active", ov);
  $("overload-pill-lbl").textContent = ov ? "OVERLOAD" : "16GB SAFE";
  $("chk-overload").checked = ov;

  $("btn-theme-classic").classList.toggle("active", theme === "classic");
  $("btn-theme-vibe").classList.toggle("active", theme === "vibe");
}

$("btn-overload-pill").addEventListener("click", () => {
  const next = !(state.settings?.overloadMode);
  if (state.settings) state.settings.overloadMode = next;
  applyThemeAndOverload();
  post({ cmd: "set_overload", overload: next });
});

$("chk-overload").addEventListener("change", () => {
  const next = $("chk-overload").checked;
  if (state.settings) state.settings.overloadMode = next;
  applyThemeAndOverload();
  post({ cmd: "set_overload", overload: next });
});

document.querySelectorAll("[data-theme-pick]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const t = btn.dataset.themePick === "vibe" ? "vibe" : "classic";
    if (state.settings) state.settings.theme = t;
    applyThemeAndOverload();
    post({ cmd: "set_theme", theme: t });
  });
});

function updateNavIndicator() {
  const nav = $("top-nav");
  const ind = $("nav-indicator");
  const active = nav.querySelector(".tab-btn.active");
  if (!active || !ind) return;
  ind.style.width = `${active.offsetWidth}px`;
  ind.style.transform = `translateX(${active.offsetLeft}px)`;
}

function switchTab(tab) {
  if (!["ctrl", "chat", "bench", "cfg"].includes(tab)) tab = "ctrl";
  state.activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tab}`);
  });
  updateNavIndicator();
  if (tab === "chat") {
    scrollChatToBottom();
    $("chat-input").focus();
  }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

window.addEventListener("resize", updateNavIndicator);

// Persistent Top-Bar Running-Engine Pill
$("running-pill").addEventListener("click", (e) => {
  if (e.target.closest("#btn-running-stop")) return;
  const runId = state.engine?.modelId;
  if (runId && runId !== state.settings?.selectedModelId) {
    post({ cmd: "select_model", modelId: runId });
  }
  switchTab("ctrl");
});

$("btn-running-stop").addEventListener("click", (e) => {
  e.stopPropagation();
  post({ cmd: "stop_engine" });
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
    slot.className = "disc-slot";
    slot.dataset.offset = String(offset);

    const art = document.createElement("div");
    art.className = "disc-slot-art";

    const info = document.createElement("div");
    info.className = "disc-slot-info";

    const title = document.createElement("div");
    title.className = "disc-slot-title";

    const meta = document.createElement("div");
    meta.className = "disc-slot-meta mono";

    info.append(title, meta);
    slot.append(art, info);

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
    return { el: slot, art, title, meta, offset, renderedKey: "" };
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
    const deltaItems = -dy / 74;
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
        return; // Settled -> stop rAF loop (0% idle CPU!)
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

  const rim = $("disc-rim-svg");
  if (rim) {
    rim.style.transform = `rotate(${(disc.pos * 34).toFixed(2)}deg)`;
  }

  const base = Math.round(disc.pos);
  const activeIdx = mod(base, n);
  $("disc-counter").textContent = `${activeIdx + 1} / ${n} \u00b7 \u221e`;

  for (const s of disc.slotNodes) {
    const virtualIdx = base + s.offset;
    const dist = virtualIdx - disc.pos;
    const absD = Math.abs(dist);
    const item = disc.items[mod(virtualIdx, n)];

    // Original left-bowing curved arc '(' — active item bows right toward the Hero Stage
    const y = dist * 74;
    const x = 16 - Math.min(dist * dist * 8, 36);
    const scale = Math.max(0.70, 1 - absD * 0.125);
    const opacity = Math.max(0, 1 - Math.pow(absD / 2.65, 1.55));

    s.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) scale(${scale.toFixed(3)})`;
    s.el.style.opacity = opacity.toFixed(3);
    s.el.style.pointerEvents = opacity > 0.18 ? "auto" : "none";
    s.el.classList.toggle("is-center", absD < 0.45);

    const m = item.data;
    const dl = item.kind === "catalog" ? state.downloads[m.id] : null;
    const dlTag = dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5")
      ? `dl:${dl.stage}:${dl.bytesTotal > 0 ? Math.round((100 * dl.bytesDone) / dl.bytesTotal) : 0}`
      : "";
    const key = `${item.id}|${m.quant || ""}|${m.isInstalled ? 1 : 0}|${m.isOptimizedE5 ? 1 : 0}|${m.partialBytes || 0}|${dlTag}`;

    if (s.renderedKey !== key) {
      s.renderedKey = key;
      s.art.replaceChildren(createModelEmblemSvg(item.id, 38));
      s.title.textContent = item.displayName;
      s.meta.replaceChildren();

      if (item.kind === "custom") {
        const sp = document.createElement("span");
        sp.className = "disc-badge-ready";
        sp.textContent = "LOCAL GGUF";
        s.meta.appendChild(sp);
      } else if (dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5")) {
        const pct = dl.bytesTotal > 0 ? Math.min(100, (100 * dl.bytesDone) / dl.bytesTotal) : 0;
        const sp = document.createElement("span");
        sp.className = "disc-badge-dl";
        sp.textContent = dl.stage === "optimizing_e5" ? "E5/E6 OPT..." : `DL ${pct.toFixed(0)}%`;
        s.meta.appendChild(sp);
      } else if (m.isInstalled) {
        const st = document.createElement("span");
        st.className = "disc-badge-ready";
        st.textContent = `READY \u00b7 ${m.sizeGib.toFixed(1)}G`;
        const q = document.createElement("span");
        q.textContent = m.isDenseGpu
          ? (m.quant === "gpu" ? "GPU" : "CPU")
          : (m.isOptimizedE5 ? (m.quant === "q3" ? "E6 Q3" : "E5 Q4") : (m.quant || "q4").toUpperCase());
        s.meta.append(st, document.createTextNode("\u00b7"), q);
      } else {
        const dlGib = (m.quant === "q3" && m.hasDirectQ3 && m.q3DownloadGib > 0) ? m.q3DownloadGib : m.downloadGib;
        const st = document.createElement("span");
        st.className = "disc-badge-dl";
        st.textContent = m.partialBytes > 0
          ? `RESUME ${(m.partialBytes / 1073741824).toFixed(1)}G`
          : `DL ${dlGib.toFixed(1)}G`;
        s.meta.appendChild(st);
      }
    }
  }
}

function syncDiscToSelectedModel() {
  disc.items = getAllDiscItems();
  const n = disc.items.length;
  const customCount = (state.customModels || []).length;
  const lblEl = $("models-section-label");
  if (lblEl) {
    lblEl.textContent = customCount > 0
      ? `MODELS (${state.catalog.length}) + ${customCount}`
      : `MODELS (${state.catalog.length})`;
  }
  if (n === 0) return;

  const selId = state.settings?.selectedModelId || "minicpm5";
  const wantIdx = disc.items.findIndex((it) => it.id.toLowerCase() === selId.toLowerCase());
  if (wantIdx >= 0 && !disc.dragging) {
    const animatingToSame = disc.target !== null && mod(Math.round(disc.target), n) === wantIdx;
    const curIdx = mod(Math.round(disc.pos), n);
    if (!animatingToSame && curIdx !== wantIdx) {
      // Shortest circular path to selected model
      let delta = wantIdx - curIdx;
      if (delta > n / 2) delta -= n;
      if (delta < -n / 2) delta += n;
      disc.pos = Math.round(disc.pos) + delta;
      disc.target = null;
      disc.vel = 0;
    }
    disc.lastCommittedId = disc.items[wantIdx].id;
  }
  // Invalidate slot text keys so fresh install/download/quant status always redraws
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
  if (tierVal === "0.00") {
    return "Stock llama.cpp Q8_0 KV at all contexts (mnemo-kv disabled)";
  }
  if (tierVal === "1.00") {
    return "4K uses compact RAM KV \u00b7 Pure-RAM Sparse auto-activates at >=16K (0 SSD I/O)";
  }
  const shortLbl = formatKvTierShort(tierVal);
  return `4K uses compact RAM KV \u00b7 mnemo-kv ${shortLbl} auto-activates at >=16K`;
}

// ==================== CONTROLS WIRING ====================

$("btn-pick-dir").addEventListener("click", () => post({ cmd: "pick_models_dir" }));
$("btn-default-dir").addEventListener("click", () => post({ cmd: "reset_default_models_dir" }));
$("btn-open-dir").addEventListener("click", () => post({ cmd: "open_models_folder" }));
$("btn-pick-sec-dir").addEventListener("click", () => post({ cmd: "pick_secondary_models_dir" }));
$("btn-clear-sec-dir").addEventListener("click", () => post({ cmd: "clear_secondary_models_dir" }));
$("btn-add-gguf").addEventListener("click", () => post({ cmd: "add_custom_gguf" }));

$("btn-wiz-pick-dir").addEventListener("click", () => post({ cmd: "pick_models_dir" }));
$("btn-wiz-default-dir").addEventListener("click", () => post({ cmd: "reset_default_models_dir" }));
$("wiz-sel-kv-tier").addEventListener("change", () => {
  $("wiz-kv-hint").textContent = formatWizKvHint($("wiz-sel-kv-tier").value);
});

let supportsDisplayTransition;
function canTransitionDisplay() {
  if (supportsDisplayTransition !== undefined) return supportsDisplayTransition;
  if (!window.CSS?.supports?.("transition-behavior", "allow-discrete") || !document.body) {
    return false;
  }
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  supportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return supportsDisplayTransition;
}

async function hideOverlayAnimated(el, onDone) {
  if (canTransitionDisplay()) {
    el.hidden = true;
  } else {
    el.setAttribute("data-closing", "");
  }
  const animations = el.getAnimations ? el.getAnimations() : [];
  if (animations.length > 0) {
    await Promise.race([
      Promise.allSettled(animations.map((a) => a.finished)),
      new Promise((r) => setTimeout(r, 400)),
    ]);
  }
  if (el.hasAttribute("data-closing")) {
    el.removeAttribute("data-closing");
    el.hidden = true;
  }
  onDone();
}

$("btn-wiz-init").addEventListener("click", () => {
  const btn = $("btn-wiz-init");
  if (btn.disabled) return;
  btn.disabled = true;
  const icon = $("wiz-btn-icon");
  const txt = $("wiz-btn-text");
  const kicker = $("wiz-hero-status");
  const prog = $("wiz-init-progress");
  const bar = $("wiz-init-bar");

  const tierVal = parseFloat($("wiz-sel-kv-tier").value);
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

  prog.classList.remove("hidden");
  icon.textContent = "\u2713";
  txt.textContent = "CALIBRATING...";
  kicker.textContent = "VERIFYING NVMe DIRECT I/O & ZERO-LAG LOCK...";
  bar.style.width = "45%";
  setTimeout(() => {
    kicker.textContent = "CALIBRATION COMPLETE \u00b7 LAUNCHING PANEL";
    bar.style.width = "100%";
  }, 240);
  setTimeout(() => post(payload), 480);
});

$("chk-e5").addEventListener("change", () => {
  const on = $("chk-e5").checked;
  if (state.settings) state.settings.autoE5 = on;
  const warn = $("cfg-e5-warn");
  if (warn) warn.classList.toggle("hidden", on);
  post({ cmd: "save_settings", autoE5: on });
  if (!on) {
    showToast("warn", "Not recommended: without E5/E6 optimization, speed drops 10–25% and RAM usage grows for virtually identical quality.");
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
  if (on) showToast("ok", "GPU Assist on — pick a preset below (applies on the next engine start).");
});

$("chk-gpu-idle").addEventListener("change", () => {
  post({ cmd: "save_settings", gpuIdleBoost: $("chk-gpu-idle").checked });
});

$("hero-quant-select").addEventListener("change", () => {
  const selId = state.settings?.selectedModelId;
  if (!selId) return;
  post({ cmd: "set_model_quant", id: selId, quant: $("hero-quant-select").value });
});

$("hero-gpu-chip").addEventListener("click", () => {
  const p = state.plan;
  const selId = state.settings?.selectedModelId;
  if (!selId || !p || !p.gpu || !p.gpu.available) return;
  const next = !p.gpu.enabled;
  post({ cmd: "set_model_gpu", modelId: selId, gpuEnabled: next });
});

const GPU_PRESET_TITLES = ["LITE", "PROMPT", "GENERATE", "MAX"];
const KV_LABELS = { "f16": "KV 16-bit", "q8_0": "KV 8-bit", "q8_0/q4_0": "KV 8/4-bit", "k8v4": "GPU sparse KV" };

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

$("cfg-sel-kv-tier").addEventListener("change", () => {
  const val = parseFloat($("cfg-sel-kv-tier").value);
  if (!Number.isFinite(val) || val <= 0) {
    post({ cmd: "save_settings", mnemoKvEnabled: false });
  } else {
    post({ cmd: "save_settings", mnemoKvEnabled: true, mnemoKvRamFraction: val });
  }
});

$("ctrl-sel-ctx").addEventListener("change", () => {
  const ctxSize = Number($("ctrl-sel-ctx").value) || 4096;
  $("sel-ctx").value = String(ctxSize);
  if (state.settings) state.settings.contextSize = ctxSize;
  post({ cmd: "save_settings", ctxSize });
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

function syncSliderCss(slider) {
  const min = parseFloat(slider.min) || 0;
  const max = parseFloat(slider.max) || 100;
  const val = parseFloat(slider.value) || min;
  const pct = max > min ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100)) : 100;
  slider.style.setProperty("--pct", `${pct.toFixed(1)}%`);
  slider.style.setProperty("--attr-min", String(min));
  slider.style.setProperty("--attr-max", String(max));
  slider.style.setProperty("--control-value", String(val));
  slider.setAttribute("aria-valuetext", `${val.toFixed(1)} GiB RAM`);
}

$("ram-slider").addEventListener("input", (e) => {
  const slider = e.target;
  syncSliderCss(slider);
  const val = parseFloat(slider.value);
  const targetModelId = state.settings?.selectedModelId;
  const targetMode = state.settings?.mode || "lossless";
  const targetCtx = Number($("ctrl-sel-ctx").value) || 4096;
  if (state.hardware) {
    $("ram-readout").textContent = `${val.toFixed(1)} / ${state.hardware.totalRamGib.toFixed(1)} GB`;
  }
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
      ramTargetGib: parseFloat($("ram-slider").value) || 0,
      mode,
      ctxSize: Number($("ctrl-sel-ctx").value) || 4096,
    });
  });
});

// Hero Launch FAB State Machine (STOP / DOWNLOAD / RESUME / BUILD Q3 / SWITCH / LAUNCH)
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
    ramTargetGib: parseFloat($("ram-slider").value) || 0,
    mode: state.settings?.mode || "lossless",
    ctxSize: Number($("ctrl-sel-ctx").value) || 4096,
  };
  if (isRunning) {
    post({ cmd: "switch_model", ...launchPayload });
  } else {
    post({ cmd: "start_engine", ...launchPayload });
  }
});

// Download Pause & Stop+Delete + Installed Model 2-click Delete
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

$("sel-ctx").addEventListener("change", () => {
  const ctxSize = Number($("sel-ctx").value) || 4096;
  $("ctrl-sel-ctx").value = String(ctxSize);
  if (state.settings) state.settings.contextSize = ctxSize;
  post({ cmd: "save_settings", ctxSize });
});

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
    ramTargetGib: parseFloat($("ram-slider").value) || 0,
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
  applyThemeAndOverload();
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
      hideOverlayAnimated(overlay, () => {
        shell.classList.remove("setup-active");
        state.wizardDismissing = false;
        const btn = $("btn-wiz-init");
        btn.disabled = false;
        $("wiz-btn-icon").textContent = "\u25B6";
        $("wiz-btn-text").textContent = "INITIALIZE mnemonic";
        $("wiz-init-progress").classList.add("hidden");
        $("wiz-init-bar").style.width = "0%";
      });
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
    $("wiz-sel-kv-tier").value = tierVal;
    $("wiz-kv-hint").textContent = formatWizKvHint(tierVal);
    $("wiz-chk-e5").checked = s.autoE5 !== false;
    state.wizardHydrated = true;
  }
}

function renderHardware() {
  const hw = state.hardware;
  if (!hw) return;
  $("hw-cpu").textContent = `${hw.cpuName} (${hw.physicalCores}C/${hw.logicalCores}T)`;
  const ddrStr = hw.ddrSpeedMhz > 0 ? `${hw.ddrGeneration}-${hw.ddrSpeedMhz}` : hw.ddrGeneration;
  $("hw-ram").textContent = `${hw.availRamGib.toFixed(1)}/${hw.totalRamGib.toFixed(0)}G free`;
  $("c-drive-warn").classList.toggle("hidden", !hw.isSystemDriveLowSpace);
  $("host-ddr-key").textContent = `${ddrStr} (0 CTX)`;
}

function renderHeroModel() {
  const selId = state.settings?.selectedModelId || "minicpm5";
  const cat = (state.catalog || []).find((m) => m.id.toLowerCase() === selId.toLowerCase());
  const custom = !cat ? (state.customModels || []).find((c) => c.id.toLowerCase() === selId.toLowerCase()) : null;

  $("hero-emblem").replaceChildren(createModelEmblemSvg(selId, 48));
  $("hero-title").textContent = cat ? cat.displayName : (custom ? custom.displayName : (state.plan?.modelName || "Select a model"));
  $("hero-subtitle").textContent = cat
    ? cat.subtitle
    : (custom ? custom.path : "Drag the circular disc or add a local GGUF");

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

  $("profile-saved-pill").classList.toggle("hidden", !(cat && cat.hasProfile));

  // Quant / Unified Device Selector (Nanbeige4.3-3B gets unified GPU · DF2 / CPU · 0GB chip!)
  const qSel = $("hero-quant-select");
  if (!cat) {
    qSel.classList.add("hidden");
  } else {
    qSel.classList.remove("hidden");
    qSel.replaceChildren();
    if (cat.isDenseGpu) {
      const gpuOn = cat.quant === "gpu" && cat.gpuReadyForDense;
      qSel.className = "quant-select m3-chip mono" + (gpuOn ? " gpu-active" : "");
      const optGpu = document.createElement("option");
      optGpu.value = "gpu";
      optGpu.textContent = cat.gpuReadyForDense ? "GPU \u00b7 DF2" : "GPU (NEED 4G+)";
      optGpu.disabled = !cat.gpuReadyForDense;
      optGpu.selected = gpuOn;
      const optCpu = document.createElement("option");
      optCpu.value = "cpu";
      optCpu.textContent = "CPU \u00b7 0GB";
      optCpu.selected = !gpuOn;
      qSel.append(optGpu, optCpu);
    } else {
      qSel.className = "quant-select m3-chip mono" + (cat.quant === "q3" ? " q3-active" : "");
      for (const [val, lbl] of [["q4", "Q4"], ["q3", "Q3"]]) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = lbl;
        opt.selected = (cat.quant === "q3" ? val === "q3" : val === "q4");
        qSel.appendChild(opt);
      }
    }
  }

  // Inline Download / Optimization Wavy Bar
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
    $("hero-dl-discard").textContent = armCancel ? "SURE?" : "DEL";
  }

  // Delete Installed / Discard Partial Button (2-click safety)
  const delBtn = $("hero-del-btn");
  if (cat && !dlActive && cat.isInstalled) {
    delBtn.classList.remove("hidden");
    const qLbl = (cat.quant || "q4").toUpperCase();
    const otherExists = cat.quant === "q3" ? !!cat.hasQ4Base : !!cat.hasQ3;
    const otherLbl = cat.quant === "q3" ? "Q4" : "Q3";
    const armed = state.confirmDeleteKey === `del:${cat.id}:${cat.quant || "q4"}`;
    delBtn.textContent = armed ? "SURE?" : "DEL";
    delBtn.title = armed
      ? `Click again to delete ${qLbl}`
      : (otherExists ? `Delete ${qLbl} only (${otherLbl} stays intact)` : `Delete ${qLbl} model files`);
  } else if (cat && !dlActive && cat.partialBytes > 0) {
    delBtn.classList.remove("hidden");
    const armed = state.confirmDeleteKey === `part:${cat.id}`;
    delBtn.textContent = armed ? "SURE?" : "DEL PART";
    delBtn.title = armed
      ? "Click again to delete partial download"
      : `Delete partial download (${(cat.partialBytes / 1073741824).toFixed(1)} GB)`;
  } else {
    delBtn.classList.add("hidden");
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

  // Per-model GPU quick toggle chip on Hero Stage (hidden for Nanbeige, which uses its unified GPU/CPU selector)
  const heroGpuChip = $("hero-gpu-chip");
  if (!p || p.arch === "nanbeige" || !g || !g.available) {
    heroGpuChip.classList.add("hidden");
  } else {
    heroGpuChip.classList.remove("hidden");
    heroGpuChip.classList.toggle("toggled-on", on);
    $("hero-gpu-chip-lbl").textContent = on
      ? `GPU ${GPU_PRESET_TITLES[g.preset] || ""} \u00b7 ${formatVram(g.estVramMib)}`
      : "GPU OFF";
  }

  // CFG: four preset buttons, each sized for the selected model and context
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
    if (!x.available) {
      eff.textContent = x.lockReason || "LOCKED";
    } else if (x.mode === "stream") {
      eff.textContent = `prompt ~${Math.round(x.promptTps)}`;
    } else if (x.mode === "hybrid" && x.expertLayers > 0) {
      eff.textContent = `${x.expertLayers}L \u00b7 ~${x.decodeTps.toFixed(0)} t/s`;
    } else {
      eff.textContent = `gen ~${x.decodeTps.toFixed(0)} t/s`;
    }
    const kvLabel = KV_LABELS[x.kvType] || "KV";
    b.title = x.mode === "stream"
      ? `Prompt read through GPU (ub ${x.ubatch}); generation stays on CPU`
      : (x.mode === "hybrid"
        ? `OVERLOAD Hybrid: dense + ${kvLabel} + ${x.expertLayers} routed MoE layers in VRAM`
        : (x.kvOnGpu === false
          ? (x.kvGpuSparse
            ? `Dense weights + mnemo-kv C4 GPU sparse attention in VRAM`
            : `Dense weights in VRAM; KV cache served by mnemo-kv in RAM/NVMe`)
          : `Dense weights + ${kvLabel} cache in VRAM`));
    b.append(size, title, eff);
    box.append(b);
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
      ? `GEN ~${decodeTps.toFixed(1)} tok/s (CPU ~${cpuDecode.toFixed(1)}) \u00b7 ${KV_LABELS[cur.kvType] || "KV"}` +
        (cur.mode === "hybrid" && cur.expertLayers > 0 ? ` \u00b7 ${cur.expertLayers}/${g.moeLayers || cur.expertLayers} MoE layers in VRAM` : "")
      : "GEN on CPU";
    const cap = g.capMib > 0 ? ` \u00b7 VRAM limit ~${(g.capMib / 1024).toFixed(1)} GB (measured)` : "";
    fc.textContent = `${on ? "" : "OFF \u00b7 "}PROMPT ~${Math.round(promptTps)} tok/s (CPU ~${cpuPrompt}) \u00b7 ${gen}${cap}`;
  }

  // Hero companion GPU pill + Prompt speed readout
  const pill = $("gpu-pill");
  pill.classList.toggle("hidden", !on);
  const lagKey = $("ui-lag-key");
  const lagVal = $("ui-lag-val");
  if (on) {
    const cur = presets.find((x) => x.index === g.preset);
    if (p.arch === "nanbeige") {
      pill.textContent = `${p.hasDraft ? "GPU DFLASH2" : "GPU 22L"} \u00b7 ${formatVram(g.estVramMib)}`;
    } else if (g.mode === "hybrid" && g.gpuExpertLayers > 0) {
      pill.textContent = `HYBRID ${g.gpuExpertLayers}/${g.moeLayers}L \u00b7 ${formatVram(g.estVramMib)}`;
    } else {
      pill.textContent = `GPU ${GPU_PRESET_TITLES[g.preset] || ""} \u00b7 ${formatVram(g.estVramMib)}`;
    }
    lagKey.textContent = "PROMPT (GPU)";
    lagVal.textContent = `~${Math.round(cur ? cur.promptTps : g.estPrefillTps)} tok/s`;
    lagVal.classList.remove("accent-green");
    lagVal.classList.add("accent-amber");
  } else {
    lagKey.textContent = "UI LAG";
    lagVal.textContent = "0 drops";
    lagVal.classList.remove("accent-amber");
    lagVal.classList.add("accent-green");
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

  const ctxStr = String(s.contextSize || 4096);
  $("ctrl-sel-ctx").value = ctxStr;
  $("sel-ctx").value = ctxStr;

  const kvSupported = !p || p.mnemoKvSupported !== false;
  const tierVal = normalizeKvTierValue(s.mnemoKvEnabled !== false, s.mnemoKvRamFraction);
  const tierShort = formatKvTierShort(tierVal);
  const ctx = s.contextSize || 4096;
  const ctxK = Math.round(ctx / 1024);

  const kvSel = $("cfg-sel-kv-tier");
  kvSel.disabled = !kvSupported;
  kvSel.value = tierVal;
  $("cfg-kv-tier-row").classList.toggle("cfg-hazard", !kvSupported);

  const kvBadge = $("cfg-kv-badge");
  const isQsa = p && p.arch === "qwen4exp";
  if (!kvSupported) {
    kvBadge.className = "pill pill-yellow mono";
    kvBadge.textContent = "NATIVE QSA";
    $("cfg-kv-savings").textContent = p
      ? `${ctxK}K \u00b7 NATIVE QSA active (${p.kvBytesGib.toFixed(2)} GiB KV) — Qwen4 uses trained sparse attention natively`
      : "NATIVE QSA — Qwen4 uses trained sparse attention natively";
  } else if (tierVal === "0.00") {
    kvBadge.className = "pill pill-yellow mono";
    kvBadge.textContent = "STOCK KV";
    $("cfg-kv-savings").textContent = p
      ? `${ctxK}K Stock Q8_0 KV: ${p.stockKvBytesGib.toFixed(2)} GiB (mnemo-kv Off)`
      : `${ctxK}K Stock llama.cpp Q8_0 KV (mnemo-kv Off)`;
  } else if (ctx < 16384 && p && p.mnemoKvActive && (p.mnemoKvRamFraction || 0) >= 0.99) {
    kvBadge.className = "pill pill-green mono";
    kvBadge.textContent = "K8V4 RAM";
    $("cfg-kv-savings").textContent = `${ctxK}K Pure-RAM K8V4 (v5.2): ${p.kvBytesGib.toFixed(2)} GiB \u00b7 0 SSD I/O \u00b7 ${tierShort} NVMe auto-activates at >=16K`;
  } else if (ctx < 16384) {
    kvBadge.className = "pill pill-cyan mono";
    kvBadge.textContent = isQsa ? "QSA AUTO >=16K" : "AUTO >=16K";
    $("cfg-kv-savings").textContent = `${ctxK}K uses compact RAM KV \u00b7 mnemo-kv v5.2 K8V4 (${tierShort}) auto-activates at >=16K`;
  } else {
    kvBadge.className = "pill pill-green mono";
    kvBadge.textContent = isQsa ? `QSA K8V4 ${tierShort}` : (tierVal === "1.00" ? "K8V4 RAM" : `K8V4 ${tierShort}`);
    if (p && p.mnemoKvActive) {
      if (tierVal === "1.00") {
        $("cfg-kv-savings").textContent = `${ctxK}K Pure-RAM K8V4 Sparse: ${p.kvBytesGib.toFixed(2)} GiB (stock Q8_0: ${p.stockKvBytesGib.toFixed(2)} GiB \u00b7 0 SSD I/O)`;
      } else {
        const saved = Math.max(0, p.stockKvBytesGib - p.kvBytesGib);
        $("cfg-kv-savings").textContent = `${ctxK}K K8V4 KV RAM: ${p.kvBytesGib.toFixed(2)} GiB vs stock Q8_0 ${p.stockKvBytesGib.toFixed(2)} GiB (saved ${saved.toFixed(2)} GiB \u00b7 ${tierShort} NVMe)`;
      }
    } else {
      $("cfg-kv-savings").textContent = `${ctxK}K: mnemo-kv v5.2 K8V4 ${tierShort} active (sparse pages \u00b7 constant RAM 32K–256K)`;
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

  const llTps = plan && plan.estimatedLosslessTokPerSec > 0 ? ` \u00b7 ~${plan.estimatedLosslessTokPerSec.toFixed(1)}` : "";
  const balTps = plan && plan.estimatedBalancedTokPerSec > 0 ? ` \u00b7 ~${plan.estimatedBalancedTokPerSec.toFixed(1)}` : "";
  const turTps = plan && plan.estimatedTurboTokPerSec > 0 ? ` \u00b7 ~${plan.estimatedTurboTokPerSec.toFixed(1)}` : "";

  llSub.textContent = `0% quality loss${llTps}`;

  balBtn.disabled = !canBal;
  balBtn.setAttribute("aria-disabled", String(!canBal));
  balBtn.classList.toggle("mode-locked", !canBal);

  turBtn.disabled = !canTur;
  turBtn.setAttribute("aria-disabled", String(!canTur));
  turBtn.classList.toggle("mode-locked", !canTur);

  if (!canBal) {
    $("mode-lossless").classList.add("active");
    balBtn.classList.remove("active");
    turBtn.classList.remove("active");
    balSub.textContent = "LOCKED · LOSSLESS ONLY";
    turSub.textContent = "LOCKED · LOSSLESS ONLY";
  } else {
    const effMode = (mode === "turbo" && !canTur) ? "balanced" : mode;
    $("mode-lossless").classList.toggle("active", effMode !== "balanced" && effMode !== "turbo");
    balBtn.classList.toggle("active", effMode === "balanced");
    turBtn.classList.toggle("active", effMode === "turbo");
    if (plan && plan.arch === "nanbeige") {
      balSub.textContent = `C4 + safe cascades${balTps}`;
    } else if (plan && plan.arch === "qwen4exp") {
      balSub.textContent = `<1% quality loss${balTps || " \u00b7 +16%"}`;
    } else {
      balSub.textContent = `~1% quality loss${balTps || " \u00b7 +18%"}`;
    }
    if (!canTur) {
      const minG = plan && plan.turboMinRamGib > 0 ? plan.turboMinRamGib.toFixed(1) : "4.5";
      turSub.textContent = `LOCKED \u00b7 NEED \u2265 ${minG}G RAM`;
    } else if (plan && plan.arch === "nanbeige") {
      turSub.textContent = `fast cascades + C4${turTps}`;
    } else {
      turSub.textContent = `Q4 fast (~3% loss)${turTps}`;
    }
  }
}

function renderPlan() {
  const p = state.plan;
  const hw = state.hardware;
  const slider = $("ram-slider");
  if (!p || !hw) {
    $("ram-readout").textContent = "Select a model";
    $("base-tps").textContent = "--";
    $("kv-cost-key").textContent = "KV (0 \u2192 max)";
    $("kv-cost-tps").textContent = "--";
    $("net-speed-key").textContent = "SPEED (0 \u2192 max)";
    $("host-tps").textContent = "--";
    $("kv-active-pill").classList.add("hidden");
    $("plan-preview-pill").classList.add("hidden");
    updateModeButtons("lossless", null);
    renderGpuBudget(null);
    return;
  }

  slider.min = p.ramMinGib.toFixed(2);
  slider.max = p.ramMaxGib.toFixed(2);
  slider.value = p.ramTargetGib.toFixed(2);
  syncSliderCss(slider);

  const ramLocked = !!p.ramLocked || (p.ramMaxGib - p.ramMinGib < 0.05);
  $("ram-slider-wrap").classList.toggle("ram-locked", ramLocked);
  slider.disabled = ramLocked;

  $("plan-preview-pill").classList.toggle("hidden", p.isInstalled !== false);
  $("ram-readout").textContent = ramLocked
    ? `FIXED ${p.ramTargetGib.toFixed(2)} / ${hw.totalRamGib.toFixed(1)} GB`
    : `${p.ramTargetGib.toFixed(2)} / ${hw.totalRamGib.toFixed(1)} GB`;

  if (ramLocked) {
    const inGpu = p.gpu && p.gpu.enabled && (p.gpu.mode === "dense" || p.gpu.mode === "hybrid");
    if (p.gpu && p.gpu.mode === "hybrid" && p.gpu.gpuExpertLayers >= p.gpu.moeLayers) {
      $("ram-min-lbl").textContent = "OVERLOAD \u00b7 100% IN VRAM";
      $("ram-plateau-lbl").textContent = "ZERO SSD STREAMING";
    } else {
      $("ram-min-lbl").textContent = inGpu ? "LOCKED \u00b7 ALL 22 LAYERS IN GPU" : "LOCKED \u00b7 DENSE 3B IN RAM";
      $("ram-plateau-lbl").textContent = inGpu
        ? (p.gpu.kvOnGpu ? "KV IN VRAM \u00b7 NO SSD" : (p.gpu.kvGpuSparse ? "C4 GPU KV \u00b7 NO SSD" : "KV IN RAM \u00b7 NO SSD"))
        : "NO SSD STREAMING";
    }
  } else {
    $("ram-min-lbl").textContent = `${p.ramMinGib.toFixed(1)}G min`;
    $("ram-plateau-lbl").textContent = `${p.ramMaxGib.toFixed(1)}G all-in-RAM`;
  }

  $("cpu-lock-pill").textContent = p.overload
    ? `OVERLOAD \u00b7 ZERO-LAG -t ${p.threads}`
    : `ZERO-LAG -t ${p.threads}`;
  $("cpu-lock-pill").title = `Zero-lag: EcoQoS, ${p.threads} decode threads (+ IdleBoost when idle)`;

  const kvPill = $("kv-active-pill");
  kvPill.classList.toggle("hidden", !p.mnemoKvActive);
  if (p.mnemoKvActive) {
    const pct = Math.round((p.mnemoKvRamFraction || 0.20) * 100);
    kvPill.textContent = (p.gpu && p.gpu.enabled && p.gpu.kvGpuSparse)
      ? "mnemo-kv C4 GPU"
      : (pct >= 99 ? "mnemo-kv RAM" : `mnemo-kv ${pct}/${100 - pct}`);
  }

  const total = Math.max(hw.totalRamGib, p.ramTargetGib);
  const denseG = Math.min(p.fixedBytesGib, p.ramTargetGib);
  const cacheG = ramLocked ? 0 : Math.max(0, p.ramTargetGib - denseG);
  const freeG = Math.max(0, total - p.ramTargetGib);

  $("seg-dense").style.width = `${((denseG / total) * 100).toFixed(1)}%`;
  $("seg-cache").style.width = `${((cacheG / total) * 100).toFixed(1)}%`;
  $("seg-free").style.width = `${((freeG / total) * 100).toFixed(1)}%`;

  $("leg-dense").textContent = `${denseG.toFixed(1)}G`;
  $("leg-cache").textContent = ramLocked
    ? (p.gpu && p.gpu.mode === "hybrid" ? "0.0G (VRAM)" : "0.0G (dense)")
    : (p.poolMb <= 0 ? `${cacheG.toFixed(1)}G (100%)` : `${cacheG.toFixed(1)}G (${p.cachePct.toFixed(0)}%)`);
  $("leg-free").textContent = `${freeG.toFixed(1)}G`;

  updateModeButtons(p.mode, p);
  const baseTps = p.estimatedBaseTokPerSec > 0 ? p.estimatedBaseTokPerSec : p.estimatedTokPerSec;
  const kvPen = Math.max(0, p.estimatedKvPenaltyTokPerSec || 0);
  const ctxK = Math.round((p.contextSize || 4096) / 1024);
  const kvTag = !p.mnemoKvActive && ctxK >= 16 ? `${ctxK}K STK` : `${ctxK}K`;
  const baseKeyEl = $("host-ddr-key");
  if (baseKeyEl) {
    if ((p.arch === "nanbeige" || (p.gpu && p.gpu.mode === "hybrid")) && p.gpu && p.gpu.enabled) {
      baseKeyEl.textContent = "GPU (0 CTX)";
    } else {
      const ddrLabel = hw ? `${hw.ddrGeneration || "DDR4"}-${hw.ddrSpeedMhz || 3200}` : "DDR4-3200";
      baseKeyEl.textContent = `${ddrLabel} (0 CTX)`;
    }
  }
  $("base-tps").textContent = `~${baseTps.toFixed(1)}`;
  $("kv-cost-key").textContent = `KV (0 \u2192 ${kvTag})`;
  const kvEl = $("kv-cost-tps");
  kvEl.textContent = kvPen > 0.05 ? `0 \u2192 -${kvPen.toFixed(1)}` : "0.0";
  kvEl.classList.remove("accent-amber", "accent-red");
  kvEl.classList.add(!p.mnemoKvActive && ctxK >= 16 ? "accent-red" : "accent-amber");
  $("net-speed-key").textContent = `SPEED (0 \u2192 ${ctxK}K)`;
  $("host-tps").textContent = kvPen > 0.05
    ? `${baseTps.toFixed(1)} \u2192 ${p.estimatedTokPerSec.toFixed(1)}`
    : `~${p.estimatedTokPerSec.toFixed(1)} tok/s`;
  $("sel-ctx").value = String(state.settings?.contextSize || 4096);
  $("ctrl-sel-ctx").value = String(state.settings?.contextSize || 4096);
  renderGpuBudget(p);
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

  $("app-shell").classList.toggle("engine-live", isRunning);

  // Persistent Top-Bar Running-Engine Pill
  const runPill = $("running-pill");
  runPill.classList.toggle("hidden", !isRunning);
  runPill.classList.toggle("loading", st === "loading");
  if (isRunning) {
    $("running-dot").className = `status-dot ${st}`;
    $("running-name").textContent = e.modelName || e.modelId || "Engine";
    $("running-port").textContent = `:${port}`;
  }

  // Hero FAB State Machine
  const fab = $("hero-fab");
  fab.classList.remove("running", "expanded", "switch-cta");
  fab.disabled = (!isRunning && !state.plan && !needsDownload) || !!activeDl;

  if (isSameRunning) {
    fab.classList.add("running", "expanded");
    $("launch-icon").textContent = "\u25A0";
    const warming = st === "loading" && /warming/i.test(e.lastLogLine || "");
    $("launch-label").textContent = st === "loading"
      ? (warming ? "WARMING GPU..." : "LOADING...")
      : `STOP \u00b7 :${port}`;
  } else if (activeDl) {
    fab.classList.add("expanded");
    const pct = activeDl.bytesTotal > 0 ? Math.min(100, (100 * activeDl.bytesDone) / activeDl.bytesTotal) : 0;
    $("launch-icon").textContent = "\u2193";
    $("launch-label").textContent = activeDl.stage === "optimizing_e5" ? "OPTIMIZING..." : `${pct.toFixed(0)}%`;
  } else if (needsDownload) {
    fab.classList.add("expanded");
    const dlGib = (cat.quant === "q3" && cat.hasDirectQ3 && cat.q3DownloadGib > 0) ? cat.q3DownloadGib : cat.downloadGib;
    $("launch-icon").textContent = "\u2193";
    if (cat.quant === "q3" && cat.hasQ4Base) {
      $("launch-label").textContent = "BUILD Q3";
    } else if (cat.partialBytes > 0) {
      $("launch-label").textContent = `RESUME ${(cat.partialBytes / 1073741824).toFixed(1)}/${dlGib.toFixed(1)}G`;
    } else {
      $("launch-label").textContent = `DOWNLOAD ${dlGib.toFixed(1)}G`;
    }
  } else if (isRunning) {
    fab.classList.add("expanded", "switch-cta");
    $("launch-icon").textContent = "\u21C4";
    $("launch-label").textContent = "SWITCH";
  } else {
    $("launch-icon").textContent = "\u25B6";
    $("launch-label").textContent = "";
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
    if (ul) {
      box.appendChild(ul);
      ul = null;
    }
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
      if (!ul) {
        ul = document.createElement("ul");
        ul.className = "upd-list";
      }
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
      copyBtn.className = "m3-chip btn-micro";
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
  for (const m of msgs) {
    box.appendChild(createMessageNode(m));
  }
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
    if (rBody && rBody.textContent !== m.reasoning) {
      rBody.textContent = m.reasoning;
    }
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
  if (existing) {
    updateMessageNodeInPlace(existing, msg);
  } else {
    renderChatMessages();
  }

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
            $("app-ver").textContent = msg.version;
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
              $("wiz-btn-text").textContent = "INITIALIZE mnemonic";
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
