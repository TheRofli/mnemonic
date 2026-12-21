// mnemonic v9.0 OVERLOAD VRAM slider: in OVERLOAD the RAM is automatic and the user sets how much of the card the model may
// take (the rest stays for games, the desktop or a second app). Right end = everything the card can give (auto).
// Safe DOM APIs only (no innerHTML).

const post = (payload) => {
  if (window.chrome?.webview) window.chrome.webview.postMessage(JSON.stringify(payload));
};
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

const row = el("div", "ov-vram-row hidden");
const head = el("div", "ram-header");
const title = el("span", "ram-title", "VRAM for the model");
const val = el("span", "ram-value mono", "auto");
head.append(title, val);
const range = el("input", "ov-vram-range");
range.type = "range";
range.min = "1024";
range.step = "256";
range.setAttribute("aria-label", "VRAM the model may use in OVERLOAD (MiB)");
const sub = el("div", "ram-subline mono");
const subL = el("span", "", "");
const subR = el("span", "", "");
sub.append(subL, subR);
row.append(head, range, sub);
document.querySelector("#ram-card .ram-section")?.after(row);

// v9.4.4: OVERLOAD's SSD slider, the other side of its RAM slider: what of the model is read from the NVMe drive on demand
const ssdRow = el("div", "ov-vram-row ov-ssd-row hidden");
const ssdHead = el("div", "ram-header");
const ssdTitle = el("span", "ram-title", "SSD for the model");
const ssdVal = el("span", "ram-value mono", "");
ssdHead.append(ssdTitle, ssdVal);
const ssdRange = el("input", "ov-vram-range");
ssdRange.type = "range";
ssdRange.min = "0";
ssdRange.step = "0.1";
ssdRange.setAttribute("aria-label", "Part of the model read from the SSD in OVERLOAD (GB)");
const ssdSub = el("div", "ram-subline mono");
const ssdL = el("span", "", "");
const ssdR = el("span", "", "");
ssdSub.append(ssdL, ssdR);
ssdRow.append(ssdHead, ssdRange, ssdSub);
document.querySelector("#ram-card .ram-section")?.after(ssdRow);

// v9.4.4: one button gives the RAM and the VRAM back to the planner
const autoBtn = el("button", "ov-auto-btn hidden", "Auto");
autoBtn.type = "button";
autoBtn.title = "The planner picks the RAM and the VRAM again";
document.querySelector("#ram-card .ram-section .ram-header .ram-title")?.after(autoBtn);
autoBtn.addEventListener("click", () => post({ cmd: "set_overload_auto" }));

const st = { settings: null, plan: null, dragging: false, sendTimer: 0, ssdDragging: false, ssdTimer: 0 };

function fmt(mib) { return `${(mib / 1024).toFixed(1)} GB`; }

function render() {
  const s = st.settings;
  const g = st.plan?.gpu;
  // v9.2.4: a ceiling too small for the model turns its GPU plan off; the slider stays so the VRAM can be given back
  // (it used to hide with the plan, and the model stayed on the CPU for good)
  const capSet = (s?.overloadVramCapMib || 0) > 0;
  const show = !!s?.overloadMode && !!g && g.totalMib >= 3000 && (g.available || capSet);
  // v9.3.1: on a PC whose card can take the expert cache the row keeps its place in Safe too (invisible), so the deck
  // has one height in both modes and nothing above it moves when the mode changes
  const reserve = !show && !!g && g.totalMib >= 3000;
  row.classList.toggle("hidden", !show && !reserve);
  row.classList.toggle("is-vacant", reserve);
  renderSsd(show || reserve);
  if (!show || st.dragging) return;
  // the card's own OVERLOAD ceiling (~92%), not the plan's max, which already includes the user's cap
  const max = Math.max(2048, Math.floor((g.totalMib * 0.92) / 256) * 256);
  const min = Math.min(max - 256, Math.max(1024, Math.ceil((g.minMib || 1024) / 256) * 256));
  range.min = String(min);
  range.max = String(max);
  const cap = s.overloadVramCapMib || 0;
  range.value = String(cap > 0 ? Math.min(max, Math.max(min, cap)) : max);
  paint(cap > 0 ? cap : 0, max);
}

function paint(cap, max) {
  const g = st.plan?.gpu;
  val.textContent = cap > 0 && cap < max ? `${fmt(cap)} of ${fmt(g?.totalMib || max)}` : `auto · up to ${fmt(max)}`;
  subL.textContent = !g ? ""
    : !g.available ? "too little for this model: it runs on the CPU, move right"
    : `plan uses ${fmt(g.estVramMib || 0)}${g.mode === "mec" && g.cacheMib ? ` · expert cache ${fmt(g.cacheMib)}` : ""}`;
  subR.textContent = "";
  const pct = ((Number(range.value) - Number(range.min)) / Math.max(1, Number(range.max) - Number(range.min))) * 100;
  range.style.setProperty("--fill", `${pct.toFixed(1)}%`);
}

function ssdGib(p) { return Math.max(0, (p?.ramMaxGib || 0) - (p?.ramTargetGib || 0)); }

function renderSsd(keepPlace) {
  const s = st.settings, p = st.plan;
  const ov = !!s?.overloadMode && !!p?.overload;
  const show = ov && !!p.isMoe && !p.ramLocked;
  ssdRow.classList.toggle("hidden", !show && !keepPlace);
  ssdRow.classList.toggle("is-vacant", !show && keepPlace);
  const manual = !!p?.ramManual || (s?.overloadVramCapMib || 0) > 0;
  autoBtn.classList.toggle("hidden", !ov);
  autoBtn.classList.toggle("is-on", ov && !manual);
  autoBtn.setAttribute("aria-pressed", ov && !manual ? "true" : "false");
  if (!show || st.ssdDragging) return;
  const max = Math.max(0, p.ramMaxGib - p.ramMinGib);
  const min = Math.max(0, Math.min(max, p.ramMaxGib - (p.ramSliderMaxGib || p.ramMaxGib)));
  ssdRange.min = min.toFixed(1);
  ssdRange.max = max.toFixed(1);
  ssdRange.value = Math.max(min, Math.min(max, ssdGib(p))).toFixed(1);
  paintSsd(Number(ssdRange.value), true);
}

function paintSsd(gib, fromPlan) {
  const p = st.plan;
  const all = gib < 0.05;
  const pct = fromPlan && p && p.poolMb > 0 ? Math.max(0, Math.min(100, 100 - (p.cachePct || 0))) : null;
  ssdVal.textContent = all ? "none" : (pct != null ? `${gib.toFixed(1)} GB \u00b7 ${pct.toFixed(0)}% of the experts` : `${gib.toFixed(1)} GB`);
  ssdL.textContent = all ? "the whole model in RAM" : "read on demand, direct I/O";
  ssdR.textContent = p ? `RAM ${Math.max(0, (p.ramMaxGib || 0) - gib).toFixed(1)} GB` : "";
  const lo = Number(ssdRange.min), hi = Number(ssdRange.max);
  const f = hi > lo ? ((gib - lo) / (hi - lo)) * 100 : 0;
  ssdRange.style.setProperty("--fill", `${Math.max(0, Math.min(100, f)).toFixed(1)}%`);
}

ssdRange.addEventListener("input", () => {
  const p = st.plan;
  if (!p) return;
  st.ssdDragging = true;
  const gib = Number(ssdRange.value);
  const ram = Math.round(Math.max(p.ramMinGib, (p.ramMaxGib || 0) - gib) * 10) / 10;
  paintSsd(gib, false);
  window.dispatchEvent(new CustomEvent("mn-ov-ram-preview", { detail: ram }));
  clearTimeout(st.ssdTimer);
  st.ssdTimer = setTimeout(() => {
    st.ssdDragging = false;
    post({ cmd: "set_overload_ram", gib: ram });
  }, 350);
});

// the RAM slider (app.js) moves this one while it is dragged
window.addEventListener("mn-ov-ram", (e) => {
  const p = st.plan;
  if (!p || st.ssdDragging || ssdRow.classList.contains("hidden")) return;
  const gib = Math.max(Number(ssdRange.min), Math.min(Number(ssdRange.max), (p.ramMaxGib || 0) - Number(e.detail)));
  ssdRange.value = gib.toFixed(1);
  paintSsd(gib, false);
});

range.addEventListener("input", () => {
  st.dragging = true;
  const max = Number(range.max);
  const v = Number(range.value);
  paint(v >= max ? 0 : v, max);
  clearTimeout(st.sendTimer);
  st.sendTimer = setTimeout(() => {
    st.dragging = false;
    post({ cmd: "set_overload_vram", mib: v >= max ? 0 : v });
  }, 350);
});

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    try {
      const msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data;
      if (msg.event === "state") {
        st.settings = msg.settings || st.settings;
        st.plan = msg.plan || st.plan;
        render();
      } else if (msg.event === "plan" || msg.event === "gpu") {
        if (msg.plan) st.plan = msg.plan;
        render();
      }
    } catch { /* not ours */ }
  });
}
