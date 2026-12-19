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

const st = { settings: null, plan: null, dragging: false, sendTimer: 0 };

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
  subR.textContent = "RAM: automatic";
  const pct = ((Number(range.value) - Number(range.min)) / Math.max(1, Number(range.max) - Number(range.min))) * 100;
  range.style.setProperty("--fill", `${pct.toFixed(1)}%`);
}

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
