// mnemonic v9.0 Models: every model as a card with its fit on this machine, forecast (and measured) speed for Safe and
// OVERLOAD, size per quant, and one click to select or download. The rotary disc on Control stays as the showcase.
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

const ICONS = { minicpm5: "icons/minicpm5.png", mneme1: "icons/mneme1.png", nanbeige43: "icons/nanbeige43.png" };
const st = { catalog: [], fits: [], settings: null, downloads: {}, measured: {}, filter: "all", query: "", engine: null };

function verdictClass(v) {
  return v === "IDEAL" ? "pill-green" : v === "GREAT" ? "pill-cyan" : v === "LOW DISK" ? "pill-red" : "pill-amber";
}

function avatar(m) {
  const wrap = el("div", "mdl-ava");
  const src = ICONS[m.id];
  if (src) {
    const img = el("img");
    img.src = src;
    img.alt = "";
    img.draggable = false;
    wrap.append(img);
  } else {
    wrap.append(el("span", "mdl-ava-letter", (m.displayName || m.id || "?").trim().charAt(0).toUpperCase()));
  }
  return wrap;
}

function speedRow(label, forecast, measured, active) {
  const r = el("div", `mdl-speed${active ? " active" : ""}`);
  r.append(el("span", "mdl-speed-lbl", label));
  const v = el("span", "mdl-speed-val mono", forecast > 0 ? `~${forecast.toFixed(forecast >= 100 ? 0 : 1)}` : "--");
  r.append(v, el("span", "mdl-speed-unit", "t/s"));
  if (measured > 0) r.append(el("span", "mdl-measured mono", `measured ${measured.toFixed(1)}`));
  return r;
}

function card(m) {
  const fit = st.fits.find((f) => f.id === m.id) || null;
  const sel = (st.settings?.selectedModelId || "").toLowerCase() === m.id.toLowerCase();
  const running = st.engine && (st.engine.state === "ready" || st.engine.state === "loading")
    && (st.engine.modelId || "").toLowerCase() === m.id.toLowerCase();
  const dl = st.downloads[m.id];
  const c = el("article", `mdl-card${sel ? " selected" : ""}`);
  const head = el("div", "mdl-head");
  const meta = el("div", "mdl-meta");
  const tr = el("div", "mdl-title-row");
  tr.append(el("span", "mdl-name", m.displayName || m.id));
  if (fit) tr.append(el("span", `pill ${verdictClass(fit.verdict)} mono`, fit.verdict));
  if (running) tr.append(el("span", "pill pill-green mono", "RUNNING"));
  meta.append(tr, el("div", "mdl-badge mono", m.badge || ""));
  head.append(avatar(m), meta);

  const sub = el("div", "mdl-sub", m.subtitle || "");
  const ov = !!st.settings?.overloadMode;
  const speeds = el("div", "mdl-speeds");
  const meas = st.measured || {};
  speeds.append(
    speedRow("Safe", fit?.safeTps || 0, meas[`${m.id}|safe`] || 0, !ov),
    speedRow("OVERLOAD", fit?.overloadTps || 0, meas[`${m.id}|overload`] || 0, ov));

  const facts = el("div", "mdl-facts mono");
  const q4 = m.downloadGib > 0 ? `Q4 ${m.downloadGib.toFixed(1)} GB` : null;
  const q3 = m.hasDirectQ3 && m.q3DownloadGib > 0 ? `Q3 ${m.q3DownloadGib.toFixed(1)} GB` : null;
  for (const f of [q4, q3, fit?.recQuant ? `best here: ${fit.recQuant}` : null, m.isInstalled ? "installed" : null].filter(Boolean)) {
    facts.append(el("span", "mdl-fact", f));
  }

  const note = fit?.note ? el("div", "mdl-note", fit.note) : null;
  const actions = el("div", "mdl-actions");
  if (dl && m.isDownloading) {
    const pct = dl.bytesTotal > 0 ? Math.min(100, (100 * dl.bytesDone) / dl.bytesTotal) : 0;
    const bar = el("div", "mdl-dl-bar");
    const fill = el("div", "mdl-dl-fill");
    fill.style.width = `${pct.toFixed(1)}%`;
    bar.append(fill);
    actions.append(bar, el("span", "mdl-dl-txt mono", `${pct.toFixed(0)}%`));
  } else {
    const go = el("button", "m3-btn m3-tonal-pill primary-tint btn-sm", m.isInstalled ? (sel ? "Open on Control" : "Select") : "Select & download");
    go.type = "button";
    go.addEventListener("click", () => {
      post({ cmd: "select_model", modelId: m.id });
      document.getElementById("tab-ctrl")?.click();
    });
    actions.append(go);
  }
  c.append(head, sub, speeds, facts);
  if (note) c.append(note);
  c.append(actions);
  return c;
}

function render() {
  const host = document.getElementById("models-grid");
  if (!host) return;
  const q = st.query.trim().toLowerCase();
  const list = st.catalog.filter((m) => {
    if (st.filter === "installed" && !m.isInstalled) return false;
    if (st.filter === "fits") {
      const f = st.fits.find((x) => x.id === m.id);
      if (!f || !(f.verdict === "IDEAL" || f.verdict === "GREAT")) return false;
    }
    if (q && !`${m.displayName} ${m.id} ${m.badge} ${m.subtitle}`.toLowerCase().includes(q)) return false;
    return true;
  });
  const cards = list.map(card);
  if (cards.length === 0) cards.push(el("div", "mdl-empty", "No model matches."));
  host.replaceChildren(...cards);
  document.querySelectorAll("#models-filter .mdl-chip").forEach((b) => b.classList.toggle("active", b.dataset.filter === st.filter));
  const count = document.getElementById("models-count");
  if (count) count.textContent = `${list.length} of ${st.catalog.length}`;
}

document.querySelectorAll("#models-filter .mdl-chip").forEach((b) => {
  b.addEventListener("click", () => { st.filter = b.dataset.filter || "all"; render(); });
});
const search = document.getElementById("models-search");
if (search) search.addEventListener("input", () => { st.query = search.value; render(); });

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    try {
      const msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data;
      if (msg.event === "state") {
        st.catalog = Array.isArray(msg.catalog) ? msg.catalog : st.catalog;
        st.fits = Array.isArray(msg.rig?.models) ? msg.rig.models : st.fits;
        st.settings = msg.settings || st.settings;
        st.downloads = msg.activeDownloads || {};
        st.engine = msg.engine || st.engine;
        st.measured = msg.settings?.measuredTps || st.measured;
        render();
      } else if (msg.event === "download_progress" && msg.data?.modelId) {
        st.downloads[msg.data.modelId] = msg.data;
        render();
      } else if (msg.event === "gpu" && Array.isArray(msg.rig?.models)) {
        st.fits = msg.rig.models;
        render();
      } else if (msg.event === "engine_status") {
        st.engine = msg.data || st.engine;
        render();
      }
    } catch { /* not ours */ }
  });
}
render();
