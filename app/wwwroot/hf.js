// mnemonic v9.3.1 Hub. Saved: the mnemonic models (downloaded or not) and the Hugging Face repos downloaded here, with
// download, resume and remove for each quant. Search: GGUF models on Hugging Face, sorted as asked. For each quant the
// Hub says how well it runs in Safe and in OVERLOAD on this PC. Safe DOM APIs only (no innerHTML).

const post = (payload) => {
  if (window.chrome?.webview) window.chrome.webview.postMessage(JSON.stringify(payload));
};
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const $ = (id) => document.getElementById(id);

const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage off */ } },
};

const hub = {
  view: store.get("hub.view", "saved") === "search" ? "search" : "saved",
  sort: store.get("hub.sort", "downloads"),
  query: "",
  results: [],
  repo: null,          // an open Hugging Face repo
  sel: null,           // { kind: "cat", id } | { kind: "hf", id }
  fits: {},            // catalog id -> catalog_fit data
  progress: {},        // "repo::quant" -> hf_progress
  app: { catalog: [], customModels: [], downloads: {}, modelsDir: "", running: "" },
  confirm: null,
  confirmTimer: 0,
};

const SORTS = [
  ["downloads", "Most downloaded"],
  ["trending", "Trending"],
  ["likes", "Most liked"],
  ["updated", "Recently updated"],
  ["newest", "Newest"],
];

const FIT = {
  gpu: ["pill-green", "Fits in VRAM"],
  overload: ["pill-cyan", "GPU + RAM"],
  ram: ["pill-cyan", "CPU, in RAM"],
  ssd: ["pill-amber", "Experts from SSD"],
  too_big: ["pill-red", "Too large"],
  no_disk: ["pill-red", "Not enough disk"],
  no_model: ["pill-red", "Does not run here"],
};
const LEVEL_WORD = { great: "great", good: "good", ok: "works", slow: "slow", no: "won't run" };
const LEVEL_RANK = { great: 4, good: 3, ok: 2, slow: 1, no: 0 };

export function fmtBytes(b) {
  if (!b || b <= 0) return "?";
  const g = b / 1073741824;
  return g >= 1 ? `${g.toFixed(g >= 100 ? 0 : 1)} GB` : `${Math.round(b / 1048576)} MB`;
}
export function fmtCount(n) {
  if (!n) return "0";
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(n >= 1e4 ? 0 : 1)}k`;
  return String(n);
}
const gib = (x) => `${Number(x || 0).toFixed(1)} GB`;

/** A forecast is good to some tens of percent: whole numbers up to 20 tok/s, then steps of 5. */
const aboutTps = (t) => `${t < 1 ? "<1" : `~${t < 20 ? Math.round(t) : 5 * Math.round(t / 5)}`} t/s`;

/** "Safe" / "OVERLOAD" chip: a dot coloured by how well it runs, the forecast or the word, the best mode filled. */
function modeChip(mode, level, text, note, best) {
  const c = el("span", `mode-chip lvl-${level || "no"}${best ? " is-best" : ""}`);
  c.append(el("i", "mode-dot"), el("span", "mode-name", mode === "overload" ? "OVERLOAD" : "Safe"), el("span", "mode-val", text));
  c.title = `${mode === "overload" ? "OVERLOAD" : "Safe (16 GB)"}: ${note || LEVEL_WORD[level] || ""}${best ? " \u00b7 the mode to pick" : ""}`;
  return c;
}

/** Arm a destructive button: the first click asks, the second (within 3 s) does it. */
function armed(key, label, confirmLabel, onConfirm) {
  const b = el("button", "m3-btn m3-tonal-pill btn-xs btn-danger-soft", hub.confirm === key ? confirmLabel : label);
  b.type = "button";
  b.addEventListener("click", () => {
    if (hub.confirm === key) {
      clearTimeout(hub.confirmTimer);
      hub.confirm = null;
      onConfirm();
    } else {
      hub.confirm = key;
      clearTimeout(hub.confirmTimer);
      hub.confirmTimer = setTimeout(() => { hub.confirm = null; render(); }, 3000);
    }
    render();
  });
  return b;
}
function actBtn(label, cls, onClick, disabled) {
  const b = el("button", `m3-btn m3-tonal-pill btn-xs ${cls || ""}`, label);
  b.type = "button";
  b.disabled = !!disabled;
  b.addEventListener("click", onClick);
  return b;
}

// ---------------- the top bar ----------------

function renderBar() {
  const seg = $("hub-view");
  if (seg) for (const b of seg.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.view === hub.view));
  const searching = hub.view === "search";
  $("hub-query").classList.toggle("hidden", !searching);
  $("hub-sort").classList.toggle("hidden", !searching);
  $("hub-go").classList.toggle("hidden", !searching);
  if (!searching) {
    const onPc = savedCatalog().filter((m) => m.isInstalled || m.hasQ4Base || m.hasQ3 || m.hasQ2).length + savedHf().length;
    $("hub-status").textContent = `${onPc} on this PC \u00b7 ${savedCatalog().length} mnemonic models`;
  }
}

function setView(v) {
  if (hub.view === v) return;
  hub.view = v;
  store.set("hub.view", v);
  if (v === "search" && !hub.results.length && !hub.busy) search();
  render();
}

function search() {
  const q = $("hub-query").value.trim();
  hub.query = q;
  hub.busy = true;
  const sortName = (SORTS.find((s) => s[0] === hub.sort) || SORTS[0])[1].toLowerCase();
  $("hub-status").textContent = q ? `Searching for \u201c${q}\u201d\u2026` : `Loading GGUF models, ${sortName}\u2026`;
  post({ cmd: "hf_search", query: q, sort: hub.sort });
}

// ---------------- Saved ----------------

function savedCatalog() { return hub.app.catalog || []; }

/** The Hugging Face repos downloaded here: their files sit in <models>\hf\<owner>\<name>\. */
function savedHf() {
  const byRepo = new Map();
  for (const m of hub.app.customModels || []) {
    const mm = /[\\/]hf[\\/]([^\\/]+)[\\/]([^\\/]+)[\\/]([^\\/]+)$/i.exec(m.path || m.id || "");
    if (!mm) continue;
    const id = `${mm[1]}/${mm[2]}`;
    const q = (/((?:UD-)?(?:IQ\d_[A-Z0-9]+|Q\d_K(?:_[A-Z0-9]+)?|Q\d_\d|MXFP4|F16|BF16))/i.exec(mm[3]) || [])[1] || "GGUF";
    if (!byRepo.has(id)) byRepo.set(id, { id, quants: [] });
    byRepo.get(id).quants.push(q.toUpperCase());
  }
  return [...byRepo.values()];
}

function catStatus(m) {
  const dl = hub.app.downloads?.[m.id];
  if (dl && dl.stage !== "done") {
    const pct = dl.bytesTotal > 0 ? Math.round((100 * dl.bytesDone) / dl.bytesTotal) : 0;
    return ["dl", dl.stage === "optimizing_e5" ? "Optimizing\u2026" : `Downloading ${pct}%`];
  }
  if (m.isDownloading) return ["dl", "Downloading\u2026"];
  const have = [m.hasQ4Base && "Q4", m.hasQ3 && "Q3", m.hasQ2 && "Q2"].filter(Boolean);
  if (m.isDenseGpu && m.isInstalled) return ["on", "On this PC"];
  if (have.length) return ["on", `On this PC \u00b7 ${have.join(" + ")}`];
  if (m.partialBytes > 0) return ["part", `Paused \u00b7 ${fmtBytes(m.partialBytes)} downloaded`];
  return ["off", `Not downloaded \u00b7 ${gib(m.downloadGib)}`];
}

function emblem(id) {
  const box = el("span", "hub-row-icon");
  try {
    const e = window.mnemonicEmblem?.(id, 26, false, false);
    if (e) box.append(e);
  } catch { /* no emblem */ }
  return box;
}

function renderSavedList(list) {
  const cat = savedCatalog();
  list.append(el("div", "hub-group", "mnemonic models"));
  for (const m of cat) {
    const row = el("button", "hub-row hub-row-cat");
    row.type = "button";
    if (hub.sel?.kind === "cat" && hub.sel.id === m.id) row.classList.add("active");
    const [st, txt] = catStatus(m);
    const t = el("div", "hub-row-text");
    t.append(el("div", "hub-row-name", m.displayName));
    const s = el("div", `hub-row-owner hub-st-${st}`);
    s.append(el("i", "hub-st-dot"), document.createTextNode(txt));
    t.append(s);
    row.append(emblem(m.id), t);
    row.addEventListener("click", () => openCatalog(m.id));
    list.append(row);
  }
  const hf = savedHf();
  list.append(el("div", "hub-group", "From Hugging Face"));
  if (!hf.length) {
    list.append(el("div", "hub-empty hub-empty-sm", "Models you download in Search appear here."));
    return;
  }
  for (const r of hf) {
    const row = el("button", "hub-row");
    row.type = "button";
    if (hub.sel?.kind === "hf" && hub.sel.id === r.id) row.classList.add("active");
    const [owner, name] = r.id.split("/");
    const t = el("div", "hub-row-text");
    t.append(el("div", "hub-row-name", name));
    row.append(el("span", "hub-row-icon hub-hf-mark", (name || "?").replace(/^[^A-Za-z0-9]+/, "").charAt(0).toUpperCase()));
    const s = el("div", "hub-row-owner hub-st-on");
    s.append(el("i", "hub-st-dot"), document.createTextNode(`${owner} \u00b7 ${r.quants.join(", ")}`));
    t.append(s);
    row.append(t);
    row.addEventListener("click", () => openRepo(r.id));
    list.append(row);
  }
}

function openCatalog(id) {
  hub.sel = { kind: "cat", id };
  post({ cmd: "catalog_fit", id });
  render();
}

function catalogQuantRow(m, f, q) {
  const row = el("div", "hub-q");
  const name = el("div", "hub-q-name");
  const size = q.onDisk ? `${gib(q.diskGib)} on disk` : `${gib(q.downloadGib)} download${q.buildsLocally ? ", Q3 made here" : ""}`;
  name.append(el("span", "hub-q-label mono", q.label), el("span", "hub-q-size mono", size));
  const [cls, txt] = FIT[q.fit] || ["pill-amber", q.fit];
  const fit = el("span", `pill ${cls}`, txt);
  const modes = el("div", "hub-q-modes");
  modes.append(
    modeChip("safe", q.safe, q.safeTps > 0 ? `~${Math.round(q.safeTps)} t/s` : LEVEL_WORD[q.safe], q.safeNote, q.best === "safe"),
    modeChip("overload", q.overload, q.overloadTps > 0 ? `~${Math.round(q.overloadTps)} t/s` : LEVEL_WORD[q.overload], q.overloadNote, q.best === "overload"),
  );
  const act = el("div", "hub-q-act");
  const dl = hub.app.downloads?.[m.id];
  const busy = !!dl || m.isDownloading;
  const running = (hub.app.running || "").toLowerCase() === m.id.toLowerCase();
  if (q.downloading || (busy && q.selected && !q.onDisk)) {
    act.append(actBtn("Pause", "", () => post({ cmd: "cancel_download", id: m.id, deletePartial: false })));
  } else if (q.onDisk) {
    act.append(el("span", "pill pill-green", "In Control"));
    act.append(running
      ? actBtn("Remove", "btn-danger-soft", () => {}, true)
      : armed(`del:${m.id}:${q.key}`, "Remove", "Remove? Click again", () => post({ cmd: "delete_model", id: m.id, quant: q.key })));
  } else if (q.partialBytes > 0) {
    act.append(actBtn("Resume", "primary-tint", () => post({ cmd: "download_model", id: m.id, quant: q.key, optimizeE5: true }), busy));
    act.append(armed(`part:${m.id}`, "Discard", "Discard? Click again", () => post({ cmd: "discard_download", id: m.id })));
  } else {
    act.append(actBtn("Download", "primary-tint", () => post({ cmd: "download_model", id: m.id, quant: q.key, optimizeE5: true }), busy || q.fit === "no_disk"));
  }
  row.append(name, fit, act, modes);
  if (dl && q.selected && !q.onDisk) {
    const bar = el("div", "hub-bar");
    const fill = el("div", "hub-bar-fill");
    fill.style.width = `${Math.min(100, (100 * (dl.bytesDone || 0)) / Math.max(1, dl.bytesTotal || 1)).toFixed(1)}%`;
    bar.append(fill);
    row.append(bar, el("div", "hub-q-note mono", dl.message || `${fmtBytes(dl.bytesDone)} of ${fmtBytes(dl.bytesTotal)}, ${Number(dl.megabytesPerSec || 0).toFixed(0)} MB/s`));
  } else if (q.partialBytes > 0) {
    row.append(el("div", "hub-q-note mono", `${fmtBytes(q.partialBytes)} downloaded, resumes where it stopped`));
  }
  return row;
}

function bestOf(quants, rankOf, prefer) {
  let best = null;
  for (const q of quants) {
    const r = rankOf(q);
    if (r <= 0) continue;
    if (!best || r > best.r || (r === best.r && prefer(q, best.q))) best = { q, r };
  }
  return best?.q || null;
}

function renderCatalogPane(pane) {
  const m = savedCatalog().find((c) => c.id === hub.sel.id);
  if (!m) { pane.append(el("div", "hub-empty", "This model is not in the catalog any more.")); return; }
  const f = hub.fits[m.id];
  const head = el("div", "hub-repo-head");
  const title = el("div", "hub-repo-title-wrap");
  title.append(emblem(m.id));
  const tt = el("div");
  tt.append(el("div", "hub-repo-title", m.displayName), el("div", "hub-repo-sub", m.subtitle || ""));
  title.append(tt);
  head.append(title);
  pane.append(head);
  if (!f) { pane.append(el("div", "hub-empty", "Working out how each quant runs on this PC\u2026")); return; }
  const best = bestOf(f.quants, (q) => Math.max(LEVEL_RANK[q.safe] || 0, LEVEL_RANK[q.overload] || 0), () => false);
  if (best) {
    const mode = best.best === "overload" ? "OVERLOAD" : "Safe";
    const tps = best.best === "overload" ? best.overloadTps : best.safeTps;
    const sum = el("div", "hub-verdict");
    sum.append(el("span", "hub-verdict-k", "Best on this PC"), el("span", "hub-verdict-v", `${best.label} in ${mode}`), el("span", "hub-verdict-n mono", tps > 0 ? `~${Math.round(tps)} t/s forecast` : ""));
    pane.append(sum);
  }
  const list = el("div", "hub-quants");
  for (const q of f.quants) list.append(catalogQuantRow(m, f, q));
  pane.append(list);
  pane.append(el("div", "hub-foot", "Forecasts come from the same planner as Control, at the context set there. Safe keeps the model within 16 GB of RAM; OVERLOAD uses all the RAM and VRAM it can."));
}

// ---------------- Search ----------------

function openRepo(id) {
  hub.sel = { kind: "hf", id };
  hub.repo = { id, loading: true };
  render();
  post({ cmd: "hf_repo", id });
}

function renderSearchList(list) {
  if (!hub.results.length) {
    list.append(el("div", "hub-empty", hub.busy ? "" : hub.query ? "No GGUF repositories match. Try a model family, such as qwen or gemma." : ""));
    return;
  }
  for (const r of hub.results) {
    const row = el("button", "hub-row");
    row.type = "button";
    if (hub.sel?.kind === "hf" && hub.sel.id === r.id) row.classList.add("active");
    const [owner, name] = r.id.split("/");
    const t = el("div", "hub-row-text");
    t.append(el("div", "hub-row-name", name), el("div", "hub-row-owner", owner));
    const meta = el("div", "hub-row-meta mono");
    const upd = r.lastModified ? new Date(r.lastModified) : null;
    const when = upd && !isNaN(upd) ? upd.toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "";
    meta.textContent = hub.sort === "updated" || hub.sort === "newest"
      ? `${when}  \u2193 ${fmtCount(r.downloads)}`
      : `\u2193 ${fmtCount(r.downloads)}  \u2665 ${fmtCount(r.likes)}`;
    row.append(t, meta);
    if (r.gated) row.append(el("span", "pill pill-amber", "Account"));
    row.addEventListener("click", () => openRepo(r.id));
    list.append(row);
  }
}

function hfQuantAction(q) {
  const repo = hub.repo.id;
  const p = hub.progress[`${repo}::${q.key}`];
  const box = el("div", "hub-q-act");
  const send = (cmd) => () => post({ cmd, id: repo, quant: q.key });
  if (q.state === "downloading" || p?.stage === "downloading") {
    box.append(actBtn("Pause", "", send("hf_cancel")));
  } else if (q.state === "installed") {
    box.append(el("span", "pill pill-green", "In Control"), armed(`hf:${repo}:${q.key}`, "Remove", "Remove? Click again", send("hf_remove")));
  } else if (q.fit === "too_big" || q.fit === "no_disk") {
    box.append(actBtn("Download", "", () => {}, true));
  } else {
    box.append(actBtn(q.state === "partial" ? "Resume" : "Download", "primary-tint", send("hf_download")));
    if (q.state === "partial") box.append(armed(`hfp:${repo}:${q.key}`, "Discard", "Discard? Click again", send("hf_remove")));
  }
  return box;
}

function renderRepoPane(pane) {
  const r = hub.repo;
  const head = el("div", "hub-repo-head");
  const title = el("div", "hub-repo-title", r.id);
  const link = actBtn("Open on Hugging Face", "", () => post({ cmd: "open_url", url: `https://huggingface.co/${r.id}` }));
  head.append(title, link);
  pane.append(head);
  if (r.loading) { pane.append(el("div", "hub-empty", "Reading the repository\u2026")); return; }
  const facts = el("div", "hub-facts");
  const fact = (k, v) => { if (v) facts.append(el("span", "rig-spec-chip mono", `${k} ${v}`)); };
  fact("arch", r.architecture);
  fact("params", r.paramCount ? `${(r.paramCount / 1e9).toFixed(1)}B` : null);
  fact("license", r.license);
  if (r.isMoe) facts.append(el("span", "pill pill-cyan", "MoE"));
  if (r.gated) facts.append(el("span", "pill pill-amber", "Needs an account: download on the website"));
  if (r.archSupported === false) facts.append(el("span", "pill pill-red", r.whyNot || "Architecture the engine does not run yet"));
  pane.append(facts);
  if (!r.quants?.length) { pane.append(el("div", "hub-empty", "This repository has no complete GGUF quant.")); return; }
  // the best quant: the best mode verdict, then among those as good the usual sweet spot (4 bits, then 5, 6, 3, 8)
  const bitsPref = (q) => { const m = /(?:^|[^0-9])Q(\d)/i.exec(q.label || ""); return m ? ({ 4: 5, 5: 4, 6: 3, 3: 2, 8: 1 }[m[1]] || 0) : 0; };
  const planned = r.forecast === "planner";
  const best = r.archSupported === false ? null : planned ? r.quants.find((q) => q.pick)
    : bestOf(r.quants, (q) => Math.max(LEVEL_RANK[q.safe] || 0, LEVEL_RANK[q.overload] || 0),
      (a, b) => bitsPref(a) > bitsPref(b) || (bitsPref(a) === bitsPref(b) && a.totalBytes > b.totalBytes));
  if (best && best.best) {
    const ov = best.best === "overload";
    const tps = ov ? best.overloadTps : best.safeTps;
    const sum = el("div", "hub-verdict");
    sum.append(el("span", "hub-verdict-k", "Best on this PC"), el("span", "hub-verdict-v", `${best.label} in ${ov ? "OVERLOAD" : "Safe"}`),
      el("span", "hub-verdict-n mono", `${tps > 0 ? `${aboutTps(tps)} forecast` : `runs ${LEVEL_WORD[ov ? best.overload : best.safe]}`}, ${fmtBytes(best.totalBytes)}`));
    pane.append(sum);
  }
  const list = el("div", "hub-quants");
  for (const q of r.quants) {
    const row = el("div", "hub-q");
    const name = el("div", "hub-q-name");
    name.append(el("span", "hub-q-label mono", q.label), el("span", "hub-q-size mono", `${fmtBytes(q.totalBytes)}${q.parts > 1 ? `, ${q.parts} parts` : ""}`));
    const [cls, txt] = FIT[q.fit] || ["pill-amber", q.fit];
    const fit = el("span", `pill ${cls}`, txt);
    fit.title = q.fitNote || "";
    const modes = el("div", "hub-q-modes");
    if (q.safe) {
      modes.append(
        modeChip("safe", q.safe, q.safeTps > 0 ? aboutTps(q.safeTps) : LEVEL_WORD[q.safe], q.safeNote, q.best === "safe"),
        modeChip("overload", q.overload, q.overloadTps > 0 ? aboutTps(q.overloadTps) : LEVEL_WORD[q.overload], q.overloadNote, q.best === "overload"),
      );
    }
    row.append(name, fit, hfQuantAction(q), modes);
    const p = hub.progress[`${r.id}::${q.key}`];
    if (p && (p.stage === "downloading" || q.state === "partial")) {
      const done = p.stage === "downloading" ? p.done : q.haveBytes;
      const total = p.total || q.totalBytes;
      const bar = el("div", "hub-bar");
      const fill = el("div", "hub-bar-fill");
      fill.style.width = `${Math.min(100, (100 * done) / Math.max(1, total)).toFixed(1)}%`;
      bar.append(fill);
      const note = p.stage === "downloading" ? `${fmtBytes(done)} of ${fmtBytes(total)}, ${p.mbps} MB/s` : `${fmtBytes(done)} of ${fmtBytes(total)} downloaded`;
      row.append(bar, el("div", "hub-q-note mono", note));
    } else if (q.state === "partial") {
      row.append(el("div", "hub-q-note mono", `${fmtBytes(q.haveBytes)} of ${fmtBytes(q.totalBytes)} downloaded`));
    }
    if (p?.stage === "error") row.append(el("div", "hub-q-note hub-err", p.message || "Download failed"));
    list.append(row);
  }
  pane.append(list);
  pane.append(el("div", "hub-foot", planned
    ? `Speeds are forecasts for a new chat on this PC, from the model's own header, planned at ${Math.round((r.forecastContext || 16384) / 1024)}K context. Best: the most precise quant that is still fast here.`
    : r.forecast === "reading" ? "Reading the model's header for a speed forecast\u2026"
      : "Verdicts here come from the file sizes and this PC's RAM, VRAM and disk; after the download Control shows the real forecast."));
}

// ---------------- render ----------------

function render() {
  if (!$("panel-hub")) return;
  renderBar();
  const list = $("hub-results");
  const keep = list.scrollTop;
  list.replaceChildren();
  if (hub.view === "saved") renderSavedList(list); else renderSearchList(list);
  list.scrollTop = keep;
  const pane = $("hub-repo");
  const keepPane = pane.scrollTop;
  pane.replaceChildren();
  if (hub.sel?.kind === "cat") renderCatalogPane(pane);
  else if (hub.sel?.kind === "hf" && hub.repo) renderRepoPane(pane);
  else pane.append(el("div", "hub-empty", hub.view === "saved"
    ? "Pick a model to see its quants, how each runs in Safe and in OVERLOAD, and to download or remove one."
    : "Pick a repository to see its quants and how each one runs on this PC."));
  pane.scrollTop = keepPane;
}

export function initHub() {
  if (!$("panel-hub")) return;
  $("hub-form").addEventListener("submit", (e) => { e.preventDefault(); if (hub.view === "search") search(); });
  for (const b of $("hub-view").querySelectorAll("button")) b.addEventListener("click", () => setView(b.dataset.view));
  const sort = $("hub-sort");
  for (const [k, label] of SORTS) {
    const o = el("option", "", label);
    o.value = k;
    sort.append(o);
  }
  sort.value = SORTS.some((s) => s[0] === hub.sort) ? hub.sort : "downloads";
  sort.addEventListener("change", () => { hub.sort = sort.value; store.set("hub.sort", hub.sort); search(); });
  render();
}

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    let msg;
    try { msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data; } catch { return; }
    switch (msg.event) {
      case "state": {
        hub.app.catalog = msg.catalog || [];
        hub.app.customModels = msg.customModels || [];
        hub.app.downloads = msg.activeDownloads || {};
        hub.app.running = msg.engine?.state === "ready" || msg.engine?.state === "loading" ? (msg.engine?.modelId || "") : "";
        // what is on disk changed (or the context the forecasts use): ask the open model again
        const sig = JSON.stringify([msg.settings?.contextSize, hub.app.catalog.map((m) =>
          [m.id, m.isInstalled, m.hasQ4Base, m.hasQ3, m.hasQ2, m.partialBytes > 0, m.isDownloading, m.quant])]);
        if (sig !== hub.sig) {
          hub.sig = sig;
          if (hub.sel?.kind === "cat") post({ cmd: "catalog_fit", id: hub.sel.id });
        }
        if (started && !hub.sel && hub.view === "saved" && hub.app.catalog.length) openFirstSaved();
        if (document.getElementById("panel-hub")?.classList.contains("active") || !started) render();
        break;
      }
      case "download_progress": {
        const d = msg.data;
        if (d.stage === "done" || d.stage === "cancelled" || d.stage === "error") delete hub.app.downloads[d.modelId];
        else hub.app.downloads[d.modelId] = d;
        if (hub.view === "saved") render();
        break;
      }
      case "catalog_fit":
        hub.fits[msg.data.id] = msg.data;
        if (hub.sel?.kind === "cat" && hub.sel.id === msg.data.id) render();
        break;
      case "hf_search":
        hub.busy = false;
        hub.results = msg.data.results || [];
        {
          const sortName = (SORTS.find((s) => s[0] === (msg.data.sort || hub.sort)) || SORTS[0])[1].toLowerCase();
          if (hub.view === "search") $("hub-status").textContent = `${hub.results.length} GGUF repositories${msg.data.query ? ` for \u201c${msg.data.query}\u201d` : ""}, ${sortName}`;
        }
        render();
        break;
      case "hf_repo":
        hub.repo = msg.data;
        if (hub.sel?.kind !== "cat") hub.sel = { kind: "hf", id: msg.data.id };
        render();
        break;
      case "hf_progress": {
        const d = msg.data;
        hub.progress[`${d.repo}::${d.quant}`] = d;
        if (hub.repo?.id === d.repo) render();
        break;
      }
      case "hf_error":
        hub.busy = false;
        $("hub-status").textContent = msg.data.message || "Hugging Face did not answer.";
        if (hub.repo?.loading) { hub.repo = null; hub.sel = null; }
        render();
        break;
    }
  });
}

let started = false;
/** First visit to the tab: Saved opens the first model; Search loads the list in the chosen order. */
export function onHubShown() {
  if (started) { render(); return; }
  started = true;
  if (hub.view === "search") search();
  else if (!hub.sel && savedCatalog().length) openFirstSaved();
  render();
}
function openFirstSaved() {
  const cat = savedCatalog();
  const sel = cat.find((m) => m.id === window.mnemonicSelectedModel?.()) || cat.find((m) => m.isInstalled) || cat[0];
  if (sel) openCatalog(sel.id);
}
window.mnemonicHub = { onHubShown };

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initHub);
else initHub();
