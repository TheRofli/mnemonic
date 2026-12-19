// mnemonic v9.3 Hub: search Hugging Face for GGUF models, see each quant's fit on this PC, download with resume.
// A downloaded quant joins the Control orbit as a local GGUF. Safe DOM APIs only (no innerHTML).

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

const hub = { query: "", results: [], repo: null, busy: false, progress: {} };

const FIT = {
  gpu: ["pill-green", "Fits in VRAM"],
  overload: ["pill-cyan", "GPU + RAM"],
  ram: ["pill-cyan", "CPU, in RAM"],
  ssd: ["pill-amber", "Experts from SSD"],
  too_big: ["pill-red", "Too large"],
  no_disk: ["pill-red", "Not enough disk"],
};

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

function search() {
  const q = $("hub-query").value.trim();
  hub.query = q;
  hub.busy = true;
  $("hub-status").textContent = q ? `Searching for “${q}”…` : "Loading the most downloaded GGUF models…";
  post({ cmd: "hf_search", query: q });
}

function openRepo(id) {
  hub.repo = { id, loading: true };
  renderRepo();
  post({ cmd: "hf_repo", id });
}

function renderResults() {
  const list = $("hub-results");
  list.replaceChildren();
  if (!hub.results.length) {
    list.append(el("div", "hub-empty", hub.query ? "No GGUF repositories match. Try a model family, such as qwen or gemma." : ""));
    return;
  }
  for (const r of hub.results) {
    const row = el("button", "hub-row");
    row.type = "button";
    if (hub.repo?.id === r.id) row.classList.add("active");
    const [owner, name] = r.id.split("/");
    const t = el("div", "hub-row-text");
    t.append(el("div", "hub-row-name", name), el("div", "hub-row-owner", owner));
    const m = el("div", "hub-row-meta mono", `↓ ${fmtCount(r.downloads)}  ♥ ${fmtCount(r.likes)}`);
    row.append(t, m);
    if (r.gated) row.append(el("span", "pill pill-amber", "Account"));
    row.addEventListener("click", () => openRepo(r.id));
    list.append(row);
  }
}

function quantAction(q) {
  const repo = hub.repo.id;
  const p = hub.progress[`${repo}::${q.key}`];
  const box = el("div", "hub-q-act");
  const btn = (label, cls, cmd) => {
    const b = el("button", `m3-btn m3-tonal-pill btn-xs ${cls || ""}`, label);
    b.type = "button";
    b.addEventListener("click", () => post({ cmd, id: repo, quant: q.key }));
    return b;
  };
  if (q.state === "downloading" || p?.stage === "downloading") {
    box.append(btn("Pause", "", "hf_cancel"));
  } else if (q.state === "installed") {
    box.append(el("span", "pill pill-green", "In Control"), btn("Remove", "btn-danger-soft", "hf_remove"));
  } else if (q.fit === "too_big" || q.fit === "no_disk") {
    box.append(btn("Download", "", "hf_download"));
    box.lastChild.disabled = true;
  } else {
    box.append(btn(q.state === "partial" ? "Resume" : "Download", "primary-tint", "hf_download"));
    if (q.state === "partial") box.append(btn("Remove", "btn-danger-soft", "hf_remove"));
  }
  return box;
}

function renderRepo() {
  const pane = $("hub-repo");
  pane.replaceChildren();
  const r = hub.repo;
  if (!r) {
    pane.append(el("div", "hub-empty", "Pick a repository to see its quants and how each one runs on this PC."));
    return;
  }
  const head = el("div", "hub-repo-head");
  const title = el("div", "hub-repo-title", r.id);
  const link = el("button", "m3-btn m3-tonal-pill btn-xs", "Open on Hugging Face");
  link.type = "button";
  link.addEventListener("click", () => post({ cmd: "open_url", url: `https://huggingface.co/${r.id}` }));
  head.append(title, link);
  pane.append(head);
  if (r.loading) {
    pane.append(el("div", "hub-empty", "Reading the repository…"));
    return;
  }
  const facts = el("div", "hub-facts");
  const fact = (k, v) => { if (v) facts.append(el("span", "rig-spec-chip mono", `${k} ${v}`)); };
  fact("arch", r.architecture);
  fact("params", r.paramCount ? `${(r.paramCount / 1e9).toFixed(1)}B` : null);
  fact("license", r.license);
  if (r.isMoe) facts.append(el("span", "pill pill-cyan", "MoE"));
  if (r.gated) facts.append(el("span", "pill pill-amber", "Needs an account: download on the website"));
  pane.append(facts);
  if (!r.quants?.length) {
    pane.append(el("div", "hub-empty", "This repository has no complete GGUF quant."));
    return;
  }
  const list = el("div", "hub-quants");
  for (const q of r.quants) {
    const row = el("div", "hub-q");
    const name = el("div", "hub-q-name");
    name.append(el("span", "hub-q-label mono", q.label), el("span", "hub-q-size mono", `${fmtBytes(q.totalBytes)}${q.parts > 1 ? `, ${q.parts} parts` : ""}`));
    const [cls, txt] = FIT[q.fit] || ["pill-amber", q.fit];
    const fit = el("span", `pill ${cls}`, txt);
    fit.title = q.fitNote || "";
    row.append(name, fit, quantAction(q));
    const p = hub.progress[`${r.id}::${q.key}`];
    if (p && (p.stage === "downloading" || q.state === "partial")) {
      const done = p.stage === "downloading" ? p.done : q.haveBytes;
      const total = p.total || q.totalBytes;
      const bar = el("div", "hub-bar");
      const fill = el("div", "hub-bar-fill");
      fill.style.width = `${Math.min(100, (100 * done) / Math.max(1, total)).toFixed(1)}%`;
      bar.append(fill);
      const note = p.stage === "downloading"
        ? `${fmtBytes(done)} of ${fmtBytes(total)}, ${p.mbps} MB/s`
        : `${fmtBytes(done)} of ${fmtBytes(total)} downloaded`;
      row.append(bar, el("div", "hub-q-note mono", note));
    } else if (q.state === "partial") {
      row.append(el("div", "hub-q-note mono", `${fmtBytes(q.haveBytes)} of ${fmtBytes(q.totalBytes)} downloaded`));
    }
    if (p?.stage === "error") row.append(el("div", "hub-q-note hub-err", p.message || "Download failed"));
    list.append(row);
  }
  pane.append(list);
}

export function initHub() {
  if (!$("panel-hub")) return;
  $("hub-form").addEventListener("submit", (e) => { e.preventDefault(); search(); });
  renderResults();
  renderRepo();
}

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    let msg;
    try { msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data; } catch { return; }
    switch (msg.event) {
      case "hf_search":
        hub.busy = false;
        hub.results = msg.data.results || [];
        $("hub-status").textContent = `${hub.results.length} GGUF repositories${msg.data.query ? ` for “${msg.data.query}”` : ", most downloaded first"}`;
        renderResults();
        break;
      case "hf_repo":
        hub.repo = msg.data;
        renderResults();
        renderRepo();
        break;
      case "hf_progress": {
        const d = msg.data;
        hub.progress[`${d.repo}::${d.quant}`] = d;
        if (hub.repo?.id === d.repo) renderRepo();
        break;
      }
      case "hf_error":
        hub.busy = false;
        $("hub-status").textContent = msg.data.message || "Hugging Face did not answer.";
        if (hub.repo?.loading) { hub.repo = null; renderRepo(); }
        break;
    }
  });
}

let started = false;
/** First visit to the tab loads the most downloaded GGUF repositories. */
export function onHubShown() {
  if (started) return;
  started = true;
  search();
}
window.mnemonicHub = { onHubShown };

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initHub);
else initHub();
