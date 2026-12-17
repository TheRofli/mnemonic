// mnemonic v9.0 Settings: search, Simple / Advanced, and "Analyze again". Works on the existing cards: no settings move.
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

const panel = document.getElementById("panel-cfg");
const ADVANCED = ["cfg-gpu-card", "cfg-kv-card"];
const KEY = "mnemonic.cfg.advanced";

function readAdvanced() {
  try { return window.localStorage.getItem(KEY) === "1"; } catch { return false; }
}
function writeAdvanced(v) {
  try { window.localStorage.setItem(KEY, v ? "1" : "0"); } catch { /* storage off */ }
}

if (panel) {
  let advanced = readAdvanced();
  const bar = el("div", "cfg-toolbar");
  const search = el("input", "mdl-search cfg-search");
  search.type = "search";
  search.placeholder = "Search settings";
  search.setAttribute("aria-label", "Search settings");
  const seg = el("div", "mdl-filter");
  seg.setAttribute("role", "radiogroup");
  seg.setAttribute("aria-label", "Settings detail");
  const bSimple = el("button", "mdl-chip", "Simple");
  const bAdv = el("button", "mdl-chip", "Advanced");
  bSimple.type = bAdv.type = "button";
  seg.append(bSimple, bAdv);
  const analyze = el("button", "m3-btn m3-tonal-pill primary-tint btn-sm", "Analyze system again");
  analyze.type = "button";
  analyze.addEventListener("click", () => {
    post({ cmd: "analyze_system" });
    document.getElementById("tab-rig")?.click();
  });
  bar.append(search, seg, analyze);
  panel.prepend(bar);

  const cards = () => Array.from(panel.querySelectorAll(".cfg-compact"));
  const rowsOf = (card) => Array.from(card.querySelectorAll(".m3-switch-item, .cfg-row, .card-head"));

  function apply() {
    bSimple.classList.toggle("active", !advanced);
    bAdv.classList.toggle("active", advanced);
    const q = search.value.trim().toLowerCase();
    // v9.1: a big window has the room: every setting is shown there, and Simple / Advanced only matters on small ones
    const wide = document.documentElement.classList.contains("wide");
    seg.classList.toggle("hidden", wide);
    for (const card of cards()) {
      const adv = ADVANCED.includes(card.id);
      let show = advanced || wide || !adv || q.length > 0;
      if (show && q) {
        const text = (card.textContent || "").toLowerCase() + " " + (card.title || "").toLowerCase();
        show = text.includes(q);
        // inside a matching card, keep the rows that match (and the whole card when its title matches)
        const title = (card.querySelector(".m3-card-title")?.textContent || "").toLowerCase();
        for (const r of rowsOf(card)) {
          const rt = `${r.textContent || ""} ${r.title || ""}`.toLowerCase();
          r.classList.toggle("cfg-dim", !title.includes(q) && !rt.includes(q));
        }
      } else {
        for (const r of rowsOf(card)) r.classList.remove("cfg-dim");
      }
      card.classList.toggle("cfg-hidden", !show);
    }
  }

  bSimple.addEventListener("click", () => { advanced = false; writeAdvanced(false); apply(); });
  bAdv.addEventListener("click", () => { advanced = true; writeAdvanced(true); apply(); });
  search.addEventListener("input", apply);
  new MutationObserver(apply).observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && panel.classList.contains("active") && document.activeElement?.tagName !== "INPUT" && document.activeElement?.tagName !== "TEXTAREA") {
      e.preventDefault();
      search.focus();
    }
  });
  apply();
}
