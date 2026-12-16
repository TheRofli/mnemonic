// mnemonic v9.0 window shell: resizable edges, maximize (double-click the header), F11 full screen, a side rail on wide
// windows and the Ctrl+K command palette. Safe DOM APIs only (no innerHTML), no dependencies.

const post = (payload) => {
  if (window.chrome?.webview) window.chrome.webview.postMessage(JSON.stringify(payload));
};
const root = document.documentElement;
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

// ---------- window: edges, maximize, full screen ----------
for (const edge of ["l", "r", "t", "b", "tl", "tr", "bl", "br"]) {
  const d = el("div", `win-edge win-edge-${edge}`);
  d.setAttribute("aria-hidden", "true");
  d.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    post({ cmd: "window_action", action: "resize", tab: edge });
  });
  document.body.appendChild(d);
}

let lastHeaderDown = 0;
document.addEventListener("mousedown", (e) => {
  const zone = e.target.closest?.("#drag-zone");
  if (!zone || e.button !== 0 || e.target.closest("button")) return;
  const now = performance.now();
  if (now - lastHeaderDown < 380) {
    // second press of a double-click: maximize / restore instead of a second drag
    e.stopImmediatePropagation();
    lastHeaderDown = 0;
    post({ cmd: "window_action", action: "toggle_max" });
    return;
  }
  lastHeaderDown = now;
}, true);

const winMax = document.getElementById("btn-max");
if (winMax) winMax.addEventListener("click", () => post({ cmd: "window_action", action: "toggle_max" }));

function applyWide() {
  const wide = window.innerWidth >= 1180 && window.innerHeight >= 640;
  if (root.classList.contains("wide") === wide) return;
  root.classList.toggle("wide", wide);
  // let the page re-measure its sliding thumbs for the new layout
  window.dispatchEvent(new Event("resize"));
}
window.addEventListener("resize", applyWide);
applyWide();

// ---------- Ctrl+K command palette ----------
const palette = {
  open: false,
  items: [],
  shown: [],
  sel: 0,
  catalog: [],
};

const dlg = el("div", "cmdk-backdrop");
dlg.hidden = true;
const box = el("div", "cmdk-box");
box.setAttribute("role", "dialog");
box.setAttribute("aria-label", "Command palette");
const input = el("input", "cmdk-input");
input.type = "text";
input.placeholder = "Type a command or a model name…";
input.setAttribute("aria-label", "Command");
const list = el("div", "cmdk-list");
list.setAttribute("role", "listbox");
const hint = el("div", "cmdk-hint", "↑↓ to move · Enter to run · Esc to close");
box.append(input, list, hint);
dlg.append(box);
document.body.appendChild(dlg);

const click = (id) => () => document.getElementById(id)?.click();
function baseCommands() {
  const cmds = [
    { group: "Go to", label: "Models & run", keys: "control models ctrl", run: click("tab-ctrl") },
    { group: "Go to", label: "Chat", keys: "chat talk", run: click("tab-chat") },
    { group: "Go to", label: "Bench", keys: "bench benchmark speed", run: click("tab-bench") },
    { group: "Go to", label: "Rig (machine passport)", keys: "rig hardware passport machine", run: click("tab-rig") },
    { group: "Go to", label: "Settings", keys: "settings config cfg preferences", run: click("tab-cfg") },
    { group: "Engine", label: "Start / stop the selected model", keys: "start stop run launch engine", run: click("hero-fab") },
    { group: "Engine", label: "Toggle OVERLOAD", keys: "overload safe mode vram", run: click("btn-mnemonic-mode") },
    { group: "Engine", label: "Run benchmark", keys: "benchmark bench measure", run: () => { click("tab-bench")(); setTimeout(click("btn-run-bench"), 60); } },
    { group: "System", label: "Analyze system", keys: "analyze system scan rig calibrate", run: () => post({ cmd: "analyze_system" }) },
    { group: "Window", label: "Maximize / restore", keys: "maximize restore window", run: () => post({ cmd: "window_action", action: "toggle_max" }) },
    { group: "Window", label: "Full screen (F11)", keys: "fullscreen full screen f11", run: () => post({ cmd: "window_action", action: "toggle_fullscreen" }) },
  ];
  for (const m of palette.catalog) {
    cmds.push({
      group: "Model",
      label: `${m.name}${m.isInstalled ? "" : " (download)"}`,
      keys: `model ${m.id} ${m.name}`.toLowerCase(),
      run: () => { click("tab-ctrl")(); post({ cmd: "select_model", modelId: m.id }); },
    });
  }
  return cmds;
}

function score(item, q) {
  if (!q) return 1;
  const hay = `${item.label} ${item.keys} ${item.group}`.toLowerCase();
  let s = 0;
  for (const w of q.split(/\s+/).filter(Boolean)) {
    const i = hay.indexOf(w);
    if (i < 0) return 0;
    s += i === 0 ? 3 : (hay[i - 1] === " " ? 2 : 1);
  }
  return s;
}

function renderPalette() {
  const q = input.value.trim().toLowerCase();
  palette.shown = palette.items
    .map((it) => ({ it, s: score(it, q) }))
    .filter((x) => x.s > 0)
    .sort((a, b) => b.s - a.s)
    .slice(0, 12)
    .map((x) => x.it);
  palette.sel = Math.min(palette.sel, Math.max(0, palette.shown.length - 1));
  const rows = palette.shown.map((it, i) => {
    const r = el("div", `cmdk-row${i === palette.sel ? " sel" : ""}`);
    r.setAttribute("role", "option");
    r.setAttribute("aria-selected", String(i === palette.sel));
    r.append(el("span", "cmdk-group", it.group), el("span", "cmdk-label", it.label));
    r.addEventListener("mousemove", () => { if (palette.sel !== i) { palette.sel = i; renderPalette(); } });
    r.addEventListener("click", () => runSelected(i));
    return r;
  });
  if (rows.length === 0) rows.push(el("div", "cmdk-empty", "Nothing found"));
  list.replaceChildren(...rows);
}

function openPalette() {
  palette.items = baseCommands();
  palette.sel = 0;
  input.value = "";
  dlg.hidden = false;
  palette.open = true;
  renderPalette();
  requestAnimationFrame(() => input.focus());
}

function closePalette() {
  dlg.hidden = true;
  palette.open = false;
}

function runSelected(i) {
  const it = palette.shown[i];
  closePalette();
  if (it) it.run();
}

input.addEventListener("input", () => { palette.sel = 0; renderPalette(); });
input.addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { palette.sel = Math.min(palette.sel + 1, palette.shown.length - 1); renderPalette(); e.preventDefault(); }
  else if (e.key === "ArrowUp") { palette.sel = Math.max(palette.sel - 1, 0); renderPalette(); e.preventDefault(); }
  else if (e.key === "Enter") { runSelected(palette.sel); e.preventDefault(); }
  else if (e.key === "Escape") { closePalette(); e.preventDefault(); }
});
dlg.addEventListener("mousedown", (e) => { if (e.target === dlg) closePalette(); });

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && (e.key === "k" || e.key === "K")) {
    e.preventDefault();
    if (palette.open) closePalette(); else openPalette();
  } else if (e.key === "F11") {
    e.preventDefault();
    post({ cmd: "window_action", action: "toggle_fullscreen" });
  } else if (e.key === "Escape" && root.dataset.win === "fullscreen" && !palette.open) {
    post({ cmd: "window_action", action: "toggle_fullscreen" });
  }
});

const kbtn = document.getElementById("btn-cmdk");
if (kbtn) kbtn.addEventListener("click", openPalette);

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    try {
      const msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data;
      if (msg.event === "window_state") {
        root.dataset.win = msg.state || "normal";
      } else if (msg.event === "state" && Array.isArray(msg.catalog)) {
        palette.catalog = msg.catalog.map((m) => ({ id: m.id, name: m.displayName || m.name || m.id, isInstalled: !!m.isInstalled }));
      }
    } catch { /* not ours */ }
  });
}
