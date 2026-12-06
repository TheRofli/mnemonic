// mnemonic v5.4.1 — WebView2 Frontend Controller (zero external deps, safe DOM rendering)

const post = (payload) => {
  if (window.chrome?.webview) {
    window.chrome.webview.postMessage(JSON.stringify(payload));
  }
};

const $ = (id) => document.getElementById(id);

const state = {
  hardware: null,
  settings: null,
  catalog: [],
  customModels: [],
  plan: null,
  engine: null,
  messages: [],
  isGenerating: false,
  lastBench: null,
  downloads: {}, // id -> DownloadProgress
  confirmDeleteId: null,
  confirmDeleteTimer: null,
  activeTab: "ctrl",
  sliderDebounce: null,
  toastTimer: null,
};

// -------------------- Window Chrome & Tabs --------------------

$("drag-zone").addEventListener("mousedown", (e) => {
  if (e.button === 0) post({ cmd: "window_action", action: "drag" });
});

$("btn-min").addEventListener("click", () => post({ cmd: "window_action", action: "minimize" }));
$("btn-close").addEventListener("click", () => post({ cmd: "window_action", action: "hide" }));

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    post({ cmd: "window_action", action: "hide" });
  }
});

function switchTab(tab) {
  if (!["ctrl", "chat", "bench"].includes(tab)) tab = "ctrl";
  state.activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tab}`);
  });
  post({ cmd: "window_action", action: tab === "chat" ? "resize_chat" : "resize_compact" });
  if (tab === "chat") {
    scrollChatToBottom();
    $("chat-input").focus();
  }
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// -------------------- Toast --------------------

function showToast(level, message) {
  const el = $("toast");
  el.textContent = message;
  el.className = `toast ${level || "ok"}`;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.add("hidden"), 4500);
}

// -------------------- Controls Wiring --------------------

$("btn-pick-dir").addEventListener("click", () => post({ cmd: "pick_models_dir" }));
$("btn-add-gguf").addEventListener("click", () => post({ cmd: "add_custom_gguf" }));

function syncSliderCss(slider) {
  slider.style.setProperty("--attr-min", slider.min || "0");
  slider.style.setProperty("--attr-max", slider.max || "100");
  slider.style.setProperty("--control-value", slider.value);
  slider.setAttribute("aria-valuetext", `${Number(slider.value).toFixed(1)} GiB RAM`);
}

$("ram-slider").addEventListener("input", (e) => {
  const slider = e.target;
  syncSliderCss(slider);
  const val = parseFloat(slider.value);
  if (state.hardware) {
    $("ram-readout").textContent = `${val.toFixed(1)} / ${state.hardware.totalRamGib.toFixed(1)} GB`;
  }
  clearTimeout(state.sliderDebounce);
  state.sliderDebounce = setTimeout(() => {
    post({
      cmd: "compute_plan",
      modelId: state.settings?.selectedModelId,
      ramTargetGib: val,
      mode: state.settings?.mode || "lossless",
      ctxSize: Number($("sel-ctx").value) || 4096,
    });
  }, 60);
});

document.querySelectorAll(".mode-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    if (state.settings) state.settings.mode = mode;
    updateModeButtons(mode);
    post({
      cmd: "compute_plan",
      modelId: state.settings?.selectedModelId,
      ramTargetGib: parseFloat($("ram-slider").value) || 0,
      mode,
      ctxSize: Number($("sel-ctx").value) || 4096,
    });
  });
});

$("btn-launch").addEventListener("click", () => {
  const running = state.engine?.state === "ready" || state.engine?.state === "loading";
  if (running) {
    post({ cmd: "stop_engine" });
  } else {
    post({
      cmd: "start_engine",
      modelId: state.settings?.selectedModelId,
      ramTargetGib: parseFloat($("ram-slider").value) || 0,
      mode: state.settings?.mode || "lossless",
      ctxSize: Number($("sel-ctx").value) || 4096,
    });
  }
});

// -------------------- Chat Wiring --------------------

$("sel-ctx").addEventListener("change", () => {
  const ctxSize = Number($("sel-ctx").value) || 4096;
  post({ cmd: "save_settings", ctxSize });
});

$("btn-sys-toggle").addEventListener("click", () => $("sys-drawer").classList.toggle("hidden"));
$("btn-chat-clear").addEventListener("click", () => post({ cmd: "chat_clear" }));
$("btn-chat-stop").addEventListener("click", () => post({ cmd: "chat_stop" }));

function sendChat() {
  const input = $("chat-input");
  const text = input.value.trim();
  if (!text) return;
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

// -------------------- Bench Wiring --------------------

$("btn-run-bench").addEventListener("click", () => {
  $("bench-log").textContent = "Launching standardized n=256 benchmark...\n";
  $("btn-run-bench").disabled = true;
  $("btn-cancel-bench").classList.remove("hidden");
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

// -------------------- Renderers --------------------

function renderAll() {
  renderHardware();
  renderModels();
  renderPlan();
  renderEngineStatus();
  renderChatMessages();
  if (state.lastBench) renderBenchResult(state.lastBench);
}

function renderHardware() {
  const hw = state.hardware;
  if (!hw) return;
  $("hw-cpu").textContent = `${hw.cpuName} (${hw.physicalCores}C/${hw.logicalCores}T)`;
  const ddrStr = hw.ddrSpeedMhz > 0 ? `${hw.ddrGeneration}-${hw.ddrSpeedMhz}` : hw.ddrGeneration;
  $("hw-ram").textContent = `${hw.availRamGib.toFixed(1)} / ${hw.totalRamGib.toFixed(1)} GiB · ${ddrStr}`;
  $("hw-disk").textContent = `${hw.modelsDriveRoot} (${hw.modelsDriveFreeGib.toFixed(1)} GiB free) · ${state.settings?.modelsDir || ""}`;
  $("c-drive-warn").classList.toggle("hidden", !hw.isSystemDriveLowSpace);
  $("est-ddr-key").textContent = `EST. (${ddrStr})`;
}

function renderModels() {
  const list = $("model-list");
  list.replaceChildren();
  const selectedId = state.settings?.selectedModelId || "minicpm5";

  for (const m of state.catalog) {
    const row = document.createElement("div");
    row.className = `model-row${m.id === selectedId ? " selected" : ""}`;
    row.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      post({ cmd: "select_model", modelId: m.id });
    });

    const top = document.createElement("div");
    top.className = "model-top";

    const name = document.createElement("div");
    name.className = "model-name";
    name.textContent = m.displayName;
    if (m.isOptimizedE5) {
      const tag = document.createElement("span");
      tag.className = "e5-tag";
      tag.textContent = "E5";
      name.appendChild(tag);
    }

    const actions = document.createElement("div");
    actions.className = "model-actions";
    const dl = state.downloads[m.id];

    if (dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5")) {
      const btnCancel = document.createElement("button");
      btnCancel.className = "btn-del";
      btnCancel.textContent = "PAUSE";
      btnCancel.addEventListener("click", () => post({ cmd: "cancel_download", id: m.id }));
      actions.appendChild(btnCancel);
    } else if (m.isInstalled) {
      const ready = document.createElement("span");
      ready.className = "badge-ready";
      ready.textContent = `READY · ${m.sizeGib.toFixed(2)} GB`;
      actions.appendChild(ready);

      const btnDel = document.createElement("button");
      btnDel.className = "btn-del";
      const armed = state.confirmDeleteId === m.id;
      btnDel.title = armed ? "Click again to confirm deletion" : "Delete model files from models folder";
      btnDel.textContent = armed ? "SURE?" : "DEL";
      btnDel.addEventListener("click", () => {
        if (state.confirmDeleteId === m.id) {
          clearTimeout(state.confirmDeleteTimer);
          state.confirmDeleteId = null;
          post({ cmd: "delete_model", id: m.id });
        } else {
          state.confirmDeleteId = m.id;
          clearTimeout(state.confirmDeleteTimer);
          state.confirmDeleteTimer = setTimeout(() => {
            state.confirmDeleteId = null;
            renderModels();
          }, 3000);
          renderModels();
        }
      });
      actions.appendChild(btnDel);
    } else {
      const btnDl = document.createElement("button");
      btnDl.className = "btn-dl";
      const hasPart = m.partialBytes > 0;
      btnDl.textContent = hasPart
        ? `RESUME (${(m.partialBytes / 1073741824).toFixed(1)}/${m.downloadGib.toFixed(1)}G)`
        : `DOWNLOAD ${m.downloadGib.toFixed(1)} GB`;
      btnDl.addEventListener("click", () => {
        post({ cmd: "download_model", id: m.id, optimizeE5: $("chk-e5").checked });
      });
      actions.appendChild(btnDl);
    }

    top.append(name, actions);
    row.appendChild(top);

    const sub = document.createElement("div");
    sub.className = "model-sub";
    sub.textContent = m.subtitle;
    row.appendChild(sub);

    if (dl && (dl.stage === "downloading" || dl.stage === "optimizing_e5")) {
      const pct = dl.bytesTotal > 0 ? Math.min(100, (100 * dl.bytesDone) / dl.bytesTotal) : 0;
      const pWrap = document.createElement("div");
      pWrap.className = "dl-progress-wrap";

      const track = document.createElement("div");
      track.className = "dl-bar-track";
      const fill = document.createElement("div");
      fill.className = "dl-bar-fill";
      fill.style.width = `${dl.stage === "optimizing_e5" ? 100 : pct.toFixed(1)}%`;
      track.appendChild(fill);

      const meta = document.createElement("div");
      meta.className = "dl-meta";
      const left = document.createElement("span");
      left.textContent = dl.stage === "optimizing_e5"
        ? dl.message
        : `File ${dl.fileIndex}/${dl.fileCount} · ${pct.toFixed(1)}%`;
      const right = document.createElement("span");
      right.textContent = dl.stage === "optimizing_e5"
        ? "E5 QUANT"
        : `${dl.megabytesPerSec.toFixed(1)} MB/s`;
      meta.append(left, right);

      pWrap.append(track, meta);
      row.appendChild(pWrap);
    }

    list.appendChild(row);
  }

  for (const cm of state.customModels || []) {
    const row = document.createElement("div");
    row.className = `model-row${cm.id === selectedId ? " selected" : ""}`;
    row.addEventListener("click", () => post({ cmd: "select_model", modelId: cm.id }));
    const top = document.createElement("div");
    top.className = "model-top";
    const name = document.createElement("div");
    name.className = "model-name";
    name.textContent = cm.displayName;
    const tag = document.createElement("span");
    tag.className = "badge-ready";
    tag.textContent = "LOCAL GGUF";
    top.append(name, tag);
    row.appendChild(top);
    list.appendChild(row);
  }
}

function updateModeButtons(mode) {
  $("mode-lossless").classList.toggle("active", mode !== "balanced");
  $("mode-balanced").classList.toggle("active", mode === "balanced");
}

function renderPlan() {
  const p = state.plan;
  const hw = state.hardware;
  const slider = $("ram-slider");
  if (!p || !hw) {
    $("ram-readout").textContent = "Model not downloaded";
    $("est-tps").textContent = "--";
    $("est-ddr5").textContent = "--";
    return;
  }

  slider.min = p.ramMinGib.toFixed(2);
  slider.max = p.ramMaxGib.toFixed(2);
  slider.value = p.ramTargetGib.toFixed(2);
  syncSliderCss(slider);

  $("ram-readout").textContent = `${p.ramTargetGib.toFixed(2)} / ${hw.totalRamGib.toFixed(1)} GB`;
  $("ram-min-lbl").textContent = `${p.ramMinGib.toFixed(1)}G min`;
  $("ram-plateau-lbl").textContent = `${p.ramMaxGib.toFixed(1)}G Full-RAM`;
  $("cpu-lock-pill").textContent = `ZERO-LAG 50% (-t ${p.threads})`;

  const total = Math.max(hw.totalRamGib, p.ramTargetGib);
  const denseG = Math.min(p.fixedBytesGib, p.ramTargetGib);
  const cacheG = Math.max(0, p.ramTargetGib - denseG);
  const freeG = Math.max(0, total - p.ramTargetGib);

  $("seg-dense").style.width = `${((denseG / total) * 100).toFixed(1)}%`;
  $("seg-cache").style.width = `${((cacheG / total) * 100).toFixed(1)}%`;
  $("seg-free").style.width = `${((freeG / total) * 100).toFixed(1)}%`;

  $("leg-dense").textContent = `${denseG.toFixed(1)}G`;
  $("leg-cache").textContent = p.poolMb <= 0 ? `${cacheG.toFixed(1)}G (100%)` : `${cacheG.toFixed(1)}G (${p.cachePct.toFixed(0)}%)`;
  $("leg-free").textContent = `${freeG.toFixed(1)}G`;

  updateModeButtons(p.mode);
  $("est-tps").textContent = `~${p.estimatedTokPerSec.toFixed(1)} tok/s`;
  $("est-ddr5").textContent = `~${p.estimatedDdr5TokPerSec.toFixed(1)} tok/s`;
  $("sel-ctx").value = String(state.settings?.contextSize || 4096);
}

function renderEngineStatus() {
  const e = state.engine;
  if (!e) return;
  const st = e.state || "stopped";
  const isRunning = st === "ready" || st === "loading";

  const btn = $("btn-launch");
  btn.classList.toggle("running", isRunning);
  btn.disabled = !isRunning && !state.plan;
  $("launch-icon").textContent = isRunning ? "\u25A0" : "\u25B6";
  $("launch-label").textContent = st === "loading" ? "LOADING... (STOP)" : (st === "ready" ? "STOP ENGINE" : "LAUNCH ENGINE");

  $("status-dot").className = `status-dot ${st}`;
  $("chat-dot").className = `status-dot ${st}`;
  $("status-text").textContent = st.toUpperCase();
  $("api-badge").textContent = `:${e.port || state.settings?.apiPort || 11435}`;
  $("chat-model-name").textContent = st === "ready"
    ? `${e.modelName} · WS ${e.peakWsGib.toFixed(2)} GiB`
    : (st === "loading" ? `Loading ${e.modelName}...` : "Engine stopped — launch on CTRL");

  const live = $("live-strip");
  live.classList.toggle("hidden", !isRunning);
  if (isRunning) {
    $("live-ws").textContent = `WS: ${e.currentWsGib.toFixed(2)}G (peak ${e.peakWsGib.toFixed(2)}G)`;
    $("live-hit").textContent = e.liveHitPfPct > 0 ? `hit+pf: ${e.liveHitPfPct.toFixed(1)}%` : "hit+pf: warm...";
    $("live-wait").textContent = e.liveWaitMs > 0 ? `wait: ${e.liveWaitMs.toFixed(1)} ms` : "wait: --";
  }
}

// -------------------- Safe Markdown/Code DOM Builder (Zero innerHTML!) --------------------

function buildSafeRichContent(container, text) {
  container.replaceChildren();
  const src = text || "";
  const fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
  let last = 0;
  let match;
  while ((match = fenceRe.exec(src)) !== null) {
    if (match.index > last) {
      appendInlineText(container, src.slice(last, match.index));
    }
    const lang = match[1] || "code";
    const codeText = match[2];

    const block = document.createElement("div");
    block.className = "code-block";
    const head = document.createElement("div");
    head.className = "code-head";
    const lbl = document.createElement("span");
    lbl.textContent = lang.toUpperCase();
    const copyBtn = document.createElement("button");
    copyBtn.className = "btn-micro";
    copyBtn.textContent = "COPY";
    copyBtn.addEventListener("click", () => post({ cmd: "copy_text", text: codeText }));
    head.append(lbl, copyBtn);

    const pre = document.createElement("pre");
    pre.className = "code-pre";
    pre.textContent = codeText;
    block.append(head, pre);
    container.appendChild(block);

    last = match.index + match[0].length;
  }
  if (last < src.length) {
    appendInlineText(container, src.slice(last));
  }
}

function appendInlineText(container, chunk) {
  const parts = chunk.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g);
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      const code = document.createElement("code");
      code.className = "inline-code";
      code.textContent = part.slice(1, -1);
      container.appendChild(code);
    } else if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      container.appendChild(strong);
    } else {
      container.appendChild(document.createTextNode(part));
    }
  }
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
  t.textContent = "MNEMONIC LOCAL TERMINAL";
  const p = document.createElement("p");
  p.textContent = "Launch a model on CTRL, then chat directly here. Replies keep streaming even if you hide the panel to tray.";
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
  roleLbl.textContent = m.role === "user" ? "YOU" : "MNEMONIC";
  const speedLbl = document.createElement("span");
  speedLbl.className = "msg-tps";
  speedLbl.textContent = m.tokPerSec > 0 ? `${m.tokPerSec.toFixed(1)} tok/s` : (m.isStreaming ? "streaming..." : "");
  meta.append(roleLbl, speedLbl);
  el.appendChild(meta);

  if (m.reasoning) {
    const det = document.createElement("details");
    det.className = "msg-reasoning";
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

function applyChatDelta(d) {
  let msg = state.messages.find((m) => m.id === d.messageId);
  if (!msg) {
    post({ cmd: "get_state" });
    return;
  }
  if (d.deltaText) msg.content += d.deltaText;
  if (d.reasoningDelta) msg.reasoning += d.reasoningDelta;
  if (d.tokPerSec > 0) msg.tokPerSec = d.tokPerSec;
  if (d.error) msg.error = d.error;
  msg.isStreaming = !d.done;
  state.isGenerating = !d.done;

  const existing = document.querySelector(`.msg[data-id="${d.messageId}"]`);
  if (existing) {
    existing.replaceWith(createMessageNode(msg));
  } else {
    renderChatMessages();
  }

  $("btn-chat-stop").classList.toggle("hidden", !state.isGenerating);
  const ws = state.engine?.peakWsGib ? ` · WS ${state.engine.peakWsGib.toFixed(2)} GiB` : "";
  $("chat-metrics").textContent = d.done
    ? `Done · ${msg.tokPerSec.toFixed(1)} tok/s${ws}`
    : `Streaming · ${msg.tokPerSec.toFixed(1)} tok/s${ws}`;
  scrollChatToBottom();
}

function scrollChatToBottom() {
  const box = $("chat-messages");
  box.scrollTop = box.scrollHeight;
}

function renderBenchResult(r) {
  $("bench-results-card").classList.remove("hidden");
  $("btn-run-bench").disabled = false;
  $("btn-cancel-bench").classList.add("hidden");
  $("b-gen").textContent = `${r.genTps.toFixed(2)} tok/s`;
  $("b-prompt").textContent = `${r.promptTps.toFixed(1)} tok/s`;
  $("b-ws").textContent = `${r.peakWsGib.toFixed(2)} GiB`;
  $("b-ui").textContent = `${r.ui.maxMs.toFixed(1)} ms (${r.ui.over16Ms} drops)`;
  $("b-moe-raw").textContent = (r.moeLines || []).join("\n") + `\n\n${r.markdownRow}`;
}

// -------------------- Bridge Listener --------------------

if (window.chrome?.webview) {
  window.chrome.webview.addEventListener("message", (ev) => {
    try {
      const msg = typeof ev.data === "string" ? JSON.parse(ev.data) : ev.data;
      switch (msg.event) {
        case "state":
          state.hardware = msg.hardware;
          state.settings = msg.settings;
          state.catalog = msg.catalog || [];
          state.customModels = msg.customModels || [];
          state.plan = msg.plan;
          state.engine = msg.engine;
          state.messages = msg.messages || [];
          state.isGenerating = !!msg.isGenerating;
          state.downloads = msg.activeDownloads || {};
          state.lastBench = msg.lastBench || null;
          if (msg.version) $("app-ver").textContent = msg.version;
          $("btn-run-bench").disabled = !!msg.isBenchmarking;
          $("btn-cancel-bench").classList.toggle("hidden", !msg.isBenchmarking);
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
        case "plan":
          state.plan = msg.plan;
          renderPlan();
          renderEngineStatus();
          break;
        case "download_progress":
          state.downloads[msg.data.modelId] = msg.data;
          if (msg.data.stage === "done" || msg.data.stage === "cancelled" || msg.data.stage === "error") {
            delete state.downloads[msg.data.modelId];
          }
          renderModels();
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
          $("bench-log").textContent += `${msg.line}\n`;
          $("bench-log").scrollTop = $("bench-log").scrollHeight;
          break;
        case "bench_result":
          state.lastBench = msg.data;
          renderBenchResult(msg.data);
          break;
        case "toast":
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
