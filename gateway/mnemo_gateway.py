"""
mnemo-gateway v0 — thin, dependency-free proxy in front of llama-server (mnemonic engine).

Why: on CPU, prefill (50–80 tok/s) dominates agent latency. Harnesses (Claude Code, Codex, ZCode, DeepSeek Harness)
resend a large, mostly-stable prefix (system prompt + tool schemas) every turn and on every restart. The gateway:
  1. Prefix snapshots on NVMe: key = sha256(model | normalized system | tools). After the first full prefill of a key
     the slot KV is saved (llama-server /slots?action=save). On a cold server or a slot holding another key, the
     snapshot is restored before forwarding, so llama-server's LCP reuse skips the shared prefix. KV is exact
     (bit-identical outputs, verified in experiments/step26.../prefix_snapshot.jsonl).
  2. Slot routing: requests are pinned to a slot by key (id_slot) so a harness's side-requests (title generation,
     haiku/subagent calls) do not evict the main conversation's KV.
  3. LCP logger: per client, logs prompt reuse from llama-server timings and the first divergent position of the
     canonical request JSON (+-80 chars) — shows exactly where a harness breaks the prefix.
  4. Normalizer (opt-in rules): strips known per-request dynamic lines (e.g. Claude Code billing header).
Endpoints are passed through unchanged (/v1/chat/completions, /v1/responses, /v1/messages, /completion, ...),
including SSE streaming.
"""
import argparse, hashlib, http.client, http.server, json, os, re, socketserver, threading, time
from pathlib import Path

GEN_PATHS = {"/v1/chat/completions", "/chat/completions", "/v1/responses", "/v1/messages", "/completion", "/v1/completions"}
NORMALIZE_RULES = [
    # Claude Code attribution / billing header injected into the system prompt, changes every request
    (re.compile(r"^x-anthropic-billing-header:[^\n]*\n?", re.M), ""),
]

class State:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.slot_key = {}          # slot id -> key currently resident
        self.slot_used = {}         # slot id -> last use time
        self.slot_lock = {i: threading.Lock() for i in range(a.slots)}
        self.saved = {}             # key -> {"file":..., "bytes":..., "t":...}
        self.last_canon = {}        # client -> canonical json string
        self.snap_dir = Path(a.snap_dir); self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.log = open(a.log, "a", encoding="utf-8")
        idx = self.snap_dir / "index.json"
        if idx.exists():
            try: self.saved = json.loads(idx.read_text())
            except Exception: self.saved = {}
    def write_index(self):
        (self.snap_dir / "index.json").write_text(json.dumps(self.saved, indent=1))
    def jlog(self, obj):
        obj["ts"] = round(time.time(), 3)
        with self.lock:
            self.log.write(json.dumps(obj, ensure_ascii=False) + "\n"); self.log.flush()

def _text_of(x):
    if isinstance(x, str): return x
    if isinstance(x, list): return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in x)
    return ""

def normalize(body):
    n = 0
    def fix(s):
        nonlocal n
        for rx, rep in NORMALIZE_RULES:
            s, k = rx.subn(rep, s); n += k
        return s
    if isinstance(body.get("system"), str): body["system"] = fix(body["system"])
    elif isinstance(body.get("system"), list):
        for b in body["system"]:
            if isinstance(b, dict) and isinstance(b.get("text"), str): b["text"] = fix(b["text"])
    for key in ("messages", "input"):
        msgs = body.get(key)
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                    if isinstance(m.get("content"), str): m["content"] = fix(m["content"])
    if isinstance(body.get("instructions"), str): body["instructions"] = fix(body["instructions"])
    return n

HOIST_PREFIXES = ("SessionStart hook additional context",)

def hoist_constant_context(body):
    """Claude Code puts SessionStart-hook output (constant, often 5K+ tokens) in a role=system message AFTER the user's
    first prompt, so every new session re-prefills it. Move such messages into the top-level system blocks, i.e. into the
    cacheable prefix. Returns the number of hoisted messages."""
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return 0
    keep, hoisted = [], []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "system":
            txt = _text_of(m.get("content"))
            if txt.startswith(HOIST_PREFIXES):
                hoisted.append(txt); continue
        keep.append(m)
    if not hoisted:
        return 0
    sysb = body.get("system")
    blocks = [{"type": "text", "text": sysb}] if isinstance(sysb, str) else list(sysb or [])
    blocks += [{"type": "text", "text": t} for t in hoisted]
    body["system"] = blocks
    body["messages"] = keep
    return len(hoisted)

def prefix_key(body, path):
    sys_parts = [_text_of(body.get("system")), body.get("instructions") or ""]
    for key in ("messages", "input"):
        msgs = body.get(key)
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict) and m.get("role") in ("system", "developer"):
                    sys_parts.append(_text_of(m.get("content")))
                else:
                    break
    tools = json.dumps(body.get("tools") or [], sort_keys=True, ensure_ascii=False)
    raw = "\x1f".join([path, str(body.get("model", "")), *sys_parts, tools])
    return hashlib.sha256(raw.encode()).hexdigest()[:24], len(raw)

def first_divergence(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]: i += 1
    return i

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def _upstream(self, method, path, body_bytes, headers):
        c = http.client.HTTPConnection(S.a.upstream_host, S.a.upstream_port, timeout=S.a.timeout)
        h = {k: v for k, v in headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        if body_bytes is not None: h["Content-Length"] = str(len(body_bytes))
        c.request(method, path, body=body_bytes, headers=h)
        return c, c.getresponse()

    def _relay(self, resp, capture=False):
        self.send_response(resp.status)
        te_chunked = resp.getheader("Transfer-Encoding", "").lower() == "chunked" or resp.getheader("Content-Length") is None
        for k, v in resp.getheaders():
            if k.lower() in ("transfer-encoding", "connection", "content-length"): continue
            self.send_header(k, v)
        head, tail = bytearray(), bytearray()
        if te_chunked:
            self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not chunk: break
                if capture:
                    if len(head) < 65536: head += chunk[: 65536 - len(head)]
                    tail += chunk
                    if len(tail) > 262144: del tail[: len(tail) - 262144]
                self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n"); self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
            return bytes(head) + b"\n" + bytes(tail)
        data = resp.read()
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        return data

    def do_GET(self):
        if self.path == "/mnemo/stats":
            out = json.dumps({"slots": S.slot_key, "snapshots": S.saved}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out); return
        c, r = self._upstream("GET", self.path, None, dict(self.headers)); self._relay(r); c.close()

    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(ln) if ln else b""
        path = self.path.split("?")[0]
        if path not in GEN_PATHS:
            c, r = self._upstream("POST", self.path, raw, dict(self.headers)); self._relay(r); c.close(); return
        try: body = json.loads(raw or b"{}")
        except Exception:
            c, r = self._upstream("POST", self.path, raw, dict(self.headers)); self._relay(r); c.close(); return
        t0 = time.perf_counter()
        n_norm = normalize(body) if S.a.normalize else 0
        if S.a.hoist and path == "/v1/messages":
            n_norm += 100 * hoist_constant_context(body)   # hundreds digit = hoisted hook messages
        key, key_len = prefix_key(body, path)
        client = self.headers.get("User-Agent", "?")[:60] + "|" + str(body.get("model", ""))
        canon = json.dumps({k: body.get(k) for k in ("system", "instructions", "tools", "messages", "input", "prompt")}, sort_keys=True, ensure_ascii=False)
        prev = S.last_canon.get(client); S.last_canon[client] = canon
        if S.a.dump_dir:   # debugging cache breakers: keep the normalized request (may contain private prompts; local only)
            try:
                os.makedirs(S.a.dump_dir, exist_ok=True)
                with open(os.path.join(S.a.dump_dir, f"{time.time():.3f}_{key}.json"), "w", encoding="utf-8") as f: f.write(canon)
            except Exception: pass
        div = None
        if prev is not None:
            i = first_divergence(prev, canon)
            div = {"pos": i, "of": len(canon), "prev_ctx": prev[max(0, i - 80): i + 80], "new_ctx": canon[max(0, i - 80): i + 80]}
        # the upstream may have restarted since we last saw it: a slot with no prompt holds nothing, whatever we remember
        occupied = _upstream_slot_tokens()
        if occupied is not None:
            with S.lock:
                for sid in list(S.slot_key):
                    if occupied.get(sid, 0) == 0:
                        S.slot_key.pop(sid, None)
        # slot choice: resident key > idle LRU
        with S.lock:
            slot = next((s for s, k in S.slot_key.items() if k == key), None)
            if slot is None:
                slot = min(range(S.a.slots), key=lambda s: S.slot_used.get(s, 0))
        restored = None
        with S.slot_lock[slot]:
            if S.slot_key.get(slot) != key and key in S.saved and S.a.snapshots:
                tr = time.perf_counter()
                try:
                    cr, rr = self._upstream("POST", f"/slots/{slot}?action=restore", json.dumps({"filename": S.saved[key]["file"]}).encode(), {"Content-Type": "application/json"})
                    rr.read(); cr.close()
                    restored = {"ok": rr.status == 200, "ms": round((time.perf_counter() - tr) * 1000, 1)}
                    if rr.status == 200: S.slot_key[slot] = key
                except Exception as e:
                    restored = {"ok": False, "err": str(e)}
            body["id_slot"] = slot
            if path in ("/completion", "/v1/completions") or S.a.force_cache_prompt:
                body.setdefault("cache_prompt", True)
            out = json.dumps(body).encode()
            c, r = self._upstream("POST", self.path, out, dict(self.headers))
            cap = self._relay(r, capture=True); c.close()
            S.slot_key[slot] = key; S.slot_used[slot] = time.time()
            timings = _find_timings(cap)
            pstats = _prompt_stats(cap, timings, path)
            saved = None
            if S.a.snapshots and r.status == 200 and (pstats.get("processed") or 0) >= S.a.min_save_tokens:  # (re)snapshot after any big new prefill
                fname = f"{key}.bin"; ts = time.perf_counter()
                try:
                    cs, rs = self._upstream("POST", f"/slots/{slot}?action=save", json.dumps({"filename": fname}).encode(), {"Content-Type": "application/json"})
                    resp_s = json.loads(rs.read() or b"{}"); cs.close()
                    S.saved[key] = {"file": fname, "bytes": resp_s.get("n_written"), "tokens": resp_s.get("n_saved"), "t": time.time()}
                    S.write_index(); saved = {"ms": round((time.perf_counter() - ts) * 1000, 1), **S.saved[key]}
                    _evict(S)
                except Exception as e:
                    saved = {"err": str(e)}
        S.jlog({"client": client, "path": path, "slot": slot, "key": key, "normalized": n_norm, "restored": restored,
                "saved": saved, "timings": timings, "prompt": pstats, "div": div, "wall_ms": round((time.perf_counter() - t0) * 1000, 1)})

def _upstream_slot_tokens():
    """slot id -> number of prompt tokens resident in llama-server (0 for a fresh/empty slot); None if unavailable."""
    try:
        c = http.client.HTTPConnection(S.a.upstream_host, S.a.upstream_port, timeout=5)
        c.request("GET", "/slots"); r = c.getresponse(); data = json.loads(r.read() or b"[]"); c.close()
        return {int(x.get("id", i)): int(x.get("n_prompt_tokens", 0) or 0) for i, x in enumerate(data)}
    except Exception:
        return None

def _find_timings(cap):
    """Extract llama-server timings from a JSON body or the last SSE event that carries them."""
    try:
        txt = cap.decode("utf-8", "ignore")
    except Exception:
        return None
    for m in reversed(list(re.finditer(r'"timings"\s*:\s*(\{[^{}]*\})', txt))):
        try: return json.loads(m.group(1))
        except Exception: continue
    return None

def _prompt_stats(cap, timings, path):
    """Prompt tokens actually computed vs. reused, from llama-server timings or the API's usage block."""
    if timings and timings.get("prompt_n") is not None:
        return {"processed": timings.get("prompt_n"), "cached": timings.get("cache_n"), "src": "timings"}
    txt = cap.decode("utf-8", "ignore")
    def last(rx):
        m = re.findall(rx, txt); return int(m[-1]) if m else None
    if path == "/v1/messages":   # anthropic: input_tokens excludes cache reads
        inp, cr = last(r'"input_tokens"\s*:\s*(\d+)'), last(r'"cache_read_input_tokens"\s*:\s*(\d+)')
        return {"processed": inp, "cached": cr, "src": "anthropic_usage"}
    tot, ct = last(r'"(?:input_tokens|prompt_tokens)"\s*:\s*(\d+)'), last(r'"cached_tokens"\s*:\s*(\d+)')
    return {"processed": (tot - (ct or 0)) if tot is not None else None, "cached": ct, "src": "openai_usage"}

def _evict(S):
    tot = sum((v.get("bytes") or 0) for v in S.saved.values())
    while tot > S.a.snap_budget_gb * (1 << 30) and len(S.saved) > 1:
        k = min(S.saved, key=lambda k: S.saved[k]["t"])
        try: (S.snap_dir / S.saved[k]["file"]).unlink()
        except Exception: pass
        tot -= S.saved[k].get("bytes") or 0; del S.saved[k]
    S.write_index()

class TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=11435)
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream-port", type=int, default=11490)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--snap-dir", default=r"D:\mnemonic-models\_prefix_snapshots")
    p.add_argument("--snap-budget-gb", type=float, default=20.0)
    p.add_argument("--min-save-tokens", type=int, default=2048)
    p.add_argument("--no-snapshots", dest="snapshots", action="store_false")
    p.add_argument("--no-normalize", dest="normalize", action="store_false")
    # step26: OFF by default. Measured with real Claude Code: the SessionStart-hook message is NOT constant (it embeds the
    # per-session MCP connection status at ~char 5,200), so hoisting it moves the first difference from the END of the
    # prompt (LCP 10.7K tokens, restored) into the system prompt (LCP ~2.7K, f_keep < 0.25, nothing restored).
    p.add_argument("--hoist", action="store_true", help="hoist SessionStart-hook context into the system prefix")
    p.add_argument("--force-cache-prompt", action="store_true")
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--log", default="mnemo_gateway.jsonl")
    p.add_argument("--dump-dir", default="", help="write each normalized request here (debugging prefix breaks; private data)")
    a = p.parse_args()
    global S; S = State(a)
    print(f"mnemo-gateway :{a.port} -> {a.upstream_host}:{a.upstream_port} slots={a.slots} snapshots={a.snapshots}", flush=True)
    TS(("127.0.0.1", a.port), Handler).serve_forever()

if __name__ == "__main__":
    main()
