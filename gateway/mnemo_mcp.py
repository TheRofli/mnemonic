"""
mnemo-mcp v0 — one MCP server (stdio, JSON-RPC 2.0, zero dependencies) that lets ANY harness (Claude Code, Codex CLI,
ZCode, DeepSeek Harness, OpenCode...) delegate work to the local mnemonic model behind mnemo-gateway.

Design (step26, see JOURNAL.md):
  * The frontier model stays the orchestrator and decides what to delegate (no trained router: our own pilot showed
    pre-start self-assessment AUROC 0.52-0.56; Delegent (arXiv 2611.33098) got 3x frontier-cost reduction with
    instructions only). The tool descriptions are the routing policy.
  * Pass PATHS, not file contents: the local model reads files itself, so the frontier pays no input tokens for them.
  * Answers are short (<=150 words by default) with path:line references the frontier can spot-check.
  * Local CPU is slow -> long jobs are async (mnemo_submit / mnemo_result); everything is logged to delegations.jsonl,
    the dataset for a future micro-router if the logs ever show a learnable pattern.
"""
import json, os, sys, threading, time, uuid, urllib.request
from pathlib import Path

GATEWAY = os.environ.get("MNEMO_URL", "http://127.0.0.1:11435")
MODEL = os.environ.get("MNEMO_MODEL", "local")
LOG = Path(os.environ.get("MNEMO_DELEGATION_LOG", Path.home() / ".mnemonic" / "delegations.jsonl"))
MAX_FILE_CHARS = int(os.environ.get("MNEMO_MAX_FILE_CHARS", "60000"))
ROOTS = [Path(p).resolve() for p in os.environ.get("MNEMO_ROOTS", os.getcwd()).split(os.pathsep) if p]
JOBS = {}

TOOLS = [
    {"name": "mnemo_ask",
     "description": ("Delegate a READ-HEAVY subtask to the free, private local model (mnemonic, CPU). It reads the given files "
                     "itself (pass paths, not contents) and answers in <= max_words with path:line references. Good for: finding "
                     "where something is implemented, extracting facts/config values, summarizing long files or logs, listing "
                     "call sites, first-pass review. Not for: architecture decisions, subtle debugging, final code. Speed: reads "
                     "~60-140 tokens/s (much faster when the same files were read before), writes ~10-20 tokens/s. For more than "
                     "~20k tokens of input use mnemo_submit and keep working."),
     "inputSchema": {"type": "object", "required": ["task"], "properties": {
         "task": {"type": "string", "description": "What to find/answer, self-contained."},
         "paths": {"type": "array", "items": {"type": "string"}, "description": "Files to read (absolute or workspace-relative)."},
         "max_words": {"type": "integer", "default": 150},
         "json_schema": {"type": "object", "description": "Optional JSON schema; the answer is grammar-constrained to it."}}}},
    {"name": "mnemo_submit",
     "description": "Same as mnemo_ask but returns a job_id immediately; the local model works in the background. Poll with mnemo_result.",
     "inputSchema": {"type": "object", "required": ["task"], "properties": {
         "task": {"type": "string"}, "paths": {"type": "array", "items": {"type": "string"}},
         "max_words": {"type": "integer", "default": 150}, "json_schema": {"type": "object"}}}},
    {"name": "mnemo_result",
     "description": "Get the status/result of a mnemo_submit job. wait_s blocks up to that many seconds.",
     "inputSchema": {"type": "object", "required": ["job_id"], "properties": {
         "job_id": {"type": "string"}, "wait_s": {"type": "number", "default": 0}}}},
    {"name": "mnemo_info",
     "description": "Local model status: queue, recent speeds, which prompt prefixes are warm (cheap to reuse).",
     "inputSchema": {"type": "object", "properties": {}}},
]

def _log(obj):
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f: f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception: pass

def _resolve(p):
    q = Path(p)
    if not q.is_absolute():
        for r in ROOTS:
            if (r / q).exists(): q = r / q; break
    q = q.resolve()
    if not any(str(q).lower().startswith(str(r).lower()) for r in ROOTS):
        raise PermissionError(f"{p}: outside MNEMO_ROOTS")
    return q

def _read_numbered(paths):
    # Deterministic layout = cache hits: fixed system prompt, then files sorted by resolved path, then the task.
    # Repeated delegations over the same files reuse their KV from the engine's prompt cache (RAM / --cache-disk).
    parts, budget = [], MAX_FILE_CHARS
    paths = sorted({str(_resolve(p)) for p in (paths or [])}, key=str.lower)
    for p in paths:
        q = _resolve(p)
        txt = q.read_text(encoding="utf-8", errors="replace")
        lines = txt.splitlines()
        body = "\n".join(f"{i+1:5d}| {l}" for i, l in enumerate(lines))
        if len(body) > budget:
            body = body[:budget] + f"\n... [truncated at {budget} chars of {len(txt)}]"
        budget = max(0, budget - len(body))
        parts.append(f"=== FILE {q} ===\n{body}")
    return "\n\n".join(parts)

def _run(args):
    t0 = time.time()
    files = _read_numbered(args.get("paths"))
    mw = int(args.get("max_words", 150))
    system = ("You are a precise code-reading assistant working for a senior engineer. Answer ONLY from the provided files. "
              f"Be terse: at most {mw} words. Cite evidence as path:line. If the files do not contain the answer, say so.")
    user = (files + "\n\n" if files else "") + "TASK: " + args["task"]
    body = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0, "max_tokens": max(64, int(mw * 2.2)), "cache_prompt": True,
            # worker answers must be short and direct: thinking would spend the whole token budget before any content
            "chat_template_kwargs": {"enable_thinking": False}}
    if args.get("json_schema"):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": args["json_schema"]}}
    req = urllib.request.Request(GATEWAY + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "mnemo-mcp/0"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.loads(r.read().decode())
    msg = out["choices"][0]["message"]
    text = msg.get("content") or ""
    if not text.strip() and msg.get("reasoning_content"):
        text = "[no final answer; model reasoning, truncated]\n" + msg["reasoning_content"][-1500:]
    rec = {"t": t0, "wall_s": round(time.time() - t0, 2), "task": args["task"][:300], "paths": args.get("paths"),
           "usage": out.get("usage"), "timings": out.get("timings"), "answer_chars": len(text)}
    _log(rec)
    return text, rec

def call_tool(name, args):
    if name == "mnemo_ask":
        text, rec = _run(args)
        return text + f"\n\n[mnemonic: {rec['wall_s']} s local, $0]"
    if name == "mnemo_submit":
        jid = uuid.uuid4().hex[:10]; JOBS[jid] = {"status": "running", "t": time.time()}
        def work():
            try:
                text, rec = _run(args); JOBS[jid].update(status="done", result=text, wall_s=rec["wall_s"])
            except Exception as e:
                JOBS[jid].update(status="error", result=str(e))
        threading.Thread(target=work, daemon=True).start()
        return json.dumps({"job_id": jid, "status": "running"})
    if name == "mnemo_result":
        j = JOBS.get(args["job_id"])
        if not j: return json.dumps({"status": "unknown"})
        deadline = time.time() + float(args.get("wait_s", 0))
        while j["status"] == "running" and time.time() < deadline: time.sleep(0.5)
        return json.dumps({k: v for k, v in j.items() if k != "t"}, ensure_ascii=False)
    if name == "mnemo_info":
        info = {"gateway": GATEWAY, "jobs_running": sum(1 for j in JOBS.values() if j["status"] == "running")}
        try:
            with urllib.request.urlopen(GATEWAY + "/mnemo/stats", timeout=3) as r: info["gateway_stats"] = json.loads(r.read())
        except Exception:
            # no gateway: talk to the engine directly
            try:
                with urllib.request.urlopen(GATEWAY + "/props", timeout=3) as r:
                    pr = json.loads(r.read()); info["model"] = pr.get("model_alias") or pr.get("model_path")
                with urllib.request.urlopen(GATEWAY + "/slots", timeout=3) as r:
                    info["slots"] = [{"id": x.get("id"), "busy": x.get("is_processing"), "cached_tokens": x.get("n_prompt_tokens", 0)} for x in json.loads(r.read())]
            except Exception as e:
                info["engine"] = f"unavailable: {e}"
        return json.dumps(info, ensure_ascii=False)
    raise ValueError(f"unknown tool {name}")

def main():
    # MCP stdio is UTF-8 by spec; on Windows a piped stdout defaults to the ANSI code page and any non-ASCII answer
    # would fail to encode (found in step26 e2e).
    for stream in (sys.stdin, sys.stdout):
        try: stream.reconfigure(encoding="utf-8")
        except Exception: pass
    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        try: msg = json.loads(line)
        except Exception: continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None: continue  # notification
        try:
            if method == "initialize":
                res = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                       "capabilities": {"tools": {}}, "serverInfo": {"name": "mnemonic", "version": "0.1.0"}}
            elif method == "tools/list":
                res = {"tools": TOOLS}
            elif method == "tools/call":
                p = msg.get("params", {})
                try:
                    res = {"content": [{"type": "text", "text": call_tool(p["name"], p.get("arguments") or {})}]}
                except Exception as e:
                    res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
            elif method == "ping":
                res = {}
            else:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}) + "\n"); sys.stdout.flush(); continue
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}, ensure_ascii=False) + "\n"); sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}}) + "\n"); sys.stdout.flush()

if __name__ == "__main__":
    main()
