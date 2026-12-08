"""Capture Claude Code's /v1/messages request bodies (fake endpoint answers 400 so nothing is generated, no cloud)."""
import http.server, json, os, subprocess, threading, time
from pathlib import Path
OUT = Path(__file__).resolve().parent
PORT = 11510
bodies = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0") or 0); raw = self.rfile.read(n)
        try: bodies.append({"path": self.path, "body": json.loads(raw)})
        except Exception: bodies.append({"path": self.path, "raw": raw[:200].decode("utf-8", "ignore")})
        msg = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "capture only"}}).encode()
        self.send_response(400); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(msg))); self.end_headers(); self.wfile.write(msg)
    def do_GET(self):
        self.send_response(404); self.end_headers()
srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
env = dict(os.environ, ANTHROPIC_BASE_URL=f"http://127.0.0.1:{PORT}", ANTHROPIC_AUTH_TOKEN="local", ANTHROPIC_API_KEY="",
           ANTHROPIC_MODEL="minicpm5", ANTHROPIC_DEFAULT_HAIKU_MODEL="minicpm5", ANTHROPIC_DEFAULT_SONNET_MODEL="minicpm5", ANTHROPIC_DEFAULT_OPUS_MODEL="minicpm5",
           CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_TELEMETRY="1", DISABLE_AUTOUPDATER="1", CLAUDE_CODE_ATTRIBUTION_HEADER="0",
           CLAUDE_CODE_MAX_RETRIES="0")
scratch = r"D:\mnemonic-models\_harness_scratch"
for prompt in ["Reply with exactly: OK", "Reply with exactly: DONE"]:
    try:
        subprocess.run([r"C:\Users\kanal\.local\bin\claude.exe", "-p", prompt, "--max-turns", "1"], env=env, cwd=scratch, timeout=90, capture_output=True)
    except subprocess.TimeoutExpired:
        pass
srv.shutdown()
(OUT / "claude_captured_requests.json").write_text(json.dumps(bodies, indent=1, ensure_ascii=False), encoding="utf-8")
msgs = [b for b in bodies if b["path"].startswith("/v1/messages") and "body" in b and "count_tokens" not in b["path"]]
print(len(bodies), "requests;", len(msgs), "message requests")
for b in msgs[:2]:
    m = b["body"]
    sys_len = sum(len(x.get("text", "")) for x in m.get("system", [])) if isinstance(m.get("system"), list) else len(m.get("system") or "")
    print("system chars", sys_len, "tools", len(m.get("tools", [])), "tool chars", len(json.dumps(m.get("tools", []))))
    for i, msg in enumerate(m.get("messages", [])):
        cs = msg["content"] if isinstance(msg["content"], list) else [{"type": "text", "text": msg["content"]}]
        print(" msg", i, msg["role"], [(c.get("type"), len(c.get("text", "")), c.get("text", "")[:60].replace("\n", " ")) for c in cs])
