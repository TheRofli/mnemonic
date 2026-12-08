"""Capture Codex CLI /v1/responses request bodies (fake endpoint answers 400; no cloud, no generation)."""
import http.server, json, os, subprocess, threading
from pathlib import Path
OUT = Path(__file__).resolve().parent
PORT = 11511
bodies = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0") or 0); raw = self.rfile.read(n)
        try: bodies.append({"path": self.path, "body": json.loads(raw)})
        except Exception: bodies.append({"path": self.path, "raw": raw[:200].decode("utf-8", "ignore")})
        msg = json.dumps({"error": {"message": "capture only", "type": "invalid_request_error"}}).encode()
        self.send_response(400); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(msg))); self.end_headers(); self.wfile.write(msg)
    def do_GET(self):
        self.send_response(404); self.end_headers()
srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
env = dict(os.environ, MNEMO_KEY="local")
for prompt in ["Reply with exactly: OK", "Reply with exactly: DONE"]:
    cmd = ["cmd", "/c", "codex", "exec", "--skip-git-repo-check", "-c", 'model="minicpm5"', "-c", 'model_provider="mnemo"',
           "-c", f'model_providers.mnemo={{name="mnemo",base_url="http://127.0.0.1:{PORT}/v1",wire_api="responses",env_key="MNEMO_KEY"}}',
           "-c", "model_context_window=60000", prompt]
    try: subprocess.run(cmd, env=env, cwd=r"D:\mnemonic-models\_harness_scratch", timeout=60, capture_output=True)
    except subprocess.TimeoutExpired: pass
srv.shutdown()
(OUT / "codex_captured_requests.json").write_text(json.dumps(bodies, indent=1, ensure_ascii=False), encoding="utf-8")
rs = [b for b in bodies if "body" in b and b["path"].endswith("/responses")]
print(len(bodies), "requests;", len(rs), "responses requests;", sorted({b["path"] for b in bodies}))
seen = []
for b in rs:
    m = b["body"]; key = json.dumps(m.get("input"))[:50]
    if key in seen: continue
    seen.append(key)
    print("instructions chars", len(m.get("instructions") or ""), "tools", len(m.get("tools", [])), "tool chars", len(json.dumps(m.get("tools", []))), "keys", sorted(m.keys()))
    for i, it in enumerate(m.get("input", [])):
        cs = it.get("content") if isinstance(it.get("content"), list) else [{"text": str(it.get("content"))}]
        print(" in", i, it.get("role") or it.get("type"), [(len(c.get("text", "")), c.get("text", "")[:70].replace("\n", " ")) for c in cs])
if len(rs) >= 2:
    a, b2 = json.dumps(rs[0]["body"], sort_keys=True), json.dumps(rs[-1]["body"], sort_keys=True)
    i = 0
    while i < min(len(a), len(b2)) and a[i] == b2[i]: i += 1
    print("first divergence at char", i, "of", len(a), ":", repr(a[max(0, i-80):i+60]), "||", repr(b2[max(0, i-80):i+60]))
