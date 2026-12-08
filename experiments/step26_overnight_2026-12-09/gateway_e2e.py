"""
step26 / P1 — end-to-end: Claude-Code-like /v1/messages session through mnemo-gateway vs direct llama-server.
Trace (identical for both arms): T1 main turn (12K-token system+tools), TITLE side request (different system), T2 main,
server RESTART, T3 main (new session, same system+tools: the cross-session case).
Metric: per-request prompt tokens actually computed (timings.prompt_n) and wall time; outputs must match across arms.
Usage: gateway_e2e.py <arm: direct|gateway> <mode: llama|mneme> <build>
"""
import json, subprocess, sys, time, urllib.request
from common26 import *
ARM, MODE, BUILD = (sys.argv + ["direct", "llama", "noomp"])[1:4]
UP = 11490; GW = 11500
JL = OUT / "gateway_e2e.jsonl"
ARGS = ["-c", "20480", "-np", "1", "-t", "6", "-tb", "14", "-ub", "512", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr",
        "-lm", "dio", "--moe-ssd-mb", "0", "--slot-save-path", r"D:\mnemonic-models\_prefix_snapshots", "--cache-ram", "0", "--jinja"]
ENV = {}
if MODE == "llama": ARGS += ["-fa", "on"]
else: ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}

def msgs_req(system, user_turns, max_tokens=48):
    messages = []
    for i, u in enumerate(user_turns):
        messages.append({"role": "user", "content": u})
        if i < len(user_turns) - 1:
            messages.append({"role": "assistant", "content": "OK."})
    return {"model": "minicpm5-15b", "max_tokens": max_tokens, "temperature": 0, "system": system, "messages": messages,
            "tools": TOOLS}

TOOLS = [{"name": n, "description": f"Tool {n}: " + ("performs an operation on the workspace. " * 6),
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "arg": {"type": "string"}}}} for n in
         ["Read", "Write", "Edit", "Bash", "Grep", "Glob", "TodoWrite", "WebFetch"]]

def call(port, body):
    t0 = time.perf_counter()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "claude-cli/e2e"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read().decode())
    wall = time.perf_counter() - t0
    txt = "".join(b.get("text", "") for b in out.get("content", []) if isinstance(b, dict))
    return {"wall_s": round(wall, 2), "text": txt, "usage": out.get("usage")}

def start_gateway():
    gw = subprocess.Popen([sys.executable, str(ROOT / "gateway" / "mnemo_gateway.py"), "--port", str(GW), "--upstream-port", str(UP),
                           "--slots", "1", "--snap-dir", r"D:\mnemonic-models\_prefix_snapshots", "--min-save-tokens", "2048",
                           "--log", str(OUT / f"gateway_{MODE}.jsonl")], stdout=subprocess.DEVNULL, stderr=open(OUT / "_gw_err.log", "a"))
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{GW}/mnemo/stats", timeout=1); return gw
        except Exception: time.sleep(0.1)
    raise RuntimeError("gateway did not start")

def main():
    import shutil
    snap = Path(r"D:\mnemonic-models\_prefix_snapshots")
    if snap.exists(): shutil.rmtree(snap)
    snap.mkdir(parents=True)
    corpus = corpus_text()
    system = "x-anthropic-billing-header: cc_version=2.1.40.abc; cc_entrypoint=cli\nYou are an agentic coding assistant.\n" + corpus[:44000]
    title_sys = "Summarize the conversation topic in at most 6 words."
    trace = [("T1", system, ["Which file implements the IOCP direct-I/O engine?"]),
             ("TITLE", title_sys, ["Which file implements the IOCP direct-I/O engine?"]),
             ("T2", system, ["Which file implements the IOCP direct-I/O engine?", "And which env var enables mneme-kv?"]),
             ("RESTART", None, None),
             ("T3", system, ["New session: what does LLAMA_MOE_NORM_K2 do?"])]
    res = {"arm": ARM, "mode": MODE, "build": BUILD, "steps": []}
    srv = Server(ARGS, UP, env_extra=ENV, build=BUILD, log=OUT / f"_e2e_{ARM}_{MODE}_1.log")
    gw = start_gateway() if ARM == "gateway" else None
    port = GW if gw else UP
    try:
        n = 0
        for name, sys_p, turns in trace:
            if name == "RESTART":
                srv.close(); n += 1
                srv = Server(ARGS, UP, env_extra=ENV, build=BUILD, log=OUT / f"_e2e_{ARM}_{MODE}_{n+1}.log")
                res["steps"].append({"step": "RESTART", "ready_s": srv.ready_s}); continue
            # billing header changes every request (as Claude Code does without CLAUDE_CODE_ATTRIBUTION_HEADER=0)
            sp = sys_p.replace("cc_version=2.1.40.abc", f"cc_version=2.1.40.{name.lower()}{time.time_ns() % 997}")
            r = call(port, msgs_req(sp, turns))
            res["steps"].append({"step": name, **r})
            print(name, r["wall_s"], r["usage"], flush=True)
    finally:
        srv.close()
        if gw: gw.terminate()
    import re
    evals = []
    for lf in sorted(OUT.glob(f"_e2e_{ARM}_{MODE}_*.log")):
        for m in re.finditer(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", lf.read_text(encoding="utf-8", errors="ignore")):
            evals.append({"log": lf.name, "prompt_ms": float(m.group(1)), "prompt_n": int(m.group(2))})
    res["server_prompt_evals"] = evals
    for st in res["steps"]: st.pop("text", None) if False else None
    append_jsonl(JL, res)
    print(json.dumps(evals))

if __name__ == "__main__":
    main()
