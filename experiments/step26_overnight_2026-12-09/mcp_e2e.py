"""step26 — mnemo-mcp end to end against the engine (no gateway): two delegations over the same file.
Expected: Q2 reuses the cached file prefix (system + numbered file) and only computes the new question."""
import json, os, subprocess, sys, time, shutil
from common26 import *
PORT = 11492
DISK = Path(r"D:\mnemonic-models\_cache_disk\mcp_e2e")
ARGS = ["-c", "32768", "-t", "6", "-tb", "8", "-ub", "2048", "-b", "2048", "--prio", "-1", "--poll", "0", "-nr", "-lm", "dio",
        "--moe-ssd-mb", "0", "--jinja", "--alias", "minicpm5", "--cache-ram", "2048", "--cache-disk", str(DISK), "--cache-disk-gb", "4"]
ENV = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}
def main():
    if "--fresh" in sys.argv: shutil.rmtree(DISK, ignore_errors=True)
    res = {"steps": []}
    with Server(ARGS, PORT, env_extra=ENV, build="step26", log=OUT / "_mcp_e2e_srv.log") as s:
        env = dict(os.environ, MNEMO_URL=f"http://127.0.0.1:{PORT}", MNEMO_ROOTS=str(ROOT), MNEMO_DELEGATION_LOG=str(OUT / "mcp_delegations.jsonl"))
        p = subprocess.Popen([sys.executable, str(ROOT / "gateway" / "mnemo_mcp.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=str(ROOT))
        def rpc(i, m, params=None):
            p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": m, "params": params or {}}) + "\n"); p.stdin.flush()
            return json.loads(p.stdout.readline())
        rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "e2e", "version": "0"}})
        for i, q in enumerate(["Which function loads a saved mneme-kv state and what does it log on failure?",
                               "Which environment variable selects the KV quantization mode, and which values are accepted?"]):
            t0 = time.perf_counter()
            r = rpc(10 + i, "tools/call", {"name": "mnemo_ask", "arguments": {"task": q, "paths": ["engine/llama-mneme-kv.cpp"], "max_words": 80}})
            txt = r["result"]["content"][0]["text"]
            res["steps"].append({"q": q, "wall_s": round(time.perf_counter() - t0, 2), "answer": txt[:700]})
            print(json.dumps(res["steps"][-1], ensure_ascii=False), flush=True)
        info = rpc(20, "tools/call", {"name": "mnemo_info", "arguments": {}})["result"]["content"][0]["text"]
        res["info"] = info[:400]
        p.stdin.close(); p.wait(10)
    import re
    txt = (OUT / "_mcp_e2e_srv.log").read_text(encoding="utf-8", errors="ignore")
    res["prompt_evals"] = re.findall(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens", txt)
    append_jsonl(OUT / "mcp_e2e.jsonl", res)
    print(res["prompt_evals"])
if __name__ == "__main__":
    main()
