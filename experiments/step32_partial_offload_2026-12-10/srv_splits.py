"""Split layout (GGML_SCHED_DEBUG=1) of llama-server's last decode graph for one plan + extra args, at a given context size.
usage: python srv_splits.py <plan> <ctx> <tag> <extra args...>   (plans from plans_128k.json; LLAMA_RS_OFFLOAD=1 set)"""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
D = Path(__file__).parent
plan, ctx, tag, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
p = {x["name"]: x for x in json.load(open(D / "plans_128k.json", encoding="utf-8-sig"))["plans"]}[plan]
args = list(p["args"])
def set_opt(k, v):
    if k in args: args[args.index(k) + 1] = v
    else: args.extend([k, v])
for k in ("--spec-type", "--cache-disk", "--cache-disk-gb", "--cache-disk-min-new", "--cache-ram"):
    if k in args:
        i = args.index(k); del args[i:i + 2]
set_opt("-c", ctx); set_opt("--port", "18098"); set_opt("-t", "4"); set_opt("-lv", "4")
i = 0
while i < len(extra):
    if extra[i].startswith("-") and i + 1 < len(extra) and not extra[i + 1].startswith("-"):
        set_opt(extra[i], extra[i + 1]); i += 2
    else:
        args.append(extra[i]); i += 1
e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
e.update(p["env"]); e["LLAMA_RS_OFFLOAD"] = "1"; e["GGML_SCHED_DEBUG"] = "1"
log = D / f"_srvsplits_{tag}.log"
f = open(log, "w", encoding="utf-8")
proc = subprocess.Popen([p["exe"]] + args, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(p["exe"]))
try:
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18098/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok": break
        except Exception: time.sleep(1)
    body = json.dumps({"prompt": "Hello, tell me about memory hierarchies in computers.", "n_predict": 4, "temperature": 0, "cache_prompt": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:18098/completion", data=body, headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=600).read()
finally:
    proc.terminate(); proc.wait(30); f.close()
lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
starts = [i for i, l in enumerate(lines) if l.startswith("## SPLIT #0:")]
blk = [l for l in lines[starts[-1]:] if l.startswith("## SPLIT")]
big = []
for l in blk:
    for name, size in re.findall(r"\[([^\]]+?) \(\s*([\d.]+)([KM])\)\]", l.replace("K)]", "K)]")):
        pass
print(f"{tag}: {len(blk)} splits in the last graph")
for l in blk:
    sizes = re.findall(r"\(\s*(\d+)([KM])\)\]", l)
    kb = sum(int(n) * (1024 if u == "M" else 1) for n, u in sizes)
    if kb >= 256: print(f"  {kb:>8} KB  {l[:200]}")

