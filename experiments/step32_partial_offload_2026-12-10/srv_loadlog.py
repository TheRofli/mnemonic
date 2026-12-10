"""Start llama-server with a plan from plans_128k.json + extra args at a given context, wait until it serves, optionally run
one completion, and print the load / placement / buffer lines of its log (-lv 4), then stop it.
usage: python srv_loadlog.py <plan> <ctx> <tag> [--gen] [--env K=V ...] -- <extra args...>"""
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
D = Path(__file__).parent
argv = sys.argv[1:]
plan, ctx, tag = argv[0], argv[1], argv[2]
rest = argv[3:]
gen = "--gen" in rest
envs = {}
extra = rest[rest.index("--") + 1:] if "--" in rest else []
for i, a in enumerate(rest):
    if a == "--env": k, v = rest[i + 1].split("=", 1); envs[k] = v
p = {x["name"]: x for x in json.load(open(D / "plans_128k.json", encoding="utf-8-sig"))["plans"]}[plan]
args = list(p["args"])
def set_opt(k, v):
    if k in args: args[args.index(k) + 1] = v
    else: args.extend([k, v])
for k in ("--spec-type", "--cache-disk", "--cache-disk-gb", "--cache-disk-min-new", "--cache-ram"):
    if k in args:
        i = args.index(k); del args[i:i + 2]
set_opt("-c", ctx); set_opt("--port", "18099"); set_opt("-t", "4"); set_opt("-lv", "4")
i = 0
while i < len(extra):
    if extra[i].startswith("-") and i + 1 < len(extra) and not extra[i + 1].startswith("-"):
        set_opt(extra[i], extra[i + 1]); i += 2
    else:
        args.append(extra[i]); i += 1
e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
e.update(p["env"]); e.update(envs)
log = D / f"_loadlog_{tag}.log"
f = open(log, "w", encoding="utf-8")
proc = subprocess.Popen([p["exe"]] + args, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(p["exe"]))
res = {}
try:
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18099/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok": break
        except Exception: time.sleep(1)
    res["load_s"] = round(time.time() - t0, 1)
    q = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{proc.pid}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "($s|Measure-Object CookedValue -Sum).Sum")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    res["vram_loaded"] = round(float(r.stdout.strip() or 0) / 2**20)
    if gen:
        body = json.dumps({"prompt": "Explain how a CPU cache hierarchy works, with examples." * 20, "n_predict": 64,
                           "temperature": 0, "cache_prompt": False}).encode()
        req = urllib.request.Request("http://127.0.0.1:18099/completion", data=body, headers={"Content-Type": "application/json"})
        j = json.loads(urllib.request.urlopen(req, timeout=900).read())
        tm = j.get("timings", {})
        res["pp"] = round(tm.get("prompt_per_second", 0), 1); res["tg"] = round(tm.get("predicted_per_second", 0), 2)
        r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
        res["vram_after"] = round(float(r.stdout.strip() or 0) / 2**20)
finally:
    proc.terminate(); proc.wait(30); f.close()
print(tag, json.dumps(res))
pat = re.compile(r"offload|assigned to device|buffer size|KV self|fit|n_ctx|layers to GPU|CPU_Mapped|Vulkan0 (model|KV|compute|RS)|"
                 r"mneme-kv v|failed|error|warning: |llama_kv_cache|recurrent|memory", re.I)
lines = [l for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if pat.search(l) and "assigned to device" not in l]
for l in lines[:60]: print("  " + l[:220])
dev = [l for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if "assigned to device" in l]
print(f"  [{len(dev)} 'assigned to device' lines; Vulkan0: {sum('Vulkan0' in l for l in dev)}]")
