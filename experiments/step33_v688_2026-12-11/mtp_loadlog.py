"""Where does the VRAM of the built-in MTP context go (draft-mtp against the target model)?
Starts a plan from plans_mtp.json with -lv 4 (with or without the draft args), runs one short completion, prints the buffer /
device lines of the log and the process's dedicated VRAM. usage: python mtp_loadlog.py <plan> <tag> [nodraft] [extra args...]"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path
D = Path(__file__).parent
plan, tag = sys.argv[1], sys.argv[2]
nodraft = "nodraft" in sys.argv[3:]
extra = [a for a in sys.argv[3:] if a != "nodraft"]
p = {x["name"]: x for x in json.load(open(D / os.environ.get("MTP_PLANS", "plans_mtp_self.json"), encoding="utf-8-sig"))["plans"]}[plan]
args = list(p["args"])
for k in ("--cache-disk", "--cache-disk-gb", "--cache-disk-min-new", "--cache-ram"):
    if k in args: i = args.index(k); del args[i:i + 2]
if nodraft:
    for k in ("-md", "-devd", "-ngld", "-td", "--spec-type", "--spec-draft-n-max", "--spec-draft-p-min"):
        if k in args: i = args.index(k); del args[i:i + 2]
def set_opt(k, v):
    if k in args: args[args.index(k) + 1] = v
    else: args.extend([k, v])
set_opt("--port", "18099"); set_opt("-lv", "4")
args += extra
e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
e.update(p["env"])
if os.environ.get("SCHED_DEBUG"): e["GGML_SCHED_DEBUG"] = os.environ["SCHED_DEBUG"]
log = D / f"_mtplog_{tag}.log"
f = open(log, "w", encoding="utf-8")
exe = os.environ.get("MTP_EXE", p["exe"])
proc = subprocess.Popen([exe] + args, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(p["exe"]))
def vram():
    q = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{proc.pid}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "($s|Measure-Object CookedValue -Sum).Sum")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    try: return round(float(r.stdout.strip()) / 1048576)
    except ValueError: return -1
try:
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen("http://127.0.0.1:18099/health", timeout=5) as r:
                if json.loads(r.read()).get("status") == "ok": break
        except Exception: pass
        time.sleep(1)
    v_load = vram()
    body = json.dumps({"prompt": "The history of the printing press " * 200, "n_predict": 32, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:18099/completion", data=body, headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=600).read()
    print(f"{tag}: VRAM after load {v_load} MiB, after a 1.4K-token prompt {vram()} MiB")
finally:
    proc.terminate(); proc.wait(30); f.close()
for line in open(log, encoding="utf-8", errors="replace"):
    if any(s in line for s in ("buffer size", "Vulkan0", "draft", "devices", "offload", "load_mtp", "n_outputs", "MTP", "mtp")):
        print("  ", line.rstrip()[:200])




