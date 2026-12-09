"""Spill check: dedicated vs shared GPU memory of llama-bench while experts of N layers sit in VRAM (MiniCPM5)."""
import json, os, subprocess, threading, time, sys
from pathlib import Path
import gpu_verify_bench as v
from gpu_bench import MODELS
def sampler(pid, stop, peak):
    q = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage','\\GPU Process Memory(pid_{pid}*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "$d=($s|?{$_.Path -like '*dedicated*'}|Measure-Object CookedValue -Sum).Sum;$h=($s|?{$_.Path -like '*shared*'}|Measure-Object CookedValue -Sum).Sum;\"$d $h\"")
    while not stop.is_set():
        r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
        try:
            d, h = [float(x or 0) / 2**20 for x in r.stdout.split()]
            peak[0] = max(peak[0], d); peak[1] = max(peak[1], h)
        except Exception: pass
        time.sleep(0.5)
out = []
for m, n in [("MiniCPM5", "28"), ("MiniCPM5", "14"), ("MiniCPM5", "10"), ("MiniCPM5", "6"), ("Qwen4", "41"), ("Qwen4", "31"), ("Qwen4", "26"), ("Qwen4", "21")]:
    cmd = [v.BENCH, "-m", MODELS[m], "-o", "jsonl", "-fa", "on", "-ngl", "99", "-ot", "blk\\.(" + "|".join(str(i) for i in range(int(n))) + ")\\.ffn_(up|down|gate)_exps=CPU", "-p", "512", "-n", "64", "-t", "4", "-r", "2"]
    e = dict(os.environ); e.update(v.BASE_ENV); e["LLAMA_N_OUTPUTS_MAX"] = "80"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=e)
    stop, peak = threading.Event(), [0.0, 0.0]
    th = threading.Thread(target=sampler, args=(p.pid, stop, peak), daemon=True); th.start()
    o, _ = p.communicate(); stop.set(); th.join(timeout=5)
    tg = [(json.loads(l)["n_prompt"], round(json.loads(l)["avg_ts"], 2)) for l in o.splitlines() if l.startswith("{")]
    row = {"model": m, "ncmoe": n, "tg": tg, "dedicated_MiB": round(peak[0]), "shared_MiB": round(peak[1])}
    out.append(row); print(json.dumps(row), flush=True)
json.dump(out, open(Path(__file__).parent / "gpu_hybrid_spill_ot.json", "w"), indent=1)
print("DONE", flush=True)
