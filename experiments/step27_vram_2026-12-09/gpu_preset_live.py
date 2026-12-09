"""v6.8 GPU Assist presets, launched exactly as the app plans them (preset_plans.json from the app's planner): load, warm-up,
dedicated/shared GPU memory of the engine (spill check), a 1.7K-token prompt + 128 generated tokens, twice."""
import json, os, subprocess, sys, time
from pathlib import Path
import gpu_server_check as g
OUT = Path(__file__).parent
plans = json.load(open(OUT / (os.environ.get("PRESET_PLANS") or "preset_plans.json"), encoding="utf-8-sig"))["plans"]
only = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else None
VARIANT = sys.argv[2] if len(sys.argv) > 2 else ""   # "nohost": add --no-host
g.PORT = 18094
def gpu_mem(pid):
    q = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage','\\GPU Process Memory(pid_{pid}_*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "$d=($s|?{$_.Path -like '*dedicated*'}|Measure-Object CookedValue -Sum).Sum;$h=($s|?{$_.Path -like '*shared*'}|Measure-Object CookedValue -Sum).Sum;\"$d $h\"")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
    try:
        d, h = [float(x or 0) / 2**20 for x in r.stdout.split()]
        return round(d), round(h)
    except Exception:
        return None
def req(seed, n):
    t0 = time.time()
    j = g.http("/completion", {"prompt": g.text(seed), "n_predict": n, "temperature": 0, "cache_prompt": False, "seed": 1, "ignore_eos": True})
    t = j.get("timings", {})
    return {"prompt_n": t.get("prompt_n"), "prompt_tps": round(t.get("prompt_per_second", 0), 1), "gen_n": t.get("predicted_n"),
            "gen_tps": round(t.get("predicted_per_second", 0), 2), "wall_s": round(time.time() - t0, 1), "text": j.get("content", "")[:90]}
for p in plans:
    if only and p["name"] not in only: continue
    e = dict(os.environ)
    for k in list(e):
        if k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_")): e.pop(k)
    e.update(p["env"])
    args = list(p["args"])
    if "--spec-type" in args:   # ngram drafts make generation speed depend on the text: measure plain decoding
        i = args.index("--spec-type"); del args[i:i + 2]
    if VARIANT == "nohost": args.append("--no-host")
    log = open(OUT / f"_preset_{p['name']}.log", "w", encoding="utf-8")
    proc = subprocess.Popen([p["exe"]] + args, stdout=log, stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(p["exe"]))
    gp = p["gpu"]
    res = {"name": p["name"] + ("+" + VARIANT if VARIANT else ""), "mode": p["gpuMode"], "layers": gp.get("GpuExpertLayers"), "est_vram": gp.get("EstVramMib"),
           "est_prompt": gp.get("EstPrefillTps") if p["gpuMode"] != "off" else gp.get("EstCpuPrefillTps"), "est_gen": p["est"], "ram": p["ram"], "pool": p["pool"]}
    try:
        t0 = time.time()
        while True:
            try:
                if g.http("/health", timeout=5).get("status") == "ok": break
            except Exception: pass
            if proc.poll() is not None: raise RuntimeError(f"server exited rc={proc.returncode}")
            if time.time() - t0 > 600: raise RuntimeError("not ready")
            time.sleep(1)
        res["load_s"] = round(time.time() - t0, 1)
        g.http("/completion", {"prompt": "warm up the gpu kernels now " * 120, "n_predict": 2, "temperature": 0, "cache_prompt": False})
        time.sleep(0.5)
        res["mem_after_warmup"] = gpu_mem(proc.pid)
        res["r1"] = req(11, 128)
        res["r2"] = req(12, 128)
        res["mem_after"] = gpu_mem(proc.pid)
        res["rc"] = 0
    except Exception as ex:
        res["rc"] = 1; res["error"] = repr(ex)
    finally:
        proc.terminate()
        try: proc.wait(30)
        except Exception: proc.kill()
        log.close()
        time.sleep(2)
    with open(OUT / "gpu_preset_live.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False), flush=True)
print("DONE", flush=True)
