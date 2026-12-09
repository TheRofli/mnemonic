"""step27: launch llama-server exactly as the app plans it with GPU Assist (live_plans.json from the app's own planner) and
check: load (incl. -lm dio), VRAM, a 1.7K-token request, GPU gate off/on (VRAM + request). Output: gpu_live_check.jsonl."""
import json, os, subprocess, time
from pathlib import Path
import gpu_server_check as g
OUT = Path(__file__).parent
plans = json.load(open(OUT / "live_plans_v43.json", encoding="utf-8-sig"))["plans"]
g.PORT = 18094
for p in plans:
    e = dict(os.environ)
    for k in list(e):
        if k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_")): e.pop(k)
    e.update(p["env"])
    log = open(OUT / f"_livev43_{p['name']}.log", "w", encoding="utf-8")
    proc = subprocess.Popen([p["exe"]] + p["args"], stdout=log, stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(p["exe"]))
    res = {"name": p["name"], "gpuMode": p["gpuMode"], "mkv": p["mkv"], "est_vram": p["gpu"]["EstVramMib"], "est_prefill": p["gpu"]["EstPrefillTps"],
           "est_decode": p["est"]}
    try:
        t0 = time.time()
        while True:
            try:
                if g.http("/health", timeout=5).get("status") == "ok": break
            except Exception: pass
            if proc.poll() is not None: raise RuntimeError(f"server exited rc={proc.returncode}")
            if time.time() - t0 > 400: raise RuntimeError("not ready")
            time.sleep(1)
        res["load_s"] = round(time.time() - t0, 1); time.sleep(2)
        res["vram_idle"] = g.vram_now(proc.pid)
        g.request(5)  # warm-up (the app does the same before READY)
        res["req1"] = g.request(11); res["vram_after_req1"] = g.vram_now(proc.pid)
        res["gate_off"] = g.http("/mnemo/gpu", {"enabled": False}); time.sleep(2); res["vram_gate_off"] = g.vram_now(proc.pid)
        res["req2_gate_off"] = g.request(11)
        res["gate_on"] = g.http("/mnemo/gpu", {"enabled": True}); time.sleep(2); res["vram_gate_on"] = g.vram_now(proc.pid)
        res["req3"] = g.request(11)
        res["copy"] = g.copy_request()
        res["rc"] = 0
    except Exception as ex:
        res["rc"] = 1; res["error"] = repr(ex)
    finally:
        proc.terminate()
        try: proc.wait(30)
        except Exception: proc.kill()
        log.close()
    with open(OUT / "gpu_live_v43.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False), flush=True)
print("DONE", flush=True)
