"""step27: VRAM needed by prefill weight streaming (op-offload) per ubatch, one ubatch per process so the peak belongs to
that ubatch alone. MiniCPM5, -ngl 0 (no weights resident), 2048-token prompt, -t 8."""
import json, subprocess, threading, time, re, sys
from pathlib import Path
from gpu_bench import BENCH, MODELS, vram_sampler
OUT = Path(__file__).parent; JL = OUT / "gpu_vram_ub.jsonl"
for m in (sys.argv[1:] or ["MiniCPM5"]):
    for ub in ["128", "256", "512", "1024", "2048"]:
        cmd = [BENCH, "-m", MODELS[m], "-fa", "on", "-r", "2", "-o", "jsonl", "-v", "-ngl", "0", "-p", "2048", "-n", "0", "-t", "8", "-ub", ub]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        stop, peak = threading.Event(), [0.0]
        th = threading.Thread(target=vram_sampler, args=(p.pid, stop, peak), daemon=True); th.start()
        out, err = p.communicate(); stop.set(); th.join(timeout=5)
        rows = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
        cb = [l.split("=")[-1].strip() for l in err.splitlines() if "Vulkan0 compute buffer size =" in l]
        res = {"model": m, "ub": int(ub), "tps": round(rows[0]["avg_ts"], 1) if rows else None, "vram_peak_MiB": round(peak[0], 1),
               "vulkan_compute_buffer": cb[:2], "rc": p.returncode}
        with open(JL, "a") as f: f.write(json.dumps(res) + "\n")
        print(json.dumps(res), flush=True)
