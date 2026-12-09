"""step27: CPU compute buffer with and without LLAMA_N_OUTPUTS_MAX=80 (llama-bench -dev none, 512-token prompt, -r 1)."""
import json, os, subprocess
from pathlib import Path
from gpu_bench import MODELS
BENCH = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-bench.exe"
JL = Path(__file__).parent / "gpu_cpu_outcap.jsonl"
for m, ub in [("MiniCPM5", "512"), ("MiniCPM5", "2048"), ("Qwen4", "512"), ("Qwen4", "2048")]:
    for cap in [None, "80"]:
        e = dict(os.environ); e.update({"KMP_BLOCKTIME": "1", "LLAMA_MOE_KQ256": "1"})
        if cap: e["LLAMA_N_OUTPUTS_MAX"] = cap
        p = subprocess.run([BENCH, "-m", MODELS[m], "-dev", "none", "-ngl", "0", "-fa", "on", "-p", "512", "-n", "0", "-t", "8", "-ub", ub,
                            "-b", "2048", "-r", "1", "-o", "jsonl", "-v"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e)
        cb = [l.split("=")[-1].strip() for l in p.stderr.splitlines() if "sched_reserve:        CPU compute buffer size" in l]
        rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        res = {"model": m, "ub": int(ub), "cap": cap, "rc": p.returncode, "cpu_compute_buffer": cb[:1], "tps": round(rows[0]["avg_ts"], 1) if rows else None}
        with open(JL, "a") as f: f.write(json.dumps(res) + "\n")
        print(json.dumps(res), flush=True)
