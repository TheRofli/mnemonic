"""Decode speed matrix with llama-bench (tg, depth 0 unless set). Each arm: model, env profile, llama-bench args.
Usage: python bench_decode.py <set-name>   (sets defined below); appends to decode.jsonl."""
import json, os, subprocess, sys, time
from pathlib import Path
OUT = Path(__file__).parent
BIN = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-vulkan\bin\llama-bench.exe"
M = r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"
Q = r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"
BAL = {"LLAMA_MOE_KQ256": "1", "LLAMA_N_OUTPUTS_MAX": "80", "LLAMA_MOE_NORM_K2": "16", "LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}
FULL = {"LLAMA_MOE_KQ256": "1", "LLAMA_N_OUTPUTS_MAX": "80"}
QBAL = {"LLAMA_MOE_KQ256": "1", "LLAMA_N_OUTPUTS_MAX": "80"}   # filled from the app plan below when available
CPU = ["-ngl", "0"]
DENSE = ["-ngl", "99", "-ot", "exps=CPU"]
SETS = {
    # CPU threads x poll, MiniCPM5 Balanced; one full-top-16 row for the roofline
    "m_cpu": [("M", BAL, CPU, "-t 3,4,6 --poll 0,50"), ("M", FULL, CPU, "-t 4 --poll 50")],
    "q_cpu": [("Q", QBAL, CPU, "-t 3,4,6 --poll 0,50")],
    "m_gpu": [("M", BAL, DENSE, "-t 3,4 --poll 0,50")],
    "q_gpu": [("Q", QBAL, DENSE, "-t 3,4 --poll 0,50")],
}
def plan_env(name):
    j = json.load(open(OUT.parent / "step27_vram_2026-12-09" / "preset_plans_v681.json", encoding="utf-8-sig"))
    for p in j["plans"]:
        if p["name"] == name:
            return {k: v for k, v in p["env"].items() if k.startswith("LLAMA_MOE") or k == "LLAMA_N_OUTPUTS_MAX"}
    return None
qe = plan_env("Q4k_p0")
if qe: QBAL.clear(); QBAL.update(qe)
def run(set_name, reps=3, n=64, depth="0"):
    for mk, env, place, extra in SETS[set_name]:
        e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK"))}
        e.update(env); e["GGML_VK_VISIBLE_DEVICES"] = "0"
        e.update({k: v for k, v in os.environ.items() if k.startswith("XGGML_")})
        args = [BIN, "-m", M if mk == "M" else Q, "-p", "0", "-n", str(n), "-d", depth, "-r", str(reps), "-fa", "on", "-lm", "dio", "-o", "jsonl"] + place + extra.split()
        t0 = time.time()
        r = subprocess.run(args, capture_output=True, text=True, env=e, cwd=os.path.dirname(BIN))
        rows = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
        for row in rows:
            rec = {"set": set_name, "model": mk, "env": "BAL" if env is BAL else "FULL" if env is FULL else "QAPP", "place": " ".join(place),
                   "threads": row.get("n_threads"), "poll": row.get("poll"), "depth": row.get("n_depth"), "tps": round(row["avg_ts"], 2), "sd": round(row["stddev_ts"], 2)}
            print(json.dumps(rec), flush=True)
            with open(OUT / "decode.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        if r.returncode != 0 or not rows:
            print("FAILED rc", r.returncode, r.stderr[-1500:], flush=True)
        print(f"# {mk} {extra} {' '.join(place)}: {time.time() - t0:.0f}s", flush=True)
if __name__ == "__main__":
    for s in sys.argv[1].split(","):
        run(s, depth=os.environ.get("BENCH_DEPTH", "0"))
    print("DONE", flush=True)
