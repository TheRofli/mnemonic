"""step27 phase-1 verification on the app's engine flavour (clang + OpenMP + Vulkan, build-mnemo-clang-vulkan) with the new
engine changes: LM head never op-offloaded, LLAMA_N_OUTPUTS_MAX caps the reserve. Prefill 2048 tok, -t 8, one ub per process.
V1 VRAM/speed per ub (new vs upstream behaviour at ub512) + CPU baseline of this binary; V2 mneme-kv Balanced + streaming."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
from gpu_bench import MODELS, vram_sampler
from gpu_extra import MKV_BAL
BENCH = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-bench.exe"
OUT = Path(__file__).parent; JL = OUT / "gpu_verify_bench.jsonl"
BASE_ENV = {"KMP_BLOCKTIME": "1", "LLAMA_MOE_KQ256": "1"}
NEW = {"LLAMA_N_OUTPUTS_MAX": "80"}
PRE = lambda ub: ["-p", "2048", "-n", "0", "-t", "8", "-ub", ub, "-r", "2"]
def plan():
    P = []
    for m in ["MiniCPM5", "Qwen4"]:
        P.append(("V1", m, "A_cpu", ["-fa", "on", "-dev", "none", "-ngl", "0"], {}, PRE("512")))
        for ub in ["128", "256", "512", "1024", "2048"]:
            P.append(("V1", m, f"S_ub{ub}", ["-fa", "on", "-ngl", "0"], NEW, PRE(ub)))
        P.append(("V1", m, "S_ub512_upstream", ["-fa", "on", "-ngl", "0"], {"LLAMA_OFFLOAD_LM_HEAD": "1"}, PRE("512")))
    P.append(("V2", "MiniCPM5", "K_cpu_ub512", ["-dev", "none", "-ngl", "0"], MKV_BAL, PRE("512")))
    for ub in ["512", "1024", "2048"]:
        P.append(("V2", "MiniCPM5", f"K_stream_ub{ub}", ["-ngl", "0"], {**MKV_BAL, **NEW}, PRE(ub)))
    return P
def run(tag, m, arm, args, env, tests):
    cmd = [BENCH, "-m", MODELS[m], "-o", "jsonl", "-v"] + args + tests
    e = dict(os.environ); e.update(BASE_ENV); e.update(env)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=e)
    stop, peak = threading.Event(), [0.0]
    th = threading.Thread(target=vram_sampler, args=(p.pid, stop, peak), daemon=True); th.start()
    out, err = p.communicate(); stop.set(); th.join(timeout=5)
    rows = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    notes = [l.strip()[:200] for l in err.splitlines() if ("compute buffer size" in l or "mneme" in l.lower() or "n_outputs_max" in l)][:16]
    res = {"tag": tag, "model": m, "arm": arm, "args": " ".join(args), "env": env, "rc": p.returncode, "wall_s": round(time.time() - t0, 1),
           "vram_peak_MiB": round(peak[0], 1), "notes": notes, "err": err[-800:] if p.returncode else "",
           "results": [{"ub": r.get("n_ubatch"), "n_prompt": r.get("n_prompt"), "tps": round(r.get("avg_ts", 0), 2), "sd": round(r.get("stddev_ts", 0), 2)} for r in rows]}
    with open(JL, "a", encoding="utf-8") as f: f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("notes", "err", "env")}), flush=True)
if __name__ == "__main__":
    P = plan(); print(f"plan: {len(P)} runs", flush=True)
    for x in P: run(*x)
    print("DONE", flush=True)
