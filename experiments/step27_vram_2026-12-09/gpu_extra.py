"""step27 extra measurements (approved 2026-12-09, ~30 min):
M3 why an active Vulkan backend costs decode (A_cpu / B / B -nopo / B --no-host, A again for drift), decode d0 -r 3;
   plus prefill ub512 with --no-host (does weight streaming survive?).
M4 Qwen4 VRAM per ubatch (prefill streaming, one ub per process).
M1 whole dense layers on the GPU, partial: -ngl N -ot exps=CPU, N ~ 25/50/75% of layers, decode d0/8K.
M2 honest base: app's Balanced mneme-kv CPU path (-dev none, ub 512, no -fa) vs F_all_dense at depth 8K/16K, -r 1.
Same Vulkan build and VRAM sampler as gpu_bench.py. Output: gpu_extra.jsonl."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
from gpu_bench import BENCH, MODELS, vram_sampler
OUT = Path(__file__).parent; JL = OUT / "gpu_extra.jsonl"
FA = ["-fa", "on"]
DEC = lambda d, r: ["-p", "0", "-n", "64", "-t", "4", "-d", d, "-r", r]
PRE = lambda ub, r: ["-p", "2048", "-n", "0", "-t", "8", "-ub", ub, "-r", r]
# RunPlanCalculator Balanced, ctx < 16K threshold irrelevant for bench: budget 0.25 as in Balanced short-ctx; RAM only
MKV_BAL = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ALPHA": "0.25", "LLAMA_MNEME_KV_RAM_FRAC": "1.00",
           "LLAMA_MNEME_KV_HIER": "1", "LLAMA_MNEME_KV_HADAMARD": "1", "LLAMA_MNEME_KV_BUDGET": "0.25", "LLAMA_MNEME_KV_DENSE_THRESH": "2048",
           "LLAMA_MNEME_KV_STEP_REUSE": "4", "LLAMA_MNEME_KV_REUSE_COS": "0.85", "LLAMA_MNEME_KV_REUSE_MIN_COS": "0.70",
           "LLAMA_MNEME_KV_MAX_PAGES": "96", "LLAMA_MNEME_KV_MIN_PAGES": "16", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.85",
           "LLAMA_MNEME_KV_MIN_BUDGET": "0.05", "LLAMA_MNEME_KV_COV_TARGET": "0.90", "LLAMA_MNEME_KV_EXPAND_MAX": "144"}
LAYERS = {"MiniCPM5": 28, "Qwen4": 41}
def plan(sel):
    P = []
    if "M3" in sel:
        for m in ["Qwen4", "MiniCPM5"]:
            for arm, a in [("A_cpu", ["-dev", "none", "-ngl", "0"]), ("B", ["-ngl", "0"]), ("B_nopo", ["-ngl", "0", "-nopo", "1"]),
                           ("B_nohost", ["-ngl", "0", "--no-host", "1"]), ("A_cpu_again", ["-dev", "none", "-ngl", "0"])]:
                P.append(("M3", m, arm, "decode", FA + a, {}, DEC("0", "3")))
            P.append(("M3", m, "B_nohost", "prefill", FA + ["-ngl", "0", "--no-host", "1"], {}, PRE("512", "2")))
    if "M4" in sel:
        for ub in ["128", "256", "512", "1024", "2048"]:
            P.append(("M4", "Qwen4", "B_ub" + ub, "prefill", FA + ["-ngl", "0"], {}, PRE(ub, "2")))
    if "M1" in sel:
        for m in ["MiniCPM5", "Qwen4"]:
            L = LAYERS[m]
            for n in [round(L * f) for f in (0.25, 0.5, 0.75)]:
                P.append(("M1", m, f"P_ngl{n}of{L}", "decode", FA + ["-ngl", str(n), "-ot", "exps=CPU"], {}, DEC("0,8192", "2")))
    if "M2" in sel:
        P.append(("M2", "MiniCPM5", "F_all_dense", "decode", FA + ["-ngl", "99", "-ot", "exps=CPU"], {}, DEC("8192,16384", "1")))
        P.append(("M2", "MiniCPM5", "K_mkv_balanced_cpu", "decode", ["-dev", "none", "-ngl", "0", "-ub", "512"], MKV_BAL, DEC("8192,16384", "1")))
        P.append(("M2", "MiniCPM5", "A_cpu", "decode", FA + ["-dev", "none", "-ngl", "0"], {}, DEC("16384", "1")))
    return P
def run(tag, m, arm, kind, args, env, tests):
    cmd = [BENCH, "-m", MODELS[m], "-o", "jsonl", "-v"] + args + tests
    e = dict(os.environ); e.update(env)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=e)
    stop, peak = threading.Event(), [0.0]
    th = threading.Thread(target=vram_sampler, args=(p.pid, stop, peak), daemon=True); th.start()
    out, err = p.communicate(); stop.set(); th.join(timeout=5)
    rows = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    note = [l.strip()[:160] for l in err.splitlines() if ("mneme" in l.lower() or "buffer size" in l or "REPACK" in l or "Vulkan_Host" in l)][:12]
    res = {"tag": tag, "model": m, "arm": arm, "kind": kind, "args": " ".join(args), "env": bool(env), "rc": p.returncode,
           "wall_s": round(time.time() - t0, 1), "vram_peak_MiB": round(peak[0], 1), "notes": note, "err": err[-600:] if p.returncode else "",
           "results": [{"ub": r.get("n_ubatch"), "depth": r.get("n_depth"), "n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"),
                        "tps": round(r.get("avg_ts", 0), 2), "sd": round(r.get("stddev_ts", 0), 2)} for r in rows]}
    with open(JL, "a", encoding="utf-8") as f: f.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("notes", "err")}), flush=True)
if __name__ == "__main__":
    sel = (sys.argv[1] if len(sys.argv) > 1 else "M3,M4,M1,M2").split(",")
    P = plan(sel); print(f"plan: {len(P)} runs", flush=True)
    for x in P: run(*x)
    print("DONE", flush=True)
