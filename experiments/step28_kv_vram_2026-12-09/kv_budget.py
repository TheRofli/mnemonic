"""step28: KV cache vs VRAM budget for GPU Assist "generate" (dense weights resident, experts in RAM).
Point 1: KV on the GPU as f16 / q8_0 / q8_0-K + q4_0-V (K8V4-like) at depth 0 / 8K / 32K / 128K.
Point 2: KV + attention in mneme-kv on the CPU (RAM/NVMe), weights on the GPU: 2a dense, 2b dense with o_proj, gate, ffn_norm,
router on the CPU too (one CPU segment per layer); vs the CPU-only mneme-kv path. Depth 0 / 8K.
llama-bench, -lm dio (weights in pinned host memory, as in the app), -t 4, pp512 + tg128 at each depth, -r 1.
Records peak dedicated / shared GPU memory of the process."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
BENCH = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-bench.exe"
MODELS = {"MiniCPM5": r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
          "Qwen4": r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"}
MKV_BAL = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ALPHA": "0.25", "LLAMA_MNEME_KV_RAM_FRAC": "1.00",
           "LLAMA_MNEME_KV_HIER": "1", "LLAMA_MNEME_KV_HADAMARD": "1", "LLAMA_MNEME_KV_BUDGET": "0.25", "LLAMA_MNEME_KV_DENSE_THRESH": "2048",
           "LLAMA_MNEME_KV_STEP_REUSE": "4", "LLAMA_MNEME_KV_REUSE_COS": "0.85", "LLAMA_MNEME_KV_REUSE_MIN_COS": "0.70",
           "LLAMA_MNEME_KV_MAX_PAGES": "96", "LLAMA_MNEME_KV_MIN_PAGES": "16", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.85",
           "LLAMA_MNEME_KV_MIN_BUDGET": "0.05", "LLAMA_MNEME_KV_COV_TARGET": "0.90", "LLAMA_MNEME_KV_EXPAND_MAX": "144"}
BASE_ENV = {"KMP_BLOCKTIME": "1", "LLAMA_MOE_KQ256": "1", "LLAMA_N_OUTPUTS_MAX": "80"}
OUT = Path(__file__).parent; JL = OUT / "kv_budget.jsonl"
DENSE = ["-ngl", "99", "-ot", "exps=CPU", "-lm", "dio", "-t", "4"]
DEEP = ["-p", "512", "-n", "128", "-r", "1", "-d", "0,8192,32768,131072"]
SHORT = ["-p", "512", "-n", "128", "-r", "1", "-d", "0,8192"]
ONE_SEG = "exps=CPU;attn_output=CPU;attn_gate=CPU;ffn_norm=CPU;ffn_gate_inp=CPU;exp_probs_b=CPU"  # llama-bench: ";" inside one test, "," = sweep
ARMS = []
for m in ["MiniCPM5", "Qwen4"]:
    for kv, k, v in [("f16", "f16", "f16"), ("q8", "q8_0", "q8_0"), ("k8v4", "q8_0", "q4_0")]:
        ARMS.append(("P1", m, f"gpu_kv_{kv}", DENSE + ["-fa", "on", "-ub", "2048", "-ctk", k, "-ctv", v], {}, DEEP))
    ARMS.append(("P2", m, "cpu_mkv", ["-dev", "none", "-ngl", "0", "-lm", "dio", "-t", "4", "-ub", "1024"], MKV_BAL, SHORT))
    ARMS.append(("P2", m, "gpu_w_mkv_2a", DENSE + ["-ub", "1024"], MKV_BAL, SHORT))
ARMS.append(("P2", "MiniCPM5", "gpu_w_mkv_2b", ["-ngl", "99", "-ot", ONE_SEG, "-lm", "dio", "-t", "4", "-ub", "1024"], MKV_BAL, SHORT))
# mneme-kv only attaches when the KV cache is not offloaded (llama-kv-cache.cpp: layers on a GPU device -> not uniform):
# point 2 needs -nkvo 1 (KV + attention on the CPU); the "2a/2b" arms above measured the stock GPU F16 KV instead
for m in ["MiniCPM5", "Qwen4"]:
    ARMS.append(("P2", m, "gpu_w_mkv_2a_nkvo", DENSE + ["-ub", "1024", "-nkvo", "1"], MKV_BAL, SHORT))
ARMS.append(("P2", "MiniCPM5", "gpu_w_mkv_2b_nkvo", ["-ngl", "99", "-ot", ONE_SEG, "-lm", "dio", "-t", "4", "-ub", "1024", "-nkvo", "1"], MKV_BAL, SHORT))
ARMS.append(("P2", "MiniCPM5", "gpu_w_stock_kv_cpu_nkvo", DENSE + ["-fa", "on", "-ub", "1024", "-nkvo", "1"], {}, SHORT))
only = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else None
def sampler(pid, stop, peak):
    q = (f"$s=(Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage','\\GPU Process Memory(pid_{pid}_*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "$d=($s|?{$_.Path -like '*dedicated*'}|Measure-Object CookedValue -Sum).Sum;$h=($s|?{$_.Path -like '*shared*'}|Measure-Object CookedValue -Sum).Sum;\"$d $h\"")
    while not stop.is_set():
        r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
        try:
            d, h = [float(x or 0) / 2**20 for x in r.stdout.split()]
            peak[0] = max(peak[0], d); peak[1] = max(peak[1], h)
        except Exception: pass
        time.sleep(1.0)
for tag, m, arm, args, env, tests in ARMS:
    if only and f"{m}:{arm}" not in only and arm not in only: continue
    cmd = [BENCH, "-m", MODELS[m], "-o", "jsonl"] + args + tests
    e = dict(os.environ); e.update(BASE_ENV); e.update(env)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=e)
    stop, peak = threading.Event(), [0.0, 0.0]
    th = threading.Thread(target=sampler, args=(p.pid, stop, peak), daemon=True); th.start()
    try:
        out, err = p.communicate(timeout=2400)
    except subprocess.TimeoutExpired:
        p.kill(); out, err = p.communicate(); err += "\nTIMEOUT"
    stop.set(); th.join(timeout=5)
    rows = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    res = {"tag": tag, "model": m, "arm": arm, "args": " ".join(args), "mkv": bool(env), "rc": p.returncode, "wall_s": round(time.time() - t0, 1),
           "ded_peak_MiB": round(peak[0]), "shared_peak_MiB": round(peak[1]), "err": err[-600:] if p.returncode else "",
           "results": [{"pp": r.get("n_prompt"), "tg": r.get("n_gen"), "depth": r.get("n_depth"), "tps": round(r.get("avg_ts", 0), 2)} for r in rows]}
    with open(JL, "a", encoding="utf-8") as f: f.write(json.dumps(res) + "\n")
    print(json.dumps(res), flush=True)
print("DONE", flush=True)
