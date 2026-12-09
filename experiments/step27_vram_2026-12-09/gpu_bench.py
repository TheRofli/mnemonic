"""Phase 0 / step27: what does a small VRAM budget buy? Same engine (Vulkan build of the mnemonic fork), same settings,
only tensor placement changes. Prefill: 2048-token prompt at ubatch 256/512/2048, -t 8. Decode: 64 tokens at depth 0 and
8192, -t 4. Stock KV F16 + flash attention (mneme-kv is a CPU-only custom op and stays out of this comparison).
VRAM: Windows' own per-process counter (GPU Process Memory\\Dedicated Usage), sampled every ~1 s, peak kept."""
import json, subprocess, sys, threading, time, re
from pathlib import Path
OUT = Path(__file__).parent; JL = OUT / "gpu_bench.jsonl"  # rows before the ^output fix: C/D/E also put every attn_output on the GPU
BENCH = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-vulkan\bin\llama-bench.exe"
MODELS = {"MiniCPM5": r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf",
          "Qwen4": r"D:\mnemonic-models\qwen4\qwen4_e6_q3k-00001-of-00002.gguf"}
ALWAYS = r"^output\.weight=Vulkan0;ffn_gate_inp=Vulkan0;shexp=Vulkan0"
ARMS = {
    "A_cpu":          ["-dev", "none", "-ngl", "0"],
    "B_prefill_stream": ["-ngl", "0"],                                     # op-offload: weights streamed per batch
    "C_lm_head":      ["-ngl", "0", "-ot", r"^output\.weight=Vulkan0"],
    "D_lm_router_shexp": ["-ngl", "0", "-ot", ALWAYS],
    "E_512MB":        ["-ngl", "0", "-ot", ALWAYS + r";blk\.([0-9]|1[0-4])\.attn_=Vulkan0"],
    "F_all_dense":    ["-ngl", "99", "-ot", "exps=CPU"],                  # every non-expert tensor + KV on the GPU
    # attention weights + KV only on the GPU (lm_head, router, shared expert, experts stay on the CPU)
    "G_attn_kv":      ["-ngl", "99", "-ot", r"exps=CPU;shexp=CPU;ffn_gate_inp=CPU;^output\.weight=CPU;ffn_(gate|up|down)\.weight=CPU"],
}
def vram_sampler(pid, stop, peak):
    q = f"(Get-Counter '\\GPU Process Memory(pid_{pid}*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object Sum"
    while not stop.is_set():
        r = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True)
        try: peak[0] = max(peak[0], float(r.stdout.strip() or 0) / 2**20)
        except ValueError: pass
        time.sleep(0.5)
def bench(model, extra, tests):
    cmd = [BENCH, "-m", model, "-fa", "on", "-r", "2", "-o", "jsonl", "-v"] + extra + tests
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    stop, peak = threading.Event(), [0.0]
    th = threading.Thread(target=vram_sampler, args=(p.pid, stop, peak), daemon=True); th.start()
    out, err = p.communicate(); stop.set(); th.join(timeout=5)
    rows = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    bufs = sorted(set(re.sub(r"^.*?(\S+ (?:model|compute|KV|kv) buffer size)", r"\1", l).strip() for l in err.splitlines()
                      if "buffer size" in l and "Vulkan" in l))[:8]
    return rows, peak[0], bufs, p.returncode, err[-600:] if p.returncode else ""
def main():
    sel_models = [m for m in MODELS if len(sys.argv) < 2 or m in sys.argv[1:]]
    sel_arms = [a for a in ARMS if not any(x.startswith("arms=") for x in sys.argv) or a in next(x for x in sys.argv if x.startswith("arms="))[5:].split(",")]
    for m in sel_models:
        for arm in sel_arms:
            for kind, tests in [("prefill", ["-p", "2048", "-n", "0", "-t", "8", "-ub", "256,512,2048"]),
                                ("decode",  ["-p", "0", "-n", "64", "-t", "4", "-d", next((x[7:] for x in sys.argv if x.startswith("depths=")), "0,8192")])]:
                t0 = time.time()
                rows, peak, bufs, rc, err = bench(MODELS[m], ARMS[arm], tests)
                res = {"model": m, "arm": arm, "kind": kind, "rc": rc, "wall_s": round(time.time() - t0, 1), "vram_peak_MiB": round(peak, 1),
                       "buffers": bufs, "err": err,
                       "results": [{"ub": r.get("n_ubatch"), "depth": r.get("n_depth"), "n_prompt": r.get("n_prompt"), "n_gen": r.get("n_gen"),
                                    "tps": round(r.get("avg_ts", 0), 2), "sd": round(r.get("stddev_ts", 0), 2)} for r in rows]}
                with open(JL, "a", encoding="utf-8") as f: f.write(json.dumps(res, ensure_ascii=False) + "\n")
                print(json.dumps({k: v for k, v in res.items() if k != "buffers"}), flush=True)
if __name__ == "__main__":
    main()
