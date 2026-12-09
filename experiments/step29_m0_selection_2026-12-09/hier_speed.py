"""v6.8.2 check: free-running decode speed at 128K with the app's plan, two-level index on vs off.

Same 125K-token non-repeated prefix as m0_kld128b.py; the app's M128k_p3 command line and env (PROMPT streaming,
Balanced, 20% of KV pages in RAM) without the prompt cache and n-gram speculation; 160 greedy tokens.
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step24_v41_scientific_audit")
import bench_deep_kld_audit as B  # noqa: E402

PORT = 18137
plan = next(p for p in json.load(open(r"D:\Research\moe-ssd-cpu\experiments\step27_vram_2026-12-09\preset_plans_v681.json"))["plans"]
            if p["name"] == "M128k_p3")
drop = {"--spec-type": 1, "--cache-ram": 1, "--cache-disk": 1, "--cache-disk-gb": 1, "--cache-disk-min-new": 1, "--port": 1}
args, i = [], 0
while i < len(plan["args"]):
    a = plan["args"][i]
    if a in drop:
        i += 2
        continue
    args.append(a); i += 1
args += ["--port", str(PORT)]
prefix = json.load(open(HERE / "m0_kld128b_tokens_in.json"))["prefix"]
slab = r"D:\mnemonic-models\_mneme_kv_m0"
os.makedirs(slab, exist_ok=True)


def run(hier):
    env = {k: v for k, v in os.environ.items() if not (k.startswith("LLAMA_MNEME_KV") or k.startswith("LLAMA_MOE_") or k.startswith("MNEME_KV_"))}
    env.update(plan["env"]); env["LLAMA_MNEME_KV_HIER"] = hier; env["LLAMA_MNEME_KV_DIR"] = slab
    log_path = HERE / f"hier_speed_{hier}.log"
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen([plan["exe"], *args], env=env, stdout=log, stderr=subprocess.STDOUT)
    B.PORT = PORT
    try:
        B.wait_server(proc, timeout=240)
        r = B.http_post("/completion", {"prompt": prefix, "n_predict": 160, "temperature": 0.0, "top_k": 1,
                                        "ignore_eos": True, "cache_prompt": False}, timeout=10800)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        log.close()
    live = re.findall(r"attn=([\d.]+)ms/t io_wait=([\d.]+)ms/t", log_path.read_text(encoding="utf-8", errors="ignore"))
    t = r["timings"]
    out = {"hier": hier, "prompt_tps": round(t["prompt_per_second"], 1), "decode_tps": round(t["predicted_per_second"], 2),
           "decode_n": t["predicted_n"], "attn_ms": live[-1][0] if live else None, "io_ms": live[-1][1] if live else None,
           "exe": plan["exe"], "args": args}
    print(json.dumps(out), flush=True)
    with open(HERE / "hier_speed.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


for h in ("1", "0"):
    run(h)
