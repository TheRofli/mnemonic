"""Same greedy output with and without each engine fix: llama-server like the app (srv_bench arms), 3 natural-text prompts,
128 new tokens at temperature 0, with n_probs 5 on every token. The fix is switched off by its env var in the 'old' run.
Writes same_text.json."""
import json, os, sys
import srv_bench as sb
from pathlib import Path
OUT = Path(__file__).parent
CASES = [("m_dense_t4", "GGML_SCHED_BATCH_READS", "0"), ("q_dense_t4", "GGML_SCHED_BATCH_READS", "0"), ("q_cpu_t4", "LLAMA_OP_OFFLOAD_MIN_TOKENS", "0")]
def collect(arm, env_key=None, env_val=None):
    if env_key: os.environ["X_" + env_key] = env_val
    texts = []
    orig_run = sb.run
    # reuse srv_bench's launcher but with our own requests
    plan, extra, t = sb.ARMS[arm]
    import subprocess, time
    p = sb.PLANS[plan]; args = list(p["args"])
    if "--spec-type" in args:
        i = args.index("--spec-type"); del args[i:i + 2]
    for k in ("--cache-disk", "--cache-disk-gb", "--cache-disk-min-new", "--cache-ram"):
        if k in args: i = args.index(k); del args[i:i + 2]
    sb.set_opt(args, "--port", str(sb.PORT)); sb.set_opt(args, "-t", str(t)); sb.set_opt(args, "-c", "8192")
    i = 0
    while i < len(extra):
        if extra[i].startswith("-") and i + 1 < len(extra) and not extra[i + 1].startswith("-"): sb.set_opt(args, extra[i], extra[i + 1]); i += 2
        else: args.append(extra[i]); i += 1
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_"))}
    e.update(p["env"]); e.update({k[2:]: v for k, v in os.environ.items() if k.startswith("X_")})
    proc = subprocess.Popen([p["exe"]] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=e, cwd=os.path.dirname(p["exe"]))
    try:
        t0 = time.time()
        while True:
            try:
                if sb.http("/health", timeout=5).get("status") == "ok": break
            except Exception: pass
            if proc.poll() is not None or time.time() - t0 > 900: raise RuntimeError("server failed")
            time.sleep(1)
        for k in range(3):
            j = sb.http("/completion", {"prompt": sb.prompt(k), "n_predict": 128, "temperature": 0, "cache_prompt": False, "seed": 1, "n_probs": 5})
            probs = [[round(c["prob"], 5) for c in tok.get("top_probs", tok.get("probs", []))][:5] for tok in j.get("completion_probabilities", [])]
            texts.append({"text": j["content"], "top_probs": probs, "gen_tps": round(j["timings"]["predicted_per_second"], 2)})
    finally:
        proc.terminate()
        try: proc.wait(30)
        except Exception: proc.kill()
        if env_key: os.environ.pop("X_" + env_key, None)
        time.sleep(2)
    return texts
res = {}
if len(sys.argv) > 1 and sys.argv[1] == "qref":
    # Qwen4 CPU decode with the fix vs a run with no GPU device at all (pure CPU reference) vs the old behaviour
    sb.ARMS["q_cpu_nodev"] = ("Q4k_p0", ["-ngl", "0", "-dev", "none"], 4)
    fix = collect("q_cpu_t4"); ref = collect("q_cpu_nodev"); old = collect("q_cpu_t4", "LLAMA_OP_OFFLOAD_MIN_TOKENS", "0")
    def first_diff(a, b):
        n = min(len(a), len(b))
        return next((i for i in range(n) if a[i] != b[i]), n if len(a) == len(b) else n)
    out = {"fix_vs_cpu_ref_same": [a["text"] == b["text"] for a, b in zip(fix, ref)],
           "old_vs_cpu_ref_same": [a["text"] == b["text"] for a, b in zip(old, ref)],
           "old_vs_cpu_ref_first_diff_char": [first_diff(a["text"], b["text"]) for a, b in zip(old, ref)],
           "text_len": [len(a["text"]) for a in ref]}
    print(json.dumps(out), flush=True)
    json.dump(out, open(OUT / "same_text_qref.json", "w"), indent=1)
    sys.exit(0)
for arm, key, val in CASES:
    new = collect(arm); old = collect(arm, key, val)
    same = [a["text"] == b["text"] for a, b in zip(new, old)]
    maxdp = 0.0
    for a, b in zip(new, old):
        for pa, pb in zip(a["top_probs"], b["top_probs"]):
            for x, y in zip(pa, pb): maxdp = max(maxdp, abs(x - y))
    res[arm] = {"fix_env_off": f"{key}={val}", "same_text": same, "max_abs_diff_top5_prob": maxdp,
                "gen_tps_new": [x["gen_tps"] for x in new], "gen_tps_old": [x["gen_tps"] for x in old],
                "first_chars": [x["text"][:80] for x in new]}
    print(arm, json.dumps(res[arm], ensure_ascii=False), flush=True)
json.dump(res, open(OUT / "same_text.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DONE")
