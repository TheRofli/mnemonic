"""Greedy text of two srv_bench arms on the same prompts (context from SRV_CTX): does the KV-in-RAM GPU plan write what the
CPU path writes? 2 natural-text prompts, 96 new tokens, temperature 0. usage: python kvram_text.py <armA> <armB>; prints the
common prefix and both texts, appends to kvram_text.jsonl."""
import json, os, subprocess, sys, time
import srv_bench as sb
from pathlib import Path
OUT = Path(__file__).parent
def collect(arm):
    plan, extra, t = sb.ARMS[arm] if arm in sb.ARMS else (arm, [], None)   # a plan name: run it as planned
    p = sb.PLANS[plan]; args = list(p["args"])
    if "--spec-type" in args:
        i = args.index("--spec-type"); del args[i:i + 2]
    for k in ("--cache-disk", "--cache-disk-gb", "--cache-disk-min-new", "--cache-ram"):
        if k in args: i = args.index(k); del args[i:i + 2]
    sb.set_opt(args, "--port", str(sb.PORT))
    if t: sb.set_opt(args, "-t", str(t))
    if sb.CTX: sb.set_opt(args, "-c", sb.CTX)
    i = 0
    while i < len(extra):
        if extra[i].startswith("-") and i + 1 < len(extra) and not extra[i + 1].startswith("-"): sb.set_opt(args, extra[i], extra[i + 1]); i += 2
        else: args.append(extra[i]); i += 1
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_"))}
    e.update(p["env"]); e.update({k[2:]: v for k, v in os.environ.items() if k.startswith("X_")})
    proc = subprocess.Popen([p["exe"]] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=e, cwd=os.path.dirname(p["exe"]))
    texts = []
    try:
        t0 = time.time()
        while True:
            try:
                if sb.http("/health", timeout=5).get("status") == "ok": break
            except Exception: pass
            if proc.poll() is not None or time.time() - t0 > 900: raise RuntimeError("server failed")
            time.sleep(1)
        for k in range(2):
            j = sb.http("/completion", {"prompt": sb.prompt(k), "n_predict": 96, "temperature": 0, "cache_prompt": False, "seed": 1})
            texts.append(j["content"])
    finally:
        proc.terminate(); proc.wait(30); time.sleep(2)
    return texts
a, b = sys.argv[1], sys.argv[2]
ta, tb = collect(a), collect(b)
for k, (x, y) in enumerate(zip(ta, tb)):
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]: n += 1
    print(f"prompt {k}: common prefix {n} of {len(x)} / {len(y)} chars")
    print("  A:", x[:300].replace("\n", " | "))
    print("  B:", y[:300].replace("\n", " | "))
with open(OUT / "kvram_text.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"a": a, "b": b, "ctx": sb.CTX, "env": {k: v for k, v in os.environ.items() if k.startswith("X_")}, "ta": ta, "tb": tb}) + "\n")
