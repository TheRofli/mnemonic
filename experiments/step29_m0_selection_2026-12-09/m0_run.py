"""M0: run MiniCPM5 decode at a long context with the mneme-kv shadow selector logging.

Usage: python m0_run.py <ctx> <tag>
Writes shadow_<tag>.csv, run_<tag>.json and server_<tag>.log next to this script.
"""
import json, os, subprocess, sys, time, urllib.request, glob

HERE = os.path.dirname(os.path.abspath(__file__))
LL = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp"
EXE = os.path.join(LL, r"build-mnemo-noomp\bin\llama-server.exe")
MODEL = r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"
PORT = 18129
N_PREDICT = 256

ctx, tag = int(sys.argv[1]), sys.argv[2]
plans = json.load(open(r"D:\Research\moe-ssd-cpu\experiments\step27_vram_2026-12-09\preset_plans_v681.json"))["plans"]
base_env = next(p for p in plans if p["name"] == "M_cpu")["env"]

env = dict(os.environ)
env.update(base_env)
shadow = os.path.join(HERE, f"shadow_{tag}.csv")
if os.path.exists(shadow):
    os.remove(shadow)
env["MNEME_KV_SHADOW_LOG"] = shadow
env["LLAMA_MNEME_KV_DIR"] = os.path.join(HERE, "_slab")
os.makedirs(env["LLAMA_MNEME_KV_DIR"], exist_ok=True)

args = [EXE, "-m", MODEL, "-ngl", "0", "-t", "6", "-tb", "12", "-c", str(ctx), "-ub", "512", "-b", "2048",
        "--prio", "-1", "--poll", "0", "-nr", "-lm", "dio", "--moe-ssd-mb", "0", "-np", "1", "--no-webui",
        "--host", "127.0.0.1", "--port", str(PORT)]
log = open(os.path.join(HERE, f"server_{tag}.log"), "w", encoding="utf-8", errors="replace")
proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)


def call(path, body=None, timeout=7200):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


try:
    for _ in range(600):
        try:
            if call("/health", timeout=5).get("status") == "ok":
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("server did not start")

    # Text: llama.cpp docs (prose) then sources (code), in a fixed order.
    files = sorted(glob.glob(os.path.join(LL, "docs", "**", "*.md"), recursive=True))
    files += sorted(glob.glob(os.path.join(LL, "src", "*.cpp")))
    parts = []
    for f in files:
        try:
            parts.append(f"\n\n===== {os.path.relpath(f, LL)} =====\n" + open(f, encoding="utf-8", errors="replace").read())
        except OSError:
            pass
    text = "".join(parts)
    question = ("\n\n===== end of files =====\n\nQuestion: Describe, file by file, what the documents and sources "
                "above are about and how they relate to each other.\nAnswer:")
    target = ctx - N_PREDICT - 64
    q_tok = call("/tokenize", {"content": question})["tokens"]
    toks = call("/tokenize", {"content": text[: target * 6]})["tokens"]
    if len(toks) < target - len(q_tok):
        raise RuntimeError(f"not enough text: {len(toks)} tokens")
    prompt = toks[: target - len(q_tok)] + q_tok

    t0 = time.time()
    res = call("/completion", {"prompt": prompt, "n_predict": N_PREDICT, "temperature": 0.0, "top_k": 1,
                               "ignore_eos": True, "cache_prompt": False, "n_probs": 0})
    wall = time.time() - t0
    out = {"ctx": ctx, "tag": tag, "prompt_tokens": len(prompt), "wall_s": round(wall, 1),
           "timings": res.get("timings"), "content_head": res.get("content", "")[:400],
           "args": args[1:], "env": base_env}
    json.dump(out, open(os.path.join(HERE, f"run_{tag}.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("ctx", "prompt_tokens", "wall_s")}), json.dumps(out["timings"]))
finally:
    proc.terminate()
    try:
        proc.wait(30)
    except Exception:
        proc.kill()
    log.close()
