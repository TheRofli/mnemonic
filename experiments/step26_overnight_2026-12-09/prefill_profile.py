"""
step26 / P0 — where does prefill time go? pp rate at depth 0 vs depth 8K (attention share),
threads-batch, ubatch, repack, OMP build, KV type, SSD mode. MiniCPM5 Q4_K_exps. Identical tokens for every config.
Metrics from llama-server timings (prompt_n, prompt_ms). One run per config (screening); repeat winners later.
"""
import json, sys, time
from common26 import *
PORT = 11483
JL = OUT / "prefill_profile.jsonl"
BASE = ["-c", "12288", "-t", "6", "--prio", "-1", "-lm", "dio", "-fa", "on"]
def cfg(name, extra, build="noomp", env=None, ssd=0):
    return (name, build, env or {}, BASE + ["--moe-ssd-mb", str(ssd)] + extra)
CONFIGS = [
    cfg("tb6_ub512",        ["-tb", "6",  "-ub", "512",  "-b", "2048", "-nr", "--poll", "0"]),
    cfg("tb8_ub512",        ["-tb", "8",  "-ub", "512",  "-b", "2048", "-nr", "--poll", "0"]),
    cfg("tb16_ub512",       ["-tb", "16", "-ub", "512",  "-b", "2048", "-nr", "--poll", "0"]),
    cfg("tb8_ub2048",       ["-tb", "8",  "-ub", "2048", "-b", "2048", "-nr", "--poll", "0"]),
    cfg("tb8_ub2048_repack",["-tb", "8",  "-ub", "2048", "-b", "2048", "--poll", "0"]),
    cfg("tb8_ub2048_omp",   ["-tb", "8",  "-ub", "2048", "-b", "2048", "-nr"], build="clang", env={"KMP_BLOCKTIME": "1"}),
    cfg("tb8_ub2048_kvq",   ["-tb", "8",  "-ub", "2048", "-b", "2048", "-nr", "--poll", "0", "-ctk", "q8_0", "-ctv", "q4_0"]),
    cfg("ssd4600_tb8_ub512",  ["-tb", "8", "-ub", "512",  "-b", "2048", "-nr", "--poll", "0"], ssd=4600),
    cfg("ssd4600_tb8_ub2048", ["-tb", "8", "-ub", "2048", "-b", "2048", "-nr", "--poll", "0"], ssd=4600),
    cfg("ssd4600_tb8_ub4096", ["-tb", "8", "-ub", "4096", "-b", "4096", "-nr", "--poll", "0"], ssd=4600),
]
def pp(port, ids):
    r = post(port, "/completion", {"prompt": ids, "n_predict": 1, "temperature": 0.0, "cache_prompt": True})
    t = r["timings"]; return {"n": t["prompt_n"], "ms": round(t["prompt_ms"], 1), "tps": round(t["prompt_per_second"], 2)}
def main():
    sel = set(sys.argv[1:])
    corpus = corpus_text()
    with Server(BASE + ["--moe-ssd-mb", "0", "-nr"], PORT, log=OUT / "_pp_tok.log") as s:
        ids = post(PORT, "/tokenize", {"content": corpus[:60000], "add_special": True})["tokens"][:11000]
    for name, build, env, args in CONFIGS:
        if sel and name not in sel: continue
        try:
            with Server(args, PORT, env_extra=env, build=build, log=OUT / f"_pp_{name}.log") as s:
                r = {"cfg": name, "build": build, "args": args, "env": env, "load_ready_s": s.ready_s}
                r["d0_2048"] = pp(PORT, ids[:2048])
                r["fill_2048_8192"] = pp(PORT, ids[:8192])
                r["d8k_2048"] = pp(PORT, ids[:10240])
                r["attn_slowdown_8k"] = round(r["d0_2048"]["tps"] / max(0.01, r["d8k_2048"]["tps"]), 3)
        except Exception as e:
            r = {"cfg": name, "error": str(e)}
        append_jsonl(JL, r)
        print(json.dumps(r), flush=True)
if __name__ == "__main__":
    main()
