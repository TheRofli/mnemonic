"""M0 quality gate: teacher-forced deep-position KLD at 32K (MiniCPM5), three arms.

  dense_fp16   llama.cpp dense FP16 KV, flash attention (reference)
  mkv_cpu      mneme-kv Balanced as the app runs it (Q8 index, hierarchical >= 32K, fast_exp)
  mkv_gpu      same, page selection with GPU-style numerics (MNEME_KV_SELECT_EXACT=1:
               flat exact FP32 scores from the FP16 index, std::exp)

Same prefix (~26K tokens with three planted notes) and the same 128 eval tokens
(64 text + 64 retrieval) as experiments/step24 bench_deep_kld_audit.py; experts lossless in every arm.
Writes m0_kld.jsonl (one line per arm comparison) and m0_kld_tokens.json (per-token KL).
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step24_v41_scientific_audit")
import bench_deep_kld_audit as B  # noqa: E402

B.PORT = 18131
plans = json.load(open(r"D:\Research\moe-ssd-cpu\experiments\step27_vram_2026-12-09\preset_plans_v681.json"))["plans"]
MKV = {k: v for k, v in next(p for p in plans if p["name"] == "M_cpu")["env"].items() if k.startswith("LLAMA_MNEME_KV")}

ARMS = [
    ("dense_fp16", {}),
    ("mkv_cpu", dict(MKV)),
    ("mkv_gpu", dict(MKV, MNEME_KV_SELECT_EXACT="1")),
]
CTX, TARGET = 32768, 26000


def post_retry(path, body, timeout):
    for attempt in range(4):
        try:
            return B.http_post(path, body, timeout=timeout)
        except Exception as e:  # connection hiccups: wait and retry the same request
            print(f"   retry {attempt + 1} after {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    return B.http_post(path, body, timeout=timeout)


def _load(p):
    a = json.load(open(p))
    a["dists"] = [{int(k): v for k, v in dd.items()} for dd in a["dists"]]
    return a


def run_arm(name, env_extra, prefix_ids, eval_ids):
    cache = HERE / f"arm_{name}.json"
    if cache.exists():
        return _load(cache)
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("LLAMA_MNEME_KV") or k.startswith("LLAMA_MOE_") or k.startswith("MNEME_KV_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(env_extra)
    cmd = [str(B.SRV_NOOMP), "-m", str(B.MODEL_MC), "-ngl", "0", "-t", "6", "-tb", "12", "-c", str(CTX),
           "-ub", "512", "-b", "512", "--prio", "-1", "--poll", "0", "-nr", "-lm", "dio", "--moe-ssd-mb", "0",
           "-np", "1", "--no-webui", "--host", "127.0.0.1", "--port", str(B.PORT)]
    if env.get("LLAMA_MNEME_KV") != "1":
        cmd += ["-fa", "on"]
    log_path = HERE / f"kld_{name}.log"
    log_f = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        B.wait_server(proc, timeout=180)
        req = {"n_predict": 1, "temperature": 0.0, "seed": 42, "n_probs": 128, "ignore_eos": True, "cache_prompt": True}
        t0 = time.perf_counter()
        r0 = B.http_post("/completion", dict(req, prompt=prefix_ids), timeout=7200)
        prefill_s = time.perf_counter() - t0
        dists, top1s = [], []
        d, t = B.extract_top_probs(r0)
        dists.append(d); top1s.append(t)
        cur = list(prefix_ids)
        for i in range(1, len(eval_ids)):
            cur.append(eval_ids[i - 1])
            d, t = B.extract_top_probs(post_retry("/completion", dict(req, prompt=cur), timeout=300))
            dists.append(d); top1s.append(t)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        log_f.close()
    live = re.findall(r"avgP=([\d.]+) cov_exp=(\d+) cov_warn=(\d+) uncov=([\d.]+)/([\d.]+)",
                      log_path.read_text(encoding="utf-8", errors="ignore"))
    out = {"arm": name, "ctx_size": CTX, "prefix_toks": len(prefix_ids), "prefill_tps": round(len(prefix_ids) / prefill_s, 1),
           "steady_tg_tps": 0.0, "tf_step_ms": 0.0, "kv_live": live[-1] if live else None, "kv_summary": None,
           "dists": [{str(k): v for k, v in dd.items()} for dd in dists], "top1s": top1s}
    json.dump(out, open(cache, "w"))
    return _load(cache)


def main():
    corpus = B.build_non_repetitive_corpus()
    prefix_txt, eval_a, eval_b = B.build_eval_sequence(corpus, TARGET)
    prefix_ids, a_ids, b_ids = B.tokenize_with_server(prefix_txt, eval_a, eval_b, TARGET)
    eval_ids, n_a = a_ids + b_ids, len(a_ids)
    print(f"prefix={len(prefix_ids)} eval_text={n_a} eval_retrieval={len(b_ids)}", flush=True)
    res = {}
    for name, env_extra in ARMS:
        print(f"-> {name}", flush=True)
        res[name] = run_arm(name, env_extra, prefix_ids, eval_ids)
    out = HERE / "m0_kld.jsonl"
    per_tok = {}
    with open(out, "w", encoding="utf-8") as f:
        for ref, cand in (("dense_fp16", "mkv_cpu"), ("dense_fp16", "mkv_gpu"), ("mkv_cpu", "mkv_gpu")):
            s = B.summarize_vs_ref(res[ref], res[cand], eval_ids, n_a)
            s = {"ref": ref, **s}
            f.write(json.dumps(s) + "\n")
            print(json.dumps({k: s[k] for k in ("ref", "arm", "kld_all", "top1_all_pct", "ppl_delta_pct", "prefill_tps", "kv_live")}), flush=True)
            per_tok[f"{ref}|{cand}"] = [B.compute_kld_pair(res[ref]["dists"][i], res[cand]["dists"][i], tid)[0]
                                        for i, tid in enumerate(eval_ids)]
    json.dump({"n_a": n_a, "eval_ids": eval_ids, "kl": per_tok}, open(HERE / "m0_kld_tokens.json", "w"))


if __name__ == "__main__":
    main()
