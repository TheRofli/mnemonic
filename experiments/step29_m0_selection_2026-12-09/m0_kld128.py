"""M0b quality gate at 128K: teacher-forced deep-position KLD, MiniCPM5, three arms in the Vulkan build.

  dense_gpu   dense FP16 KV on the GPU (-ngl 99 -ot exps=CPU -fa on): the reference
  mkv_cpu     mneme-kv Balanced as the app runs it at 128K (PROMPT streaming, ub 1024), CPU page selection
  mkv_gpu     same, page selection with GPU-style numerics (MNEME_KV_SELECT_EXACT=1)

Control first: dense_gpu at 32K on the 32K prefix, against the CPU dense arm of m0_kld.py (arm_dense_fp16.json),
to bound how much the GPU reference itself differs from a CPU reference.
Same harness as m0_kld.py (step24 prefix builder with three planted notes, 64 text + 64 retrieval tokens).
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step24_v41_scientific_audit")
import bench_deep_kld_audit as B  # noqa: E402

B.PORT = 18133
VK = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-server.exe"
plans = json.load(open(r"D:\Research\moe-ssd-cpu\experiments\step27_vram_2026-12-09\preset_plans_v681.json"))["plans"]
MKV = {k: v for k, v in next(p for p in plans if p["name"] == "M128k_p3")["env"].items() if k.startswith("LLAMA_MNEME_KV")}
MKV["LLAMA_MNEME_KV_DIR"] = r"D:\mnemonic-models\_mneme_kv_m0"   # the app's 128K plan keeps 20% of pages in RAM, the rest on NVMe
os.makedirs(MKV["LLAMA_MNEME_KV_DIR"], exist_ok=True)
COMMON_ENV = {"CUDA_VISIBLE_DEVICES": "", "GGML_VK_VISIBLE_DEVICES": "0", "LLAMA_N_OUTPUTS_MAX": "80"}
BASE = ["-t", "6", "-tb", "12", "--prio", "-1", "--poll", "0", "-nr", "-lm", "dio", "--moe-ssd-mb", "0",
        "-np", "1", "--no-webui", "--host", "127.0.0.1"]
DENSE_GPU = (["-ngl", "99", "-ot", "exps=CPU", "-fa", "on", "-ub", "512", "-b", "512"], {})
STREAM = ["-ngl", "0", "-ub", "1024", "-b", "2048"]


def _load(p):
    a = json.load(open(p))
    a["dists"] = [{int(k): v for k, v in dd.items()} for dd in a["dists"]]
    return a


def post_retry(path, body, timeout):
    for attempt in range(4):
        try:
            return B.http_post(path, body, timeout=timeout)
        except Exception as e:
            print(f"   retry {attempt + 1} after {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    return B.http_post(path, body, timeout=timeout)


def run_arm(name, ctx, args, env_extra, prefix_ids, eval_ids):
    cache = HERE / f"arm_{name}.json"
    if cache.exists():
        return _load(cache)
    env = {k: v for k, v in os.environ.items()
           if not (k.startswith("LLAMA_MNEME_KV") or k.startswith("LLAMA_MOE_") or k.startswith("MNEME_KV_"))}
    env.update(COMMON_ENV)
    env.update(env_extra)
    cmd = [VK, "-m", str(B.MODEL_MC), "-c", str(ctx), *args, *BASE, "--port", str(B.PORT)]
    log_path = HERE / f"kld_{name}.log"
    log_f = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    try:
        B.wait_server(proc, timeout=240)
        req = {"n_predict": 1, "temperature": 0.0, "seed": 42, "n_probs": 128, "ignore_eos": True, "cache_prompt": True}
        t0 = time.perf_counter()
        r0 = B.http_post("/completion", dict(req, prompt=prefix_ids), timeout=10800)
        prefill_s = time.perf_counter() - t0
        dists, top1s = [], []
        d, t = B.extract_top_probs(r0)
        dists.append(d); top1s.append(t)
        cur = list(prefix_ids)
        for i in range(1, len(eval_ids)):
            cur.append(eval_ids[i - 1])
            d, t = B.extract_top_probs(post_retry("/completion", dict(req, prompt=cur), timeout=600))
            dists.append(d); top1s.append(t)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        log_f.close()
    live = re.findall(r"avgP=([\d.]+) cov_exp=(\d+) cov_warn=(\d+) uncov=([\d.]+)/([\d.]+)",
                      log_path.read_text(encoding="utf-8", errors="ignore"))
    out = {"arm": name, "ctx_size": ctx, "prefix_toks": len(prefix_ids), "prefill_tps": round(len(prefix_ids) / prefill_s, 1),
           "steady_tg_tps": 0.0, "tf_step_ms": 0.0, "kv_live": live[-1] if live else None, "kv_summary": None,
           "args": cmd[1:], "env": {k: v for k, v in env_extra.items()},
           "dists": [{str(k): v for k, v in dd.items()} for dd in dists], "top1s": top1s}
    json.dump(out, open(cache, "w"))
    print(f"   {name}: prefill {out['prefill_tps']} tok/s, kv {out['kv_live']}", flush=True)
    return _load(cache)


def compare(pairs, res, eval_ids, n_a, out_name, tok_name):
    per_tok = {}
    with open(HERE / out_name, "w", encoding="utf-8") as f:
        for ref, cand in pairs:
            s = {"ref": ref, **B.summarize_vs_ref(res[ref], res[cand], eval_ids, n_a)}
            f.write(json.dumps(s) + "\n")
            print(json.dumps({k: s[k] for k in ("ref", "arm", "kld_all", "top1_all_pct", "ppl_delta_pct", "prefill_tps")}), flush=True)
            per_tok[f"{ref}|{cand}"] = [B.compute_kld_pair(res[ref]["dists"][i], res[cand]["dists"][i], tid)[0]
                                        for i, tid in enumerate(eval_ids)]
    json.dump({"n_a": n_a, "eval_ids": eval_ids, "kl": per_tok}, open(HERE / tok_name, "w"))


def prepare(target):
    corpus = B.build_non_repetitive_corpus()
    prefix_txt, eval_a, eval_b = B.build_eval_sequence(corpus, target)
    prefix_ids, a_ids, b_ids = B.tokenize_with_server(prefix_txt, eval_a, eval_b, target)
    return prefix_ids, a_ids + b_ids, len(a_ids)


def main():
    # 1. control at 32K: GPU dense reference vs the CPU dense reference of m0_kld.py
    p32, e32, n32 = prepare(26000)
    print(f"32K control: prefix={len(p32)} eval={len(e32)}", flush=True)
    res32 = {"dense_fp16": _load(HERE / "arm_dense_fp16.json"),
             "dense_gpu32": run_arm("dense_gpu32", 32768, *DENSE_GPU, p32, e32)}
    compare([("dense_fp16", "dense_gpu32")], res32, e32, n32, "m0_kld_ref_control.jsonl", "m0_kld_ref_control_tokens.json")

    # 2. 128K
    p128, e128, n128 = prepare(125000)
    print(f"128K: prefix={len(p128)} eval={len(e128)}", flush=True)
    res = {}
    res["dense_gpu"] = run_arm("dense_gpu128", 131072, *DENSE_GPU, p128, e128)
    res["mkv_cpu"] = run_arm("mkv_cpu128", 131072, STREAM, dict(MKV), p128, e128)
    res["mkv_gpu"] = run_arm("mkv_gpu128", 131072, STREAM, dict(MKV, MNEME_KV_SELECT_EXACT="1"), p128, e128)
    compare([("dense_gpu", "mkv_cpu"), ("dense_gpu", "mkv_gpu"), ("mkv_cpu", "mkv_gpu")], res, e128, n128,
            "m0_kld128.jsonl", "m0_kld128_tokens.json")


if __name__ == "__main__":
    main()
