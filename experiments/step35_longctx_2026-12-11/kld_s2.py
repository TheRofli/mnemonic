"""Quality gate for mnemo-kv changes (MiniCPM5): teacher-forced KLD against dense attention.

128K: step29's "b" set (125K-token prefix of llama.cpp docs/sources with 8 planted notes; 512 eval tokens: 256 held-out
prose + 256 of a summary restating the notes), reference arm_b_dense_gpu.json (dense FP16 KV on the GPU). Step29's flat
scan scored KLD 0.119, PPL +8.0%, top-1 89.1% there.
32K: the last 30,000 tokens of the same prefix (notes 7 and 8 inside) and the same 512 eval tokens; reference: dense FP16
KV on the GPU at 32K (arm dense32, run here). (Step29's own 32K set is built from repo files that changed since.)
Candidate arms: the Vulkan build streaming prompts (-ngl 0 -ub 1024, as the app's PROMPT preset), mnemo-kv env of the
current 128K / 32K Balanced plan (plans_v691) plus the arm's overrides. Usage: python kld_s2.py <arm>[,<arm>...]"""
import json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
S29 = Path(r"D:\Research\moe-ssd-cpu\experiments\step29_m0_selection_2026-12-09")
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step24_v41_scientific_audit")
import bench_deep_kld_audit as B  # noqa: E402
B.PORT = 18141
VK = r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang-vulkan\bin\llama-server.exe"
PLANS = {p["name"]: p for p in json.load(open(HERE / "plans_v691.json", encoding="utf-8-sig"))["plans"]}
COMMON_ENV = {"CUDA_VISIBLE_DEVICES": "", "GGML_VK_VISIBLE_DEVICES": "0", "LLAMA_N_OUTPUTS_MAX": "80"}
BASE = ["-t", "6", "-tb", "12", "--prio", "-1", "--poll", "0", "-nr", "-lm", "dio", "--moe-ssd-mb", "0",
        "-np", "1", "--no-webui", "--host", "127.0.0.1"]
STREAM = ["-ngl", "0", "-ub", "1024", "-b", "2048"]
DENSE_GPU = ["-ngl", "99", "-ot", "exps=CPU", "-fa", "on", "-ub", "512", "-b", "512"]

# arm name -> (context, overrides of the plan's mnemo-kv env); "dense*" arms are references without mnemo-kv
ARMS = {
    "dense32": (32, None),
    "base128": (128, {}),
    "base32": (32, {}),
    "noexp128": (128, {"LLAMA_MNEMO_KV_EXPAND_MAX": "96"}),
    "noexp32": (32, {"LLAMA_MNEMO_KV_EXPAND_MAX": "96"}),
    "cov85_128": (128, {"LLAMA_MNEMO_KV_COV_TARGET": "0.85"}),
    "p64_128": (128, {"LLAMA_MNEMO_KV_MAX_PAGES": "64", "LLAMA_MNEMO_KV_EXPAND_MAX": "112"}),
    "r8_32": (32, {"LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.75", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.50"}),
    "r8_e112_32": (32, {"LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.75", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.50", "LLAMA_MNEMO_KV_EXPAND_MAX": "112", "LLAMA_MNEMO_KV_COV_TARGET": "0.85"}),
    "r8_128": (128, {"LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.75", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.50"}),
    "r8_e112_128": (128, {"LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.75", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.50", "LLAMA_MNEMO_KV_EXPAND_MAX": "112", "LLAMA_MNEMO_KV_COV_TARGET": "0.85"}),
    "r8_strict_32": (32, {"LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.80", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.60"}),
    "r8_strict_128": (128, {"LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.80", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.60"}),
    "base32_gpu": (32, {"LLAMA_MNEMO_KV_GPU": "1", "LLAMA_MNEMO_KV_SPLIT": "0", "LLAMA_KV_GPU_LAYERS": "0"}),
    "base128_gpu": (128, {"LLAMA_MNEMO_KV_GPU": "1", "LLAMA_MNEMO_KV_SPLIT": "0", "LLAMA_KV_GPU_LAYERS": "0"}),
    "r8_strict_128_gpu": (128, {"LLAMA_MNEMO_KV_GPU": "1", "LLAMA_MNEMO_KV_SPLIT": "0", "LLAMA_KV_GPU_LAYERS": "0", "LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.80", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.60"}),
    "r8_e112_128_gpu": (128, {"LLAMA_MNEMO_KV_GPU": "1", "LLAMA_MNEMO_KV_SPLIT": "0", "LLAMA_KV_GPU_LAYERS": "0", "LLAMA_MNEMO_KV_STEP_REUSE": "8", "LLAMA_MNEMO_KV_REUSE_COS": "0.80", "LLAMA_MNEMO_KV_REUSE_MIN_COS": "0.60", "LLAMA_MNEMO_KV_EXPAND_MAX": "112", "LLAMA_MNEMO_KV_COV_TARGET": "0.85"}),
}


def load_arm(p):
    a = json.load(open(p))
    a["dists"] = [{int(k): v for k, v in dd.items()} for dd in a["dists"]]
    return a


def tokens():
    d = json.load(open(S29 / "m0_kld128b_tokens_in.json"))
    return d["prefix"], d["eval"], d["n_a"]


def run_arm(name):
    ctx_k, over = ARMS[name]
    prefix, ev, n_a = tokens()
    if ctx_k == 32:
        prefix = prefix[:1] + prefix[-30000:]          # keep the BOS
    ctx = 131072 if ctx_k == 128 else 32768
    plan = "M128_ram" if ctx_k == 128 else "M32_ram"
    out_path = HERE / f"kld_arm_{name}.json"
    if not out_path.exists():
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_VK", "KMP_", "OMP_"))}
        env.update(COMMON_ENV)
        if over is None:
            args = DENSE_GPU
        elif name.endswith("_gpu"):
            args = ["-ngl", "99", "-ot", "exps=CPU", "-nkvo", "-fa", "on", "-ub", "512", "-b", "2048"]
            env.update({k: v for k, v in PLANS[plan]["env"].items() if k.startswith("LLAMA_MNEMO_KV")})
            env.update(over)
        else:
            args = STREAM
            # mnemo-kv only, as step29 (expert tail-skip off: the KLD measures the KV approximation alone)
            env.update({k: v for k, v in PLANS[plan]["env"].items() if k.startswith("LLAMA_MNEMO_KV")})
            env.update(over)
        for kv in filter(None, os.environ.get("KLD_ENV", "").split(";")):   # engine-wide extras, K=V;K=V
            k, v = kv.split("=", 1); env[k] = v
        cmd = [VK, "-m", str(B.MODEL_MC), "-c", str(ctx), *args, *BASE, "--port", str(B.PORT)]
        log_path = HERE / f"kld_{name}.log"
        log_f = open(log_path, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            B.wait_server(proc, timeout=300)
            req = {"n_predict": 1, "temperature": 0.0, "seed": 42, "n_probs": 128, "ignore_eos": True, "cache_prompt": True}
            t0 = time.perf_counter()
            r0 = B.http_post("/completion", dict(req, prompt=prefix), timeout=14400)
            prefill_s = time.perf_counter() - t0
            dists, top1s = [], []
            d, t = B.extract_top_probs(r0); dists.append(d); top1s.append(t)
            cur = list(prefix)
            t1 = time.perf_counter()
            for i in range(1, len(ev)):
                cur.append(ev[i - 1])
                d, t = B.extract_top_probs(B.http_post("/completion", dict(req, prompt=cur), timeout=900))
                dists.append(d); top1s.append(t)
            step_ms = (time.perf_counter() - t1) * 1000 / max(1, len(ev) - 1)
        finally:
            proc.terminate()
            try: proc.wait(timeout=30)
            except Exception: proc.kill()
            log_f.close()
        live = re.findall(r"avgP=([\d.]+) cov_exp=(\d+) cov_warn=(\d+) uncov=([\d.]+)/([\d.]+)",
                          log_path.read_text(encoding="utf-8", errors="ignore"))
        json.dump({"arm": name, "ctx_size": ctx, "prefix_toks": len(prefix), "prefill_tps": round(len(prefix) / prefill_s, 1),
                   "tf_step_ms": round(step_ms, 1), "kv_live": live[-1] if live else None, "env": over,
                   "dists": [{str(k): v for k, v in dd.items()} for dd in dists], "top1s": top1s}, open(out_path, "w"))
    if over is None:
        print(f"{name}: reference written", flush=True)
        return
    cand = load_arm(out_path)
    cand.setdefault("steady_tg_tps", round(1000.0 / cand["tf_step_ms"], 2) if cand.get("tf_step_ms") else 0.0)
    cand.setdefault("kv_summary", None)
    ref = load_arm(S29 / "arm_b_dense_gpu.json") if ctx_k == 128 else load_arm(HERE / "kld_arm_dense32.json")
    s = B.summarize_vs_ref(ref, cand, ev, n_a)
    s = {"arm": name, "ctx": ctx_k, "env": over, "kld": s["kld_all"]["mean"], "kld_p95": s["kld_all"]["p95"],
         "kld_text": s["kld_text_a"]["mean"], "kld_retrieval": s["kld_retrieval_b"]["mean"], "ppl_delta_pct": s["ppl_delta_pct"],
         "top1_pct": s["top1_all_pct"], "avgP": (cand.get("kv_live") or [None])[0], "tf_step_ms": cand.get("tf_step_ms"),
         "prefill_tps": cand.get("prefill_tps")}
    with open(HERE / "kld_s2.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s), flush=True)


if __name__ == "__main__":
    for a in sys.argv[1].split(","):
        run_arm(a)
    print("DONE", flush=True)
