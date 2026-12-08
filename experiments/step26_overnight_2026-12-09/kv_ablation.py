"""
step26 / P0a — KV ablation: separate (1) mneme-kv attention-kernel error from (2) KV quantization error.
Pre-registered criteria (2026-12-09, before any run):
  C1 noise floor  : llama_fp16_repeat vs llama_fp16 mean KLD  -> expected ~0 (<1e-4).
  C2 kernel error : mneme_fp16_dense KLD > 1e-3  => bug/approximation in mneme-kv attention path.
  C3 quant error  : mneme_k8v4_dense KLD > 2x llama_q8k_q4v KLD => bug in mneme-kv quantization path;
                    otherwise the 0.05 KLD is a property of K8/V4 at depth (PR #7412 short-ctx numbers do not transfer).
  C4 hadamard     : had1 vs had0 identical to 5 decimals => flag not applied in dense path.
Same prefix/eval tokens as step24 deep-KLD audit (16K depth), MiniCPM5 Q4_K_exps Full-RAM (-lm dio --moe-ssd-mb 0).
Threads raised to -t 6 -tb 14 for wall-clock (all arms identical). Reference = arm 0.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step24_v41_scientific_audit")
import bench_deep_kld_audit as B

OUT = Path(r"D:\Research\moe-ssd-cpu\experiments\step26_overnight_2026-12-09")
B.OUT_DIR = OUT
B.SLAB_DIR = Path(r"D:\mnemonic-models\_step26_slab")
B.PORT = 11481

_orig_popen = B.subprocess.Popen
EXTRA = {"args": []}
def _popen(cmd, *a, **k):
    cmd = list(cmd)
    # raise threads for wall-clock; identical across arms
    for i, x in enumerate(cmd):
        if x == "-t": cmd[i+1] = "6"
        if x == "-tb": cmd[i+1] = "14"
    if "-fa" in cmd:
        pass
    if "off" in EXTRA["args"] and "-fa" in cmd:
        i = cmd.index("-fa"); del cmd[i:i+2]
    cmd += EXTRA["args"]
    return _orig_popen(cmd, *a, **k)
B.subprocess.Popen = _popen

DENSE = {"LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_RAM_FRAC": "1.00", "LLAMA_MNEME_KV_DENSE_THRESH": "999999"}
ARMS = [
    ("llama_fp16",        {}, []),
    ("llama_fp16_repeat", {}, []),
    ("llama_q8k_q4v",     {}, ["-ctk", "q8_0", "-ctv", "q4_0"]),
    ("llama_q8k_q8v",     {}, ["-ctk", "q8_0", "-ctv", "q8_0"]),
    ("mneme_fp16_dense",  {**DENSE}, []),
    ("mneme_q8_dense",    {**DENSE, "LLAMA_MNEME_KV_QUANT": "q8_0"}, []),
    ("mneme_k8v4_dense",  {**DENSE, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_HADAMARD": "0"}, []),
    ("mneme_k8v4_dense_had1", {**DENSE, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_HADAMARD": "1"}, []),
    # gold references added after C2 fired (mneme fp16 dense KLD 0.027 vs llama fp16+FA): is the FA reference itself lossy?
    ("llama_f32_nofa",    {}, ["-fa", "off", "-ctk", "f32", "-ctv", "f32"]),
    ("llama_f16_nofa",    {}, ["-fa", "off"]),
    # step26 prefill-only expert tail-skip (new LLAMA_MOE_TAIL_PREFILL_ONLY, step26 build); control = same build, no skip
    ("s26_mneme_q8_dense", {**DENSE, "LLAMA_MNEME_KV_QUANT": "q8_0"}, [], "step26"),
    ("s26_mneme_q8_prefillskip_p085", {**DENSE, "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8",
                                       "LLAMA_MOE_NORM_K2": "16", "LLAMA_MOE_TAIL_PREFILL_ONLY": "1"}, [], "step26"),
    ("s26_mneme_q8_prefillskip_p075", {**DENSE, "LLAMA_MNEME_KV_QUANT": "q8_0", "LLAMA_MOE_TAIL_TOPP": "0.75", "LLAMA_MOE_TAIL_MIN_K": "6",
                                       "LLAMA_MOE_NORM_K2": "16", "LLAMA_MOE_TAIL_PREFILL_ONLY": "1"}, [], "step26"),
]

def main():
    only = set(sys.argv[1:])
    corpus = B.build_non_repetitive_corpus()
    prefix_txt, ea, eb = B.build_eval_sequence(corpus, 13800)
    p_ids, a_ids, b_ids = B.tokenize_with_server(prefix_txt, ea, eb, 13800)
    eval_ids = a_ids + b_ids; n_a = len(a_ids)
    print(f"prefix={len(p_ids)} eval={len(eval_ids)}", flush=True)
    raw_dir = OUT / "kv_ablation_raw"; raw_dir.mkdir(exist_ok=True)
    jl = OUT / "kv_ablation.jsonl"
    ref = None
    for arm in ARMS:
        name, env, args = arm[0], arm[1], arm[2]
        B.SRV_NOOMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp") / ("build-step26" if len(arm) > 3 else "build-mnemo-noomp") / "bin" / "llama-server.exe"
        if only and name not in only and name != "llama_fp16":
            continue
        rawp = raw_dir / f"{name}.json"
        if rawp.exists():
            res = json.loads(rawp.read_text())
            res["dists"] = [{int(k): v for k, v in d.items()} for d in res["dists"]]
        else:
            EXTRA["args"] = args
            t0 = time.time()
            res = B.run_arm(name, 16384, env, p_ids, eval_ids, n_a, OUT / f"_kv_ablation_{name}.log")
            res["wall_s"] = round(time.time() - t0, 1)
            rawp.write_text(json.dumps(res))
        if ref is None:
            ref = res
        s = B.summarize_vs_ref(ref, res, eval_ids, n_a)
        s["extra_args"] = args; s["env"] = env; s["wall_s"] = res.get("wall_s")
        with open(jl, "a", encoding="utf-8") as f:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"[{name}] KLD={s['kld_all']['mean']:.5f} (text {s['kld_text_a']['mean']:.5f} retr {s['kld_retrieval_b']['mean']:.5f}) "
              f"top1={s['top1_all_pct']}% dPPL={s['ppl_delta_pct']}% tg={s['steady_tg_tps']} step={s['tf_step_ms']}ms pp={s['prefill_tps']} wall={res.get('wall_s')}", flush=True)

if __name__ == "__main__":
    main()
