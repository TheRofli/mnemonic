import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Research\moe-ssd-cpu")
BIN_DIR = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin"
COMP = str(BIN_DIR / "llama-completion.exe")
PPL = str(BIN_DIR / "llama-perplexity.exe")
MODEL = r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"
CORPUS = str(ROOT / "experiments" / "step12_qwen4_opt" / "eval_kld_corpus.txt")
OUT_DIR = ROOT / "experiments" / "step17_v6_phase_b1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
KLD_BASE = str(OUT_DIR / "minicpm5_c2_kld_base.kld")

PROMPTS = {
    "prose": "Explain in thorough technical detail how modern NVMe SSD queues, Direct I/O bypassing the OS page cache, and per-layer LFU caching work together to serve Mixture-of-Experts language models on consumer desktop CPUs.",
    "code": "Write a complete, production-quality C++20 lock-free ring buffer with cache-line padding, memory-order acquire/release semantics, and a short unit test verifying single-producer single-consumer throughput.",
}

def make_env(extra=None):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LLAMA_MOE_SSD_STATS"] = "1"
    # Clean any inherited overrides
    for k in [
        "LLAMA_MOE_SSD_MB", "LLAMA_MOE_NORM_K2", "LLAMA_MOE_TAIL_TAU",
        "LLAMA_MOE_TAIL_TOPP", "LLAMA_MOE_TAIL_MIN_K", "LLAMA_MOE_SSD_PREFILL_QD",
        "LLAMA_MOE_SSD_ADAPTIVE_MTP", "LLAMA_MNEME_KV"
    ]:
        env.pop(k, None)
    if extra:
        env.update(extra)
    return env

def run_comp(extra_args, extra_env=None, prompt=None, prompt_file=None, n_predict=192):
    cmd = [
        COMP, "-m", MODEL, "-ngl", "0", "-t", "4", "-nr",
        "--prio", "-1", "--poll", "50", "--temp", "0", "--seed", "42",
        "-no-cnv", "--no-display-prompt", "--simple-io", "-n", str(n_predict),
    ] + extra_args
    if prompt_file:
        cmd += ["-f", prompt_file]
    else:
        cmd += ["-p", prompt or PROMPTS["prose"]]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, env=make_env(extra_env), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"llama-completion failed rc={proc.returncode}:\n{proc.stderr[-1500:]}")
    out_text = proc.stdout
    err = proc.stderr

    sha = hashlib.sha256(out_text.encode("utf-8")).hexdigest()[:16]
    m_pp = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([\d.]+)\s*tokens per second", err)
    m_tg = re.search(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*([\d.]+)\s*tokens per second", err)
    m_ts = re.search(r"\[moe-tail-skip\].*?avg_k=([\d.]+)\s*/\s*(\d+)\s*\(pruned=([\d.]+)%", err)
    m_st = re.search(r"\[moe-ssd STATS\].*?hit\+pf=([\d.]+)%.*?decode_SSD=([\d.]+).*?decode_wait=([\d.]+).*?prefill_SSD=([\d.]+)\s*GiB\s*\(wait=([\d.]+)\s*ms", err)

    res = {
        "wall_s": round(wall, 3),
        "sha256_16": sha,
        "pp_ms": float(m_pp.group(1)) if m_pp else None,
        "pp_toks": int(m_pp.group(2)) if m_pp else None,
        "pp_tps": float(m_pp.group(3)) if m_pp else None,
        "tg_ms": float(m_tg.group(1)) if m_tg else None,
        "tg_toks": int(m_tg.group(2)) if m_tg else None,
        "tg_tps": float(m_tg.group(3)) if m_tg else None,
        "avg_k": float(m_ts.group(1)) if m_ts else None,
        "pruned_pct": float(m_ts.group(3)) if m_ts else None,
        "hit_pf_pct": float(m_st.group(1)) if m_st else None,
        "decode_ssd_mib_t": float(m_st.group(2)) if m_st else None,
        "decode_wait_ms": float(m_st.group(3)) if m_st else None,
        "prefill_ssd_gib": float(m_st.group(4)) if m_st else None,
        "prefill_wait_ms": float(m_st.group(5)) if m_st else None,
    }
    return res

def run_kld(label, extra_args=None, extra_env=None, build_base=False):
    cmd = [
        PPL, "-m", MODEL, "-f", CORPUS, "-ngl", "0", "-t", "6", "-nr",
        "-c", "512", "--chunks", "8",
    ]
    if build_base:
        cmd += ["--kl-divergence-base", KLD_BASE]
    else:
        cmd += ["--kl-divergence-base", KLD_BASE, "--kl-divergence"]
    if extra_args:
        cmd += extra_args
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, env=make_env(extra_env), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed ({label}) rc={proc.returncode}:\n{proc.stderr[-1500:]}")
    txt = proc.stdout + "\n" + proc.stderr
    m_ppl = re.search(r"(?:Final estimate:\s*PPL\s*=\s*|Mean\s+PPL\(Q\):\s*)([\d.]+)", txt)
    m_kld = re.search(r"Mean\s+KLD:\s*([\d.]+)", txt)
    m_p99 = re.search(r"99\.0% quantile:\s*([\d.]+)", txt)
    m_top1 = re.search(r"Same top p:\s*([\d.]+)%", txt)
    m_ts = re.search(r"\[moe-tail-skip\].*?avg_k=([\d.]+)\s*/\s*(\d+)\s*\(pruned=([\d.]+)%", txt)
    return {
        "label": label,
        "wall_s": round(wall, 2),
        "ppl": float(m_ppl.group(1)) if m_ppl else None,
        "mean_kld": float(m_kld.group(1)) if m_kld else None,
        "p99_kld": float(m_p99.group(1)) if m_p99 else None,
        "same_top1_pct": float(m_top1.group(1)) if m_top1 else None,
        "avg_k": float(m_ts.group(1)) if m_ts else None,
        "pruned_pct": float(m_ts.group(3)) if m_ts else None,
    }

def main():
    results = {"model": MODEL, "corpus": CORPUS}

    print("=== 1. Bit-Exactness Check (Lossless Full-RAM vs mnemo 4600 MiB) ===", flush=True)
    r_full = run_comp(["-c", "2048"], n_predict=128)
    r_ssd  = run_comp(["-c", "2048", "--moe-ssd-mb", "4600"], n_predict=128)
    bit_exact = (r_full["sha256_16"] == r_ssd["sha256_16"])
    print(f"Full-RAM: {r_full['tg_tps']} tok/s sha={r_full['sha256_16']} | SSD 4600M: {r_ssd['tg_tps']} tok/s sha={r_ssd['sha256_16']} | BIT-EXACT={bit_exact}", flush=True)
    results["bit_exactness"] = {"full_ram": r_full, "ssd_4600": r_ssd, "match": bit_exact}
    assert bit_exact, "BIT-EXACTNESS FAILED!"

    print("\n=== 2. KLD Quality Audit (4,096 tokens): Static top-12 vs Dynamic Tail-Skip ===", flush=True)
    if not Path(KLD_BASE).exists():
        base_r = run_kld("ref_top16_c2", build_base=True)
        print(f"BASE ref_top16_c2: PPL={base_r['ppl']} ({base_r['wall_s']}s)", flush=True)
    else:
        base_r = {"label": "ref_top16_c2", "cached": True}

    kld_configs = [
        ("static_top12_k2_16", ["--override-kv", "minicpm5_moe.expert_used_count=int:12"], {"LLAMA_MOE_NORM_K2": "16"}),
        ("tail_topp0.90_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("tail_topp0.85_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("tail_topp0.80_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.80", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("tail_topp0.75_min6", [], {"LLAMA_MOE_TAIL_TOPP": "0.75", "LLAMA_MOE_TAIL_MIN_K": "6"}),
        ("tail_tau0.50_min8",  [], {"LLAMA_MOE_TAIL_TAU": "0.50",  "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("tail_tau0.60_min8",  [], {"LLAMA_MOE_TAIL_TAU": "0.60",  "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("tail_tau0.70_min8",  [], {"LLAMA_MOE_TAIL_TAU": "0.70",  "LLAMA_MOE_TAIL_MIN_K": "8"}),
    ]
    kld_rows = []
    for name, args, env in kld_configs:
        kr = run_kld(name, args, env, build_base=False)
        kld_rows.append(kr)
        print(f"  {name:22s}: PPL={kr['ppl']} KLD={kr['mean_kld']} p99={kr['p99_kld']} Top1={kr['same_top1_pct']}% avg_k={kr['avg_k']} ({kr['wall_s']}s)", flush=True)
    results["kld_base"] = base_r
    results["kld_audit"] = kld_rows

    print("\n=== 3. Live Decode Speed (Full-RAM, 4600 MiB SSD, 3100 MiB SSD) ===", flush=True)
    speed_configs = [
        ("lossless_top16", [], {}),
        ("static_top12_k2_16", ["--override-kv", "minicpm5_moe.expert_used_count=int:12"], {"LLAMA_MOE_NORM_K2": "16"}),
        ("tail_topp0.85_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("tail_topp0.80_min8", [], {"LLAMA_MOE_TAIL_TOPP": "0.80", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("tail_tau0.60_min8",  [], {"LLAMA_MOE_TAIL_TAU": "0.60",  "LLAMA_MOE_TAIL_MIN_K": "8"}),
    ]
    speed_rows = []
    for tier_name, tier_args in [("full_ram", []), ("ssd_4600", ["--moe-ssd-mb", "4600"]), ("ssd_3100", ["--moe-ssd-mb", "3100"])]:
        for cname, cargs, cenv in speed_configs:
            r = run_comp(["-c", "2048"] + tier_args + cargs, cenv, n_predict=192)
            row = {"tier": tier_name, "config": cname, **r}
            speed_rows.append(row)
            print(f"  [{tier_name:8s}] {cname:20s}: tg={r['tg_tps']:5.2f} tok/s | avg_k={r['avg_k']} | hit+pf={r['hit_pf_pct']} | wait={r['decode_wait_ms']}", flush=True)
    results["decode_speed"] = speed_rows

    print("\n=== 4. Long-Prompt Prefill (4,096 tok) on 3100 MiB SSD: QD=2 ub=512 vs QD=6 ub=512 vs QD=6 ub=2048 ===", flush=True)
    prefill_rows = []
    for pname, ub, qd in [("qd2_ub512_old", 512, 2), ("qd6_ub512_new", 512, 6), ("qd6_ub2048_wave", 2048, 6)]:
        r = run_comp(
            ["-c", "8192", "-b", str(ub), "-ub", str(ub), "--moe-ssd-mb", "3100"],
            {"LLAMA_MOE_SSD_PREFILL_QD": str(qd)},
            prompt_file=CORPUS,
            n_predict=16,
        )
        row = {"config": pname, "ub": ub, "qd": qd, **r}
        prefill_rows.append(row)
        print(f"  {pname:18s}: pp={r['pp_tps']:6.2f} tok/s ({r['pp_ms']/1000:.2f}s for {r['pp_toks']} tok) | prefill_SSD={r['prefill_ssd_gib']} GiB | wait={r['prefill_wait_ms']} ms", flush=True)
    results["prefill_4k"] = prefill_rows

    out_path = OUT_DIR / "minicpm5_phase_b1_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)

if __name__ == "__main__":
    main()
