"""Step 15 — Pushing MiniCPM5-15B-A2.5B to 20+ tok/s Straight from NVMe SSD (Unloaded CPU -t 4, 0 UI Drops!).

Combines ALL lessons from Step 13 + Step 14 (E5) + v5.3 engine upgrade:
  1) Part 1 (100% Unmodified Q4_K_M, 0.000 KLD):
     - v5.3 Naive1L prefetch sweep (N_STAGING_SLOTS=12, PF_K=16, PF_MAX=2/4/6, BG_QD=3/6/9, SLICE_QD=6/12)
       in 5.47 GiB WS (4600 MiB) and 3.98 GiB WS (3100 MiB), top-16 (100% lossless) and top-12 k2=16!
     - Empirical SSD proof of MiniCPM5-15B + MiniCPM5-1B-Q3_K_S (documenting why 1B draft loses on top-16 MoE).
  2) Part 2 (E5 Surgical Requantization on MiniCPM5-15B-A2.5B, KLD-gated on 4,096 tokens):
     - C1_pure_q4_k (-612 MiB: all Q6_K -> Q4_K, uniform 27-layer Q4_K, active 1502 -> 1380 MiB/tok!)
     - C2_exps_q4_k_out_q6_k (-536 MiB: only ffn_down_exps Q6_K -> Q4_K, output stays Q6_K)
     - C3_exps_q3_k (-1940 MiB: all routed _exps -> Q3_K, dense stays untouched!)
     - C1_pure_q4_k + top-12 (k2=16) combined KLD check!
  3) Part 3 (Live Speed + Peak WS + UI Jitter + 4.53 GiB RAM Limiter + SHA-256 Bit-Exactness):
     - C1_pure_q4_k + v5.3 Naive1L across Full-RAM, 5.47 GiB WS (4675 MiB, 64% cache), 3.98 GiB WS (3175 MiB, 43.5% cache),
       Prose / C++ Code / Russian, top-16 and top-12 k2=16, and inside 4.53 GiB ZeroCommitRAMLimiter!
     - C3_exps_q3_k live check in 3.98 GiB & 5.47 GiB WS (full Pareto curve).
     - SHA-256 bit-exactness verification for v5.3 engine (both unmodified Q4_K_M and C1_pure_q4_k).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Research\moe-ssd-cpu")
sys.path.insert(0, str(ROOT / "experiments" / "step07_stage2_local"))
sys.path.insert(0, str(ROOT / "experiments" / "step12_qwen4_opt"))
sys.path.insert(0, str(ROOT / "experiments" / "step14_qwen4_e5"))

import bench_part2_mmap_16gb as m
import bench_stage1_e1_e2_e4 as s1
import bench_e5_kld as e5k

CLI_NOOMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-cli.exe")
CLI_OMP   = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang\bin\llama-cli.exe")
QUANT_EXE = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-quantize.exe")
PPL_EXE   = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-perplexity.exe")

M_ORIG    = Path(r"D:\Research\moe-ssd-cpu\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_M.gguf")
D_1B_Q3   = Path(r"D:\Research\moe-ssd-cpu\models\minicpm5\MiniCPM5-1B-Q3_K_S.gguf")
WORK_DIR  = Path(r"D:\Research\moe-ssd-cpu\models\minicpm5\E5_work")
M_C1      = WORK_DIR / "MiniCPM5-15B-A2.5B-Q4_K_pure.gguf"
M_TMP     = WORK_DIR / "minicpm5_tmp.gguf"

KLD_TEXT  = ROOT / "experiments" / "step12_qwen4_opt" / "eval_kld_corpus.txt"
OUT_DIR   = Path(__file__).resolve().parent
KLD_BASE  = OUT_DIR / "minicpm5_e5_base.kld"
OUT_JSON  = OUT_DIR / "step15_minicpm5_results.json"

s1.PROMPTS["russian"] = (
    "Подробно объясни, как работают современные NVMe SSD: выравнивание износа, сборка мусора, "
    "таблица трансляции FTL и почему случайное чтение блоками 4 КБ под нагрузкой памяти Windows "
    "отличается от последовательного чтения с глубиной очереди QD=6 через Direct I/O."
)

# Clean base flags for MiniCPM5 on unloaded CPU (-t 4, 50% CPU free, 0 UI drops, -nr faster by +10.9%!)
NOOMP_T4 = ["-nr", "--prio", "-1", "--poll", "50", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
TOP12_KV = ["--override-kv", "minicpm5_moe.expert_used_count=int:12"]
TOP10_KV = ["--override-kv", "minicpm5_moe.expert_used_count=int:10"]


def run_case(
    model_path: Path,
    tag: str,
    pkey: str,
    extra: list[str],
    threads: int = 4,
    n_gen: int = 256,
    env_extra: dict[str, str] | None = None,
    cli: Path = CLI_NOOMP,
) -> dict:
    old_m = s1.M_Q4
    s1.M_Q4 = model_path
    try:
        return s1.run_case(cli, tag, pkey, extra, threads, n_gen=n_gen, env_extra=env_extra)
    finally:
        s1.M_Q4 = old_m


def run_quant(src: Path, dst: Path, args: list[str], qmode: str = "COPY") -> dict:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    cmd = [str(QUANT_EXE), "--allow-requantize", *args, str(src), str(dst), qmode, "12"]
    env = os.environ.copy()
    env["LLAMA_QUANT_NO_MMAP"] = "1"
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    txt = p.stdout + "\n" + p.stderr
    org_mib = new_mib = 0.0
    m_org = re.search(r"model size\s*=\s*([\d.]+)\s*MiB", txt)
    m_new = re.search(r"quant size\s*=\s*([\d.]+)\s*MiB", txt)
    if m_org: org_mib = float(m_org.group(1))
    if m_new: new_mib = float(m_new.group(1))
    saved_mib = round(org_mib - new_mib, 2)
    n_conv = len(re.findall(r"converting to ", txt))
    print(f"[QUANT {dst.name:34s}] rc={p.returncode} wall={dt:4.1f}s conv={n_conv:3d} saved={saved_mib:7.2f} MiB ({dst.stat().st_size/1024**3:.3f} GiB)", flush=True)
    if p.returncode != 0:
        print(txt[-1200:], flush=True)
        raise RuntimeError(f"quantize failed for {dst.name}")
    return {"wall_s": round(dt, 1), "n_converted": n_conv, "org_mib": org_mib, "new_mib": new_mib, "saved_mib": saved_mib, "file_gib": round(dst.stat().st_size / 1024**3, 3)}


def run_kld(tag: str, model_path: Path, is_base: bool = False, extra: list[str] | None = None, env_extra: dict[str, str] | None = None) -> dict:
    cmd = [
        str(PPL_EXE), "-m", str(model_path),
        "-ngl", "0", "-t", "8", "--prio", "-1", "--poll", "0",
        "-lm", "dio", "--moe-ssd-mb", "0", "-nr",
        "-c", "512", "-b", "512", "-ub", "128",
        "-f", str(KLD_TEXT), "--chunks", "8",
        "--kl-divergence-base", str(KLD_BASE),
        *(extra or []),
    ]
    if not is_base:
        cmd.append("--kl-divergence")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    parsed = e5k.parse_kld_output(p.stdout + "\n" + p.stderr)
    parsed["tag"] = tag
    parsed["rc"] = p.returncode
    parsed["wall_s"] = round(dt, 1)
    print(f"[KLD   {tag:28s}] rc={p.returncode} wall={dt:4.1f}s PPL={parsed.get('ppl')} dPPL={parsed.get('ppl_rel_pct')}% meanKLD={parsed.get('mean_kld')} p99={parsed.get('p99_kld')} top1={parsed.get('same_top1_pct')}%", flush=True)
    return parsed


def run_sha(model_path: Path, tag: str, extra: list[str], env_extra: dict[str, str] | None = None) -> str:
    cmd = [
        str(CLI_NOOMP), "-m", str(model_path),
        "-ngl", "0", "-t", "4", "-td", "4", "-c", "4096",
        "--temp", "0", "--seed", "42", "-n", "64",
        "--single-turn", "--simple-io", "--show-timings",
        "-p", s1.PROMPTS["prose"], *extra,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    lines, gen, started = p.stdout.splitlines(), [], False
    for line in lines:
        if line.startswith("> "):
            started = True
            continue
        if started:
            if line.strip().startswith("[ Prompt:") or line.strip() == "Exiting...":
                break
            gen.append(line)
    txt = "\n".join(gen).strip()
    h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    print(f"  [BIT-EXACT {tag:28s}] rc={p.returncode} len={len(txt)} sha={h[:16]}", flush=True)
    return h


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    results: dict = {
        "note": "Step 15 — MiniCPM5-15B-A2.5B v5.3 Naive1L prefetch + E5 surgical Q4_K_pure/Q3_K + 20+ tok/s from NVMe SSD (-t 4, 0 UI drops).",
        "part1_orig_v53_sweep": {},
        "part2_e5_kld": {},
        "part3_c1_live": {},
        "part3_c3_live": {},
        "part4_limiter_4_53g": {},
        "part5_bit_exact": {},
    }

    # --- PART 1: 100% Unmodified Q4_K_M (0.000 KLD) — v5.3 Naive1L prefetch sweep ---
    print("=== PART 1: UNMODIFIED MiniCPM5-15B-A2.5B-Q4_K_M (0.000 KLD) — v5.3 Naive1L SWEEP (-t 4) ===", flush=True)
    pf_v52 = {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "8",  "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "3", "LLAMA_MOE_SSD_SLICE_QD": "6"}
    pf_v53_m4 = {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "16", "LLAMA_MOE_SSD_PF_MAX": "4", "LLAMA_MOE_SSD_BG_QD": "6", "LLAMA_MOE_SSD_SLICE_QD": "12"}
    pf_v53_m6 = {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "16", "LLAMA_MOE_SSD_PF_MAX": "6", "LLAMA_MOE_SSD_BG_QD": "9", "LLAMA_MOE_SSD_SLICE_QD": "12"}
    pf_v53_m3 = {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "16", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6", "LLAMA_MOE_SSD_SLICE_QD": "12"}

    p1_cases = [
        # 5.47 GiB WS (4600 MiB, 58.1% cache), 100% lossless top-16
        ("orig_5.5G_v52_k8_m2_top16",      "prose", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], pf_v52),
        ("orig_5.5G_v53_k16_m3_top16",     "prose", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], pf_v53_m3),
        ("orig_5.5G_v53_k16_m4_top16",     "prose", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], pf_v53_m4),
        ("orig_5.5G_v53_k16_m6_top16",     "prose", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], pf_v53_m6),
        ("orig_5.5G_v53_k16_m4_top16_code","code",  ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], pf_v53_m4),
        ("orig_5.5G_v53_k16_m4_top16_ru",  "russian",["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], pf_v53_m4),
        # 5.47 GiB WS + top-12 (k2=16, PPL +1.14%)
        ("orig_5.5G_v53_k16_m4_top12_prose","prose", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**pf_v53_m4, "LLAMA_MOE_NORM_K2": "16"}),
        ("orig_5.5G_v53_k16_m4_top12_code", "code",  ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**pf_v53_m4, "LLAMA_MOE_NORM_K2": "16"}),
        ("orig_5.5G_v53_k16_m4_top12_ru",   "russian",["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**pf_v53_m4, "LLAMA_MOE_NORM_K2": "16"}),
        # 3.98 GiB WS (3100 MiB, 38.8% cache), 100% lossless top-16 & top-12
        ("orig_4G_v53_k16_m4_top16_prose", "prose", ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], pf_v53_m4),
        ("orig_4G_v53_k16_m6_top16_prose", "prose", ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], pf_v53_m6),
        ("orig_4G_v53_k16_m4_top12_prose", "prose", ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**pf_v53_m4, "LLAMA_MOE_NORM_K2": "16"}),
        # Empirical SSD negative-result record: 1B-Q3_K_S external draft on SSD (same ~5.5 GiB WS)
        ("orig_5.5G_1Bq3_n1_ssd_proof",    "code",  ["--moe-ssd-mb", "4000", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", *NOOMP_T4, "--reasoning-budget", "0", "-md", str(D_1B_Q3), "--spec-type", "draft-simple", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], {}),
    ]
    for tag, pkey, extra, envx in p1_cases:
        results["part1_orig_v53_sweep"][tag] = run_case(M_ORIG, tag, pkey, extra, threads=4, n_gen=256, env_extra=envx)
        save_json(results)

    # Pick best v5.3 prefetch env based on orig_5.5G_v53 top-16 speed
    best_pf_tag = max(
        [("m3", pf_v53_m3, results["part1_orig_v53_sweep"]["orig_5.5G_v53_k16_m3_top16"]["gen_tok_s"]),
         ("m4", pf_v53_m4, results["part1_orig_v53_sweep"]["orig_5.5G_v53_k16_m4_top16"]["gen_tok_s"]),
         ("m6", pf_v53_m6, results["part1_orig_v53_sweep"]["orig_5.5G_v53_k16_m6_top16"]["gen_tok_s"])],
        key=lambda x: x[2],
    )
    BEST_PF = best_pf_tag[1]
    print(f"\n>>> Best v5.3 Naive1L preset on unmodified Q4_K_M: {best_pf_tag[0]} ({best_pf_tag[2]} tok/s)", flush=True)

    # --- PART 2: E5 Surgical Requantization KLD Matrix on MiniCPM5-15B-A2.5B ---
    print("\n=== PART 2: E5 SURGICAL KLD MATRIX ON MiniCPM5-15B-A2.5B (4,096 tok) ===", flush=True)
    try:
        if KLD_BASE.exists():
            KLD_BASE.unlink()
        results["part2_e5_kld"]["base_Q4_K_M"] = run_kld("base_Q4_K_M", M_ORIG, is_base=True)
        save_json(results)

        # C2: ONLY ffn_down_exps Q6_K -> Q4_K (-536 MiB)
        q_c2 = run_quant(M_ORIG, M_TMP, ["--tensor-type", r"ffn_down_exps\.weight$=q4_k"])
        k_c2 = run_kld("C2_exps_q4k_out_q6k", M_TMP)
        results["part2_e5_kld"]["C2_exps_q4k_out_q6k"] = {"quant": q_c2, "kld": k_c2}
        save_json(results)

        # C3: ALL routed _exps -> Q3_K (-1,940 MiB), keeping ALL dense untouched
        q_c3 = run_quant(M_ORIG, M_TMP, ["--tensor-type", r"ffn_(gate|up|down)_exps\.weight$=q3_k"])
        k_c3 = run_kld("C3_exps_q3_k", M_TMP)
        results["part2_e5_kld"]["C3_exps_q3_k"] = {"quant": q_c3, "kld": k_c3}
        save_json(results)

        # Benchmark C3 live right now before overwriting M_TMP! (so we never keep two temp models)
        print("\n=== PART 3B: C3_exps_q3_k (6.59 GiB total!) LIVE PARETO CHECK (-t 4, 0 UI drops) ===", flush=True)
        for tag, pkey, extra, envx in [
            ("c3_fullram_t4_top16_prose",  "prose", ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4], {}),
            ("c3_5.5G_4600_t4_top16_prose","prose", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
            ("c3_4G_3100_t4_top16_prose",  "prose", ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
            ("c3_4G_3100_t4_top16_code",   "code",  ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ]:
            results["part3_c3_live"][tag] = run_case(M_TMP, tag, pkey, extra, threads=4, n_gen=256, env_extra=envx)
            save_json(results)
        if M_TMP.exists():
            M_TMP.unlink()

        # C1: Pure Q4_K (all Q6_K -> Q4_K: ffn_down_exps + output.weight + ffn_down + ffn_down_shexp + attn_v, -612 MiB!)
        q_c1 = run_quant(
            M_ORIG, M_C1,
            ["--output-tensor-type", "q4_k",
             "--tensor-type", r"(ffn_down_exps|ffn_down_shexp|ffn_down|attn_v)\.weight$=q4_k"],
        )
        k_c1 = run_kld("C1_pure_q4_k", M_C1)
        k_c1_t12 = run_kld("C1_pure_q4_k_top12_k2_16", M_C1, extra=TOP12_KV, env_extra={"LLAMA_MOE_NORM_K2": "16"})
        results["part2_e5_kld"]["C1_pure_q4_k"] = {"quant": q_c1, "kld": k_c1}
        results["part2_e5_kld"]["C1_pure_q4_k_top12_k2_16"] = {"kld": k_c1_t12}
        save_json(results)
    finally:
        if KLD_BASE.exists():
            KLD_BASE.unlink()

    # --- PART 3A: C1_pure_q4_k (Uniform 27-layer Q4_K, -612 MiB) LIVE BENCHMARK (-t 4, 0 UI drops!) ---
    print("\n=== PART 3A: C1_pure_q4_k (Uniform Q4_K, -612 MiB) + v5.3 Naive1L LIVE BENCHMARK (-t 4) ===", flush=True)
    # Note: C1 saves ~75 MiB dense RAM -> 4675 MiB & 3175 MiB land at exact same 5.47 GiB & 3.98 GiB WS!
    c1_cases = [
        ("c1_fullram_t4_top16_prose",         "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4], {}),
        ("c1_fullram_t4_top12_prose",         "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4, *TOP12_KV], {"LLAMA_MOE_NORM_K2": "16"}),
        # 5.47 GiB WS (4675 MiB -> 64.1% cache, 102/160 experts/layer!)
        ("c1_5.5G_4675_t4_top16_prose",       "prose",   ["--moe-ssd-mb", "4675", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ("c1_5.5G_4675_t4_top16_code",        "code",    ["--moe-ssd-mb", "4675", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ("c1_5.5G_4675_t4_top16_ru",          "russian", ["--moe-ssd-mb", "4675", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ("c1_5.5G_4675_t4_top12_prose",       "prose",   ["--moe-ssd-mb", "4675", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**BEST_PF, "LLAMA_MOE_NORM_K2": "16"}),
        ("c1_5.5G_4675_t4_top12_code",        "code",    ["--moe-ssd-mb", "4675", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**BEST_PF, "LLAMA_MOE_NORM_K2": "16"}),
        ("c1_5.5G_4675_t4_top12_ru",          "russian", ["--moe-ssd-mb", "4675", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**BEST_PF, "LLAMA_MOE_NORM_K2": "16"}),
        # 6.2 GiB WS (5400 MiB -> 74.1% cache, 118/160 experts/layer!) — test 100% top-16 20+ tok/s threshold!
        ("c1_6.2G_5400_t4_top16_prose",       "prose",   ["--moe-ssd-mb", "5400", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ("c1_6.2G_5400_t4_top16_code",        "code",    ["--moe-ssd-mb", "5400", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        # 3.98 GiB WS (3175 MiB -> 43.5% cache, 70/160 experts/layer!)
        ("c1_4G_3175_t4_top16_prose",         "prose",   ["--moe-ssd-mb", "3175", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ("c1_4G_3175_t4_top16_code",          "code",    ["--moe-ssd-mb", "3175", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ("c1_4G_3175_t4_top16_ru",            "russian", ["--moe-ssd-mb", "3175", "--moe-ssd-stats", *NOOMP_T4], BEST_PF),
        ("c1_4G_3175_t4_top12_prose",         "prose",   ["--moe-ssd-mb", "3175", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**BEST_PF, "LLAMA_MOE_NORM_K2": "16"}),
        ("c1_4G_3175_t4_top12_code",          "code",    ["--moe-ssd-mb", "3175", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**BEST_PF, "LLAMA_MOE_NORM_K2": "16"}),
    ]
    for tag, pkey, extra, envx in c1_cases:
        results["part3_c1_live"][tag] = run_case(M_C1, tag, pkey, extra, threads=4, n_gen=256, env_extra=envx)
        save_json(results)

    # --- PART 4: Strict 4.53 GiB RAM Limiter (ZeroCommitRAMLimiter, mem_load ~94%, -t 4) ---
    print("\n=== PART 4: STRICT 4.53 GiB RAM LIMITER (ZeroCommitRAMLimiter, -t 4) ===", flush=True)
    lim = m.ZeroCommitRAMLimiter()
    try:
        lim.acquire(target_avail_phys_gib=4.6)
        results["part4_limiter_4_53g"]["c1_4G_3175_top16_prose"] = run_case(
            M_C1, "lim4.5G_c1_3175_top16_prose", "prose",
            ["--moe-ssd-mb", "3175", "--moe-ssd-stats", *NOOMP_T4],
            threads=4, n_gen=256, env_extra=BEST_PF,
        )
        results["part4_limiter_4_53g"]["c1_4G_3175_top12_prose"] = run_case(
            M_C1, "lim4.5G_c1_3175_top12_prose", "prose",
            ["--moe-ssd-mb", "3175", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV],
            threads=4, n_gen=256, env_extra={**BEST_PF, "LLAMA_MOE_NORM_K2": "16"},
        )
        save_json(results)
    finally:
        lim.release()

    # --- PART 5: 100% SHA-256 Bit-Exactness Verification for v5.3 Engine ---
    print("\n=== PART 5: v5.3 SHA-256 BIT-EXACTNESS VERIFICATION (--temp 0, n=64, -t 4) ===", flush=True)
    h_o_fr = run_sha(M_ORIG, "orig_fullram",    ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4])
    h_o_mn = run_sha(M_ORIG, "orig_v53_3100",   ["--moe-ssd-mb", "3100", *NOOMP_T4], BEST_PF)
    h_c_fr = run_sha(M_C1,   "c1_fullram",      ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4])
    h_c_mn = run_sha(M_C1,   "c1_v53_3175",     ["--moe-ssd-mb", "3175", *NOOMP_T4], BEST_PF)
    results["part5_bit_exact"] = {
        "orig_fullram": h_o_fr, "orig_v53_3100": h_o_mn, "orig_exact": (h_o_fr == h_o_mn),
        "c1_fullram": h_c_fr,   "c1_v53_3175": h_c_mn,   "c1_exact": (h_c_fr == h_c_mn),
    }
    print(f"  => orig v5.3 exact: {h_o_fr == h_o_mn} ({h_o_fr[:16]}) | C1 v5.3 exact: {h_c_fr == h_c_mn} ({h_c_fr[:16]})", flush=True)
    save_json(results)
    print(f"\n[STEP 15 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
