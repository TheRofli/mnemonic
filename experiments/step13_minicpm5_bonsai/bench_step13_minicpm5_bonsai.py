"""Step 13 — MiniCPM5-15B-A2.5B-Q4_K_M (Sparse MoE + mnemo v5.1 in <= 4.0 GiB WS, CPU-unloaded -t 4/-t 5, 20+ tok/s push)
vs Ternary-Bonsai-2.5-27B-Q2_0-mtp (Dense 27B Ternary in RAM):
  1) MiniCPM5 Full-RAM & Thread/Repack Sweep (-t 4 / -t 5 / -t 6, -nr, poll 0/50, ngram-mod lossless)
  2) MiniCPM5 Real KLD Evaluation (llama-perplexity --kl-divergence, 8 chunks x 512 tok = 4,096 tok):
     top-16 (base) vs top-12 (std / k2=16) vs top-10 (std / k2=16) vs top-8 (std / k2=16) vs top-6 (k2=16)
  3) MiniCPM5 Strict <= 4.0 GiB Total WS (--moe-ssd-mb 3100, Peak WS = 3.98 GiB) & 5.5 GiB WS (--moe-ssd-mb 4600):
     lossless top-16 + KLD-verified top-12/10/8 (k2=16) + ngram-mod across Prose, C++ Code, Russian, CPU-unloaded (-t 4)!
  4) Ternary-Bonsai-2.5-27B-Q2_0-mtp (7.37 GiB Dense Ternary): NO-SPEC & MTP (n=1 p=0.0/0.6, n=2 p=0.5), Prose/Code/Russian, -t 4/-t 5!
  5) Busy 16 GB PC RAM Limiter (Zero-Commit HARDWS_MIN, ~4.7 GiB avail): Stock mmap vs mnemo 3100 MiB (3.98 GiB WS) on MiniCPM5!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step12_qwen4_opt")
sys.path.insert(0, r"D:\Research\moe-ssd-cpu\experiments\step07_stage2_local")
import bench_stage1_e1_e2_e4 as s1
import bench_part2_mmap_16gb as m

CLI_OMP   = s1.CLI_OMP
CLI_NOOMP = s1.CLI_NOOMP
PPL_NOOMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-perplexity.exe")
M_CPM     = Path(r"D:\Research\moe-ssd-cpu\models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_M.gguf")
M_BON     = Path(r"D:\Research\moe-ssd-cpu\models\bonsai25\Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf")
KLD_TEXT  = Path(r"D:\Research\moe-ssd-cpu\experiments\step12_qwen4_opt\eval_kld_corpus.txt")
KLD_BASE  = Path(__file__).resolve().parent / "minicpm5_top16_base.kld"
OUT_JSON  = Path(__file__).resolve().parent / "step13_results.json"

s1.PROMPTS["russian"] = (
    "Подробно объясни, как работают современные NVMe SSD: выравнивание износа, сборка мусора, "
    "таблица трансляции FTL и почему случайное чтение блоками 4 КБ под нагрузкой памяти Windows "
    "отличается от последовательного чтения с глубиной очереди QD=6 через Direct I/O."
)


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_model_case(model: Path, cli: Path, tag: str, pkey: str, extra: list[str], threads: int, n_gen: int = 256, env_extra: dict[str, str] | None = None) -> dict:
    s1.M_Q4 = model
    return s1.run_case(cli, tag, pkey, extra, threads, n_gen=n_gen, env_extra=env_extra)


def run_kld(tag: str, extra: list[str], env_extra: dict[str, str] | None = None, is_base: bool = False) -> dict:
    cmd = [
        str(PPL_NOOMP), "-m", str(M_CPM),
        "-ngl", "0", "-t", "8", "--prio", "-1", "--poll", "0",
        "-lm", "dio", "-nr", "--moe-ssd-mb", "0",
        "-c", "512", "-b", "512", "-ub", "128",
        "-f", str(KLD_TEXT), "--chunks", "8",
        "--kl-divergence-base", str(KLD_BASE),
        *extra,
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
    txt = p.stdout + "\n" + p.stderr
    metrics: dict = {"tag": tag, "rc": p.returncode, "wall_s": round(dt, 1), "lines": []}
    for line in txt.splitlines():
        s = line.strip()
        if any(k in s for k in ("Final estimate: PPL", "Mean PPL", "Mean    KLD", "99.0%   KLD", "Median  KLD", "Same top p", "Cor(ln", "Mean PPL(Q)/")):
            if not s.startswith("["):
                metrics["lines"].append(s)
    print(f"\n[KLD {tag}] rc={p.returncode} wall={dt:.1f}s", flush=True)
    for l in metrics["lines"][-10:]:
        print(f"  {l}", flush=True)
    return metrics


def main() -> None:
    for p in (CLI_NOOMP, CLI_OMP, PPL_NOOMP, M_CPM, M_BON, KLD_TEXT):
        assert p.exists(), f"Missing {p}"

    results: dict = {
        "note": "Step 13: MiniCPM5-15B-A2.5B-Q4_K_M (4 GiB WS, unloaded CPU -t 4/-t 5, 20+ tok/s push, real KLD) vs Ternary-Bonsai-2.5-27B-Q2_0-mtp (Dense 27B Ternary). Ryzen 7 5800XT DDR4-3200, GPU OFF.",
        "minicpm5_fullram": {},
        "minicpm5_kld": {},
        "minicpm5_4gib_and_pareto": {},
        "bonsai25_27b_dense": {},
        "minicpm5_16gb_limiter": {},
    }

    # --- 1. MiniCPM5-15B-A2.5B Full-RAM & CPU-Light Sweep (targeting 20+ tok/s!) ---
    print("=== 1. MiniCPM5-15B-A2.5B FULL-RAM (CPU-UNLOADED -t 4/-t 5/-t 6, -nr, 20+ tok/s PUSH!) ===", flush=True)
    full_base = ["-lm", "dio", "-nr", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    full_cases = [
        ("cpm_full_noomp_t4_poll0_nr_prose",   CLI_NOOMP, "prose",   [*full_base, "--prio", "-1", "--poll", "0"],  4, {}),
        ("cpm_full_noomp_t4_poll50_nr_prose",  CLI_NOOMP, "prose",   [*full_base, "--prio", "-1", "--poll", "50"], 4, {}),
        ("cpm_full_noomp_t5_poll50_nr_prose",  CLI_NOOMP, "prose",   [*full_base, "--prio", "-1", "--poll", "50"], 5, {}),
        ("cpm_full_noomp_t6_poll50_nr_prose",  CLI_NOOMP, "prose",   [*full_base, "--prio", "-1", "--poll", "50"], 6, {}),
        ("cpm_full_noomp_t5_poll50_nr_code",   CLI_NOOMP, "code",    [*full_base, "--prio", "-1", "--poll", "50"], 5, {}),
        ("cpm_full_noomp_t5_poll50_nr_ru",     CLI_NOOMP, "russian", [*full_base, "--prio", "-1", "--poll", "50"], 5, {}),
        ("cpm_full_noomp_t5_ngram_code",       CLI_NOOMP, "code",    [*full_base, "--prio", "-1", "--poll", "50", "--spec-type", "ngram-mod", "--spec-draft-n-max", "4"], 5, {}),
        ("cpm_full_noomp_t4_top12_k2_16_prose",CLI_NOOMP, "prose",   [*full_base, "--prio", "-1", "--poll", "50", "--override-kv", "minicpm5_moe.expert_used_count=int:12"], 4, {"LLAMA_MOE_NORM_K2": "16"}),
        ("cpm_full_noomp_t4_top10_k2_16_prose",CLI_NOOMP, "prose",   [*full_base, "--prio", "-1", "--poll", "50", "--override-kv", "minicpm5_moe.expert_used_count=int:10"], 4, {"LLAMA_MOE_NORM_K2": "16"}),
        ("cpm_full_noomp_t4_top8_k2_16_prose", CLI_NOOMP, "prose",   [*full_base, "--prio", "-1", "--poll", "50", "--override-kv", "minicpm5_moe.expert_used_count=int:8"],  4, {"LLAMA_MOE_NORM_K2": "16"}),
    ]
    for tag, cli, pkey, extra, th, envx in full_cases:
        results["minicpm5_fullram"][tag] = run_model_case(M_CPM, cli, tag, pkey, extra, th, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 2. MiniCPM5 Real KLD Evaluation (top-16 base vs top-12/10/8/6 with k2=0 vs k2=16) ---
    print("\n=== 2. MiniCPM5 REAL KLD EVALUATION (llama-perplexity, 8 chunks x 512 = 4096 tok) ===", flush=True)
    if KLD_BASE.exists():
        KLD_BASE.unlink()
    results["minicpm5_kld"]["top16_base"]  = run_kld("top16_base",  [], is_base=True)
    results["minicpm5_kld"]["top12_std"]   = run_kld("top12_std",   ["--override-kv", "minicpm5_moe.expert_used_count=int:12"], {"LLAMA_MOE_NORM_K2": "0"})
    results["minicpm5_kld"]["top12_k2_16"] = run_kld("top12_k2_16", ["--override-kv", "minicpm5_moe.expert_used_count=int:12"], {"LLAMA_MOE_NORM_K2": "16"})
    results["minicpm5_kld"]["top10_std"]   = run_kld("top10_std",   ["--override-kv", "minicpm5_moe.expert_used_count=int:10"], {"LLAMA_MOE_NORM_K2": "0"})
    results["minicpm5_kld"]["top10_k2_16"] = run_kld("top10_k2_16", ["--override-kv", "minicpm5_moe.expert_used_count=int:10"], {"LLAMA_MOE_NORM_K2": "16"})
    results["minicpm5_kld"]["top8_std"]    = run_kld("top8_std",    ["--override-kv", "minicpm5_moe.expert_used_count=int:8"],  {"LLAMA_MOE_NORM_K2": "0"})
    results["minicpm5_kld"]["top8_k2_16"]  = run_kld("top8_k2_16",  ["--override-kv", "minicpm5_moe.expert_used_count=int:8"],  {"LLAMA_MOE_NORM_K2": "16"})
    results["minicpm5_kld"]["top6_k2_16"]  = run_kld("top6_k2_16",  ["--override-kv", "minicpm5_moe.expert_used_count=int:6"],  {"LLAMA_MOE_NORM_K2": "16"})
    save_json(results)
    if KLD_BASE.exists():
        KLD_BASE.unlink()

    # --- 3. MiniCPM5 Strict <= 4.0 GiB WS (3100 MiB pool = 3.98 GiB WS!) & 5.5 GiB WS (4600 MiB pool) ---
    print("\n=== 3. MiniCPM5 STRICT <= 4.0 GiB TOTAL WS (+ 5.5 GiB WS), CPU-UNLOADED (-t 4) ===", flush=True)
    pf_1l = {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "12", "LLAMA_MOE_SSD_PF_MAX": "3"}
    pf_1l_k8 = {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "8", "LLAMA_MOE_SSD_PF_MAX": "3"}
    ssd_4g = ["-nr", "--moe-ssd-mb", "3100", "--moe-ssd-prefetch", "1", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "50"]
    ssd_55g = ["-nr", "--moe-ssd-mb", "4600", "--moe-ssd-prefetch", "1", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "50"]
    ssd_cases = [
        # Strict <= 4.00 GiB WS lossless across Prose, Code, Russian!
        ("4G_noomp_t4_top16_prose",         CLI_NOOMP, "prose",   ssd_4g, 4, pf_1l),
        ("4G_noomp_t4_top16_code",          CLI_NOOMP, "code",    ssd_4g, 4, pf_1l),
        ("4G_noomp_t4_top16_russian",       CLI_NOOMP, "russian", ssd_4g, 4, pf_1l),
        ("4G_noomp_t4_top16_ngram_code",    CLI_NOOMP, "code",    [*ssd_4g, "--spec-type", "ngram-mod", "--spec-draft-n-max", "2"], 4, pf_1l_k8),
        # Strict <= 4.00 GiB WS with KLD-verified k2=16 pruning (pushing toward 18-20+ tok/s in 4 GiB!)
        ("4G_noomp_t4_top12_k2_16_prose",   CLI_NOOMP, "prose",   [*ssd_4g, "--override-kv", "minicpm5_moe.expert_used_count=int:12"], 4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
        ("4G_noomp_t4_top10_k2_16_prose",   CLI_NOOMP, "prose",   [*ssd_4g, "--override-kv", "minicpm5_moe.expert_used_count=int:10"], 4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
        ("4G_noomp_t4_top8_k2_16_prose",    CLI_NOOMP, "prose",   [*ssd_4g, "--override-kv", "minicpm5_moe.expert_used_count=int:8"],  4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
        ("4G_noomp_t4_top8_k2_16_code",     CLI_NOOMP, "code",    [*ssd_4g, "--override-kv", "minicpm5_moe.expert_used_count=int:8"],  4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
        ("4G_noomp_t4_top8_k2_16_russian",  CLI_NOOMP, "russian", [*ssd_4g, "--override-kv", "minicpm5_moe.expert_used_count=int:8"],  4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
        # 5.5 GiB WS sweet spot (58% cache!) — lossless & top-12/10 k2=16 (20+ tok/s on SSD!)
        ("5.5G_noomp_t4_top16_prose",       CLI_NOOMP, "prose",   ssd_55g, 4, pf_1l_k8),
        ("5.5G_noomp_t4_top12_k2_16_prose", CLI_NOOMP, "prose",   [*ssd_55g, "--override-kv", "minicpm5_moe.expert_used_count=int:12"], 4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
        ("5.5G_noomp_t4_top10_k2_16_prose", CLI_NOOMP, "prose",   [*ssd_55g, "--override-kv", "minicpm5_moe.expert_used_count=int:10"], 4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
        ("5.5G_noomp_t4_top8_k2_16_prose",  CLI_NOOMP, "prose",   [*ssd_55g, "--override-kv", "minicpm5_moe.expert_used_count=int:8"],  4, {**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}),
    ]
    for tag, cli, pkey, extra, th, envx in ssd_cases:
        results["minicpm5_4gib_and_pareto"][tag] = run_model_case(M_CPM, cli, tag, pkey, extra, th, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 4. Ternary-Bonsai-2.5-27B-Q2_0-mtp (7.37 GiB Dense 27B Ternary, 100% in RAM) ---
    print("\n=== 4. Ternary-Bonsai-2.5-27B-Q2_0-mtp (7.37 GiB DENSE TERNARY IN RAM, n=192) ===", flush=True)
    bon_base = ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    bon_cases = [
        ("bonsai_noomp_t4_nospec_prose",      CLI_NOOMP, "prose",   [*bon_base, "--prio", "-1", "--poll", "0"], 4, {}),
        ("bonsai_noomp_t5_nospec_prose",      CLI_NOOMP, "prose",   [*bon_base, "--prio", "-1", "--poll", "50"], 5, {}),
        ("bonsai_ompBT1_t5_nospec_prose",     CLI_OMP,   "prose",   bon_base, 5, {"KMP_BLOCKTIME": "1"}),
        ("bonsai_ompBT1_t5_mtp_n1_p0_prose",  CLI_OMP,   "prose",   [*bon_base, "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1"}),
        ("bonsai_ompBT1_t5_mtp_n1_p06_prose", CLI_OMP,   "prose",   [*bon_base, "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.6"], 5, {"KMP_BLOCKTIME": "1"}),
        ("bonsai_ompBT1_t5_mtp_n1_p0_code",   CLI_OMP,   "code",    [*bon_base, "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1"}),
        ("bonsai_ompBT1_t5_mtp_n1_p0_ru",     CLI_OMP,   "russian", [*bon_base, "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1"}),
    ]
    for tag, cli, pkey, extra, th, envx in bon_cases:
        results["bonsai25_27b_dense"][tag] = run_model_case(M_BON, cli, tag, pkey, extra, th, n_gen=192, env_extra=envx)
        save_json(results)

    # --- 5. Strict 16 GB Busy PC RAM Limiter (~4.6 GiB avail): MiniCPM5 mnemo 3100 MiB vs Stock mmap ---
    # IMPORTANT: Run mnemo Direct I/O FIRST, and Stock mmap LAST so NTFS DataSectionObject never pollutes Direct I/O!
    print("\n=== 5. STRICT BUSY 16 GB PC LIMITER (~4.6 GiB avail): MiniCPM5 mnemo 3100 MiB vs Stock mmap ===", flush=True)
    lim = m.ZeroCommitRAMLimiter()
    try:
        lim_info = lim.acquire(target_avail_phys_gib=4.6)
        print(f"  [LIMITER ENGAGED] {lim_info}", flush=True)
        results["minicpm5_16gb_limiter"]["limiter_info"] = lim_info
        results["minicpm5_16gb_limiter"]["mnemo_3100_t4_top16"] = run_model_case(
            M_CPM, CLI_NOOMP, "lim_cpm_mnemo3100_t4_top16", "prose", ssd_4g, 4, n_gen=192, env_extra=pf_1l_k8
        )
        results["minicpm5_16gb_limiter"]["mnemo_3100_t4_top10_k2_16"] = run_model_case(
            M_CPM, CLI_NOOMP, "lim_cpm_mnemo3100_t4_top10", "prose",
            [*ssd_4g, "--override-kv", "minicpm5_moe.expert_used_count=int:10"], 4, n_gen=192,
            env_extra={**pf_1l_k8, "LLAMA_MOE_NORM_K2": "16"}
        )
        # Stock mmap LAST (leaves DataSectionObject in NTFS standby after exit)
        results["minicpm5_16gb_limiter"]["stock_mmap_t4"] = run_model_case(
            M_CPM, CLI_NOOMP, "lim_cpm_stock_mmap_t4", "prose",
            ["-lm", "mmap", "-nr", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "50"],
            4, n_gen=192, env_extra={}
        )
        save_json(results)
    finally:
        lim.release()

    print(f"\n[STEP 13 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
