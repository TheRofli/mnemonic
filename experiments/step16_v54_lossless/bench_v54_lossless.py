"""Step 16 — mnemo v5.4 Zero-Quality-Loss Speedup Suite (100% Q4_K / Original Quants, NO Q3!):

Tests all three v5.4 engine upgrades + auto-profiler:
  1) Qwen4-35B-A3B (V2a near-lossless: PPL -0.89%, KLD 0.041, 7.87 GiB WS + orig 7.95 GiB WS):
     - NEW Naive0.5L pre-attention hook (`moe_ssd_pf05` via `attn_mix.cur`, supports batch=2 MTP!)
       A/B vs pf=0 across NO-SPEC and FR-Spec 65k MTP (-t 5, 0 UI drops).
  2) LFM2.5-24B-A2B-Q4_K_M (100% lossless!) + DSpark-Q4_K_M (190 MiB):
     - NEW batch-decode Naive1L (1 <= n_tokens <= 8) A/B vs pf=0 at 8000 / 6000 / 4000 MiB (-t 5, 0 UI drops).
  3) MiniCPM5-15B-A2.5B C2 (Q4_K, dPPL +0.40%, NO Q3!):
     - Zero-env-var Auto-Profiler check (automatically picks Naive1L k=8!)
     - NEW Confidence-Gated Naive1L (PF_K=8, PF_GATE_K=16, PF_MARGIN=0.05..0.20) in 4.00 / 5.44 / 6.25 GiB WS
     - -t 4 vs -t 5 zero-lag check on 4.00 / 5.44 / 6.25 GiB WS (top-16 & top-12 k2=16).
  4) 100% SHA-256 Bit-Exactness verification for all v5.4 prefetch paths!
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Research\moe-ssd-cpu")
sys.path.insert(0, str(ROOT / "experiments" / "step12_qwen4_opt"))
sys.path.insert(0, str(ROOT / "experiments" / "step14_qwen4_e5"))

import bench_stage1_e1_e2_e4 as s1
import bench_e5_kld as e5k

CLI_NOOMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-cli.exe")
CLI_OMP   = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-clang\bin\llama-cli.exe")

M_Q4_ORIG = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
M_Q4_E5   = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\E5_work\qwen4_e5-00001-of-00002.gguf")
D_Q4_65K  = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\MTP\mtp-Qwen4-35B-A3B-Q4_0-65k.gguf")

M_LFM     = Path(r"D:\Research\moe-ssd-cpu\models\lfm25\LFM2.5-24B-A2B-Q4_K_M.gguf")
D_LFM     = Path(r"D:\Research\moe-ssd-cpu\models\lfm25\LFM2.5-24B-A2B-DSpark-Q4_K_M.gguf")

M_CPM_C2  = Path(r"D:\Research\moe-ssd-cpu\models\minicpm5\E5_work\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")

OUT_JSON  = Path(__file__).resolve().parent / "v54_lossless_results.json"

s1.PROMPTS["russian"] = (
    "Подробно объясни, как работают современные NVMe SSD: выравнивание износа, сборка мусора, "
    "таблица трансляции FTL и почему случайное чтение блоками 4 КБ под нагрузкой памяти Windows "
    "отличается от последовательного чтения с глубиной очереди QD=6 через Direct I/O."
)


def run_case(cli: Path, model_path: Path, tag: str, pkey: str, extra: list[str], threads: int, n_gen: int = 256, env_extra: dict[str, str] | None = None) -> dict:
    old_m = s1.M_Q4
    s1.M_Q4 = model_path
    try:
        return s1.run_case(cli, tag, pkey, extra, threads, n_gen=n_gen, env_extra=env_extra)
    finally:
        s1.M_Q4 = old_m


def run_sha(cli: Path, model_path: Path, tag: str, extra: list[str], threads: int = 4, env_extra: dict[str, str] | None = None) -> str:
    cmd = [
        str(cli), "-m", str(model_path),
        "-ngl", "0", "-t", str(threads), "-td", str(threads), "-c", "4096",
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
        "note": "Step 16 — mnemo v5.4 Zero-Quality-Loss Speedups: Qwen4 Naive0.5L (moe_ssd_pf05), LFM2.5 batch-decode Naive1L, MiniCPM5 C2 Confidence-Gated Naive1L & Auto-Profiler.",
        "qwen4_pf05": {},
        "lfm25_batch_1l": {},
        "minicpm5_c2_cg": {},
        "bit_exact": {},
    }

    # --- 1. Build V2a near-lossless (-617.5 MiB, PPL -0.89%, KLD 0.041) & test Naive0.5L on Qwen4 ---
    print("=== 1. QWEN4-35B-A3B V2a (near-lossless, PPL -0.89%) — NEW Naive0.5L (moe_ssd_pf05) A/B (-t 5) ===", flush=True)
    e5k.ensure_split2_hardlink()
    v2a = [v for v in e5k.VARIANTS if v["id"] == "V2a_claude_safe_q4_k"][0]
    e5k.run_quantize(v2a)

    mtp_65k = ["-md", str(D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]
    q4_base = ["--moe-ssd-mb", "4250", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    q4_cases = [
        ("q4_v2a_nospec_pf0",          "prose",   [*q4_base, "--moe-ssd-prefetch", "0"], {"KMP_BLOCKTIME": "1"}),
        ("q4_v2a_nospec_pf05_k4_m2",   "prose",   [*q4_base, "--moe-ssd-prefetch", "1"], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "0", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("q4_v2a_65k_pf0_prose",       "prose",   [*q4_base, "--moe-ssd-prefetch", "0", *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("q4_v2a_65k_pf05_k4_m2_prose","prose",   [*q4_base, "--moe-ssd-prefetch", "1", *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "0", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("q4_v2a_65k_pf05_k6_m3_prose","prose",   [*q4_base, "--moe-ssd-prefetch", "1", *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "0", "LLAMA_MOE_SSD_PF_K": "6", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("q4_v2a_65k_pf05_k4_m2_code", "code",    [*q4_base, "--moe-ssd-prefetch", "1", *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "0", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("q4_v2a_65k_pf05_k4_m2_ru",   "russian", [*q4_base, "--moe-ssd-prefetch", "1", *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "0", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
    ]
    for tag, pkey, extra, envx in q4_cases:
        results["qwen4_pf05"][tag] = run_case(CLI_OMP, M_Q4_E5, tag, pkey, extra, threads=5, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 2. LFM2.5-24B-A2B-Q4_K_M (100% lossless!) + DSpark-Q4_K_M — NEW batch_decode Naive1L! ---
    print("\n=== 2. LFM2.5-24B-A2B + DSpark-Q4 (100% lossless!) — NEW batch_decode Naive1L A/B (-t 5) ===", flush=True)
    dspark = ["-md", str(D_LFM), "--spec-type", "draft-dspark", "--spec-draft-n-max", "4", "--spec-draft-p-min", "0.5"]
    lfm_flags = ["--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    lfm_cases = [
        ("lfm_8G_pf0_prose",        CLI_OMP,   "prose", ["--moe-ssd-mb", "8000", "--moe-ssd-prefetch", "0", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1"}),
        ("lfm_8G_1L_k4_m2_prose",   CLI_OMP,   "prose", ["--moe-ssd-mb", "8000", "--moe-ssd-prefetch", "1", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("lfm_8G_1L_k4_m4_prose",   CLI_OMP,   "prose", ["--moe-ssd-mb", "8000", "--moe-ssd-prefetch", "1", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "4", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("lfm_8G_1L_k4_m2_code",    CLI_OMP,   "code",  ["--moe-ssd-mb", "8000", "--moe-ssd-prefetch", "1", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("lfm_6G_pf0_prose",        CLI_OMP,   "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-prefetch", "0", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1"}),
        ("lfm_6G_1L_k4_m2_prose",   CLI_OMP,   "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-prefetch", "1", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("lfm_6G_1L_k4_m4_prose",   CLI_OMP,   "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-prefetch", "1", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "4", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("lfm_6G_1L_k4_m2_code",    CLI_OMP,   "code",  ["--moe-ssd-mb", "6000", "--moe-ssd-prefetch", "1", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("lfm_6G_noomp_1L_m2_prose",CLI_NOOMP, "prose", ["--moe-ssd-mb", "6000", "--moe-ssd-prefetch", "1", "--prio", "-1", "--poll", "50", *lfm_flags, *dspark], {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("lfm_4G_pf0_prose",        CLI_OMP,   "prose", ["--moe-ssd-mb", "4000", "--moe-ssd-prefetch", "0", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1"}),
        ("lfm_4G_1L_k4_m4_prose",   CLI_OMP,   "prose", ["--moe-ssd-mb", "4000", "--moe-ssd-prefetch", "1", *lfm_flags, *dspark], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "4", "LLAMA_MOE_SSD_BG_QD": "6"}),
    ]
    for tag, cli, pkey, extra, envx in lfm_cases:
        results["lfm25_batch_1l"][tag] = run_case(cli, M_LFM, tag, pkey, extra, threads=5, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 3. MiniCPM5-15B C2 (Q4_K, dPPL +0.40%, NO Q3!) — Auto-Profiler + Confidence-Gated Naive1L + -t 5 ---
    print("\n=== 3. MINICPM5-15B C2 (Q4_K, NO Q3!) — AUTO-PROFILER & CONFIDENCE-GATED Naive1L ===", flush=True)
    cpm_flags = ["-nr", "--prio", "-1", "--poll", "50", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    top12_kv  = ["--override-kv", "minicpm5_moe.expert_used_count=int:12"]
    cpm_cases = [
        # Zero-env-var auto-profiler check (should auto-pick Naive1L k=8 m=2!)
        ("cpm_c2_5.5G_auto_t4_top16",       "prose", 4, ["--moe-ssd-mb", "4600", *cpm_flags], {}),
        # Confidence-gated Naive1L sweep on 5.44 GiB WS (top-16, -t 4)
        ("cpm_c2_5.5G_cg005_m3_t4_top16",   "prose", 4, ["--moe-ssd-mb", "4600", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.05", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("cpm_c2_5.5G_cg010_m3_t4_top16",   "prose", 4, ["--moe-ssd-mb", "4600", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.10", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("cpm_c2_5.5G_cg015_m3_t4_top16",   "prose", 4, ["--moe-ssd-mb", "4600", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.15", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("cpm_c2_5.5G_cg010_m4_t4_top16",   "prose", 4, ["--moe-ssd-mb", "4600", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.10", "LLAMA_MOE_SSD_PF_MAX": "4", "LLAMA_MOE_SSD_BG_QD": "6"}),
        # Confidence-gated Naive1L on compressed 4.00 GiB WS (top-16, -t 4 & -t 5)
        ("cpm_c2_4G_auto_t4_top16",         "prose", 4, ["--moe-ssd-mb", "3100", *cpm_flags], {}),
        ("cpm_c2_4G_cg005_m3_t4_top16",     "prose", 4, ["--moe-ssd-mb", "3100", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.05", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("cpm_c2_4G_cg010_m3_t4_top16",     "prose", 4, ["--moe-ssd-mb", "3100", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.10", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6"}),
        ("cpm_c2_4G_cg010_m4_t4_top16",     "prose", 4, ["--moe-ssd-mb", "3100", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.10", "LLAMA_MOE_SSD_PF_MAX": "4", "LLAMA_MOE_SSD_BG_QD": "6"}),
        # -t 5 zero-lag check on C2 (4.00 / 5.44 / 6.25 GiB WS, top-16 & top-12 k2=16!)
        ("cpm_c2_4G_auto_t5_top16",         "prose", 5, ["--moe-ssd-mb", "3100", *cpm_flags], {}),
        ("cpm_c2_4G_auto_t5_top12",         "prose", 5, ["--moe-ssd-mb", "3100", *cpm_flags, *top12_kv], {"LLAMA_MOE_NORM_K2": "16"}),
        ("cpm_c2_5.5G_auto_t5_top16",       "prose", 5, ["--moe-ssd-mb", "4600", *cpm_flags], {}),
        ("cpm_c2_5.5G_auto_t5_top12",       "prose", 5, ["--moe-ssd-mb", "4600", *cpm_flags, *top12_kv], {"LLAMA_MOE_NORM_K2": "16"}),
        ("cpm_c2_6.2G_auto_t5_top16",       "prose", 5, ["--moe-ssd-mb", "5400", *cpm_flags], {}),
        ("cpm_c2_6.2G_cg010_m3_t5_top16",   "prose", 5, ["--moe-ssd-mb", "5400", *cpm_flags], {"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.10", "LLAMA_MOE_SSD_PF_MAX": "3", "LLAMA_MOE_SSD_BG_QD": "6"}),
    ]
    for tag, pkey, th, extra, envx in cpm_cases:
        results["minicpm5_c2_cg"][tag] = run_case(CLI_NOOMP, M_CPM_C2, tag, pkey, extra, threads=th, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 4. SHA-256 Bit-Exactness Verification for ALL v5.4 paths ---
    print("\n=== 4. v5.4 SHA-256 BIT-EXACTNESS VERIFICATION (--temp 0, n=64) ===", flush=True)
    h_q4_fr = run_sha(CLI_NOOMP, M_Q4_E5, "q4_v2a_fullram_nr",   ["-nr", "-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", *mtp_65k], threads=5)
    h_q4_pf = run_sha(CLI_NOOMP, M_Q4_E5, "q4_v2a_pf05_nr",      ["-nr", "--moe-ssd-mb", "4250", "--moe-ssd-prefetch", "1", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", *mtp_65k], threads=5, env_extra={"LLAMA_MOE_SSD_PF_1L": "0", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2"})
    h_lf_fr = run_sha(CLI_NOOMP, M_LFM,   "lfm_fullram_nr",      ["-nr", "-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", *dspark], threads=5)
    h_lf_1l = run_sha(CLI_NOOMP, M_LFM,   "lfm_batch1L_nr",      ["-nr", "--moe-ssd-mb", "6000", "--moe-ssd-prefetch", "1", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", *dspark], threads=5, env_extra={"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "4", "LLAMA_MOE_SSD_PF_MAX": "2"})
    h_cp_fr = run_sha(CLI_NOOMP, M_CPM_C2,"cpm_c2_fullram_nr",   ["-nr", "-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"], threads=4)
    h_cp_cg = run_sha(CLI_NOOMP, M_CPM_C2,"cpm_c2_cg010_nr",     ["-nr", "--moe-ssd-mb", "3100", "--moe-ssd-prefetch", "1", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"], threads=4, env_extra={"LLAMA_MOE_SSD_PF_GATE_K": "16", "LLAMA_MOE_SSD_PF_MARGIN": "0.10", "LLAMA_MOE_SSD_PF_MAX": "3"})
    results["bit_exact"] = {
        "qwen4_v2a_pf05_exact": h_q4_fr == h_q4_pf, "qwen4_sha": h_q4_fr,
        "lfm25_batch1L_exact":  h_lf_fr == h_lf_1l, "lfm25_sha": h_lf_fr,
        "minicpm5_cg_exact":    h_cp_fr == h_cp_cg, "minicpm5_sha": h_cp_fr,
        "all_exact": (h_q4_fr == h_q4_pf) and (h_lf_fr == h_lf_1l) and (h_cp_fr == h_cp_cg),
    }
    print(f"  => ALL v5.4 SHA-256 EXACT: {results['bit_exact']['all_exact']}", flush=True)
    save_json(results)
    print(f"\n[STEP 16 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
