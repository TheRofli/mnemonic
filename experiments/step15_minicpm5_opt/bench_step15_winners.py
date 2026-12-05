"""Step 15 (Part 2) — Optimal Low-RA Prefetch (k=8, m=2, RA~1.1x) on the Two True Pareto Winners:
  1) C2_exps_q4k_out_q6k (-536.2 MiB, 7.96 GiB, Mean KLD = 0.0261, dPPL = +0.402%, Top-1 = 90.34% — NEAR-LOSSLESS!)
     + Exact combined KLD of C2 + top-12 (k2=16)
     + Live speed in Full-RAM, 6.2 GiB WS (5400 MiB), 5.47 GiB WS (4600 MiB), 3.98 GiB WS (3100 MiB), -t 4, 0 UI drops!
     + SHA-256 bit-exactness check!
  2) C3_exps_q3_k (-2,257.5 MiB, 6.29 GiB, Mean KLD = 0.0846, Top-1 = 84.56%, ALL dense untouched, ALL top-16!)
     + Live speed in 5.46 GiB WS (4600 MiB) & 3.98 GiB WS (3100 MiB), top-16 & top-12, + strict 4.53 GiB RAM Limiter!
  3) Unmodified Q4_K_M (0.000 KLD) check in 6.2 GiB WS (5400 MiB) & 5.47 GiB WS with clean k=8, m=2!

Cleans up C1 & temporary C3 afterwards, keeping ONLY the near-lossless C2 (7.96 GiB) in models/minicpm5/E5_work/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(r"D:\Research\moe-ssd-cpu")
sys.path.insert(0, str(ROOT / "experiments" / "step07_stage2_local"))
sys.path.insert(0, str(ROOT / "experiments" / "step15_minicpm5_opt"))

import bench_part2_mmap_16gb as m
import bench_step15_minicpm5 as s15

M_ORIG   = s15.M_ORIG
WORK_DIR = s15.WORK_DIR
M_C1     = s15.M_C1
M_C2     = WORK_DIR / "MiniCPM5-15B-A2.5B-Q4_K_exps.gguf"
M_C3_TMP = WORK_DIR / "minicpm5_c3_tmp.gguf"
OUT_JSON = Path(__file__).resolve().parent / "step15_winners_results.json"

NOOMP_T4 = s15.NOOMP_T4
TOP12_KV = s15.TOP12_KV
# Proven optimal low-RA Naive1L preset (RA ~1.10-1.25x, 99.8-100% on-time!)
PF_CLEAN = {"LLAMA_MOE_SSD_PF_1L": "1", "LLAMA_MOE_SSD_PF_K": "8", "LLAMA_MOE_SSD_PF_MAX": "2", "LLAMA_MOE_SSD_BG_QD": "3", "LLAMA_MOE_SSD_SLICE_QD": "6"}


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    results: dict = {
        "note": "Step 15 Part 2 — Optimal low-RA Naive1L (k=8, m=2) on C2 (near-lossless KLD 0.026), C3 (Q3_K exps), and unmodified Q4_K_M (-t 4, 0 UI drops).",
        "orig_clean": {},
        "c2_kld_combined": {},
        "c2_live": {},
        "c3_live": {},
        "limiter_4_53g": {},
        "c2_bit_exact": {},
    }

    # Remove inferior C1 (output Q4_K hurt PPL +3.24% for only 65 MiB) to keep disk tidy
    if M_C1.exists():
        M_C1.unlink()
        print(f"[CLEANUP] Removed inferior {M_C1.name}", flush=True)

    # --- 1. Unmodified Q4_K_M (0.000 KLD) with optimal PF_CLEAN ---
    print("=== 1. UNMODIFIED Q4_K_M (0.000 KLD) + PF_CLEAN (k=8, m=2) (-t 4) ===", flush=True)
    for tag, pkey, extra, envx in [
        ("orig_6.2G_5400_t4_top16_prose", "prose", ["--moe-ssd-mb", "5400", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("orig_6.2G_5400_t4_top16_code",  "code",  ["--moe-ssd-mb", "5400", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("orig_5.5G_4600_t4_top12_prose", "prose", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
        ("orig_5.5G_4600_t4_top12_code",  "code",  ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
    ]:
        results["orig_clean"][tag] = s15.run_case(M_ORIG, tag, pkey, extra, threads=4, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 2. Build & Benchmark C2_exps_q4k_out_q6k (NEAR-LOSSLESS: Mean KLD 0.0261, dPPL +0.402%, Top-1 90.34%!) ---
    print("\n=== 2. Building & Benchmarking C2_exps_q4k_out_q6k (-536 MiB, KLD=0.0261, dPPL=+0.40%) ===", flush=True)
    s15.run_quant(M_ORIG, M_C2, ["--tensor-type", r"ffn_down_exps\.weight$=q4_k"])

    # Measure exact combined KLD of C2 + top-12 (k2=16)
    try:
        if s15.KLD_BASE.exists():
            s15.KLD_BASE.unlink()
        s15.run_kld("orig_base", M_ORIG, is_base=True)
        results["c2_kld_combined"]["C2_top12_k2_16"] = s15.run_kld(
            "C2_top12_k2_16", M_C2, extra=TOP12_KV, env_extra={"LLAMA_MOE_NORM_K2": "16"}
        )
        save_json(results)
    finally:
        if s15.KLD_BASE.exists():
            s15.KLD_BASE.unlink()

    for tag, pkey, extra, envx in [
        ("c2_fullram_t4_top16_prose",      "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4], {}),
        ("c2_fullram_t4_top12_prose",      "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4, *TOP12_KV], {"LLAMA_MOE_NORM_K2": "16"}),
        # 6.2 GiB WS (5400 MiB -> 73.8% cache, 118/160 experts/layer, ALL top-16!)
        ("c2_6.2G_5400_t4_top16_prose",    "prose",   ["--moe-ssd-mb", "5400", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("c2_6.2G_5400_t4_top16_code",     "code",    ["--moe-ssd-mb", "5400", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("c2_6.2G_5400_t4_top16_ru",       "russian", ["--moe-ssd-mb", "5400", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        # 5.47 GiB WS (4600 MiB -> 62.5% cache, 100/160 experts/layer!)
        ("c2_5.5G_4600_t4_top16_prose",    "prose",   ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("c2_5.5G_4600_t4_top16_code",     "code",    ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("c2_5.5G_4600_t4_top16_ru",       "russian", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("c2_5.5G_4600_t4_top12_prose",    "prose",   ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
        ("c2_5.5G_4600_t4_top12_code",     "code",    ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
        ("c2_5.5G_4600_t4_top12_ru",       "russian", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
        # 3.98 GiB WS (3100 MiB -> 41.9% cache, 67/160 experts/layer!)
        ("c2_4G_3100_t4_top16_prose",      "prose",   ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("c2_4G_3100_t4_top16_code",       "code",    ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
        ("c2_4G_3100_t4_top12_prose",      "prose",   ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
        ("c2_4G_3100_t4_top12_code",       "code",    ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
    ]:
        results["c2_live"][tag] = s15.run_case(M_C2, tag, pkey, extra, threads=4, n_gen=256, env_extra=envx)
        save_json(results)

    # SHA-256 bit-exactness on C2
    h_fr = s15.run_sha(M_C2, "c2_fullram",  ["-lm", "dio", "--moe-ssd-mb", "0", *NOOMP_T4])
    h_mn = s15.run_sha(M_C2, "c2_v53_3100", ["--moe-ssd-mb", "3100", *NOOMP_T4], PF_CLEAN)
    results["c2_bit_exact"] = {"fullram": h_fr, "mnemo3100": h_mn, "exact": h_fr == h_mn}
    print(f"  => C2 SHA-256 EXACT MATCH: {h_fr == h_mn} ({h_fr[:16]})", flush=True)
    save_json(results)

    # --- 3. Build & Benchmark C3_exps_q3_k (-2,257 MiB, 6.29 GiB total, ALL dense untouched!) with PF_CLEAN ---
    print("\n=== 3. Benchmarking C3_exps_q3_k (6.29 GiB, KLD=0.085, ALL top-16) + PF_CLEAN (-t 4) ===", flush=True)
    try:
        s15.run_quant(M_ORIG, M_C3_TMP, ["--tensor-type", r"ffn_(gate|up|down)_exps\.weight$=q3_k"])
        for tag, pkey, extra, envx in [
            ("c3_5.5G_4600_t4_top16_prose", "prose",   ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
            ("c3_5.5G_4600_t4_top16_code",  "code",    ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
            ("c3_5.5G_4600_t4_top16_ru",    "russian", ["--moe-ssd-mb", "4600", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
            ("c3_4G_3100_t4_top16_prose",   "prose",   ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
            ("c3_4G_3100_t4_top16_code",    "code",    ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], PF_CLEAN),
            ("c3_4G_3100_t4_top12_prose",   "prose",   ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
            ("c3_4G_3100_t4_top12_code",    "code",    ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], {**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"}),
        ]:
            results["c3_live"][tag] = s15.run_case(M_C3_TMP, tag, pkey, extra, threads=4, n_gen=256, env_extra=envx)
            save_json(results)

        # Strict 4.53 GiB RAM Limiter on BOTH C2 (near-lossless) and C3 (Q3_K exps)!
        print("\n=== 4. STRICT 4.53 GiB RAM LIMITER (-t 4, 0 UI drops) ===", flush=True)
        lim = m.ZeroCommitRAMLimiter()
        try:
            lim.acquire(target_avail_phys_gib=4.6)
            results["limiter_4_53g"]["c2_4G_3100_top16_prose"] = s15.run_case(
                M_C2, "lim4.5G_c2_3100_top16_prose", "prose",
                ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], threads=4, n_gen=256, env_extra=PF_CLEAN,
            )
            results["limiter_4_53g"]["c2_4G_3100_top12_prose"] = s15.run_case(
                M_C2, "lim4.5G_c2_3100_top12_prose", "prose",
                ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4, *TOP12_KV], threads=4, n_gen=256, env_extra={**PF_CLEAN, "LLAMA_MOE_NORM_K2": "16"},
            )
            results["limiter_4_53g"]["c3_4G_3100_top16_prose"] = s15.run_case(
                M_C3_TMP, "lim4.5G_c3_3100_top16_prose", "prose",
                ["--moe-ssd-mb", "3100", "--moe-ssd-stats", *NOOMP_T4], threads=4, n_gen=256, env_extra=PF_CLEAN,
            )
            save_json(results)
        finally:
            lim.release()
    finally:
        if M_C3_TMP.exists():
            M_C3_TMP.unlink()
            print(f"[CLEANUP] Removed temporary {M_C3_TMP.name}", flush=True)

    print(f"\n[STEP 15 PART 2 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
