"""Step 14 (Part 2) — Live Speed, <= 8.0 GiB WS, UI Jitter & Bit-Exactness Benchmark for E5 Winners on Qwen4-35B-A3B.

Tests the two Pareto winners from Part 1 (e5_kld_matrix.json):
  1) V2a_claude_safe_q4_k (-617.5 MiB dense, Mean KLD 0.0410, p99 0.3589, PPL -0.89%):
     - Full-RAM (ompBT1 -t 5, NO-SPEC & FR-Spec 65k MTP)
     - Strict <= 8.0 GiB WS (--moe-ssd-mb 4250, +600 MiB extra hot expert cache!)
  2) V4_all_safe_q4_k_out_q4_k (-902.5 MiB dense, Mean KLD 0.0696, p99 0.5311, PPL +0.83%):
     - Full-RAM (ompBT1 -t 5, NO-SPEC, FR-Spec 65k MTP, and FR-Spec 65k + top-6 k2=8)
     - Strict <= 8.0 GiB WS (--moe-ssd-mb 4550, +900 MiB extra hot expert cache! Prose / C++ Code / Russian, both ompBT1 and noomp, top-8 and top-6 k2=8)
     - SHA-256 bit-exactness verification (Full-RAM vs mnemo Direct I/O vs mnemo + FR-Spec 65k)
     - Combined KLD verification of V4 + top-6 k2=8 (so combined quality is measured, never guessed!)

Leaves ONLY the winning V4 file in models/qwen4/E5_work/ (with 0-byte split-2 hardlink).
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"D:\Research\moe-ssd-cpu")
sys.path.insert(0, str(ROOT / "experiments" / "step12_qwen4_opt"))
sys.path.insert(0, str(ROOT / "experiments" / "step14_qwen4_e5"))

import bench_stage1_e1_e2_e4 as s1
import bench_stage2_e3_e7 as s2
import bench_e5_kld as e5k

CLI_OMP   = s1.CLI_OMP
CLI_NOOMP = s1.CLI_NOOMP
D_Q4_65K  = s2.D_Q4_65K
WORK_S1   = e5k.WORK_S1
OUT_JSON  = Path(__file__).resolve().parent / "e5_live_results.json"

# Ensure russian prompt is registered in s1.PROMPTS
s1.PROMPTS["russian"] = (
    "Подробно объясни, как работают современные NVMe SSD: выравнивание износа, сборка мусора, "
    "таблица трансляции FTL и почему случайное чтение блоками 4 КБ под нагрузкой памяти Windows "
    "отличается от последовательного чтения с глубиной очереди QD=6 через Direct I/O."
)


def run_case_model(
    cli: Path,
    model_path: Path,
    tag: str,
    pkey: str,
    extra: list[str],
    threads: int = 5,
    n_gen: int = 256,
    env_extra: dict[str, str] | None = None,
) -> dict:
    """Identical to s1.run_case, parameterized by model_path."""
    old_m = s1.M_Q4
    s1.M_Q4 = model_path
    try:
        return s1.run_case(cli, tag, pkey, extra, threads, n_gen=n_gen, env_extra=env_extra)
    finally:
        s1.M_Q4 = old_m


def run_sha_check(model_path: Path, tag: str, extra: list[str]) -> dict:
    cmd = [
        str(CLI_NOOMP), "-m", str(model_path),
        "-ngl", "0", "-t", "5", "-td", "5",
        "-c", "4096", "--temp", "0", "--seed", "42",
        "-n", "64", "--single-turn", "--simple-io", "--show-timings",
        "-p", s1.PROMPTS["prose"],
        *extra,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    lines = p.stdout.splitlines()
    gen_lines = []
    started = False
    for line in lines:
        if line.startswith("> "):
            started = True
            continue
        if started:
            if line.strip().startswith("[ Prompt:") or line.strip() == "Exiting...":
                break
            gen_lines.append(line)
    gen_text = "\n".join(gen_lines).strip()
    sha = hashlib.sha256(gen_text.encode("utf-8")).hexdigest()
    print(f"  [BIT-EXACT {tag:28s}] rc={p.returncode} wall={dt:4.1f}s len={len(gen_text)} sha256={sha[:16]}", flush=True)
    return {"tag": tag, "rc": p.returncode, "wall_s": round(dt, 2), "len": len(gen_text), "sha256": sha}


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    e5k.ensure_split2_hardlink()
    v_map = {v["id"]: v for v in e5k.VARIANTS}

    results: dict = {
        "note": "Step 14 Part 2 — Live tok/s, <=8.0 GiB WS, UI Jitter, and SHA-256 bit-exactness for E5 winners (V2a & V4) on Qwen4-35B-A3B, Pure CPU Zen 3 DDR4 (-t 5).",
        "v2a_live": {},
        "v4_live": {},
        "v4_bit_exact": {},
        "v4_top6_k2_8_kld": {},
    }

    # --- 1. Build & Benchmark V2a_claude_safe_q4_k (-617.5 MiB, Mean KLD 0.0410) ---
    print("=== 1. Building & Benchmarking V2a_claude_safe_q4_k (-617.5 MiB, Mean KLD 0.0410) ===", flush=True)
    e5k.run_quantize(v_map["V2a_claude_safe_q4_k"])

    mtp_65k = ["-md", str(D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]
    base_omp_v2a   = ["--moe-ssd-mb", "4250", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    base_noomp_v2a = [*base_omp_v2a, "--prio", "-1", "--poll", "0"]

    v2a_cases = [
        ("v2a_fullram_ompBT1_nospec_prose",    CLI_OMP,   "prose", ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128"], {"KMP_BLOCKTIME": "1"}),
        ("v2a_fullram_ompBT1_65k_prose",       CLI_OMP,   "prose", ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("v2a_8GB_ompBT1_65k_prose",           CLI_OMP,   "prose", [*base_omp_v2a,   *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("v2a_8GB_noomp_65k_prose",            CLI_NOOMP, "prose", [*base_noomp_v2a, *mtp_65k], {}),
        ("v2a_8GB_ompBT1_65k_code",            CLI_OMP,   "code",  [*base_omp_v2a,   *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("v2a_8GB_ompBT1_65k_russian",         CLI_OMP,   "russian", [*base_omp_v2a, *mtp_65k], {"KMP_BLOCKTIME": "1"}),
    ]
    for tag, cli, pkey, extra, envx in v2a_cases:
        results["v2a_live"][tag] = run_case_model(cli, WORK_S1, tag, pkey, extra, threads=5, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 2. Build & Benchmark V4_all_safe_q4_k_out_q4_k (-902.5 MiB, Mean KLD 0.0696, PPL +0.83%) ---
    print("\n=== 2. Building & Benchmarking V4_all_safe_q4_k_out_q4_k (-902.5 MiB, Mean KLD 0.0696) ===", flush=True)
    e5k.run_quantize(v_map["V4_all_safe_q4_k_out_q4_k"])

    # With -902.5 MiB saved vs original (where 3650 MiB landed at 7.95 GiB WS),
    # 4550 MiB lands right at <= 7.95 GiB WS (+900 MiB extra hot expert cache!)
    base_omp_v4   = ["--moe-ssd-mb", "4550", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    base_noomp_v4 = [*base_omp_v4, "--prio", "-1", "--poll", "0"]
    top6_kv       = ["--override-kv", "qwen4exp.expert_used_count=int:6"]

    v4_cases = [
        ("v4_fullram_ompBT1_nospec_prose",         CLI_OMP,   "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128"], {"KMP_BLOCKTIME": "1"}),
        ("v4_fullram_ompBT1_65k_prose",            CLI_OMP,   "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("v4_fullram_ompBT1_65k_top6k28_prose",    CLI_OMP,   "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", *top6_kv, *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
        ("v4_8GB_ompBT1_nospec_prose",             CLI_OMP,   "prose",   [*base_omp_v4], {"KMP_BLOCKTIME": "1"}),
        ("v4_8GB_ompBT1_65k_prose",                CLI_OMP,   "prose",   [*base_omp_v4,   *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("v4_8GB_noomp_65k_prose",                 CLI_NOOMP, "prose",   [*base_noomp_v4, *mtp_65k], {}),
        ("v4_8GB_ompBT1_65k_code",                 CLI_OMP,   "code",    [*base_omp_v4,   *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("v4_8GB_noomp_65k_code",                  CLI_NOOMP, "code",    [*base_noomp_v4, *mtp_65k], {}),
        ("v4_8GB_ompBT1_65k_russian",              CLI_OMP,   "russian", [*base_omp_v4,   *mtp_65k], {"KMP_BLOCKTIME": "1"}),
        ("v4_8GB_ompBT1_65k_top6k28_prose",        CLI_OMP,   "prose",   [*base_omp_v4,   *top6_kv, *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
        ("v4_8GB_ompBT1_65k_top6k28_code",         CLI_OMP,   "code",    [*base_omp_v4,   *top6_kv, *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
        ("v4_8GB_ompBT1_65k_top6k28_russian",      CLI_OMP,   "russian", [*base_omp_v4,   *top6_kv, *mtp_65k], {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
    ]
    for tag, cli, pkey, extra, envx in v4_cases:
        results["v4_live"][tag] = run_case_model(cli, WORK_S1, tag, pkey, extra, threads=5, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 3. SHA-256 Bit-Exactness on V4 (Full-RAM == mnemo Direct I/O == mnemo + FR-Spec 65k) ---
    print("\n=== 3. SHA-256 Bit-Exactness Check on V4 (--temp 0, n=64) ===", flush=True)
    results["v4_bit_exact"]["fullram_nospec"] = run_sha_check(
        WORK_S1, "v4_fullram_nospec",
        ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0"],
    )
    results["v4_bit_exact"]["mnemo4550_nospec"] = run_sha_check(
        WORK_S1, "v4_mnemo4550_nospec",
        [*base_noomp_v4],
    )
    results["v4_bit_exact"]["mnemo4550_65k"] = run_sha_check(
        WORK_S1, "v4_mnemo4550_65k",
        [*base_noomp_v4, *mtp_65k],
    )
    h0 = results["v4_bit_exact"]["fullram_nospec"]["sha256"]
    h1 = results["v4_bit_exact"]["mnemo4550_nospec"]["sha256"]
    h2 = results["v4_bit_exact"]["mnemo4550_65k"]["sha256"]
    results["v4_bit_exact"]["all_match"] = (h0 == h1 == h2)
    print(f"  => V4 3-way SHA-256 EXACT MATCH: {h0 == h1 == h2} ({h0[:16]})", flush=True)
    save_json(results)

    # --- 4. Measure combined KLD of V4 + top-6 (k2=8) vs original UD-Q4_K_M ---
    print("\n=== 4. Combined KLD Check: V4 + top-6 (k2=8) vs original UD-Q4_K_M ===", flush=True)
    try:
        if e5k.KLD_BASE.exists():
            e5k.KLD_BASE.unlink()
        e5k.run_kld("orig_base", e5k.ORIG_S1, is_base=True)
        cmd = [
            str(e5k.PPL_EXE), "-m", str(WORK_S1),
            "-ngl", "0", "-t", "8", "--prio", "-1", "--poll", "0",
            "-lm", "dio", "--moe-ssd-mb", "0",
            "-c", "512", "-b", "512", "-ub", "128",
            "--override-kv", "qwen4exp.expert_used_count=int:6",
            "-f", str(e5k.KLD_TEXT), "--chunks", "8",
            "--kl-divergence-base", str(e5k.KLD_BASE), "--kl-divergence",
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["LLAMA_MOE_NORM_K2"] = "8"
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        dt = time.perf_counter() - t0
        parsed = e5k.parse_kld_output(p.stdout + "\n" + p.stderr)
        parsed["rc"] = p.returncode
        parsed["wall_s"] = round(dt, 1)
        results["v4_top6_k2_8_kld"] = parsed
        print(
            f"[KLD V4+top6_k2=8] rc={p.returncode} wall={dt:.1f}s "
            f"PPL={parsed.get('ppl')} dPPL={parsed.get('ppl_rel_pct')}% "
            f"meanKLD={parsed.get('mean_kld')} p99={parsed.get('p99_kld')} top1={parsed.get('same_top1_pct')}%",
            flush=True,
        )
        save_json(results)
    finally:
        if e5k.KLD_BASE.exists():
            e5k.KLD_BASE.unlink()

    print(f"\n[E5 PART 2 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
