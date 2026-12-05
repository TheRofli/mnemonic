"""Step 12 — Stage 2 (E3 FR-Spec 65k d2t MTP + E7 top-6/top-4 k2-norm + real KLD evaluation):
1) E3: Benchmark mtp-Qwen4-35B-A3B-Q4_0-65k.gguf (72 MiB output.weight, 820 MiB total!) vs full 248k mtp-Q4_0 (1,020 MiB)
   on English prose, C++ code, and Russian technical text — in BOTH <= 8.0 GiB WS and Full-RAM, comparing
   GGML_OPENMP=OFF (--prio -1 --poll 0) and OpenMP (KMP_BLOCKTIME=1), with live UI Jitter monitor!
2) E7: Run real llama-perplexity --kl-divergence-base / --kl-divergence comparing:
   top-8 (reference) vs top-6 (std / k2=8 / k2=16) vs top-4 (std / k2=8 / k2=16),
   then measure live tok/s + <= 8.0 GiB WS + UI Jitter for the best KLD-verified combo!
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_stage1_e1_e2_e4 as s1

CLI_OMP   = s1.CLI_OMP
CLI_NOOMP = s1.CLI_NOOMP
PPL_NOOMP = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\build-mnemo-noomp\bin\llama-perplexity.exe")
M_Q4      = s1.M_Q4
D_Q4_FULL = s1.D_Q4
D_Q4_65K  = Path(r"D:\Research\moe-ssd-cpu\models\qwen4\MTP\mtp-Qwen4-35B-A3B-Q4_0-65k.gguf")
OUT_JSON  = Path(__file__).resolve().parent / "stage2_e3_e7_results.json"
KLD_TEXT  = Path(__file__).resolve().parent / "eval_kld_corpus.txt"
KLD_BASE  = Path(__file__).resolve().parent / "qwen4_top8_base.kld"

# Extend prompts with Russian technical prompt to test Cyrillic coverage of FR-Spec 65k d2t!
s1.PROMPTS["russian"] = (
    "Подробно объясни, как работают современные NVMe SSD: выравнивание износа, сборка мусора, "
    "таблица трансляции FTL и почему случайное чтение блоками 4 КБ под нагрузкой памяти Windows "
    "отличается от последовательного чтения с глубиной очереди QD=6 через Direct I/O."
)


def build_kld_corpus() -> Path:
    """Create a deterministic, uncontaminated, non-repeating ~6,500-token mixed corpus
    (Russian/English technical prose + C++ systems code + ML survey) from local project files."""
    root = Path(r"D:\Research\moe-ssd-cpu")
    slices = [
        (root / "REPORT.md", 0, 10000),
        (root / "experiments" / "step08_stage4_cpp" / "ggml-moe-ssd.cpp", 0, 10000),
        (root / "literature" / "MNEMO-2026-MOE-MODEL-SURVEY.md", 0, 10000),
    ]
    parts = []
    for p, start, length in slices:
        txt = p.read_text(encoding="utf-8", errors="replace")
        parts.append(f"=== {p.name} ===\n" + txt[start:start + length] + "\n\n")
    KLD_TEXT.write_text("".join(parts), encoding="utf-8")
    return KLD_TEXT


def save_json(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_kld(tag: str, extra: list[str], env_extra: dict[str, str] | None = None, is_base: bool = False) -> dict:
    cmd = [
        str(PPL_NOOMP), "-m", str(M_Q4),
        "-ngl", "0", "-t", "8", "--prio", "-1", "--poll", "0",
        "-lm", "dio", "--moe-ssd-mb", "0",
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
        if any(k in s for k in ("Final estimate: PPL", "Mean   KLD", "Mean KLD", "99.0%", "99%", "Same top p", "Same top-1", "KLD", "PPL", "error", "Error")):
            if not s.startswith("["):
                metrics["lines"].append(s)
    print(f"\n[KLD {tag}] rc={p.returncode} wall={dt:.1f}s", flush=True)
    for l in metrics["lines"][-12:]:
        print(f"  {l}", flush=True)
    return metrics


def main() -> None:
    for p in (CLI_NOOMP, CLI_OMP, PPL_NOOMP, M_Q4, D_Q4_FULL, D_Q4_65K):
        assert p.exists(), f"Missing {p}"

    results: dict = {
        "note": "Stage 2 (E3 FR-Spec 65k d2t MTP + E7 top-k2 normalization + real KLD) on Qwen4-35B-A3B-UD-Q4_K_M, Zen 3 DDR4, GPU OFF.",
        "e3_frspec_65k": {},
        "e7_kld_eval": {},
        "e7_live_8gib": {},
    }

    # --- 1. E3: FR-Spec 65k d2t MTP (72 MiB head, 820 MiB total) vs Full 248k MTP (1020 MiB) ---
    print("=== E3: FR-SPEC 65k d2t MTP (72 MiB head) vs 248k MTP (273 MiB head) (n=256) ===", flush=True)
    base_noomp = ["--moe-ssd-mb", "3650", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0"]
    base_omp   = ["--moe-ssd-mb", "3650", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    e3_cases = [
        # Strict <= 8.0 GiB WS head-to-head: 248k vs 65k FR-Spec across prose, code, russian!
        ("8GB_noomp_248k_n1_p0_prose",     CLI_NOOMP, "prose",   [*base_noomp, "-md", str(D_Q4_FULL), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {}),
        ("8GB_noomp_65k_n1_p0_prose",      CLI_NOOMP, "prose",   [*base_noomp, "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {}),
        ("8GB_noomp_65k_n2_p06_prose",     CLI_NOOMP, "prose",   [*base_noomp, "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.6"], 5, {}),
        ("8GB_noomp_65k_n1_p0_code",       CLI_NOOMP, "code",    [*base_noomp, "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {}),
        ("8GB_noomp_65k_n2_p06_code",      CLI_NOOMP, "code",    [*base_noomp, "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.6"], 5, {}),
        ("8GB_noomp_65k_n1_p0_russian",    CLI_NOOMP, "russian", [*base_noomp, "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {}),
        ("8GB_noomp_248k_n1_p0_russian",   CLI_NOOMP, "russian", [*base_noomp, "-md", str(D_Q4_FULL), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {}),
        # Also test OMP KMP_BLOCKTIME=1 (our E1 fastest zero-lag mode!) with FR-Spec 65k in <= 8.0 GiB WS!
        ("8GB_ompBT1_65k_n1_p0_prose",     CLI_OMP,   "prose",   [*base_omp,   "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1"}),
        ("8GB_ompBT1_65k_n1_p0_code",      CLI_OMP,   "code",    [*base_omp,   "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1"}),
        # Full-RAM ceiling comparison: 248k vs 65k FR-Spec (ompBT1 -t 5)
        ("fullram_ompBT1_248k_n1_p0",      CLI_OMP,   "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-md", str(D_Q4_FULL), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1"}),
        ("fullram_ompBT1_65k_n1_p0",       CLI_OMP,   "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1"}),
        ("fullram_ompBT1_65k_n2_p06",      CLI_OMP,   "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-md", str(D_Q4_65K),  "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.6"], 5, {"KMP_BLOCKTIME": "1"}),
    ]
    for tag, cli, pkey, extra, th, envx in e3_cases:
        results["e3_frspec_65k"][tag] = s1.run_case(cli, tag, pkey, extra, th, n_gen=256, env_extra=envx)
        save_json(results)

    # --- 2. E7: REAL KLD Evaluation (top-8 base vs top-6 std/k2=8/k2=16 vs top-4 std/k2=8/k2=16) ---
    print("\n=== E7: REAL KLD + TOP-1 EVALUATION (llama-perplexity, 8 chunks x 512 tok = 4096 tok) ===", flush=True)
    build_kld_corpus()
    if KLD_BASE.exists():
        KLD_BASE.unlink()
    results["e7_kld_eval"]["top8_base"]      = run_kld("top8_base",      [], is_base=True)
    results["e7_kld_eval"]["top6_std"]       = run_kld("top6_std",       ["--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "0"})
    results["e7_kld_eval"]["top6_k2_8"]      = run_kld("top6_k2_8",      ["--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"})
    results["e7_kld_eval"]["top6_k2_16"]     = run_kld("top6_k2_16",     ["--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "16"})
    results["e7_kld_eval"]["top4_std"]       = run_kld("top4_std",       ["--override-kv", "qwen4exp.expert_used_count=int:4"], {"LLAMA_MOE_NORM_K2": "0"})
    results["e7_kld_eval"]["top4_k2_8"]      = run_kld("top4_k2_8",      ["--override-kv", "qwen4exp.expert_used_count=int:4"], {"LLAMA_MOE_NORM_K2": "8"})
    results["e7_kld_eval"]["top4_k2_16"]     = run_kld("top4_k2_16",     ["--override-kv", "qwen4exp.expert_used_count=int:4"], {"LLAMA_MOE_NORM_K2": "16"})
    save_json(results)

    # --- 3. E7 Live Speed in <= 8.0 GiB WS (top-6 k2=16 + FR-Spec 65k MTP, zero-lag) ---
    print("\n=== E7 LIVE: <= 8.0 GiB WS + FR-SPEC 65k MTP + TOP-6 (k2=16) & TOP-4 (k2=16) ===", flush=True)
    e7_live = [
        ("8GB_ompBT1_65k_n1_top6_k2_16_prose", CLI_OMP,   "prose", [*base_omp,   "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "16"}),
        ("8GB_ompBT1_65k_n1_top6_k2_16_code",  CLI_OMP,   "code",  [*base_omp,   "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "16"}),
        ("8GB_noomp_65k_n1_top6_k2_16_prose",  CLI_NOOMP, "prose", [*base_noomp, "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"LLAMA_MOE_NORM_K2": "16"}),
        ("8GB_ompBT1_65k_n1_top4_k2_16_prose", CLI_OMP,   "prose", [*base_omp,   "--override-kv", "qwen4exp.expert_used_count=int:4", "-md", str(D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "16"}),
    ]
    for tag, cli, pkey, extra, th, envx in e7_live:
        results["e7_live_8gib"][tag] = s1.run_case(cli, tag, pkey, extra, th, n_gen=256, env_extra=envx)
        save_json(results)

    # Clean up large temporary KLD logits file after evaluation
    if KLD_BASE.exists():
        KLD_BASE.unlink()
    print(f"\n[STAGE 2 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
