"""Verify mnemo v5.1 SHA-256 bit-exactness AND measure live speed of the KLD-winning E7 preset (k2=8 = native k_train!)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_stage1_e1_e2_e4 as s1
import bench_stage2_e3_e7 as s2

OUT_JSON = Path(__file__).resolve().parent / "stage2_verify_and_k2_8.json"


def run_completion_sha(cli: Path, tag: str, extra: list[str], env_extra: dict[str, str] | None = None) -> dict:
    cmd = [
        str(cli), "-m", str(s1.M_Q4),
        "-ngl", "0", "-t", "5", "-td", "5",
        "-c", "4096", "--temp", "0", "--seed", "42",
        "-n", "64", "--single-turn", "--simple-io", "--show-timings",
        "-p", s1.PROMPTS["prose"],
        *extra,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_MOE_", "OMP_", "KMP_"))}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    dt = time.perf_counter() - t0
    # Strip the header banner and final timing line to hash pure generated text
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
    return {"tag": tag, "rc": p.returncode, "wall_s": round(dt, 2), "len": len(gen_text), "sha256": sha, "preview": gen_text[:160]}


def main() -> None:
    results: dict = {"bit_exact": {}, "k2_8_live": {}}

    print("=== 1. SHA-256 BIT-EXACTNESS CHECK (mnemo v5.1, --temp 0, n=64) ===", flush=True)
    results["bit_exact"]["fullram_nospec"] = run_completion_sha(
        s1.CLI_NOOMP, "fullram_nospec",
        ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0"],
    )
    results["bit_exact"]["mnemo3650_nospec"] = run_completion_sha(
        s1.CLI_NOOMP, "mnemo3650_nospec",
        ["--moe-ssd-mb", "3650", "--moe-ssd-prefetch", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0"],
    )
    results["bit_exact"]["mnemo3650_frspec65k_n1"] = run_completion_sha(
        s1.CLI_NOOMP, "mnemo3650_frspec65k_n1",
        ["--moe-ssd-mb", "3650", "--moe-ssd-prefetch", "0", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--prio", "-1", "--poll", "0",
         "-md", str(s2.D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"],
    )
    h_ref = results["bit_exact"]["fullram_nospec"]["sha256"]
    h_mno = results["bit_exact"]["mnemo3650_nospec"]["sha256"]
    h_fr  = results["bit_exact"]["mnemo3650_frspec65k_n1"]["sha256"]
    print(f"  => FullRAM vs mnemo3650 NO-SPEC exact match: {h_ref == h_mno}", flush=True)
    print(f"  => FullRAM vs mnemo3650 FR-Spec 65k match  : {h_ref == h_fr}", flush=True)

    print("\n=== 2. LIVE SPEED FOR KLD-WINNING E7 PRESET (top-6, k2=8 + FR-Spec 65k, <= 8.0 GiB WS) ===", flush=True)
    base_omp   = ["--moe-ssd-mb", "3650", "--moe-ssd-prefetch", "0", "--moe-ssd-stats", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    base_noomp = [*base_omp, "--prio", "-1", "--poll", "0"]
    cases = [
        ("8GB_ompBT1_65k_n1_top6_k2_8_prose",   s1.CLI_OMP,   "prose",   [*base_omp,   "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(s2.D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
        ("8GB_ompBT1_65k_n1_top6_k2_8_code",    s1.CLI_OMP,   "code",    [*base_omp,   "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(s2.D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
        ("8GB_ompBT1_65k_n1_top6_k2_8_russian", s1.CLI_OMP,   "russian", [*base_omp,   "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(s2.D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
        ("8GB_noomp_65k_n1_top6_k2_8_prose",    s1.CLI_NOOMP, "prose",   [*base_noomp, "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(s2.D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"LLAMA_MOE_NORM_K2": "8"}),
        ("8GB_ompBT1_65k_n1_top4_k2_8_prose",   s1.CLI_OMP,   "prose",   [*base_omp,   "--override-kv", "qwen4exp.expert_used_count=int:4", "-md", str(s2.D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
        ("fullram_ompBT1_65k_n1_top6_k2_8",     s1.CLI_OMP,   "prose",   ["-lm", "dio", "--moe-ssd-mb", "0", "-ub", "128", "--override-kv", "qwen4exp.expert_used_count=int:6", "-md", str(s2.D_Q4_65K), "--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"], 5, {"KMP_BLOCKTIME": "1", "LLAMA_MOE_NORM_K2": "8"}),
    ]
    for tag, cli, pkey, extra, th, envx in cases:
        results["k2_8_live"][tag] = s1.run_case(cli, tag, pkey, extra, th, n_gen=256, env_extra=envx)
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[VERIFY + K2=8 DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
