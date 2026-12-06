"""Phase B1 Part 2 Continuation + 4K Prefill Suite (loads existing Part 1 & KLD from phase_b1_complete_results.json):
  - [1.4] MiniCPM5-15B-A2.5B 4K Long-Prompt Prefill (3100 MiB SSD): QD=2 ub=512 vs QD=6 ub=512 vs QD=6 ub=2048
  - [2.1] Qwen4 V2a Bit-Exactness (-nr Full-RAM vs -nr 4250 MiB SSD)
  - [2.3] Qwen4 Live Speed & Stretch-to-20 Matrix (V2a & E6 Q3_K, FR-Spec 65k MTP, Full-RAM & <= 8.0 GiB WS)
  - [2.4] Qwen4 Hit-Rate-Gated Adaptive MTP (cold 2400 MiB SSD)
  - [2.5] Qwen4 V2a 4K Long-Prompt Prefill (4250 MiB SSD): QD=2 ub=512 vs QD=6 ub=512 vs QD=6 ub=2048
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step17_v6_phase_b1")
sys.path.insert(0, str(OUT_DIR))
import run_phase_b1_complete as b1

PROMPT_4K = OUT_DIR / "prompt_4k.txt"

def main() -> None:
    results = json.loads(b1.OUT_JSON.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # [1.4] MiniCPM5 4K Long-Prompt Prefill (3100 MiB SSD)
    # -------------------------------------------------------------------------
    print("\n[1.4] MiniCPM5 4K Long-Prompt Prefill (3100 MiB SSD): QD=2 ub=512 vs QD=6 ub=512 vs QD=6 ub=2048...", flush=True)
    mc_prefill = []
    for pname, ub, qd in [("qd2_ub512_v54", 512, 2), ("qd6_ub512_v60", 512, 6), ("qd6_ub2048_v60", 2048, 6)]:
        r = b1.run_cli_monitored(
            b1.CLI_NOOMP, b1.M_MINICPM,
            ["-c", "8192", "-nr", "--prio", "-1", "--poll", "50", "-b", str(ub), "-ub", str(ub), "--moe-ssd-mb", "3100"],
            threads=4, n_gen=16, prompt_file=PROMPT_4K,
            env_extra={"LLAMA_MOE_SSD_PREFILL_QD": str(qd)},
            timeout_s=480,
        )
        row = {"config": pname, "ub": ub, "qd": qd, **r}
        mc_prefill.append(row)
        print(f"  {pname:16s}: pp={r['pp_tps']:6.2f} tok/s | wall={r['wall_s']:5.1f}s | prefill_SSD={r['prefill_ssd_gib']} GiB | wait={r['prefill_wait_ms']} ms | ui_drops={r['ui_drops_16ms']}", flush=True)
    results["part1_minicpm5"]["prefill_4k"] = mc_prefill
    b1.save(results)

    # -------------------------------------------------------------------------
    # [2.1] Qwen4 V2a Bit-Exactness (-nr Full-RAM vs -nr 4250 MiB SSD)
    # -------------------------------------------------------------------------
    q4_omp_env = {"KMP_BLOCKTIME": "1"}
    q4_base_args = ["-c", "4096", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0"]
    q4_mtp1 = ["-md", str(b1.D_Q4_65K), "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]
    q4_mtp2 = ["-md", str(b1.D_Q4_65K), "--spec-draft-n-max", "2", "--spec-draft-p-min", "0.5"]

    print("\n[2.1] Qwen4 V2a Bit-Exactness (-nr Full-RAM vs -nr 4250 MiB SSD, NO-SPEC)...", flush=True)
    qf = b1.run_cli_monitored(b1.CLI_OMP, b1.M_Q4_V2A, q4_base_args + ["-nr"], threads=5, n_gen=96, env_extra=q4_omp_env)
    qs = b1.run_cli_monitored(b1.CLI_OMP, b1.M_Q4_V2A, q4_base_args + ["-nr", "--moe-ssd-mb", "4250"], threads=5, n_gen=96, env_extra=q4_omp_env)
    q4_exact = (qf["sha256_16"] == qs["sha256_16"])
    print(f"  Full-RAM (-nr): {qf['tg_tps']} tok/s ws={qf['peak_ws_gib']}G sha={qf['sha256_16']} | "
          f"SSD 4250M (-nr): {qs['tg_tps']} tok/s ws={qs['peak_ws_gib']}G sha={qs['sha256_16']} | BIT-EXACT={q4_exact}", flush=True)
    results["part2_qwen4"]["bit_exactness_nr"] = {"full_ram": qf, "ssd_4250": qs, "match": q4_exact}
    b1.save(results)

    # -------------------------------------------------------------------------
    # [2.3] Qwen4 Live Speed & Stretch-to-20 Matrix (FR-Spec 65k MTP, ompBT1 -t 5)
    # -------------------------------------------------------------------------
    print("\n[2.3] Qwen4 Live Speed & Stretch-to-20 Matrix (FR-Spec 65k MTP, ompBT1 -t 5)...", flush=True)
    q4_speed = []
    q4_matrix = [
        ("v2a_full_top8_mtp1",         b1.M_Q4_V2A, q4_mtp1, {}, ("prose", "code")),
        ("v2a_full_top8_mtp2",         b1.M_Q4_V2A, q4_mtp2, {}, ("prose",)),
        ("v2a_full_static6_mtp1",      b1.M_Q4_V2A, q4_mtp1 + ["--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}, ("prose",)),
        ("v2a_full_tail088_mtp1",      b1.M_Q4_V2A, q4_mtp1, {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("v2a_8G_top8_mtp1",           b1.M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250"], {}, ("prose", "code")),
        ("v2a_8G_static6_mtp1",        b1.M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250", "--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}, ("prose", "code")),
        ("v2a_8G_tail088_mtp1",        b1.M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250"], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("v2a_8G_tail085_mtp1",        b1.M_Q4_V2A, q4_mtp1 + ["--moe-ssd-mb", "4250"], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose",)),
        ("e6_q3k_full_top8_mtp1",      b1.M_Q4_E6,  q4_mtp1, {}, ("prose", "code")),
        ("e6_q3k_full_top8_mtp2",      b1.M_Q4_E6,  q4_mtp2, {}, ("prose",)),
        ("e6_q3k_full_tail088_mtp1",   b1.M_Q4_E6,  q4_mtp1, {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("e6_q3k_full_tail085_mtp2",   b1.M_Q4_E6,  q4_mtp2, {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose",)),
        ("e6_q3k_8G_top8_mtp1",        b1.M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450"], {}, ("prose", "code")),
        ("e6_q3k_8G_static6_mtp1",     b1.M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450", "--override-kv", "qwen4exp.expert_used_count=int:6"], {"LLAMA_MOE_NORM_K2": "8"}, ("prose",)),
        ("e6_q3k_8G_tail088_mtp1",     b1.M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450"], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose", "code")),
        ("e6_q3k_8G_tail085_mtp1",     b1.M_Q4_E6,  q4_mtp1 + ["--moe-ssd-mb", "4450"], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "4"}, ("prose",)),
    ]
    for tag, mpath, eargs, eenv, pkeys in q4_matrix:
        env = {**q4_omp_env, **eenv}
        for pkey in pkeys:
            r = b1.run_cli_monitored(b1.CLI_OMP, mpath, q4_base_args + eargs, threads=5, n_gen=192, prompt=b1.PROMPTS[pkey], env_extra=env)
            row = {"tag": tag, "prompt": pkey, **r}
            q4_speed.append(row)
            print(f"  [{tag:26s}][{pkey:5s}]: {r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | ui_max={r['ui_max_ms']:4.1f}ms ({r['ui_drops_16ms']} dr) | avg_k={r['avg_k']} | hit+pf={r['hit_pf_pct']}% wait={r['decode_wait_ms']}ms", flush=True)
    results["part2_qwen4"]["decode_speed"] = q4_speed
    b1.save(results)

    # -------------------------------------------------------------------------
    # [2.4] Hit-Rate-Gated Adaptive MTP Test (Cold 2400 MiB SSD on Qwen4 V2a)
    # -------------------------------------------------------------------------
    print("\n[2.4] Hit-Rate-Gated Adaptive MTP Test (Cold 2400 MiB SSD on Qwen4 V2a)...", flush=True)
    amtp_rows = []
    for tag, eargs, eenv in [
        ("cold2400_nospec",           ["--moe-ssd-mb", "2400"], {}),
        ("cold2400_mtp1_always_on",   ["--moe-ssd-mb", "2400"] + q4_mtp1, {}),
        ("cold2400_mtp1_adaptive070", ["--moe-ssd-mb", "2400"] + q4_mtp1, {"LLAMA_MOE_SSD_ADAPTIVE_MTP": "0.70"}),
        ("cold2400_mtp1_adaptive060", ["--moe-ssd-mb", "2400"] + q4_mtp1, {"LLAMA_MOE_SSD_ADAPTIVE_MTP": "0.60"}),
    ]:
        r = b1.run_cli_monitored(b1.CLI_OMP, b1.M_Q4_V2A, q4_base_args + eargs, threads=5, n_gen=160, prompt=b1.PROMPTS["prose"], env_extra={**q4_omp_env, **eenv})
        row = {"tag": tag, **r}
        amtp_rows.append(row)
        print(f"  {tag:28s}: {r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | hit+pf={r['hit_pf_pct']}% | wait={r['decode_wait_ms']}ms | gated={r['adaptive_mtp_gated']}", flush=True)
    results["part2_qwen4"]["adaptive_mtp"] = amtp_rows
    b1.save(results)

    # -------------------------------------------------------------------------
    # [2.5] Qwen4 V2a 4K Long-Prompt Prefill (4250 MiB SSD)
    # -------------------------------------------------------------------------
    print("\n[2.5] Qwen4 V2a 4K Long-Prompt Prefill (4250 MiB SSD): QD=2 ub=512 vs QD=6 ub=512 vs QD=6 ub=2048...", flush=True)
    q4_prefill = []
    for pname, ub, qd in [("qd2_ub512_v54", 512, 2), ("qd6_ub512_v60", 512, 6), ("qd6_ub2048_v60", 2048, 6)]:
        r = b1.run_cli_monitored(
            b1.CLI_OMP, b1.M_Q4_V2A,
            ["-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0", "-b", str(ub), "-ub", str(ub), "--moe-ssd-mb", "4250"],
            threads=5, n_gen=16, prompt_file=PROMPT_4K,
            env_extra={**q4_omp_env, "LLAMA_MOE_SSD_PREFILL_QD": str(qd)},
            timeout_s=480,
        )
        row = {"config": pname, "ub": ub, "qd": qd, **r}
        q4_prefill.append(row)
        print(f"  {pname:16s}: pp={r['pp_tps']:6.2f} tok/s | wall={r['wall_s']:5.1f}s | prefill_SSD={r['prefill_ssd_gib']} GiB | wait={r['prefill_wait_ms']} ms | ui_drops={r['ui_drops_16ms']}", flush=True)
    results["part2_qwen4"]["prefill_4k"] = q4_prefill
    b1.save(results)

    print(f"\nALL_PHASE_B1_PART2_COMPLETE -> {b1.OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
