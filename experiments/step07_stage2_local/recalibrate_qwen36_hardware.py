"""Re-calibrate Qwen3.6-35B-A3B v2 simulator using EXACT Stage 2 local hardware measurements
(Ryzen 7 5800XT + Samsung 970 EVO Plus D: + real GGUF layout + real CPU+NVMe contention bounds)
and compare side-by-side against live 16 GB RAM-limited llama.cpp (-lm mmap -nr) steady-state n=256 runs!
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "step05"))
sys.path.insert(0, str(ROOT / "experiments" / "step06_qwen36"))

from step05_v2_sim import NVMeProfile, SimConfigV2, simulate_doc_v2
from run_qwen36_sim import load_traces, make_schedule, L_QWEN, E_QWEN, K_QWEN, ATTN_FRAC, SHARED_FRAC, WARMUP

PART1_JSON = Path(__file__).resolve().parent / "stage2_part1_results.json"
PART2B_JSON = Path(__file__).resolve().parent / "stage2_part2b_steadystate256.json"
OUT_JSON = Path(__file__).resolve().parent / "stage2_recalibrated_comparison.json"

_DOCS = None


def _init_worker():
    global _DOCS
    _, _DOCS = load_traces()


def _eval_one(args):
    tag, rname, avail_gib, total_slots, cfg, sched_spec = args
    stalls, totals, hits, ssd_mibs, wasted_mibs = [], [], [], [], []
    ood_stalls = []
    for d in _DOCS:
        sched = make_schedule(d, sched_spec)
        r = simulate_doc_v2(d["topk"], cfg, policy="lfu_decay", router_weights=d["topw"], prefetch_schedule=sched)
        stalls.append(r["mean_stall_ms"])
        totals.append(r["mean_total_ms"])
        hits.append(r["cache_hit_rate"])
        ssd_mibs.append(r["ssd_mib_per_tok"])
        wasted_mibs.append(r["wasted_pf_mib_per_tok"])
        if d["domain"] == "finance_ood":
            ood_stalls.append(r["mean_stall_ms"])

    mean_stall = float(np.mean(stalls))
    mean_tot = float(np.mean(totals))
    mean_ssd = float(np.mean(ssd_mibs))
    mean_waste = float(np.mean(wasted_mibs))
    useful_ssd = max(1e-6, mean_ssd - mean_waste)
    ra = mean_ssd / useful_ssd

    return {
        "tag": tag,
        "regime": rname,
        "avail_gib": avail_gib,
        "total_slots": total_slots,
        "cache_gib": round(total_slots * cfg.expert_mib_q4 / 1024.0, 2),
        "cache_pct": round(100.0 * total_slots / (L_QWEN * E_QWEN), 1),
        "stall_ms": round(mean_stall, 2),
        "ood_stall_ms": round(float(np.mean(ood_stalls)), 2),
        "total_ms": round(mean_tot, 2),
        "tok_s": round(1000.0 / mean_tot, 2),
        "hit_pct": round(100.0 * float(np.mean(hits)), 1),
        "ra": round(ra, 3),
        "mib_per_tok": round(mean_ssd, 1),
    }


def make_nvme(exp_mib: float, t_1exp_ms: float, t_2exp_ms: float) -> NVMeProfile:
    # Exact match at size=exp_mib: set seek=0, bw = exp_mib / t_ms
    return NVMeProfile(
        qd1_seek_ms=0.0, qd1_bw_mib_ms=exp_mib / t_1exp_ms,
        qd2_seek_ms=0.0, qd2_bw_mib_ms=exp_mib / t_2exp_ms,
        qd4_seek_ms=0.0, qd4_bw_mib_ms=exp_mib / t_2exp_ms,
    )


def main():
    t0 = time.time()
    p1 = json.loads(PART1_JSON.read_text(encoding="utf-8"))
    p2b = json.loads(PART2B_JSON.read_text(encoding="utf-8")) if PART2B_JSON.exists() else {}

    exp_mib = float(p1["gguf_layout"]["single_expert_mib_mean"])  # 1.8225 MiB
    t_3s_1exp = float(p1["nvme_1blob_vs_3slice"]["runs"]["3slice_QD3"]["eff_ms_per_expert_med"])  # 0.5841 ms
    t_3s_2exp = float(p1["nvme_1blob_vs_3slice"]["runs"]["3slice_QD6"]["eff_ms_per_expert_med"])  # 0.5733 ms
    cont_bw = float(p1["thermal_and_contention"]["concurrent_cpu_nvme_7t"]["nvme_qd2_gb_s"])  # 2.265 GB/s
    idle_bw = float(p1["nvme_1blob_vs_3slice"]["runs"]["3slice_QD6"]["bw_gb_s_med"])  # 3.323 GB/s
    worst_slowdown = idle_bw / cont_bw  # 1.467x

    hw_regimes = {
        "A_optimistic_async_io": {
            "layer_compute_ms": 2.225,  # real -t 7 Full-RAM (89.0 ms/tok = 11.24 tok/s)
            "nvme": make_nvme(exp_mib, t_3s_1exp, t_3s_2exp),
            "desc": "Real -t 7 compute (89.0 ms/tok, 11.24 tok/s) + stock GGUF 3slice_QD3/QD6 (3.26-3.32 GB/s, zero extra contention)",
        },
        "B_realistic_proportional_tax": {
            "layer_compute_ms": 2.40,  # +8% CPU tax (scaled for ~30-35% I/O duty cycle vs 100%-blast test) -> 96.0 ms/tok (10.42 tok/s)
            "nvme": make_nvme(exp_mib, t_3s_1exp * 1.15, t_3s_2exp * 1.15),  # ~2.85 GB/s
            "desc": "Realistic ~30-35% I/O duty cycle: +8% CPU tax (96.0 ms/tok) + 2.85 GB/s NVMe",
        },
        "C_worst_case_100pct_blast": {
            "layer_compute_ms": 2.826,  # exact measured contention-7t (113.0 ms/tok = 8.85 tok/s)
            "nvme": make_nvme(exp_mib, t_3s_1exp * worst_slowdown, t_3s_2exp * worst_slowdown),  # 2.265 GB/s
            "desc": "Worst-case 100%-blast contention-7t (113.0 ms/tok CPU + 2.27 GB/s NVMe)",
        },
    }

    # Exact RAM budgets matching Part 2B (total available RAM minus 3.6 GiB fixed = 2.38 GiB non-routed + 1.22 GiB KV/runtime):
    # 8.5 GiB avail -> 4.9 GiB expert cache = 2720 slots (68/layer, 26.6%)
    # 6.5 GiB avail -> 2.9 GiB expert cache = 1600 slots (40/layer, 15.6%)
    # 5.0 GiB avail -> 1.4 GiB expert cache =  760 slots (19/layer,  7.4%)
    budgets = [
        (8.5, 2720),
        (6.5, 1600),
        (5.0, 760),
    ]

    jobs = []
    for rname, rspec in hw_regimes.items():
        lc = rspec["layer_compute_ms"]
        nvme = rspec["nvme"]
        for avail_gib, total_slots in budgets:
            # 1. B1: Pipelined LFU-decay QD2, 0 prefetch
            cfg_b1 = SimConfigV2(
                num_layers=L_QWEN, num_experts=E_QWEN, top_k=K_QWEN,
                total_ram_slots=total_slots, staging_slots=0,
                expert_mib_q4=exp_mib, layer_compute_ms=lc,
                attn_frac=ATTN_FRAC, shared_expert_frac=SHARED_FRAC,
                exec_mode="pipelined", max_qd=2, warmup_tokens=WARMUP, nvme=nvme,
            )
            jobs.append(("B1_pipe_nopf", rname, avail_gib, total_slots, cfg_b1, None))

            # 2. C1: Simple Surgical Naive0.5L (k=3 at 8.5G, k=4 at 6.5G/5.0G, stg=2, bg_qd=1, skip L0)
            k_pf = 3 if avail_gib >= 8.0 else 4
            cfg_c1 = SimConfigV2(
                num_layers=L_QWEN, num_experts=E_QWEN, top_k=K_QWEN,
                total_ram_slots=total_slots, staging_slots=2,
                expert_mib_q4=exp_mib, layer_compute_ms=lc,
                attn_frac=ATTN_FRAC, shared_expert_frac=SHARED_FRAC,
                exec_mode="pipelined", max_qd=2, max_bg_qd=1, warmup_tokens=WARMUP, nvme=nvme,
            )
            jobs.append((f"C1_pipe_n05l_k{k_pf}", rname, avail_gib, total_slots, cfg_c1, ("n05l_uniform", k_pf, True)))

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as ex:
        rows = list(ex.map(_eval_one, jobs))

    print(f"\n=== HARDWARE-GROUNDED PROJECTION (Qwen3.6-35B-A3B, exact {exp_mib:.4f} MiB/expert, stock GGUF 3slice_QD3/QD6) ===", flush=True)
    for rname, rspec in hw_regimes.items():
        print(f"\n--- {rname}: {rspec['desc']} ---", flush=True)
        for row in [x for x in rows if x["regime"] == rname]:
            print(
                f"  avail={row['avail_gib']:4.1f}G (cache {row['cache_gib']:4.2f}G, {row['cache_pct']:4.1f}%) | "
                f"{row['tag']:16s} | {row['tok_s']:5.2f} tok/s ({row['total_ms']:5.1f} ms/tok, stall={row['stall_ms']:5.2f} ms, OOD={row['ood_stall_ms']:5.2f} ms) "
                f"| hit={row['hit_pct']:4.1f}% | RA={row['ra']:.3f}x | {row['mib_per_tok']:5.1f} MiB/tok",
                flush=True,
            )

    live_summary = {}
    if p2b and "regimes" in p2b:
        print("\n=== LIVE STOCK llama.cpp (-lm mmap -nr -c 4096, n=256) ON SAME PC ===", flush=True)
        for k, v in p2b["regimes"].items():
            reps = v["reps_n256"]
            live_summary[k] = [
                {
                    "rep": i + 1,
                    "tg_tok_s": r["timings"].get("tg_tok_s"),
                    "tg_ms_per_tok": r["timings"].get("tg_ms_per_tok"),
                    "load_s": round(r["timings"].get("load_ms", 0.0) / 1000.0, 2),
                    "prompt_s": round(r["timings"].get("prompt_ms", 0.0) / 1000.0, 2),
                    "decode_mib_per_tok": r["pure_decode_window"]["decode_mib_per_tok"],
                    "decode_mean_gb_s": r["pure_decode_window"]["decode_mean_gb_s"],
                    "decode_max_standby_gib": r["pure_decode_window"]["decode_max_standby_gib"],
                    "stall_vs_ram_ms": round(r["timings"].get("tg_ms_per_tok", 0.0) - 86.66, 1),
                    "ms_per_mib_decoded": round((r["timings"].get("tg_ms_per_tok", 0.0) - 86.66) / max(0.1, r["pure_decode_window"]["decode_mib_per_tok"]), 2),
                }
                for i, r in enumerate(reps)
            ]
            for s in live_summary[k]:
                print(
                    f"  {k:34s} rep={s['rep']} | {s['tg_tok_s']:5.2f} tok/s ({s['tg_ms_per_tok']:6.1f} ms/tok, stall={s['stall_vs_ram_ms']:4.1f}ms) "
                    f"| TTFT={s['load_s']+s['prompt_s']:4.1f}s | decode={s['decode_mib_per_tok']:4.1f} MiB/tok ({s['ms_per_mib_decoded']:.2f} ms/MiB) | standby={s['decode_max_standby_gib']}G",
                    flush=True,
                )

    out = {
        "expert_mib_measured": exp_mib,
        "full_ram_ceiling_repack0_t8_tok_s": 11.54,
        "full_ram_ceiling_repack1_t8_tok_s": p1["full_ram_ceiling"]["warm_t8_mmap1"]["tg128"]["avg_ts"],
        "hw_regimes_desc": {k: v["desc"] for k, v in hw_regimes.items()},
        "sim_rows": rows,
        "live_llamacpp_part2b": live_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
