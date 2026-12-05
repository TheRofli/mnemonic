"""Step 0.5 v2 Offline Ablation Suite — 8-core parallelized (0 Colab units, 0 SSD writes).

Evaluates on saved OLMoE-1B-7B traces (step05_traces.npz: 12 dev, 32 test incl. 8 Finance OOD),
calibrated strictly to real Samsung 970 EVO Plus Direct I/O + Ryzen 7 5800XT (local_hw_bench.json):
- Part A: Realistic PS-QD2 / PS-QD4 re-evaluation of Step 0.5 baselines
- Part B: Zero-waste (RA=1.00x) levers: Intra-Layer Pipelining + 8-slot Shared Scratchpad + LFU-Admission (Bypass)
- Part C: Dev-tuned Surgical Naive1L (k_pf sweep, Layer-1 skip / dev-precision cutoff, small staging, max_bg_qd, prefetch-aware DP)
- Part D: Fixed honest HOBBIT Q3 cold misses + Oracles + Sensitivity (attn_frac, slower CPU) + Paired 95% Bootstrap CIs
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np

from step05_v2_sim import (
    NVMeProfile,
    SimConfigV2,
    dp_allocate_layer_caps,
    paired_bootstrap_ci,
    simulate_doc_v2,
)

BASE = Path(__file__).resolve().parent
TRACES_PATH = BASE / "step05_traces.npz"
HW_PATH = BASE / "local_hw_bench.json"
OUT_JSON = BASE / "step05_v2_results.json"

WARMUP = 64

# Worker-local state (initialized once per process)
_W_DEV = None
_W_TEST = None


def load_traces():
    z = np.load(TRACES_PATH, allow_pickle=True)

    def unpack(prefix):
        doms = z[f"{prefix}_domains"]
        topk = z[f"{prefix}_topk"]
        topw = z[f"{prefix}_topw"]
        n1 = z[f"{prefix}_naive1l"]
        return [
            {"domain": str(doms[i]), "topk": topk[i], "topw": topw[i], "naive_1l_topk": n1[i]}
            for i in range(len(doms))
        ]

    return unpack("dev"), unpack("test")


def _worker_init():
    global _W_DEV, _W_TEST
    _W_DEV, _W_TEST = load_traces()


def make_naive1l_schedule(doc: dict, sched_spec) -> dict | None:
    if sched_spec is None:
        return None
    kind = sched_spec[0]
    if kind == "oracle":
        horizon_toks = sched_spec[1]
        tk = doc["topk"]
        T, L, K = tk.shape
        sched = {}
        for t in range(T):
            items = []
            for dt in range(horizon_toks):
                tt = t + dt
                if tt >= T:
                    break
                for l in range(L):
                    for k in range(K):
                        items.append((tt, l, int(tk[tt, l, k]), 1.0 - 0.1 * dt))
            sched[(t, -1)] = items
        return sched

    arr = doc["naive_1l_topk"]
    T, L, K = arr.shape
    if kind == "uniform":
        k_pf, skip_l1 = sched_spec[1], sched_spec[2]
        k_vec = [0] + [0 if (skip_l1 and l == 1) else min(K, k_pf) for l in range(1, L)]
    elif kind == "vec":
        k_vec = [min(K, int(x)) for x in sched_spec[1]]
    else:
        raise ValueError(f"Unknown sched_spec: {sched_spec}")

    sched: dict[tuple[int, int], list] = {}
    for t in range(T):
        for l in range(1, L):
            kl = k_vec[l]
            if kl <= 0:
                continue
            issue_l = max(-1, l - 2)
            items = sched.setdefault((t, issue_l), [])
            for k in range(kl):
                items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
    return sched


def _agg_docs(per_doc: list[dict]) -> dict:
    def agg(sub):
        keys = [
            "cache_hit_rate", "demand_miss_rate", "cold_quant_miss_share",
            "ontime_prefetch_rate", "late_prefetch_rate", "pf_precision",
            "ssd_mib_per_tok", "wasted_pf_mib_per_tok", "bypass_rate_on_misses",
            "mean_stall_ms", "p50_stall_ms", "p95_stall_ms", "p99_stall_ms",
            "mean_total_ms", "sim_tok_s",
        ]
        out = {k: float(np.mean([x[k] for x in sub])) for k in keys}
        out["layer_miss_rates"] = np.mean([x["layer_miss_rates"] for x in sub], axis=0).tolist()
        out["layer_stall_ms"] = np.mean([x["layer_stall_ms"] for x in sub], axis=0).tolist()
        return out

    return {
        "all": agg(per_doc),
        "id": agg([x for x in per_doc if x["domain"] != "finance_ood"]),
        "ood": agg([x for x in per_doc if x["domain"] == "finance_ood"]) if any(x["domain"] == "finance_ood" for x in per_doc) else {},
    }


def _eval_task(task: tuple):
    tag_name, split_name, cfg, policy, sched_spec = task
    docs = _W_DEV if split_name == "dev" else _W_TEST
    per_doc = []
    for d in docs:
        sched = make_naive1l_schedule(d, sched_spec)
        r = simulate_doc_v2(d["topk"], cfg, policy=policy, router_weights=d["topw"], prefetch_schedule=sched)
        r["domain"] = d["domain"]
        per_doc.append(r)
    return tag_name, per_doc, _agg_docs(per_doc)


def compute_dev_rank_precision(dev_docs) -> np.ndarray:
    L, K = 16, 8
    hits = np.zeros((L, K), dtype=np.float64)
    cnts = np.zeros((L, K), dtype=np.float64)
    for d in dev_docs:
        tk = d["topk"][WARMUP:]
        n1 = d["naive_1l_topk"][WARMUP:]
        T = tk.shape[0]
        for l in range(1, L):
            for k in range(K):
                pred = n1[:, l, k : k + 1]
                hits[l, k] += float(np.sum(np.any(tk[:, l, :] == pred, axis=-1)))
                cnts[l, k] += T
    return np.where(cnts > 0, hits / np.maximum(1.0, cnts), 0.0)


def build_nvme_profile_from_hw() -> NVMeProfile:
    hw = json.loads(HW_PATH.read_text(encoding="utf-8"))["nvme_summary"]
    t1_35 = hw["3.50MiB_olmoe_q4"]["QD1"]["eff_ms_per_expert_med"]
    t1_17 = hw["1.75MiB_olmoe_q2_qwen36_q4"]["QD1"]["eff_ms_per_expert_med"]
    t2_35 = hw["3.50MiB_olmoe_q4"]["QD2"]["eff_ms_per_expert_med"]
    t2_17 = hw["1.75MiB_olmoe_q2_qwen36_q4"]["QD2"]["eff_ms_per_expert_med"]
    t4_35 = hw["3.50MiB_olmoe_q4"]["QD4"]["eff_ms_per_expert_med"]
    t4_17 = hw["1.75MiB_olmoe_q2_qwen36_q4"]["QD4"]["eff_ms_per_expert_med"]

    bw1 = (3.50 - 1.75) / (t1_35 - t1_17)
    sk1 = t1_35 - 3.50 / bw1
    bw2 = (3.50 - 1.75) / (t2_35 - t2_17)
    sk2 = max(0.0, t2_35 - 3.50 / bw2)
    bw4 = (3.50 - 1.75) / (t4_35 - t4_17)
    sk4 = max(0.0, t4_35 - 3.50 / bw4)
    return NVMeProfile(qd1_seek_ms=sk1, qd1_bw_mib_ms=bw1, qd2_seek_ms=sk2, qd2_bw_mib_ms=bw2, qd4_seek_ms=sk4, qd4_bw_mib_ms=bw4)


def fit_dp_caps_parallel(
    ex: ProcessPoolExecutor,
    nvme: NVMeProfile,
    net_slots: int,
    scratchpad_slots: int,
    staging_slots: int,
    admission: str,
    exec_mode: str,
    max_qd: int,
    max_bg_qd: int | None,
    sched_spec=None,
) -> list[int]:
    min_c = 2 if scratchpad_slots >= 8 else 8
    max_c = 36
    grid = list(range(min_c, max_c + 1, 2))
    if grid[-1] != max_c:
        grid.append(max_c)

    tasks = []
    for c_l in grid:
        cfg = SimConfigV2(
            total_ram_slots=16 * c_l + scratchpad_slots + staging_slots,
            scratchpad_slots=scratchpad_slots,
            staging_slots=staging_slots,
            admission=admission,
            exec_mode=exec_mode,
            max_qd=max_qd,
            max_bg_qd=max_bg_qd,
            nvme=nvme,
            warmup_tokens=WARMUP,
        )
        tasks.append((c_l, "dev", cfg, "lfu_decay", sched_spec))

    curves = np.zeros((16, max_c + 1), dtype=np.float64)
    for c_l, _, summ in ex.map(_eval_task, tasks):
        curves[:, c_l] = summ["all"]["layer_stall_ms"]
    for c_l in range(min_c + 1, max_c, 2):
        curves[:, c_l] = 0.5 * (curves[:, c_l - 1] + curves[:, c_l + 1])
    return dp_allocate_layer_caps(curves, total_slots=net_slots, min_per_layer=min_c)


def main():
    t0 = time.time()
    dev_docs, _ = load_traces()
    nvme = build_nvme_profile_from_hw()
    print(f"[nvme] Calibrated 970 EVO Plus: QD1(3.5M={nvme.read_ms_qd1(3.5):.3f}ms), QD2(3.5M={nvme.read_ms_eff(3.5,2):.3f}ms), QD4(3.5M={nvme.read_ms_eff(3.5,4):.3f}ms)", flush=True)

    dev_rank_prec = compute_dev_rank_precision(dev_docs)
    dev_w = np.concatenate([d["topw"][WARMUP:].ravel().astype(np.float32) for d in dev_docs])
    w_p50 = float(np.percentile(dev_w, 50))
    w_p75 = float(np.percentile(dev_w, 75))
    print(f"[dev] Router weight percentiles: p50={w_p50:.4f}, p75={w_p75:.4f}", flush=True)

    prec_k_tables = {}
    for p_min in [0.75, 0.80, 0.85, 0.90]:
        k_vec = [0] + [int(np.sum(dev_rank_prec[l] >= p_min)) for l in range(1, 16)]
        prec_k_tables[f"prec_{int(p_min*100)}"] = k_vec
        print(f"[dev] Precision>={p_min:.2f} k_pf/layer: {k_vec} (mean={np.mean(k_vec[1:]):.2f})", flush=True)

    all_out = {
        "nvme_profile": nvme.__dict__,
        "dev_rank_precision": np.round(dev_rank_prec, 4).tolist(),
        "dev_prec_k_tables": prec_k_tables,
        "dev_weight_percentiles": {"p50": w_p50, "p75": w_p75},
        "budgets": {},
    }

    with ProcessPoolExecutor(max_workers=8, initializer=_worker_init) as ex:
        for total_slots, tag in [(208, "ram_20pct_208slots"), (256, "ram_25pct_256slots")]:
            tb = time.time()
            print(f"\n==================== {tag} ====================", flush=True)

            # 1. DEV reference + admission comparison (parallel)
            dev_adm_tasks = [
                ("ref_qd1", "dev", SimConfigV2(total_ram_slots=total_slots, exec_mode="legacy_monolithic", max_qd=1, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("always_no_sp", "dev", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=0, admission="always", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("bypass_lfu_soft", "dev", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_soft", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("bypass_lfu_ge", "dev", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_ge", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("bypass_lfu_gt", "dev", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_gt", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("bypass_lfu_2hit", "dev", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_2hit", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
            ]
            dev_adm_res = {}
            dev_lfu_mib = 0.0
            for kname, _, summ in ex.map(_eval_task, dev_adm_tasks):
                if kname == "ref_qd1":
                    dev_lfu_mib = summ["all"]["ssd_mib_per_tok"]
                else:
                    dev_adm_res[kname] = {
                        "stall_ms": round(summ["all"]["mean_stall_ms"], 3),
                        "miss": round(summ["all"]["demand_miss_rate"], 4),
                        "ssd_mib": round(summ["all"]["ssd_mib_per_tok"], 2),
                        "bypass_rate": round(summ["all"]["bypass_rate_on_misses"], 3),
                    }
            best_adm_key = min(dev_adm_res, key=lambda k: dev_adm_res[k]["stall_ms"])
            best_sp = 0 if best_adm_key == "always_no_sp" else 8
            best_adm = "always" if best_adm_key == "always_no_sp" else best_adm_key.replace("bypass_", "")
            print(f"[dev admission] {dev_adm_res} -> BEST={best_adm_key}", flush=True)

            # 2. DEV Pareto sweep for surgical Naive1L (72 configs in parallel!)
            sched_specs = {
                "k1_noL1": ("uniform", 1, True),
                "k2_noL1": ("uniform", 2, True),
                "k3_noL1": ("uniform", 3, True),
                "k4_noL1": ("uniform", 4, True),
                "k2_all": ("uniform", 2, False),
                "k4_all": ("uniform", 4, False),
                "k6_all": ("uniform", 6, False),
                "k8_all": ("uniform", 8, False),
            }
            for pname, kvec in prec_k_tables.items():
                sched_specs[pname] = ("vec", tuple(kvec))

            pf_tasks = []
            for sname, sspec in sched_specs.items():
                for stg in [2, 4, 8]:
                    for bg_qd in [1, 2]:
                        c = SimConfigV2(
                            total_ram_slots=total_slots,
                            scratchpad_slots=best_sp,
                            staging_slots=stg,
                            admission=best_adm,
                            exec_mode="pipelined",
                            max_qd=2,
                            max_bg_qd=bg_qd,
                            nvme=nvme,
                            warmup_tokens=WARMUP,
                        )
                        pf_tasks.append(((sname, stg, bg_qd), "dev", c, "lfu_decay", sspec))

            dev_pf_sweep = []
            for (sname, stg, bg_qd), _, s in ex.map(_eval_task, pf_tasks):
                ra = s["all"]["ssd_mib_per_tok"] / dev_lfu_mib
                dev_pf_sweep.append({
                    "sched": sname, "stg": stg, "bg_qd": bg_qd,
                    "dev_stall_ms": round(s["all"]["mean_stall_ms"], 3),
                    "dev_ssd_mib": round(s["all"]["ssd_mib_per_tok"], 2),
                    "dev_ra": round(ra, 4),
                    "dev_prec": round(s["all"]["pf_precision"], 4),
                })

            ra105_cands = [x for x in dev_pf_sweep if x["dev_ra"] <= 1.05]
            ra110_cands = [x for x in dev_pf_sweep if x["dev_ra"] <= 1.10]
            best_ra105 = min(ra105_cands, key=lambda x: x["dev_stall_ms"]) if ra105_cands else min(dev_pf_sweep, key=lambda x: x["dev_ra"])
            best_ra110 = min(ra110_cands, key=lambda x: x["dev_stall_ms"]) if ra110_cands else min(dev_pf_sweep, key=lambda x: x["dev_ra"])
            best_uncon = min(dev_pf_sweep, key=lambda x: x["dev_stall_ms"])
            print(f"[dev PF RA<=1.05] {best_ra105}", flush=True)
            print(f"[dev PF RA<=1.10] {best_ra110}", flush=True)
            print(f"[dev PF unconstr] {best_uncon}", flush=True)

            # 3. Fit DP layer caps strictly on DEV (stall-minimizing!)
            dp_nopf = tuple(fit_dp_caps_parallel(
                ex, nvme, net_slots=total_slots - best_sp,
                scratchpad_slots=best_sp, staging_slots=0, admission=best_adm,
                exec_mode="pipelined", max_qd=2, max_bg_qd=None, sched_spec=None,
            ))
            dp_pf110 = tuple(fit_dp_caps_parallel(
                ex, nvme, net_slots=total_slots - best_sp - best_ra110["stg"],
                scratchpad_slots=best_sp, staging_slots=best_ra110["stg"], admission=best_adm,
                exec_mode="pipelined", max_qd=2, max_bg_qd=best_ra110["bg_qd"],
                sched_spec=sched_specs[best_ra110["sched"]],
            ))
            print(f"[dev DP nopf ] caps={list(dp_nopf)} (sum={sum(dp_nopf)})", flush=True)
            print(f"[dev DP pf110] caps={list(dp_pf110)} (sum={sum(dp_pf110)})", flush=True)

            # 4. Full TEST evaluation (32 docs incl. 8 OOD Finance) — parallel across all arms!
            test_tasks = [
                # Part A: Realistic PS-QD2 / QD4 re-evaluation of Step 0.5 baselines
                ("A1_lfu_QD1_legacy_mono", "test", SimConfigV2(total_ram_slots=total_slots, exec_mode="legacy_monolithic", max_qd=1, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("A2_lfu_QD2_real_mono", "test", SimConfigV2(total_ram_slots=total_slots, exec_mode="monolithic", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("A3_lfu_QD4_real_mono", "test", SimConfigV2(total_ram_slots=total_slots, exec_mode="monolithic", max_qd=4, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("A4_step05_n1l_k8_stg16_QD2_mono", "test", SimConfigV2(total_ram_slots=total_slots, staging_slots=16, exec_mode="monolithic", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", ("uniform", 8, False)),
                ("A5_step05_n1l_k8_stg16_QD4_mono", "test", SimConfigV2(total_ram_slots=total_slots, staging_slots=16, exec_mode="monolithic", max_qd=4, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", ("uniform", 8, False)),

                # Part B: Zero-waste (RA <= 1.00x) pure systems levers!
                ("B1_lfu_QD2_pipelined", "test", SimConfigV2(total_ram_slots=total_slots, exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("B2_lfu_QD4_pipelined", "test", SimConfigV2(total_ram_slots=total_slots, exec_mode="pipelined", max_qd=4, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("B3_pipe_bypass_lfu_soft", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_soft", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("B4_pipe_bypass_lfu_ge", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_ge", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("B5_pipe_bypass_lfu_gt", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_gt", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("B6_pipe_best_adm_dp_nopf", "test", SimConfigV2(total_ram_slots=total_slots, layer_caps=dp_nopf, scratchpad_slots=best_sp, admission=best_adm, exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),

                # Part C: Dev-selected Surgical Naive1L + Pipelined + Best Admission (+ Prefetch-Aware DP)
                ("C1_surgical_n1l_ra105", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=best_sp, staging_slots=best_ra105["stg"], admission=best_adm, exec_mode="pipelined", max_qd=2, max_bg_qd=best_ra105["bg_qd"], nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", sched_specs[best_ra105["sched"]]),
                ("C2_surgical_n1l_ra110", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=best_sp, staging_slots=best_ra110["stg"], admission=best_adm, exec_mode="pipelined", max_qd=2, max_bg_qd=best_ra110["bg_qd"], nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", sched_specs[best_ra110["sched"]]),
                ("C3_surgical_n1l_ra110_dp", "test", SimConfigV2(total_ram_slots=total_slots, layer_caps=dp_pf110, scratchpad_slots=best_sp, staging_slots=best_ra110["stg"], admission=best_adm, exec_mode="pipelined", max_qd=2, max_bg_qd=best_ra110["bg_qd"], nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", sched_specs[best_ra110["sched"]]),
                ("C4_surgical_n1l_uncon", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=best_sp, staging_slots=best_uncon["stg"], admission=best_adm, exec_mode="pipelined", max_qd=2, max_bg_qd=best_uncon["bg_qd"], nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", sched_specs[best_uncon["sched"]]),

                # Part D: Fixed Honest HOBBIT Q3 (2.625 MiB on cold misses; hot promotions stay Q4!)
                ("D1_pipe_q3_p75_lfu_soft_nopf", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_soft", expert_mib_cold=2.625, cold_quant_weight_thresh=w_p75, exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("D2_pipe_q3_allcold_lfu_soft_nopf", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_soft", expert_mib_cold=2.625, cold_quant_weight_thresh=10.0, exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", None),
                ("D3_stack_c3_q3_p75_lfu_soft", "test", SimConfigV2(total_ram_slots=total_slots, layer_caps=dp_pf110, scratchpad_slots=8, staging_slots=best_ra110["stg"], admission="lfu_soft", expert_mib_cold=2.625, cold_quant_weight_thresh=w_p75, exec_mode="pipelined", max_qd=2, max_bg_qd=best_ra110["bg_qd"], nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", sched_specs[best_ra110["sched"]]),
                ("D4_stack_c3_q3_allcold_lfu_ge", "test", SimConfigV2(total_ram_slots=total_slots, layer_caps=dp_pf110, scratchpad_slots=8, staging_slots=best_ra110["stg"], admission="lfu_ge", expert_mib_cold=2.625, cold_quant_weight_thresh=10.0, exec_mode="pipelined", max_qd=2, max_bg_qd=best_ra110["bg_qd"], nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", sched_specs[best_ra110["sched"]]),

                # Part E: Realistic Oracles under PS-QD2 + Pipelining (true physical ceiling!)
                ("E1_oracle_belady_QD2_pipe", "test", SimConfigV2(total_ram_slots=total_slots, exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "belady", None),
                ("E2_oracle_belady_bypass_QD2_pipe", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=8, admission="lfu_gt", exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "belady", None),
                ("E3_oracle_pf1_lfu_QD2_pipe", "test", SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=best_sp, staging_slots=8, admission=best_adm, exec_mode="pipelined", max_qd=2, nvme=nvme, warmup_tokens=WARMUP), "lfu_decay", ("oracle", 1)),
            ]

            res_map = {}
            pd_map = {}
            for name, pd, summ in ex.map(_eval_task, test_tasks):
                res_map[name] = summ
                pd_map[name] = pd

            lfu_test_mib = res_map["A1_lfu_QD1_legacy_mono"]["all"]["ssd_mib_per_tok"]
            for name, _, _, _, _ in test_tasks:
                a, o = res_map[name]["all"], res_map[name]["ood"]
                ra = a["ssd_mib_per_tok"] / lfu_test_mib
                print(
                    f"  {name:35s} | stall={a['mean_stall_ms']:5.2f}ms (OOD={o['mean_stall_ms']:5.2f}, p95={a['p95_stall_ms']:5.2f}) "
                    f"| tok/s={a['sim_tok_s']:5.2f} | hit={a['cache_hit_rate']:.3f} | SSD={a['ssd_mib_per_tok']:5.1f}MiB (RA={ra:.3f}x) "
                    f"| prec={a['pf_precision']:.3f}",
                    flush=True,
                )

            # Sensitivity checks (parallel)
            sens_specs = [
                ("attn25_5800xt_2.25ms", 0.25, 2.25),
                ("attn30_5800xt_2.25ms", 0.30, 2.25),
                ("attn35_5800xt_2.25ms", 0.35, 2.25),
                ("attn25_fast_1.86ms", 0.25, 1.86),
                ("attn25_r5600_2.70ms", 0.25, 2.70),
            ]
            sens_tasks = []
            for s_tag, attn_f, cpu_ms in sens_specs:
                sens_tasks.append((
                    (s_tag, "nopf"), "test",
                    SimConfigV2(total_ram_slots=total_slots, scratchpad_slots=best_sp, admission=best_adm, exec_mode="pipelined", max_qd=2, attn_frac=attn_f, layer_compute_ms=cpu_ms, nvme=nvme, warmup_tokens=WARMUP),
                    "lfu_decay", None,
                ))
                sens_tasks.append((
                    (s_tag, "c3"), "test",
                    SimConfigV2(total_ram_slots=total_slots, layer_caps=dp_pf110, scratchpad_slots=best_sp, staging_slots=best_ra110["stg"], admission=best_adm, exec_mode="pipelined", max_qd=2, max_bg_qd=best_ra110["bg_qd"], attn_frac=attn_f, layer_compute_ms=cpu_ms, nvme=nvme, warmup_tokens=WARMUP),
                    "lfu_decay", sched_specs[best_ra110["sched"]],
                ))
            sens = {}
            for (s_tag, mode_k), _, summ in ex.map(_eval_task, sens_tasks):
                sens.setdefault(s_tag, {})[f"{mode_k}_stall_ms"] = round(summ["all"]["mean_stall_ms"], 2)
                sens[s_tag][f"{mode_k}_tok_s"] = round(summ["all"]["sim_tok_s"], 2)

            # Paired 95% bootstrap CIs on TEST (32 docs & 8 OOD)
            def ci_pair(arm_a: str, arm_b: str):
                sa = [x["mean_stall_ms"] for x in pd_map[arm_a]]
                sb = [x["mean_stall_ms"] for x in pd_map[arm_b]]
                oa = [x["mean_stall_ms"] for x in pd_map[arm_a] if x["domain"] == "finance_ood"]
                ob = [x["mean_stall_ms"] for x in pd_map[arm_b] if x["domain"] == "finance_ood"]
                return {"all": paired_bootstrap_ci(sa, sb), "ood": paired_bootstrap_ci(oa, ob)}

            cis = {
                "B1_pipe_vs_A2_mono_QD2": ci_pair("A2_lfu_QD2_real_mono", "B1_lfu_QD2_pipelined"),
                "B1_pipe_vs_A4_step05_n1l": ci_pair("A4_step05_n1l_k8_stg16_QD2_mono", "B1_lfu_QD2_pipelined"),
                "C1_ra105_vs_B1_pipe": ci_pair("B1_lfu_QD2_pipelined", "C1_surgical_n1l_ra105"),
                "C2_ra110_vs_B1_pipe": ci_pair("B1_lfu_QD2_pipelined", "C2_surgical_n1l_ra110"),
                "C3_ra110_dp_vs_C2_uni": ci_pair("C2_surgical_n1l_ra110", "C3_surgical_n1l_ra110_dp"),
                "C3_ra110_dp_vs_A1_QD1": ci_pair("A1_lfu_QD1_legacy_mono", "C3_surgical_n1l_ra110_dp"),
                "C3_ra110_dp_vs_A4_step05_n1l": ci_pair("A4_step05_n1l_k8_stg16_QD2_mono", "C3_surgical_n1l_ra110_dp"),
            }
            print(f"\n  [Paired 95% Bootstrap CIs — {tag} ({time.time()-tb:.1f}s)]", flush=True)
            for cname, cv in cis.items():
                a_ci, o_ci = cv["all"], cv["ood"]
                print(
                    f"    {cname:32s}: {a_ci['diff_ms']:+5.2f}ms ({a_ci['rel_reduction']*100:+5.1f}%, CI95={[round(x*100,1) for x in a_ci['rel_ci95']]}) "
                    f"| OOD={o_ci['diff_ms']:+5.2f}ms ({o_ci['rel_reduction']*100:+5.1f}%)",
                    flush=True,
                )

            all_out["budgets"][tag] = {
                "dev_lfu_mib": round(dev_lfu_mib, 3),
                "dev_admission": dev_adm_res,
                "best_dev_admission": best_adm_key,
                "dev_pf_best": {"ra_le_105": best_ra105, "ra_le_110": best_ra110, "unconstrained": best_uncon},
                "dev_pf_sweep_top10_ra110": sorted(ra110_cands, key=lambda x: x["dev_stall_ms"])[:10],
                "dp_caps_nopf": list(dp_nopf),
                "dp_caps_pf110": list(dp_pf110),
                "test_results": res_map,
                "sensitivity": sens,
                "paired_bootstrap_cis": cis,
            }

    all_out["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {all_out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
