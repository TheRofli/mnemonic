"""Offline Step 0.5 v2 Simulation on REAL Qwen3.6-35B-A3B-FP8 Autoregressive Traces (40L, 256E, top-8 + 1 shared).

Calibrated strictly to REAL measured Samsung 970 EVO Plus Direct I/O (local_hw_bench.json):
- Expert size in Q4_K_M: 1.80 MiB (exact 3*2048*512 = 3.15M params * ~0.60 B/param; pure Q4_K = 1.69 MiB)
  -> QD1: 0.801 ms, QD2: 0.572 ms eff (1.145 ms pair), QD4: 0.567 ms eff.
- CPU layer compute estimate on Ryzen 7 5800XT: 2.10 ms/layer (84.0 ms/tok = 11.90 tok/s RAM ceiling),
  with attn_frac = 0.38 (0.80 ms DeltaNet/Attn), shared_expert_frac = 0.07 (0.145 ms),
  and 8 routed experts = 0.55 (0.144 ms each). Sensitivity swept across 1.72..2.60 ms/layer!
- Compares: LRU QD1, LFU QD1, LFU QD2 mono, Intra-Layer Pipelining (0 PF, RA=1.00x),
  Surgical Naive0.5L (pre-Attention, all 40 layers!), Surgical Naive1L, and Oracles (Belady, Perfect-PF1).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "step05"))

from step05_v2_sim import NVMeProfile, SimConfigV2, paired_bootstrap_ci, simulate_doc_v2

BASE = Path(__file__).resolve().parent
TRACES_PATH = BASE / "qwen36_traces.npz"
HW_PATH = ROOT / "step05" / "local_hw_bench.json"
OUT_JSON = BASE / "qwen36_sim_results.json"

L_QWEN = 40
E_QWEN = 256
K_QWEN = 8
EXPERT_MIB_Q4 = 1.80
CPU_LAYER_MS = 2.10
ATTN_FRAC = 0.38
SHARED_FRAC = 0.07
WARMUP = 64

_W_DEV = None
_W_TEST = None


def load_traces():
    z = np.load(TRACES_PATH, allow_pickle=True)

    def unpack(prefix):
        doms = z[f"{prefix}_domains"]
        topk = z[f"{prefix}_topk"]
        topw = z[f"{prefix}_topw"]
        n1 = z[f"{prefix}_naive1l"]
        n05 = z[f"{prefix}_naive05l"]
        return [
            {
                "domain": str(doms[i]),
                "topk": topk[i],
                "topw": topw[i],
                "naive_1l_topk": n1[i],
                "naive_05l_topk": n05[i],
            }
            for i in range(len(doms))
        ]

    return unpack("dev"), unpack("test")


def _worker_init():
    global _W_DEV, _W_TEST
    _W_DEV, _W_TEST = load_traces()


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


def make_schedule(doc: dict, sched_spec) -> dict | None:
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

    if kind == "n05l_uniform":
        k_pf, skip_l0 = sched_spec[1], sched_spec[2]
        arr = doc["naive_05l_topk"]
        T, L, K = arr.shape
        sched: dict[tuple[int, int], list] = {}
        start_l = 1 if skip_l0 else 0
        for t in range(T):
            for l in range(start_l, L):
                # hidden_states[l] is ready right after Layer l-1 (for l=0: at (t, -1) before L0!)
                issue_l = l - 1
                items = sched.setdefault((t, issue_l), [])
                for k in range(min(K, k_pf)):
                    items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
        return sched

    if kind == "n05l_vec":
        k_vec = sched_spec[1]
        arr = doc["naive_05l_topk"]
        T, L, K = arr.shape
        sched = {}
        for t in range(T):
            for l in range(L):
                kl = min(K, int(k_vec[l]))
                if kl <= 0:
                    continue
                items = sched.setdefault((t, l - 1), [])
                for k in range(kl):
                    items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
        return sched

    if kind == "n1l_vec":
        k_vec = sched_spec[1]
        arr = doc["naive_1l_topk"]
        T, L, K = arr.shape
        sched = {}
        for t in range(T):
            for l in range(1, L):
                kl = min(K, int(k_vec[l]))
                if kl <= 0:
                    continue
                issue_l = max(-1, l - 2)
                items = sched.setdefault((t, issue_l), [])
                for k in range(kl):
                    items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
        return sched

    if kind == "n1l_uniform":
        k_pf, skip_l1 = sched_spec[1], sched_spec[2]
        arr = doc["naive_1l_topk"]
        T, L, K = arr.shape
        sched = {}
        start_l = 2 if skip_l1 else 1
        for t in range(T):
            for l in range(start_l, L):
                issue_l = max(-1, l - 2)
                items = sched.setdefault((t, issue_l), [])
                for k in range(min(K, k_pf)):
                    items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
        return sched

    raise ValueError(f"Unknown sched_spec: {sched_spec}")


def _agg_docs(per_doc: list[dict]) -> dict:
    def agg(sub):
        keys = [
            "cache_hit_rate", "demand_miss_rate", "ontime_prefetch_rate", "late_prefetch_rate",
            "pf_precision", "ssd_mib_per_tok", "wasted_pf_mib_per_tok",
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
        sched = make_schedule(d, sched_spec)
        r = simulate_doc_v2(d["topk"], cfg, policy=policy, router_weights=d["topw"], prefetch_schedule=sched)
        r["domain"] = d["domain"]
        per_doc.append(r)
    return tag_name, per_doc, _agg_docs(per_doc)


def compute_dev_rank_prec(dev_docs, key: str) -> np.ndarray:
    hits = np.zeros((L_QWEN, K_QWEN), dtype=np.float64)
    cnts = np.zeros((L_QWEN, K_QWEN), dtype=np.float64)
    for d in dev_docs:
        tk = d["topk"][WARMUP:]
        pr = d[key][WARMUP:]
        T = tk.shape[0]
        for l in range(L_QWEN):
            for k in range(K_QWEN):
                hits[l, k] += float(np.sum(np.any(tk[:, l, :] == pr[:, l, k : k + 1], axis=-1)))
                cnts[l, k] += T
    return hits / np.maximum(1.0, cnts)


def compute_batch_union(test_docs) -> dict:
    res = {}
    for k_tok in [1, 2, 4, 8]:
        ratios = []
        for d in test_docs:
            tk = d["topk"][WARMUP:]
            T, L, K = tk.shape
            uniq_tot, cnt = 0, 0
            for s in range(0, T - k_tok + 1, k_tok):
                ch = tk[s : s + k_tok]
                for l in range(L):
                    uniq_tot += len(np.unique(ch[:, l, :]))
                cnt += k_tok
            ratios.append(uniq_tot / (cnt * L * K))
        res[f"k_{k_tok}"] = round(float(np.mean(ratios)), 4)
    return res


def qcfg(total_slots: int, nvme: NVMeProfile, **kw) -> SimConfigV2:
    defaults = dict(
        num_layers=L_QWEN,
        num_experts=E_QWEN,
        top_k=K_QWEN,
        total_ram_slots=total_slots,
        expert_mib_q4=EXPERT_MIB_Q4,
        layer_compute_ms=CPU_LAYER_MS,
        attn_frac=ATTN_FRAC,
        shared_expert_frac=SHARED_FRAC,
        warmup_tokens=WARMUP,
        nvme=nvme,
    )
    defaults.update(kw)
    return SimConfigV2(**defaults)


def main():
    t0 = time.time()
    dev_docs, test_docs = load_traces()
    nvme = build_nvme_profile_from_hw()
    print(
        f"[nvme] 970 EVO Plus @ {EXPERT_MIB_Q4:.2f} MiB (Qwen3.6 Q4_K_M): "
        f"QD1={nvme.read_ms_qd1(EXPERT_MIB_Q4):.3f}ms, QD2={nvme.read_ms_eff(EXPERT_MIB_Q4,2):.3f}ms, QD4={nvme.read_ms_eff(EXPERT_MIB_Q4,4):.3f}ms",
        flush=True,
    )
    print(f"[cpu ] Qwen3.6 compute={L_QWEN*CPU_LAYER_MS:.1f} ms/tok ({1000/(L_QWEN*CPU_LAYER_MS):.2f} tok/s RAM ceiling)", flush=True)

    p05 = compute_dev_rank_prec(dev_docs, "naive_05l_topk")
    p1 = compute_dev_rank_prec(dev_docs, "naive_1l_topk")
    p1[0, :] = 0.0

    k05_75 = tuple(int(np.sum(p05[l] >= 0.75)) for l in range(L_QWEN))
    k05_85 = tuple(int(np.sum(p05[l] >= 0.85)) for l in range(L_QWEN))
    k1_75 = tuple([0] + [int(np.sum(p1[l] >= 0.75)) for l in range(1, L_QWEN)])
    k1_85 = tuple([0] + [int(np.sum(p1[l] >= 0.85)) for l in range(1, L_QWEN)])
    print(f"[dev] Naive0.5L >=75% mean k_pf={np.mean(k05_75):.2f} (L0={k05_75[0]}, L1={k05_75[1]})", flush=True)
    print(f"[dev] Naive0.5L >=85% mean k_pf={np.mean(k05_85):.2f} (L0={k05_85[0]}, L1={k05_85[1]})", flush=True)
    print(f"[dev] Naive1L   >=75% mean k_pf={np.mean(k1_75[1:]):.2f} (L1={k1_75[1]}, L2={k1_75[2]})", flush=True)

    bu = compute_batch_union(test_docs)
    print(f"[batch-union] Unique experts/active across k consecutive tokens: {bu}", flush=True)

    all_out = {
        "model": "Qwen/Qwen3.6-35B-A3B",
        "expert_mib_q4": EXPERT_MIB_Q4,
        "cpu_layer_ms": CPU_LAYER_MS,
        "attn_frac": ATTN_FRAC,
        "shared_expert_frac": SHARED_FRAC,
        "ram_ceiling_tok_s": round(1000.0 / (L_QWEN * CPU_LAYER_MS), 2),
        "nvme_qwen36_ms": {
            "qd1": round(nvme.read_ms_qd1(EXPERT_MIB_Q4), 4),
            "qd2": round(nvme.read_ms_eff(EXPERT_MIB_Q4, 2), 4),
            "qd4": round(nvme.read_ms_eff(EXPERT_MIB_Q4, 4), 4),
        },
        "batch_union": bu,
        "cap_sweep": {},
        "budgets": {},
    }

    with ProcessPoolExecutor(max_workers=8, initializer=_worker_init) as ex:
        # 1. Capacity sweep across 10%..50% RAM (LRU vs LFU-decay vs Belady) on TEST!
        print("\n=== CAPACITY SWEEP (Qwen3.6-35B-A3B, 10%..50% RAM, 10,240 total experts) ===", flush=True)
        sweep_tasks = []
        for pct, c_l in [(10.2, 26), (14.8, 38), (20.0, 51), (25.0, 64), (30.1, 77), (39.8, 102), (50.0, 128)]:
            tot = L_QWEN * c_l
            for pol in ["lru", "lfu_decay", "belady"]:
                sweep_tasks.append(((pct, tot, pol), "test", qcfg(tot, nvme, exec_mode="pipelined", max_qd=2), pol, None))
        sweep_raw = {}
        for (pct, tot, pol), _, summ in ex.map(_eval_task, sweep_tasks):
            sweep_raw.setdefault(f"ram_{pct:.1f}pct_{tot}slots", {"ram_gib": round(tot * EXPERT_MIB_Q4 / 1024, 2)})[pol] = {
                "hit": round(summ["all"]["cache_hit_rate"], 4),
                "miss": round(summ["all"]["demand_miss_rate"], 4),
                "ood_hit": round(summ["ood"]["cache_hit_rate"], 4),
                "ssd_mib": round(summ["all"]["ssd_mib_per_tok"], 1),
                "pipe_qd2_stall_ms": round(summ["all"]["mean_stall_ms"], 2),
                "pipe_qd2_tok_s": round(summ["all"]["sim_tok_s"], 2),
            }
        all_out["cap_sweep"] = sweep_raw
        for k, v in sweep_raw.items():
            lf, lr, be = v["lfu_decay"], v["lru"], v["belady"]
            print(
                f"  {k:24s} ({v['ram_gib']:4.2f} GiB) | hit: LFU={lf['hit']:.3f} (OOD={lf['ood_hit']:.3f}) LRU={lr['hit']:.3f} Bel={be['hit']:.3f} "
                f"| LFU SSD={lf['ssd_mib']:5.1f}MiB | pipeQD2={lf['pipe_qd2_stall_ms']:5.2f}ms ({lf['pipe_qd2_tok_s']:5.2f} tok/s)",
                flush=True,
            )

        # 2. Full Ablation at 15% (2.7 GiB), 20% (3.6 GiB), 25% (4.5 GiB) RAM!
        sched_specs = {
            "n05l_k2_all": ("n05l_uniform", 2, False),
            "n05l_k3_all": ("n05l_uniform", 3, False),
            "n05l_k4_all": ("n05l_uniform", 4, False),
            "n05l_k4_noL0": ("n05l_uniform", 4, True),
            "n05l_prec75": ("n05l_vec", k05_75),
            "n05l_prec85": ("n05l_vec", k05_85),
            "n1l_k4_noL1": ("n1l_uniform", 4, True),
            "n1l_prec75": ("n1l_vec", k1_75),
            "n1l_prec85": ("n1l_vec", k1_85),
        }

        for total_slots, tag in [
            (1536, "ram_15pct_1536slots_2.7GiB"),
            (2048, "ram_20pct_2048slots_3.6GiB"),
            (2560, "ram_25pct_2560slots_4.5GiB"),
        ]:
            tb = time.time()
            print(f"\n==================== {tag} ====================", flush=True)

            # DEV tuning of Naive0.5L vs Naive1L (strictly on DEV!)
            dev_ref_task = [("ref", "dev", qcfg(total_slots, nvme, exec_mode="legacy_monolithic", max_qd=1), "lfu_decay", None)]
            dev_pf_tasks = list(dev_ref_task)
            for sname, sspec in sched_specs.items():
                for stg in [2, 4]:
                    for bg_qd in [1, 2]:
                        dev_pf_tasks.append((
                            (sname, stg, bg_qd), "dev",
                            qcfg(total_slots, nvme, staging_slots=stg, exec_mode="pipelined", max_qd=2, max_bg_qd=bg_qd),
                            "lfu_decay", sspec,
                        ))
            dev_lfu_mib = 0.0
            dev_sweep = []
            for key_t, _, summ in ex.map(_eval_task, dev_pf_tasks):
                if key_t == "ref":
                    dev_lfu_mib = summ["all"]["ssd_mib_per_tok"]
                else:
                    sname, stg, bg_qd = key_t
                    dev_sweep.append({
                        "sched": sname, "stg": stg, "bg_qd": bg_qd,
                        "dev_stall_ms": round(summ["all"]["mean_stall_ms"], 3),
                        "dev_ssd_mib": round(summ["all"]["ssd_mib_per_tok"], 2),
                        "dev_ra": round(summ["all"]["ssd_mib_per_tok"] / dev_lfu_mib, 4),
                        "dev_prec": round(summ["all"]["pf_precision"], 4),
                    })

            n05_ra105 = [x for x in dev_sweep if x["sched"].startswith("n05l") and x["dev_ra"] <= 1.05]
            n05_ra110 = [x for x in dev_sweep if x["sched"].startswith("n05l") and x["dev_ra"] <= 1.10]
            n1_ra110 = [x for x in dev_sweep if x["sched"].startswith("n1l") and x["dev_ra"] <= 1.10]
            best_05_105 = min(n05_ra105, key=lambda x: x["dev_stall_ms"]) if n05_ra105 else min([x for x in dev_sweep if x["sched"].startswith("n05l")], key=lambda x: x["dev_ra"])
            best_05_110 = min(n05_ra110, key=lambda x: x["dev_stall_ms"]) if n05_ra110 else best_05_105
            best_1l_110 = min(n1_ra110, key=lambda x: x["dev_stall_ms"]) if n1_ra110 else min([x for x in dev_sweep if x["sched"].startswith("n1l")], key=lambda x: x["dev_ra"])
            print(f"[dev best 0.5L RA<=1.05] {best_05_105}", flush=True)
            print(f"[dev best 0.5L RA<=1.10] {best_05_110}", flush=True)
            print(f"[dev best 1.0L RA<=1.10] {best_1l_110}", flush=True)

            # TEST evaluation (32 docs incl. 8 Finance OOD)
            test_tasks = [
                ("A1_lru_QD1_mono", "test", qcfg(total_slots, nvme, exec_mode="legacy_monolithic", max_qd=1), "lru", None),
                ("A2_lfu_QD1_mono", "test", qcfg(total_slots, nvme, exec_mode="legacy_monolithic", max_qd=1), "lfu_decay", None),
                ("A3_lfu_QD2_mono", "test", qcfg(total_slots, nvme, exec_mode="monolithic", max_qd=2), "lfu_decay", None),
                ("B1_lfu_QD2_pipelined", "test", qcfg(total_slots, nvme, exec_mode="pipelined", max_qd=2), "lfu_decay", None),
                ("B2_lfu_QD4_pipelined", "test", qcfg(total_slots, nvme, exec_mode="pipelined", max_qd=4), "lfu_decay", None),
                ("C1_pipe_n05l_simple_k3_stg2", "test", qcfg(total_slots, nvme, staging_slots=2, exec_mode="pipelined", max_qd=2, max_bg_qd=1), "lfu_decay", ("n05l_uniform", 3, False)),
                ("C2_pipe_n05l_best_ra105", "test", qcfg(total_slots, nvme, staging_slots=best_05_105["stg"], exec_mode="pipelined", max_qd=2, max_bg_qd=best_05_105["bg_qd"]), "lfu_decay", sched_specs[best_05_105["sched"]]),
                ("C3_pipe_n05l_best_ra110", "test", qcfg(total_slots, nvme, staging_slots=best_05_110["stg"], exec_mode="pipelined", max_qd=2, max_bg_qd=best_05_110["bg_qd"]), "lfu_decay", sched_specs[best_05_110["sched"]]),
                ("C4_pipe_n1l_best_ra110", "test", qcfg(total_slots, nvme, staging_slots=best_1l_110["stg"], exec_mode="pipelined", max_qd=2, max_bg_qd=best_1l_110["bg_qd"]), "lfu_decay", sched_specs[best_1l_110["sched"]]),
                ("E1_oracle_belady_QD2_pipe", "test", qcfg(total_slots, nvme, exec_mode="pipelined", max_qd=2), "belady", None),
                ("E2_oracle_pf1_lfu_QD2_pipe", "test", qcfg(total_slots, nvme, staging_slots=8, exec_mode="pipelined", max_qd=2), "lfu_decay", ("oracle", 1)),
            ]

            res_map, pd_map = {}, {}
            for name, pd, summ in ex.map(_eval_task, test_tasks):
                res_map[name] = summ
                pd_map[name] = pd

            lfu_test_mib = res_map["A2_lfu_QD1_mono"]["all"]["ssd_mib_per_tok"]
            for name, _, _, _, _ in test_tasks:
                a, o = res_map[name]["all"], res_map[name]["ood"]
                ra = a["ssd_mib_per_tok"] / lfu_test_mib
                pct_ram_ceil = 100.0 * a["sim_tok_s"] / (1000.0 / (L_QWEN * CPU_LAYER_MS))
                print(
                    f"  {name:29s} | stall={a['mean_stall_ms']:6.2f}ms (OOD={o['mean_stall_ms']:6.2f}, p95={a['p95_stall_ms']:6.2f}) "
                    f"| tok/s={a['sim_tok_s']:5.2f} ({pct_ram_ceil:4.1f}% RAM) | hit={a['cache_hit_rate']:.3f} | SSD={a['ssd_mib_per_tok']:5.1f}MiB (RA={ra:.3f}x) | prec={a['pf_precision']:.3f}",
                    flush=True,
                )

            # CPU speed sensitivity on B1 (0 PF) and C2 (Naive0.5L RA<=1.05)
            sens_tasks = []
            for s_tag, cpu_ms in [("fast_1.72ms_14.5tps", 1.72), ("5800xt_2.10ms_11.9tps", 2.10), ("r5600_2.60ms_9.6tps", 2.60)]:
                sens_tasks.append(((s_tag, "B1_nopf"), "test", qcfg(total_slots, nvme, layer_compute_ms=cpu_ms, exec_mode="pipelined", max_qd=2), "lfu_decay", None))
                sens_tasks.append(((s_tag, "C2_n05l"), "test", qcfg(total_slots, nvme, layer_compute_ms=cpu_ms, staging_slots=best_05_105["stg"], exec_mode="pipelined", max_qd=2, max_bg_qd=best_05_105["bg_qd"]), "lfu_decay", sched_specs[best_05_105["sched"]]))
            sens = {}
            for (s_tag, mk), _, summ in ex.map(_eval_task, sens_tasks):
                sens.setdefault(s_tag, {})[f"{mk}_stall_ms"] = round(summ["all"]["mean_stall_ms"], 2)
                sens[s_tag][f"{mk}_tok_s"] = round(summ["all"]["sim_tok_s"], 2)

            def ci_pair(a_k, b_k):
                sa = [x["mean_stall_ms"] for x in pd_map[a_k]]
                sb = [x["mean_stall_ms"] for x in pd_map[b_k]]
                oa = [x["mean_stall_ms"] for x in pd_map[a_k] if x["domain"] == "finance_ood"]
                ob = [x["mean_stall_ms"] for x in pd_map[b_k] if x["domain"] == "finance_ood"]
                return {"all": paired_bootstrap_ci(sa, sb), "ood": paired_bootstrap_ci(oa, ob)}

            cis = {
                "B1_pipe_vs_A1_lru_QD1": ci_pair("A1_lru_QD1_mono", "B1_lfu_QD2_pipelined"),
                "B1_pipe_vs_A3_lfu_QD2_mono": ci_pair("A3_lfu_QD2_mono", "B1_lfu_QD2_pipelined"),
                "C2_n05l_vs_B1_pipe": ci_pair("B1_lfu_QD2_pipelined", "C2_pipe_n05l_best_ra105"),
                "C2_n05l_vs_C4_n1l": ci_pair("C4_pipe_n1l_best_ra110", "C2_pipe_n05l_best_ra105"),
                "C2_n05l_vs_A1_lru_QD1": ci_pair("A1_lru_QD1_mono", "C2_pipe_n05l_best_ra105"),
            }
            print(f"  [Paired 95% Bootstrap CIs — {tag} ({time.time()-tb:.1f}s)]", flush=True)
            for cname, cv in cis.items():
                a_ci, o_ci = cv["all"], cv["ood"]
                print(
                    f"    {cname:28s}: {a_ci['diff_ms']:+6.2f}ms ({a_ci['rel_reduction']*100:+5.1f}%, CI95={[round(x*100,1) for x in a_ci['rel_ci95']]}) "
                    f"| OOD={o_ci['diff_ms']:+6.2f}ms ({o_ci['rel_reduction']*100:+5.1f}%)",
                    flush=True,
                )

            all_out["budgets"][tag] = {
                "dev_lfu_mib": round(dev_lfu_mib, 2),
                "dev_best": {"n05l_ra105": best_05_105, "n05l_ra110": best_05_110, "n1l_ra110": best_1l_110},
                "test_results": res_map,
                "sensitivity": sens,
                "paired_bootstrap_cis": cis,
            }

    all_out["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {all_out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
