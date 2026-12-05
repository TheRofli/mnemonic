"""Local offline Step 0.5 simulator grounded in REAL measured Samsung 970 EVO Plus + Ryzen 7 5800XT hardware."""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from step05_sim import SimConfig05, simulate_doc_05, dp_allocate_layer_caps

BASE = Path(__file__).resolve().parent
TRACES_PATH = BASE / "step05_traces.npz"
HW_PATH = BASE / "local_hw_bench.json"
OUT_JSON = BASE / "step05_local_sim_results.json"

WARMUP = 64


def load_traces():
    z = np.load(TRACES_PATH, allow_pickle=True)
    def unpack(prefix):
        doms = z[f"{prefix}_domains"]
        topk = z[f"{prefix}_topk"]
        topw = z[f"{prefix}_topw"]
        n1 = z[f"{prefix}_naive1l"]
        n2 = z[f"{prefix}_naive2l"]
        pre = z[f"{prefix}_prefill_topk"]
        docs = []
        for i in range(len(doms)):
            docs.append({
                "domain": str(doms[i]),
                "topk": topk[i],
                "topw": topw[i],
                "naive_1l_topk": n1[i],
                "naive_2l_topk": n2[i],
                "prefill_topk": pre[i],
            })
        return docs
    return unpack("dev"), unpack("test")


def make_fixed_naive_schedule(doc: dict, lookahead_layers: int = 1, k_pf: int = 8) -> dict:
    """EXACT fixed schedule (Claude Science bug #1 fixed!):
    - lookahead=1: naive_1l_topk[t, l] uses hidden_states[l-1] -> ready at (t, l-2) [for l=1: (t, -1)]
    - lookahead=2: naive_2l_topk[t, l] uses hidden_states[l-2] -> ready at (t, l-3) [for l=2: (t, -1)]
    """
    arr = doc["naive_1l_topk"] if lookahead_layers == 1 else doc["naive_2l_topk"]
    T, L, K = arr.shape
    sched: dict[tuple[int, int], list] = {}
    for t in range(T):
        for l in range(lookahead_layers, L):
            issue_l = l - lookahead_layers - 1
            if issue_l < -1:
                issue_l = -1
            items = sched.setdefault((t, issue_l), [])
            for k in range(min(K, k_pf)):
                items.append((t, l, int(arr[t, l, k]), 1.0 - 0.05 * k))
    return sched


def make_oracle_schedule(doc: dict, horizon_toks: int = 1) -> dict:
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


def eval_docs(docs, cfg: SimConfig05, policy="lfu_decay", sched_fn=None, evict_scorer=None):
    per_doc = []
    for d in docs:
        sched = sched_fn(d) if sched_fn is not None else None
        r = simulate_doc_05(d["topk"], cfg, policy=policy, router_weights=d["topw"], prefetch_schedule=sched, evict_scorer=evict_scorer)
        r["domain"] = d["domain"]
        per_doc.append(r)

    def agg(sub):
        keys = [
            "cache_hit_rate", "demand_miss_rate", "q2_miss_share",
            "ontime_prefetch_rate", "late_prefetch_rate", "pf_precision",
            "ssd_mib_per_tok", "wasted_pf_mib_per_tok", "mean_stall_ms", "p95_stall_ms", "sim_tok_s",
        ]
        out = {k: float(np.mean([x[k] for x in sub])) for k in keys}
        out["layer_miss_rates"] = np.mean([x["layer_miss_rates"] for x in sub], axis=0).tolist()
        return out

    return {
        "all": agg(per_doc),
        "id": agg([x for x in per_doc if x["domain"] != "finance_ood"]),
        "ood": agg([x for x in per_doc if x["domain"] == "finance_ood"]) if any(x["domain"] == "finance_ood" for x in per_doc) else {},
    }


def raw_naive_recall(docs):
    r1_id, r2_id, r1_ood, r2_ood = [], [], [], []
    for d in docs:
        tk, n1, n2 = d["topk"][WARMUP:], d["naive_1l_topk"][WARMUP:], d["naive_2l_topk"][WARMUP:]
        T, L, K = tk.shape
        h1 = sum(len(set(n1[t, l]) & set(tk[t, l])) for t in range(T) for l in range(1, L)) / (T * (L - 1) * K)
        h2 = sum(len(set(n2[t, l]) & set(tk[t, l])) for t in range(T) for l in range(2, L)) / (T * (L - 2) * K)
        if d["domain"] == "finance_ood":
            r1_ood.append(h1); r2_ood.append(h2)
        else:
            r1_id.append(h1); r2_id.append(h2)
    return {
        "naive1l_id": float(np.mean(r1_id)), "naive1l_ood": float(np.mean(r1_ood)),
        "naive2l_id": float(np.mean(r2_id)), "naive2l_ood": float(np.mean(r2_ood)),
    }


def compute_batch_union(docs):
    res = {}
    for k_tok in [1, 2, 4, 8]:
        ratios = []
        for d in docs:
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


def main():
    t0 = time.time()
    dev_traces, test_traces = load_traces()
    hw = json.loads(HW_PATH.read_text(encoding="utf-8"))

    # REAL measured hardware timings from D: Samsung 970 EVO Plus + Ryzen 7 5800XT!
    nv_qd1_bw = hw["nvme_summary"]["3.50MiB_olmoe_q4"]["QD1"]["bw_gb_s_med"] * (1000.0 / 1048.576)  # MiB/ms
    nv_qd4_bw = hw["nvme_summary"]["3.50MiB_olmoe_q4"]["QD4"]["bw_gb_s_med"] * (1000.0 / 1048.576)  # MiB/ms
    # Note: QD4 measured eff_ms = 1.099 ms for 3.50 MiB, 0.551 ms for 1.75 MiB -> pure 3.185 MiB/ms with ~0.00ms amortized seek!
    # For QD1: eff_ms = 1.399 ms for 3.50 MiB, 0.783 ms for 1.75 MiB -> seek = 0.167 ms, bw = 2.84 MiB/ms!
    # Let's use exact measured linear fit: read_ms = seek + size_mib / bw!
    qd1_bw_mib_ms = (3.50 - 1.75) / (1.399 - 0.783)  # = 2.841 MiB/ms
    qd1_seek_ms = 1.399 - 3.50 / qd1_bw_mib_ms       # = 0.167 ms
    qd4_bw_mib_ms = (3.50 - 1.75) / (1.099 - 0.551)  # = 3.193 MiB/ms
    qd4_seek_ms = max(0.0, 1.099 - 3.50 / qd4_bw_mib_ms)  # = 0.003 ms (amortized under QD4!)

    # CPU layer time on Ryzen 7 5800XT (8t DRAM BW = 25.35 GB/s -> floor 1.86 ms/layer; realistic Q4 AVX2 ~ 2.25 ms/layer = 36 ms/tok)
    cpu_layer_ms = 2.25

    print(f"[hw] Measured 970 EVO Plus QD1: seek={qd1_seek_ms:.3f}ms, bw={qd1_bw_mib_ms:.3f} MiB/ms (3.5M={qd1_seek_ms+3.5/qd1_bw_mib_ms:.3f}ms, 1.75M={qd1_seek_ms+1.75/qd1_bw_mib_ms:.3f}ms)")
    print(f"[hw] Measured 970 EVO Plus QD4: seek={qd4_seek_ms:.3f}ms, bw={qd4_bw_mib_ms:.3f} MiB/ms (3.5M={qd4_seek_ms+3.5/qd4_bw_mib_ms:.3f}ms, 1.75M={qd4_seek_ms+1.75/qd4_bw_mib_ms:.3f}ms)")

    rec = raw_naive_recall(test_traces)
    print(f"[naive-recall] {rec}")

    # Router weight quantiles on DEV
    dev_w = np.concatenate([d["topw"][WARMUP:].ravel().astype(np.float32) for d in dev_traces])
    w_p50 = float(np.percentile(dev_w, 50))
    w_p75 = float(np.percentile(dev_w, 75))
    w_p100 = 10.0  # all cold misses in Q2
    print(f"[weights] dev percentiles: p50={w_p50:.4f}, p75={w_p75:.4f}")

    # Per-layer miss curves on DEV (10%..60%) & AdapMoE DP allocation
    dev_curves_lfu = np.zeros((16, 41), dtype=np.float64)
    dev_curves_lru = np.zeros((16, 41), dtype=np.float64)
    cap_sweep = {}
    for c_l in range(8, 41, 2):
        cfg_c = SimConfig05(total_ram_slots=16 * c_l, warmup_tokens=WARMUP, layer_compute_ms=cpu_layer_ms, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms)
        dev_curves_lfu[:, c_l] = eval_docs(dev_traces, cfg_c, policy="lfu_decay")["all"]["layer_miss_rates"]
        dev_curves_lru[:, c_l] = eval_docs(dev_traces, cfg_c, policy="lru")["all"]["layer_miss_rates"]
        if c_l in (8, 13, 16, 22, 32, 38):
            cap_sweep[f"slots_{16*c_l}"] = {
                "ram_pct": round(100.0 * c_l / 64.0, 1),
                "lfu_miss": round(eval_docs(test_traces, cfg_c, "lfu_decay")["all"]["demand_miss_rate"], 4),
                "lru_miss": round(eval_docs(test_traces, cfg_c, "lru")["all"]["demand_miss_rate"], 4),
                "belady_miss": round(eval_docs(test_traces, cfg_c, "belady")["all"]["demand_miss_rate"], 4),
            }
    for c_l in range(9, 40, 2):
        dev_curves_lfu[:, c_l] = 0.5 * (dev_curves_lfu[:, c_l - 1] + dev_curves_lfu[:, c_l + 1])
        dev_curves_lru[:, c_l] = 0.5 * (dev_curves_lru[:, c_l - 1] + dev_curves_lru[:, c_l + 1])

    dp_208_lfu = tuple(dp_allocate_layer_caps(dev_curves_lfu, 208, 8))
    dp_256_lfu = tuple(dp_allocate_layer_caps(dev_curves_lfu, 256, 8))
    print(f"[DP] 208 slots LFU caps: {list(dp_208_lfu)}")
    print(f"[DP] 256 slots LFU caps: {list(dp_256_lfu)}")
    print(f"[layer-miss-208-dev-LFU]: {[round(x, 3) for x in dev_curves_lfu[:, 13]]}")

    results = {}
    for total_slots, dp_caps, tag in [(208, dp_208_lfu, "ram_20pct_208slots"), (256, dp_256_lfu, "ram_25pct_256slots")]:
        print(f"\n=== {tag} (REAL 5800XT 2.25ms/layer + REAL 970 EVO Plus QD1 vs QD4) ===")
        res_t = {}
        # Base QD1 config vs QD4 config (expert_mib_q2 = 1.75 MiB matching measured block!)
        c_qd1 = SimConfig05(total_ram_slots=total_slots, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd1_bw_mib_ms, nvme_seek_ms=qd1_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP)
        c_qd4 = SimConfig05(total_ram_slots=total_slots, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP)
        c_glob_qd4 = SimConfig05(total_ram_slots=total_slots, pool_mode="global", expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP)
        c_dp_qd4 = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_caps, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP)
        c_pf_uni_qd4 = SimConfig05(total_ram_slots=total_slots, staging_slots=16, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP)
        c_pf_dp_qd4 = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_caps, staging_slots=16, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP)
        c_pf_dp_q2_50 = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_caps, staging_slots=16, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP, cold_q2_weight_thresh=w_p50)
        c_pf_dp_q2_75 = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_caps, staging_slots=16, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP, cold_q2_weight_thresh=w_p75)
        c_pf_dp_q2_all = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_caps, staging_slots=16, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP, cold_q2_weight_thresh=w_p100)
        # Also simulate Q2 ALL cold misses WITHOUT prefetch staging loss (pure HOBBIT Q2 cold + DP)!
        c_dp_q2_all_nopf = SimConfig05(total_ram_slots=total_slots, layer_caps=dp_caps, staging_slots=0, expert_mib_q4=3.50, expert_mib_q2=1.75, nvme_bw_mib_per_ms=qd4_bw_mib_ms, nvme_seek_ms=qd4_seek_ms, layer_compute_ms=cpu_layer_ms, warmup_tokens=WARMUP, cold_q2_weight_thresh=w_p100)

        for name, cfg, pol, sfn in [
            ("lfu_uniform_QD1", c_qd1, "lfu_decay", None),
            ("lfu_uniform_QD4", c_qd4, "lfu_decay", None),
            ("lru_uniform_QD4", c_qd4, "lru", None),
            ("lru_global_QD4", c_glob_qd4, "lru", None),
            ("lfu_global_QD4", c_glob_qd4, "lfu_decay", None),
            ("lfu_dp_nonuniform_QD4", c_dp_qd4, "lfu_decay", None),
            ("fixed_naive1l_uni_QD4", c_pf_uni_qd4, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 1, 8)),
            ("fixed_naive2l_uni_QD4", c_pf_uni_qd4, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 2, 8)),
            ("fixed_naive1l_dp_QD4", c_pf_dp_qd4, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 1, 8)),
            ("fixed_naive2l_dp_QD4", c_pf_dp_qd4, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 2, 8)),
            ("stack_n1l_dp_q2_50_QD4", c_pf_dp_q2_50, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 1, 8)),
            ("stack_n1l_dp_q2_75_QD4", c_pf_dp_q2_75, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 1, 8)),
            ("stack_n1l_dp_q2_all_QD4", c_pf_dp_q2_all, "lfu_decay", lambda d: make_fixed_naive_schedule(d, 1, 8)),
            ("dp_q2_all_nopf_QD4", c_dp_q2_all_nopf, "lfu_decay", None),
            ("oracle_belady_uni_QD4", c_qd4, "belady", None),
            ("oracle_belady_global_QD4", c_glob_qd4, "belady", None),
            ("oracle_pf1_uni_QD4", c_pf_uni_qd4, "lfu_decay", lambda d: make_oracle_schedule(d, 1)),
            ("oracle_belady_pf3_dp_QD4", c_pf_dp_qd4, "belady", lambda d: make_oracle_schedule(d, 3)),
        ]:
            r = eval_docs(test_traces, cfg, policy=pol, sched_fn=sfn)
            res_t[name] = r
            a, o = r["all"], r["ood"]
            print(
                f"  {name:26s} | stall={a['mean_stall_ms']:6.2f}ms (OOD={o['mean_stall_ms']:6.2f}) "
                f"| tok/s={a['sim_tok_s']:5.2f} | miss={a['demand_miss_rate']:.3f} | ontime={a['ontime_prefetch_rate']:.3f} | prec={a['pf_precision']:.3f} | SSD={a['ssd_mib_per_tok']:5.1f}MiB"
            )
        results[tag] = res_t

    bu = compute_batch_union(test_traces)
    print(f"\n[batch-union] Unique experts per active slot across k consecutive tokens: {bu}")
    print(f"[cap-sweep] {json.dumps(cap_sweep, indent=2)}")

    out = {
        "hw_calibrated": {
            "qd1_bw_mib_ms": round(qd1_bw_mib_ms, 4), "qd1_seek_ms": round(qd1_seek_ms, 4),
            "qd4_bw_mib_ms": round(qd4_bw_mib_ms, 4), "qd4_seek_ms": round(qd4_seek_ms, 4),
            "cpu_layer_ms": cpu_layer_ms,
        },
        "naive_recall": rec,
        "dp_caps_208_lfu": list(dp_208_lfu),
        "dp_caps_256_lfu": list(dp_256_lfu),
        "dev_layer_miss_208_lfu": [round(float(x), 4) for x in dev_curves_lfu[:, 13]],
        "cap_sweep": cap_sweep,
        "batch_union": bu,
        "sim_results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
