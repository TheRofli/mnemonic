"""Unit tests for step05_sim.py (priority queue, exact slot budgets, DP allocation, precision <= 1.0, Q2 cold misses)."""

import numpy as np
from step05_sim import SimConfig05, simulate_doc_05, dp_allocate_layer_caps


def make_hetero_trace(T=220, L=16, E=64, K=8, seed=0):
    """Layers 0..7 are skewed (hot experts), layers 8..15 are nearly uniform."""
    rng = np.random.default_rng(seed)
    trace = np.zeros((T, L, K), dtype=np.int32)
    weights = np.zeros((T, L, K), dtype=np.float32)
    for l in range(L):
        alpha = 1.6 if l < 8 else 0.25
        p = 1.0 / (np.arange(1, E + 1) ** alpha)
        p /= p.sum()
        for t in range(T):
            ex = rng.choice(E, size=K, replace=False, p=p)
            trace[t, l] = ex
            w = np.array([0.30, 0.20, 0.15, 0.12, 0.09, 0.06, 0.05, 0.03], dtype=np.float32)
            weights[t, l] = w
    return trace, weights


def test_exact_slot_budgets():
    # Zero rounding loss across per-layer, global, and prefetch-deducted configs!
    c_u = SimConfig05(total_ram_slots=208, pool_mode="per_layer", staging_slots=0)
    c_g = SimConfig05(total_ram_slots=208, pool_mode="global", staging_slots=0)
    c_p = SimConfig05(total_ram_slots=208, pool_mode="per_layer", staging_slots=16)
    assert c_u.resolve_caps()[0] == 208
    assert c_g.resolve_caps()[0] == 208
    assert c_p.resolve_caps()[0] == 192 and c_p.resolve_caps()[0] + 16 == 208
    print("PASS test_exact_slot_budgets:", c_u.resolve_caps()[0], c_g.resolve_caps()[0], c_p.resolve_caps()[0])


def test_dp_nonuniform_beats_uniform():
    trace, w = make_hetero_trace(T=220, seed=1)
    # Build layer miss curves at capacities 8..32
    curves = np.zeros((16, 33), dtype=np.float64)
    for c in range(8, 33):
        cfg = SimConfig05(total_ram_slots=16 * c, warmup_tokens=32)
        r = simulate_doc_05(trace, cfg, policy="lfu_decay", router_weights=w)
        curves[:, c] = r["layer_miss_rates"]
    caps = dp_allocate_layer_caps(curves, total_slots=208, min_per_layer=8)
    assert sum(caps) == 208
    r_uni = simulate_doc_05(trace, SimConfig05(total_ram_slots=208, warmup_tokens=32), policy="lfu_decay", router_weights=w)
    r_dp = simulate_doc_05(trace, SimConfig05(total_ram_slots=208, layer_caps=tuple(caps), warmup_tokens=32), policy="lfu_decay", router_weights=w)
    assert r_dp["demand_miss_rate"] < r_uni["demand_miss_rate"], (r_dp, r_uni)
    print(f"PASS test_dp_nonuniform_beats_uniform: uni={r_uni['demand_miss_rate']:.3f} dp={r_dp['demand_miss_rate']:.3f} caps={caps}")


def test_precision_never_exceeds_one_and_priority_queue():
    trace, w = make_hetero_trace(T=150, seed=2)
    cfg = SimConfig05(total_ram_slots=208, staging_slots=16, layer_compute_ms=2.0, warmup_tokens=32)
    # Issue 3-token lookahead oracle with priority queue
    sched = {}
    for t in range(trace.shape[0]):
        items = []
        for dt in range(3):
            if t + dt < trace.shape[0]:
                for l in range(16):
                    for k in range(8):
                        items.append((t + dt, l, int(trace[t + dt, l, k]), 1.0 - 0.1 * dt))
        sched[(t, -1)] = items
    r = simulate_doc_05(trace, cfg, policy="belady", router_weights=w, prefetch_schedule=sched)
    assert r["pf_precision"] <= 1.0 + 1e-9, f"Precision > 1.0 bug: {r['pf_precision']}"
    assert r["pf_precision"] > 0.98, r["pf_precision"]
    print(f"PASS test_precision_never_exceeds_one: prec={r['pf_precision']:.4f} stall={r['mean_stall_ms']:.2f}ms")


def test_q2_cold_misses_reduce_bytes():
    trace, w = make_hetero_trace(T=150, seed=3)
    r_q4 = simulate_doc_05(trace, SimConfig05(total_ram_slots=208, warmup_tokens=32, cold_q2_weight_thresh=0.0), policy="lfu_decay", router_weights=w)
    r_mix = simulate_doc_05(trace, SimConfig05(total_ram_slots=208, warmup_tokens=32, cold_q2_weight_thresh=0.10), policy="lfu_decay", router_weights=w)
    assert r_mix["ssd_mib_per_tok"] < r_q4["ssd_mib_per_tok"]
    assert r_mix["mean_stall_ms"] < r_q4["mean_stall_ms"]
    assert 0.25 < r_mix["q2_miss_share"] < 0.60
    print(f"PASS test_q2_cold_misses: Q4={r_q4['mean_stall_ms']:.2f}ms ({r_q4['ssd_mib_per_tok']:.1f}MiB) -> MixQ2={r_mix['mean_stall_ms']:.2f}ms ({r_mix['ssd_mib_per_tok']:.1f}MiB, q2_share={r_mix['q2_miss_share']:.2f})")


if __name__ == "__main__":
    test_exact_slot_budgets()
    test_dp_nonuniform_beats_uniform()
    test_precision_never_exceeds_one_and_priority_queue()
    test_q2_cold_misses_reduce_bytes()
    print("ALL 4 STEP-0.5 UNIT TESTS PASSED.")
