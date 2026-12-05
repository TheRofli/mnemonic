"""Unit tests verifying step05_v2_sim.py physics, QD1/QD2 timing, pipelining, bypass, and Q3 promotion."""

from __future__ import annotations

import numpy as np
from step05_v2_sim import NVMeProfile, SimConfigV2, simulate_doc_v2


def test_nvme_processor_sharing_matches_970evo():
    """Verify exact QD1 (1.399ms) and QD2 (2.194ms pair -> 1.097ms/op) on synthetic single-layer misses."""
    nv = NVMeProfile()
    assert abs(nv.read_ms_qd1(3.50) - 1.3991) < 1e-3
    assert abs(nv.read_ms_qd1(1.75) - 0.7832) < 1e-3
    assert abs(nv.read_ms_eff(3.50, 2) - 1.0972) < 1e-3
    assert abs(nv.read_ms_eff(1.75, 2) - 0.5570) < 1e-3

    # Trace with 1 miss per layer vs 2 misses per layer under legacy_monolithic (no overlap)
    T, L, K = 40, 16, 8
    trace = np.zeros((T, L, K), dtype=np.int32)
    for t in range(T):
        for l in range(L):
            # 7 constant hot experts (0..6) + 1 fresh cold miss rotating (7..63)
            trace[t, l, :7] = np.arange(7)
            trace[t, l, 7] = 7 + (t % 50)
    # 1 miss/layer -> QD2 cannot parallelize 1 miss, MUST pay QD1 latency (1.3991 ms * 16 = 22.386 ms)!
    cfg_1m = SimConfigV2(total_ram_slots=208, exec_mode="legacy_monolithic", max_qd=2, warmup_tokens=20)
    r1 = simulate_doc_v2(trace, cfg_1m, policy="lfu_decay")
    assert abs(r1["mean_stall_ms"] - 16 * nv.read_ms_qd1(3.50)) < 0.05, r1["mean_stall_ms"]

    # Now 2 misses/layer -> QD2 reads both in parallel in 2 * 1.0972 = 2.1944 ms (NOT 2 * 1.3991 = 2.798 ms)!
    for t in range(T):
        for l in range(L):
            trace[t, l, :6] = np.arange(6)
            trace[t, l, 6] = 6 + ((2 * t) % 50)
            trace[t, l, 7] = 6 + ((2 * t + 1) % 50)
    r2_qd1 = simulate_doc_v2(trace, SimConfigV2(total_ram_slots=208, exec_mode="legacy_monolithic", max_qd=1, warmup_tokens=20), policy="lfu_decay")
    r2_qd2 = simulate_doc_v2(trace, SimConfigV2(total_ram_slots=208, exec_mode="legacy_monolithic", max_qd=2, warmup_tokens=20), policy="lfu_decay")
    assert abs(r2_qd1["mean_stall_ms"] - 16 * 2 * nv.read_ms_qd1(3.50)) < 0.05, r2_qd1["mean_stall_ms"]
    assert abs(r2_qd2["mean_stall_ms"] - 16 * 2 * nv.read_ms_eff(3.50, 2)) < 0.05, r2_qd2["mean_stall_ms"]
    print(f"PASS test_nvme_processor_sharing: 1-miss={r1['mean_stall_ms']:.2f}ms (QD1), 2-miss QD1={r2_qd1['mean_stall_ms']:.2f}ms vs QD2={r2_qd2['mean_stall_ms']:.2f}ms")


def test_intralayer_pipelining_hides_1miss_completely():
    """With 7 cached hits (7 * 0.2109 = 1.4766 ms) and 1 miss (1.3991 ms QD1), pipelined stall MUST be 0.0 ms!"""
    T, L, K = 40, 16, 8
    trace = np.zeros((T, L, K), dtype=np.int32)
    for t in range(T):
        for l in range(L):
            trace[t, l, :7] = np.arange(7)
            trace[t, l, 7] = 7 + (t % 50)
    cfg_mono = SimConfigV2(total_ram_slots=208, exec_mode="monolithic", max_qd=2, warmup_tokens=20)
    cfg_pipe = SimConfigV2(total_ram_slots=208, exec_mode="pipelined", max_qd=2, warmup_tokens=20)
    rm = simulate_doc_v2(trace, cfg_mono, policy="lfu_decay")
    rp = simulate_doc_v2(trace, cfg_pipe, policy="lfu_decay")
    assert rm["mean_stall_ms"] > 22.0, rm["mean_stall_ms"]
    assert rp["mean_stall_ms"] < 1e-6, f"Expected 0.0 ms stall, got {rp['mean_stall_ms']}"
    assert abs(rp["ssd_mib_per_tok"] - rm["ssd_mib_per_tok"]) < 1e-9  # Zero extra reads (RA = 1.00x)!
    print(f"PASS test_intralayer_pipelining_hides_1miss: monolithic={rm['mean_stall_ms']:.2f}ms -> pipelined={rp['mean_stall_ms']:.4f}ms (RA=1.00x)")


def test_bypass_prevents_one_shot_cache_pollution():
    """On a skewed workload with one-shot cold bursts, scratchpad + LFU-admission must cut misses dramatically."""
    rng = np.random.default_rng(7)
    T, L, K = 200, 16, 8
    trace = np.zeros((T, L, K), dtype=np.int32)
    # 10 hot experts (0..9) used frequently + bursts of 6 cold one-shot experts (10..63) every 3rd token
    for t in range(T):
        for l in range(L):
            if t % 3 == 0:
                trace[t, l, :2] = rng.choice(10, size=2, replace=False)
                trace[t, l, 2:] = rng.choice(np.arange(10, 64), size=6, replace=False)
            else:
                trace[t, l, :] = rng.choice(10, size=8, replace=False)
    # Tight 160-slot budget (10/layer without scratchpad vs 9.5/layer + 8 global scratchpad)
    r_no_byp = simulate_doc_v2(trace, SimConfigV2(total_ram_slots=160, scratchpad_slots=0, admission="always", warmup_tokens=40))
    r_bypass = simulate_doc_v2(trace, SimConfigV2(total_ram_slots=160, scratchpad_slots=8, admission="lfu_gt", warmup_tokens=40))
    assert r_no_byp["total_ram_used"] == 160 and r_bypass["total_ram_used"] == 160
    assert r_bypass["demand_miss_rate"] < r_no_byp["demand_miss_rate"] - 0.05, (r_no_byp["demand_miss_rate"], r_bypass["demand_miss_rate"])
    print(f"PASS test_bypass_prevents_pollution: always_miss={r_no_byp['demand_miss_rate']:.3f} -> bypass_miss={r_bypass['demand_miss_rate']:.3f} (bypass_rate={r_bypass['bypass_rate_on_misses']:.2f})")


def test_q3_cold_miss_still_populates_cache_honestly():
    """Fix for Step 0.5 bug #1: even with high cold_quant_weight_thresh, hot experts get promoted in Q4!"""
    T, L, K = 120, 16, 8
    rng = np.random.default_rng(11)
    trace = np.zeros((T, L, K), dtype=np.int32)
    weights = np.full((T, L, K), 0.05, dtype=np.float32)  # ALL below thresh!
    for t in range(T):
        for l in range(L):
            trace[t, l, :6] = np.arange(6)  # 6 repeated hot experts
            trace[t, l, 6:] = rng.choice(np.arange(6, 64), size=2, replace=False)
    cfg = SimConfigV2(
        total_ram_slots=208, scratchpad_slots=8, admission="lfu_gt",
        expert_mib_cold=2.625, cold_quant_weight_thresh=1.0, warmup_tokens=40,
    )
    r = simulate_doc_v2(trace, cfg, router_weights=weights)
    # The 6 repeated hot experts MUST be in cache (~75% hit rate!), NOT 0.0 like Step 0.5 bug!
    assert r["cache_hit_rate"] > 0.75, f"Cache stayed empty! hit={r['cache_hit_rate']}"
    assert 0.60 < r["cold_quant_miss_share"] < 0.90, f"Unexpected Q3 share={r['cold_quant_miss_share']}"
    print(f"PASS test_q3_honest_promotion: hit={r['cache_hit_rate']:.3f}, q3_share={r['cold_quant_miss_share']:.3f}, stall={r['mean_stall_ms']:.2f}ms")


def test_non_preemptible_bg_prefetch_blocks_demand():
    """With 1 urgent demand miss/layer and wrong bg prefetches, max_bg_qd=1 wastes less SSD & stalls less than max_bg_qd=2."""
    T, L, K = 40, 16, 8
    trace = np.zeros((T, L, K), dtype=np.int32)
    for t in range(T):
        for l in range(L):
            trace[t, l, :7] = np.arange(7)          # 7 hot hits
            trace[t, l, 7] = 7 + (t % 50)           # 1 demand miss
    # Wrong prefetch schedule for every layer: predicts experts 60..63 (never in trace!)
    sched = {}
    for t in range(T):
        for l in range(1, L):
            sched[(t, l - 2 if l >= 2 else -1)] = [(t, l, 60 + k, 1.0 - 0.1 * k) for k in range(4)]
    r_nopf = simulate_doc_v2(trace, SimConfigV2(total_ram_slots=208, exec_mode="monolithic", staging_slots=0, max_qd=2, warmup_tokens=20))
    r_bg2 = simulate_doc_v2(trace, SimConfigV2(total_ram_slots=208, exec_mode="monolithic", staging_slots=4, max_qd=2, max_bg_qd=2, warmup_tokens=20), prefetch_schedule=sched)
    r_bg1 = simulate_doc_v2(trace, SimConfigV2(total_ram_slots=208, exec_mode="monolithic", staging_slots=4, max_qd=2, max_bg_qd=1, warmup_tokens=20), prefetch_schedule=sched)
    assert r_bg2["pf_precision"] == 0.0 and r_bg1["pf_precision"] == 0.0
    assert r_bg2["mean_stall_ms"] > r_nopf["mean_stall_ms"] + 5.0  # Wrong in-flight prefetches genuinely hurt!
    assert r_bg1["wasted_pf_mib_per_tok"] < r_bg2["wasted_pf_mib_per_tok"]
    assert r_bg1["mean_stall_ms"] < r_bg2["mean_stall_ms"]
    print(f"PASS test_non_preemptible_bg_prefetch: nopf={r_nopf['mean_stall_ms']:.2f}ms < bg1={r_bg1['mean_stall_ms']:.2f}ms (waste={r_bg1['wasted_pf_mib_per_tok']:.0f}MiB) < bg2={r_bg2['mean_stall_ms']:.2f}ms (waste={r_bg2['wasted_pf_mib_per_tok']:.0f}MiB)")


def test_parity_with_step05_legacy_qd1():
    """Verify exact numerical parity with step05_sim.py on QD1 legacy_monolithic (no overlap)."""
    from step05_sim import SimConfig05, simulate_doc_05

    rng = np.random.default_rng(99)
    T, L, K = 150, 16, 8
    p = 1.0 / (np.arange(1, 65) ** 1.1)
    p /= p.sum()
    trace = np.array([[rng.choice(64, size=K, replace=False, p=p) for _ in range(L)] for _ in range(T)], dtype=np.int32)
    r_old = simulate_doc_05(
        trace,
        SimConfig05(total_ram_slots=208, expert_mib_q4=3.50, nvme_bw_mib_per_ms=2.8414, nvme_seek_ms=0.1673, layer_compute_ms=2.25, warmup_tokens=32),
        policy="lfu_decay",
    )
    r_new = simulate_doc_v2(
        trace,
        SimConfigV2(total_ram_slots=208, exec_mode="legacy_monolithic", max_qd=1, scratchpad_slots=0, admission="always", warmup_tokens=32),
        policy="lfu_decay",
    )
    assert abs(r_old["cache_hit_rate"] - r_new["cache_hit_rate"]) < 1e-9
    assert abs(r_old["ssd_mib_per_tok"] - r_new["ssd_mib_per_tok"]) < 1e-9
    assert abs(r_old["mean_stall_ms"] - r_new["mean_stall_ms"]) < 1e-3
    print(f"PASS test_parity_with_step05_legacy_qd1: old={r_old['mean_stall_ms']:.3f}ms == new={r_new['mean_stall_ms']:.3f}ms")


if __name__ == "__main__":
    test_nvme_processor_sharing_matches_970evo()
    test_intralayer_pipelining_hides_1miss_completely()
    test_bypass_prevents_one_shot_cache_pollution()
    test_q3_cold_miss_still_populates_cache_honestly()
    test_non_preemptible_bg_prefetch_blocks_demand()
    test_parity_with_step05_legacy_qd1()
    print("ALL 6 STEP-0.5 V2 UNIT TESTS PASSED.")
