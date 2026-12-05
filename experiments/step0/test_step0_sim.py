"""Unit tests for step0_sim.py (runs locally on CPU with synthetic traces in <1s)."""

import numpy as np
from step0_sim import SimConfig, simulate_doc, paired_bootstrap_ci


def make_zipf_trace(T=200, L=16, E=64, K=8, seed=0):
    rng = np.random.default_rng(seed)
    probs = 1.0 / (np.arange(1, E + 1) ** 1.15)
    probs /= probs.sum()
    trace = np.zeros((T, L, K), dtype=np.int32)
    for t in range(T):
        for l in range(L):
            trace[t, l] = rng.choice(E, size=K, replace=False, p=probs)
    return trace


def test_belady_beats_lru_and_lfu():
    trace = make_zipf_trace(T=200, seed=42)
    cfg = SimConfig(cache_frac=0.20, pool_mode="per_layer", warmup_tokens=32)
    r_lru = simulate_doc(trace, cfg, policy="lru")
    r_lfu = simulate_doc(trace, cfg, policy="lfu_decay")
    r_opt = simulate_doc(trace, cfg, policy="belady")
    assert r_opt["demand_miss_rate"] <= r_lfu["demand_miss_rate"] + 1e-9, (r_opt, r_lfu)
    assert r_opt["demand_miss_rate"] <= r_lru["demand_miss_rate"] + 1e-9, (r_opt, r_lru)
    assert r_lfu["demand_miss_rate"] < r_lru["demand_miss_rate"], (r_lfu, r_lru)
    print("PASS test_belady_beats_lru_and_lfu:",
          f"LRU={r_lru['demand_miss_rate']:.3f}",
          f"LFU={r_lfu['demand_miss_rate']:.3f}",
          f"Belady={r_opt['demand_miss_rate']:.3f}")


def test_perfect_prefetch_reduces_stall():
    trace = make_zipf_trace(T=150, seed=7)
    cfg_base = SimConfig(cache_frac=0.20, staging_slots=0, layer_compute_ms=2.0, warmup_tokens=32)
    cfg_pf = SimConfig(cache_frac=0.20, staging_slots=16, layer_compute_ms=2.0, warmup_tokens=32)
    # Schedule exact future experts for layers 1..15 right after layer 0
    sched = {}
    for t in range(trace.shape[0]):
        sched[(t, 0)] = [(l, int(trace[t, l, k])) for l in range(1, 16) for k in range(8)]
    r_base = simulate_doc(trace, cfg_base, policy="lfu_decay")
    r_pf = simulate_doc(trace, cfg_pf, policy="lfu_decay", prefetch_schedule=sched)
    assert r_pf["mean_stall_ms"] < r_base["mean_stall_ms"], (r_pf["mean_stall_ms"], r_base["mean_stall_ms"])
    assert r_pf["pf_precision"] > 0.90, r_pf["pf_precision"]
    print("PASS test_perfect_prefetch_reduces_stall:",
          f"base_stall={r_base['mean_stall_ms']:.2f}ms",
          f"pf_stall={r_pf['mean_stall_ms']:.2f}ms",
          f"prec={r_pf['pf_precision']:.3f}")


def test_ram_budget_deduction():
    cfg_a = SimConfig(cache_frac=0.20, pool_mode="per_layer", deduct_predictor_slots=0, staging_slots=0)
    cfg_b = SimConfig(cache_frac=0.20, pool_mode="per_layer", deduct_predictor_slots=16, staging_slots=16)
    assert cfg_b.main_cache_capacity()[0] < cfg_a.main_cache_capacity()[0]
    cfg_g = SimConfig(cache_frac=0.20, pool_mode="global", deduct_predictor_slots=10, staging_slots=20)
    assert cfg_g.main_cache_capacity()[0] == int(round(1024 * 0.20)) - 30
    print("PASS test_ram_budget_deduction:", cfg_a.main_cache_capacity(), cfg_b.main_cache_capacity(), cfg_g.main_cache_capacity())


def test_garbage_prefetch_causes_wasted_bytes_and_pollution():
    trace = make_zipf_trace(T=150, seed=99)
    rng = np.random.default_rng(123)
    # Garbage prefetches of cold experts (ids 50..63)
    sched = {(t, 0): [(l, int(rng.integers(50, 64))) for l in range(1, 16)] for t in range(trace.shape[0])}
    # Compare LRU with direct-to-cache (pollution) vs demand-only LRU at identical main cache slots
    cfg_base = SimConfig(cache_frac=0.20, staging_slots=0, use_staging_buffer=True, warmup_tokens=32)
    cfg_direct = SimConfig(cache_frac=0.20, staging_slots=0, use_staging_buffer=False, warmup_tokens=32)
    cfg_staged = SimConfig(cache_frac=0.20, staging_slots=16, use_staging_buffer=True, warmup_tokens=32)
    r_base = simulate_doc(trace, cfg_base, policy="lru")
    r_direct = simulate_doc(trace, cfg_direct, policy="lru", prefetch_schedule=sched)
    r_staged = simulate_doc(trace, cfg_staged, policy="lru", prefetch_schedule=sched)
    assert r_staged["wasted_pf_mib_per_tok"] > 0
    assert r_direct["non_cache_miss_rate"] > r_base["non_cache_miss_rate"], (r_direct, r_base)
    print("PASS test_garbage_prefetch_causes_wasted_bytes_and_pollution:",
          f"base_miss={r_base['non_cache_miss_rate']:.3f}",
          f"direct_miss={r_direct['non_cache_miss_rate']:.3f}",
          f"staged_miss={r_staged['non_cache_miss_rate']:.3f}",
          f"wasted_MiB={r_staged['wasted_pf_mib_per_tok']:.1f}")


def test_prefetch_cannot_start_in_past():
    # Single expert trace where layer 0 triggers prefetch for layer 1;
    # with layer_compute_ms = 0.25 (< read_ms ~1.30), prefetch MUST be LATE, never on-time!
    trace = np.zeros((10, 16, 8), dtype=np.int32)
    for t in range(10):
        for l in range(16):
            trace[t, l] = [(t * 8 + k) % 64 for k in range(8)]
    cfg = SimConfig(cache_frac=0.20, staging_slots=16, layer_compute_ms=0.25, warmup_tokens=0)
    # Issue prefetch for layer 1 right after layer 0 finishes -> 0ms gap before layer 1 starts!
    sched = {(t, 0): [(1, int(trace[t, 1, k])) for k in range(8)] for t in range(10)}
    r = simulate_doc(trace, cfg, policy="lru", prefetch_schedule=sched)
    assert r["ontime_prefetch_rate"] == 0.0, f"Impossible on-time prefetch with 0ms gap: {r}"
    assert r["late_prefetch_rate"] > 0.0, r
    print("PASS test_prefetch_cannot_start_in_past:",
          f"ontime={r['ontime_prefetch_rate']:.3f}", f"late={r['late_prefetch_rate']:.3f}")


def test_bootstrap_ci():
    ci = paired_bootstrap_ci([10.0, 12.0, 11.0, 13.0], [6.0, 7.0, 6.5, 8.0])
    assert ci["rel_ci95"][0] > 0.30
    print("PASS test_bootstrap_ci:", ci)


if __name__ == "__main__":
    test_belady_beats_lru_and_lfu()
    test_perfect_prefetch_reduces_stall()
    test_ram_budget_deduction()
    test_garbage_prefetch_causes_wasted_bytes_and_pollution()
    test_prefetch_cannot_start_in_past()
    test_bootstrap_ci()
    print("ALL 6 UNIT TESTS PASSED.")
