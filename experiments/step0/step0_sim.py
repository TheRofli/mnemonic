"""Offline NVMe + RAM cache + prefetch simulator for MoE Step 0 (OLMoE-1B-7B).

Implements lossless top-k expert execution with exact byte/timing accounting:
- Per-layer and global cache pools with strict RAM budget (deducting predictor + staging slots)
- Policies: LRU, LFU-decay (Slipstream style), Static-Pin + LFU-decay, Belady MIN (exact oracle),
  and Prefetch-assisted (staging buffer OR direct-to-cache, optional predicted-reuse eviction)
- Discrete-event NVMe queue with demand priority over queued background prefetches
- Paired document-level bootstrap CIs
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class SimConfig:
    num_layers: int = 16
    num_experts: int = 64
    top_k: int = 8
    cache_frac: float = 0.20          # 0.20 or 0.25 of total expert weights
    pool_mode: str = "per_layer"      # "per_layer" or "global"
    deduct_predictor_slots: int = 0   # RAM slots deducted for predictor weights
    staging_slots: int = 0            # Dedicated staging buffer slots (also deducted from RAM budget!)
    use_staging_buffer: bool = True   # If False, prefetches write directly into main cache (pollution test)
    expert_mib: float = 3.50          # Q4_K ~3.50 MiB/expert for OLMoE-1B-7B
    nvme_bw_mib_per_ms: float = 2.861 # ~3.0 GB/s = 2861 MiB/s = 2.861 MiB/ms (970 EVO Plus realistic rand 3.5 MiB)
    nvme_seek_ms: float = 0.075       # 75 us random seek
    layer_compute_ms: float = 2.0     # CPU 5800XT ~2.0 ms/layer (32 ms/tok); GPU 4070S ~0.25 ms/layer (4 ms/tok)
    lfu_decay_period: int = 32        # Halve LFU counts every N tokens (Slipstream style)
    warmup_tokens: int = 64           # Exclude initial warm-up tokens from steady-state stats
    profile_name: str = "cpu_970evo"

    @property
    def expert_read_ms(self) -> float:
        return self.nvme_seek_ms + self.expert_mib / self.nvme_bw_mib_per_ms

    def main_cache_capacity(self) -> tuple[int, int]:
        """Returns (total_main_slots, per_layer_main_slots)."""
        total_experts = self.num_layers * self.num_experts
        gross_slots = int(round(total_experts * self.cache_frac))
        overhead = self.deduct_predictor_slots + (self.staging_slots if self.use_staging_buffer else 0)
        net_total = max(self.num_layers * self.top_k, gross_slots - overhead)
        if self.pool_mode == "per_layer":
            per_layer = max(self.top_k, net_total // self.num_layers)
            return per_layer * self.num_layers, per_layer
        return net_total, -1


def compute_belady_next_use(trace: np.ndarray, num_experts: int) -> np.ndarray:
    """For trace of shape [T, L, K], returns next step index (t*L + l) of same (l, e), or INF."""
    T, L, K = trace.shape
    INF = T * L + 10**6
    next_use = np.full((T, L, K), INF, dtype=np.int64)
    last_seen = np.full((L, num_experts), INF, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        for l in range(L - 1, -1, -1):
            step = t * L + l
            for k in range(K):
                e = int(trace[t, l, k])
                next_use[t, l, k] = last_seen[l, e]
            for k in range(K):
                e = int(trace[t, l, k])
                last_seen[l, e] = step
    return next_use


def _key(l: int, e: int) -> int:
    return (l << 10) | e


def simulate_doc(
    trace: np.ndarray,
    cfg: SimConfig,
    policy: str = "lru",
    static_pin_set: set[tuple[int, int]] | None = None,
    prefetch_schedule: dict[tuple[int, int], list[tuple[int, int]]] | None = None,
    evict_protect_scores: np.ndarray | None = None,
) -> dict:
    """Simulate lossless top-k MoE decoding on one document trace [T, L, K].

    Args:
        trace: int array [T, L, K] of actual router top-k expert IDs per (token, layer).
        cfg: SimConfig specifying RAM budget, NVMe bandwidth/latency, compute time.
        policy: "lru", "lfu_decay", "static_lfu", "belady", or "pred_evict_lfu".
        static_pin_set: set of (layer, expert) permanently pinned in RAM (for static_lfu).
        prefetch_schedule: dict mapping (issue_t, issue_l) -> ordered list of (target_l, target_e)
            to prefetch asynchronously into staging buffer (or main cache if use_staging_buffer=False).
            issue_l == -1 means issued before layer 0 starts (e.g. from embed(t) / h_last(t-1)).
        evict_protect_scores: optional float array [T, L, E] giving predicted near-future reuse
            probability for (l, e) at token t (used by policy="pred_evict_lfu").
    """
    T, L, K = trace.shape
    assert L == cfg.num_layers and K == cfg.top_k

    total_main, per_layer_main = cfg.main_cache_capacity()
    read_ms = cfg.expert_read_ms

    belady_next = compute_belady_next_use(trace, cfg.num_experts) if policy == "belady" else None
    belady_cur_next: dict[int, int] = {}

    # Main cache storage: either per-layer OrderedDicts or one global OrderedDict
    if cfg.pool_mode == "per_layer":
        caches: list[OrderedDict[int, float]] = [OrderedDict() for _ in range(L)]
    else:
        global_cache: OrderedDict[int, float] = OrderedDict()

    pinned_keys: set[int] = set()
    if static_pin_set and policy == "static_lfu":
        # Respect capacity: cannot pin more than capacity - top_k per layer (or total)
        per_layer_counts = [0] * L
        for (pl, pe) in static_pin_set:
            if cfg.pool_mode == "per_layer":
                max_pin = max(0, per_layer_main - K)
                if per_layer_counts[pl] < max_pin:
                    k_id = _key(pl, pe)
                    pinned_keys.add(k_id)
                    caches[pl][k_id] = 1e9
                    per_layer_counts[pl] += 1
            else:
                if len(pinned_keys) < max(0, total_main - L * K):
                    k_id = _key(pl, pe)
                    pinned_keys.add(k_id)
                    global_cache[k_id] = 1e9

    lfu_scores = np.zeros((L, cfg.num_experts), dtype=np.float64)

    # Staging buffer: OrderedDict mapping key -> [ready_time_ms, issued_during_measured_window, used_flag, target_step]
    staging: OrderedDict[int, list] = OrderedDict()
    # Queued background prefetches not yet started on NVMe:
    # deque of (key, target_l, target_e, in_window, enq_time_ms, target_step)
    bg_queue: deque[tuple[int, int, int, bool, float, int]] = deque()
    bg_queued_keys: set[int] = set()
    # Currently executing NVMe transfer end time
    nvme_busy_until: float = 0.0
    in_flight_ready: dict[int, float] = {}

    def cache_contains(l: int, k_id: int) -> bool:
        if cfg.pool_mode == "per_layer":
            return k_id in caches[l]
        return k_id in global_cache

    def cache_touch(l: int, e: int, k_id: int, step_idx: int, next_use_val: int) -> None:
        lfu_scores[l, e] += 1.0
        if policy == "belady":
            belady_cur_next[k_id] = next_use_val
        c = caches[l] if cfg.pool_mode == "per_layer" else global_cache
        c.move_to_end(k_id)

    def cache_insert(l: int, e: int, k_id: int, t: int, next_use_val: int, protect_keys: set[int]) -> None:
        c = caches[l] if cfg.pool_mode == "per_layer" else global_cache
        cap = per_layer_main if cfg.pool_mode == "per_layer" else total_main
        if k_id in c:
            c.move_to_end(k_id)
            if policy == "belady":
                belady_cur_next[k_id] = next_use_val
            return
        while len(c) >= cap:
            victim = None
            if policy == "lru":
                for cand in c:
                    if cand not in protect_keys and cand not in pinned_keys:
                        victim = cand
                        break
            elif policy in ("lfu_decay", "static_lfu", "pred_evict_lfu"):
                best_score = float("inf")
                for cand in c:
                    if cand in protect_keys or cand in pinned_keys:
                        continue
                    cl = cand >> 10
                    ce = cand & 1023
                    sc = lfu_scores[cl, ce]
                    if policy == "pred_evict_lfu" and evict_protect_scores is not None:
                        # Combine decayed frequency with predicted near-future reuse score
                        sc = sc + 4.0 * float(evict_protect_scores[t, cl, ce])
                    if sc < best_score:
                        best_score = sc
                        victim = cand
            elif policy == "belady":
                farthest = -1
                for cand in c:
                    if cand in protect_keys:
                        continue
                    nu = belady_cur_next.get(cand, 10**12)
                    if nu > farthest:
                        farthest = nu
                        victim = cand
            if victim is None:
                # Fallback: evict oldest non-protected
                for cand in c:
                    if cand not in protect_keys:
                        victim = cand
                        break
                if victim is None:
                    victim = next(iter(c))
            del c[victim]
            if policy == "belady":
                belady_cur_next.pop(victim, None)
        c[k_id] = 1.0
        if policy == "belady":
            belady_cur_next[k_id] = next_use_val

    def advance_nvme_up_to(now: float, t_cur: int, cur_step: int) -> None:
        """Start queued background prefetches whenever NVMe becomes free before `now`."""
        nonlocal nvme_busy_until
        # First expire any staging items whose target_step has already passed
        if cfg.use_staging_buffer and cfg.staging_slots > 0:
            expired = [k for k, meta in staging.items() if meta[3] < cur_step]
            for old_k in expired:
                old_meta = staging.pop(old_k)
                in_flight_ready.pop(old_k, None)
                if old_meta[1] and not old_meta[2]:
                    stats["wasted_prefetch_reads"] += 1

        while bg_queue and max(nvme_busy_until, bg_queue[0][4]) <= now:
            k_id, tl, te, in_win, enq_t, tgt_step = bg_queue[0]
            # Drop stale prefetches whose target layer already passed
            if tgt_step < cur_step:
                bg_queue.popleft()
                bg_queued_keys.discard(k_id)
                continue
            # Backpressure: don't evict fresh unconsumed staging items just to read farther ahead
            if cfg.use_staging_buffer and cfg.staging_slots > 0 and len(staging) >= cfg.staging_slots:
                break
            bg_queue.popleft()
            bg_queued_keys.discard(k_id)
            if cache_contains(tl, k_id) or k_id in staging or k_id in in_flight_ready:
                continue
            start_t = max(nvme_busy_until, enq_t)
            finish_t = start_t + read_ms
            nvme_busy_until = finish_t
            in_flight_ready[k_id] = finish_t
            if in_win:
                stats["prefetch_reads"] += 1
            if cfg.use_staging_buffer and cfg.staging_slots > 0:
                staging[k_id] = [finish_t, in_win, False, tgt_step]
            else:
                # Direct-to-cache (no staging buffer) — writes directly into main cache
                cache_insert(tl, te, k_id, t_cur, 10**12, set())
                staging[k_id] = [finish_t, in_win, False, tgt_step]

    def enqueue_prefetches(items: list, now: float, t_cur: int, cur_step: int, in_win: bool) -> None:
        """items: list of (target_l, target_e) [same token t_cur] or (target_t, target_l, target_e)."""
        max_queue = 256
        for item in items:
            if len(bg_queue) >= max_queue:
                break
            if len(item) == 3:
                tt, tl, te = item
            else:
                tt, (tl, te) = t_cur, item
            tgt_step = tt * L + tl
            if tgt_step < cur_step:
                continue
            k_id = _key(tl, te)
            if cache_contains(tl, k_id) or k_id in staging or k_id in bg_queued_keys or k_id in in_flight_ready:
                continue
            bg_queue.append((k_id, tl, te, in_win, now, tgt_step))
            bg_queued_keys.add(k_id)
        advance_nvme_up_to(now, t_cur, cur_step)

    stats = {
        "tokens_measured": 0,
        "active_lookups": 0,
        "cache_hits": 0,
        "prefetch_ontime_hits": 0,
        "prefetch_late_hits": 0,
        "demand_misses": 0,
        "prefetch_reads": 0,
        "wasted_prefetch_reads": 0,
        "token_stall_ms": [],
        "layer_misses": np.zeros(L, dtype=np.int64),
        "layer_burst_misses": [],
    }

    now = 0.0
    for t in range(T):
        in_win = t >= cfg.warmup_tokens
        if in_win:
            stats["tokens_measured"] += 1
        tok_stall = 0.0

        # Periodic LFU decay (Slipstream style)
        if policy in ("lfu_decay", "static_lfu", "pred_evict_lfu") and t > 0 and (t % cfg.lfu_decay_period == 0):
            lfu_scores *= 0.5

        # Issue pre-layer-0 prefetches (e.g., from embed(t) / h_last(t-1) / MTP)
        if prefetch_schedule and (t, -1) in prefetch_schedule:
            enqueue_prefetches(prefetch_schedule[(t, -1)], now, t, t * L, in_win)

        for l in range(L):
            cur_step = t * L + l
            # Advance background NVMe reads up to current compute timestamp
            advance_nvme_up_to(now, t, cur_step)

            active_e = [int(trace[t, l, k]) for k in range(K)]
            active_keys = {_key(l, e) for e in active_e}
            layer_miss_cnt = 0

            # First check hits, then handle late prefetches and demand misses
            need_demand: list[tuple[int, int, int]] = []
            max_wait_until = now

            for k_idx, e in enumerate(active_e):
                k_id = _key(l, e)
                nu = int(belady_next[t, l, k_idx]) if belady_next is not None else 0
                if in_win:
                    stats["active_lookups"] += 1

                if cfg.use_staging_buffer and cache_contains(l, k_id):
                    if in_win:
                        stats["cache_hits"] += 1
                    cache_touch(l, e, k_id, t * L + l, nu)
                elif (not cfg.use_staging_buffer) and cache_contains(l, k_id) and (k_id not in staging):
                    if in_win:
                        stats["cache_hits"] += 1
                    cache_touch(l, e, k_id, t * L + l, nu)
                elif k_id in staging:
                    ready_t = staging[k_id][0]
                    staging[k_id][2] = True  # mark used
                    del staging[k_id]
                    in_flight_ready.pop(k_id, None)
                    if ready_t <= now:
                        if in_win:
                            stats["prefetch_ontime_hits"] += 1
                    else:
                        if in_win:
                            stats["prefetch_late_hits"] += 1
                        if ready_t > max_wait_until:
                            max_wait_until = ready_t
                    lfu_scores[l, e] += 1.0
                    cache_insert(l, e, k_id, t, nu, active_keys)
                else:
                    # Demand miss! Remove from bg_queue if sitting there unstarted
                    if k_id in bg_queued_keys:
                        bg_queued_keys.discard(k_id)
                        bg_queue = deque(x for x in bg_queue if x[0] != k_id)
                    need_demand.append((e, k_id, nu))
                    layer_miss_cnt += 1

            # Issue demand misses with priority over queued bg prefetches
            for e, k_id, nu in need_demand:
                if in_win:
                    stats["demand_misses"] += 1
                    stats["layer_misses"][l] += 1
                start_t = max(now, nvme_busy_until)
                finish_t = start_t + read_ms
                nvme_busy_until = finish_t
                if finish_t > max_wait_until:
                    max_wait_until = finish_t
                lfu_scores[l, e] += 1.0
                cache_insert(l, e, k_id, t, nu, active_keys)

            if in_win:
                stats["layer_burst_misses"].append(layer_miss_cnt)

            # Apply stall if any expert wasn't ready by `now`
            if max_wait_until > now:
                stall = max_wait_until - now
                tok_stall += stall
                now = max_wait_until

            # Compute layer l
            now += cfg.layer_compute_ms

            # Issue post-layer-l prefetches (e.g., layer 0 -> layers 1..15, or layer l -> layer l+1)
            if prefetch_schedule and (t, l) in prefetch_schedule:
                enqueue_prefetches(prefetch_schedule[(t, l)], now, t, cur_step + 1, in_win)

        if in_win:
            stats["token_stall_ms"].append(tok_stall)

    # Flush remaining unused staging items counted in window
    for _, meta in staging.items():
        if meta[1] and not meta[2]:
            stats["wasted_prefetch_reads"] += 1

    toks = max(1, stats["tokens_measured"])
    active = max(1, stats["active_lookups"])
    total_ssd_reads = stats["demand_misses"] + stats["prefetch_reads"]
    stalls = np.array(stats["token_stall_ms"], dtype=np.float64)
    compute_per_tok = L * cfg.layer_compute_ms
    mean_stall = float(stalls.mean()) if len(stalls) else 0.0
    sim_tok_s = 1000.0 / (compute_per_tok + mean_stall)

    # Misses that were NOT already in main RAM cache
    non_cache_lookups = stats["demand_misses"] + stats["prefetch_ontime_hits"] + stats["prefetch_late_hits"]
    pf_useful = stats["prefetch_ontime_hits"] + stats["prefetch_late_hits"]
    pf_precision = pf_useful / max(1, stats["prefetch_reads"])
    pf_recall_on_misses = pf_useful / max(1, non_cache_lookups)

    return {
        "tokens_measured": toks,
        "main_cache_slots": total_main,
        "staging_slots": cfg.staging_slots if cfg.use_staging_buffer else 0,
        "deduct_predictor_slots": cfg.deduct_predictor_slots,
        "cache_hit_rate": stats["cache_hits"] / active,
        "demand_miss_rate": stats["demand_misses"] / active,
        "non_cache_miss_rate": non_cache_lookups / active,
        "unhidden_miss_rate": (stats["demand_misses"] + stats["prefetch_late_hits"]) / active,
        "ontime_prefetch_rate": stats["prefetch_ontime_hits"] / active,
        "late_prefetch_rate": stats["prefetch_late_hits"] / active,
        "pf_precision": pf_precision,
        "pf_recall_on_misses": pf_recall_on_misses,
        "ssd_reads_per_tok": total_ssd_reads / toks,
        "ssd_mib_per_tok": (total_ssd_reads * cfg.expert_mib) / toks,
        "wasted_pf_mib_per_tok": (stats["wasted_prefetch_reads"] * cfg.expert_mib) / toks,
        "mean_stall_ms": mean_stall,
        "p50_stall_ms": float(np.percentile(stalls, 50)) if len(stalls) else 0.0,
        "p95_stall_ms": float(np.percentile(stalls, 95)) if len(stalls) else 0.0,
        "p99_stall_ms": float(np.percentile(stalls, 99)) if len(stalls) else 0.0,
        "burst_p95_misses_per_layer": float(np.percentile(stats["layer_burst_misses"], 95)) if stats["layer_burst_misses"] else 0.0,
        "compute_ms_per_tok": compute_per_tok,
        "sim_tok_s": sim_tok_s,
    }


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    n_boot: int = 2000,
    seed: int = 20261204,
) -> dict:
    """Paired bootstrap CI for relative reduction (a - b) / a and absolute diff (a - b)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    ma = a[idx].mean(axis=1)
    mb = b[idx].mean(axis=1)
    diff = ma - mb
    rel = np.where(ma > 1e-12, (ma - mb) / ma, 0.0)
    obs_diff = float(a.mean() - b.mean())
    obs_rel = float((a.mean() - b.mean()) / a.mean()) if a.mean() > 1e-12 else 0.0
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": obs_diff,
        "diff_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "rel_reduction": obs_rel,
        "rel_ci95": [float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))],
    }
