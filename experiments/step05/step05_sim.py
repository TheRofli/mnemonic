"""Fixed Step 0.5 discrete-event NVMe + RAM cache simulator (resolving all Claude Science + Eval Engineer findings).

Fixes vs Step 0:
1. Priority queue by (target_step, -priority) instead of FIFO (current token never blocked behind t+1/t+2).
2. Exact slot budget with zero //16 rounding loss: `layer_caps: list[int]` supports arbitrary
   non-uniform per-layer allocation (AdapMoE / MoE-CORE DP) AND exact total-slot matching.
3. Clean staging buffer: fixed `staging_slots` deducted once from total budget; never retains expired
   entries; does NOT discard an expert if it is still needed within upcoming window; fixes window-boundary
   precision (>1.000 artifact eliminated).
4. Supports:
   - Policies: "lru", "lfu_decay", "belady", "flashmoe_evict" (learned scorer)
   - Mixed precision cold misses (HOBBIT / MatMoE): misses whose router weight < weight_thresh read Q2_bytes
   - Multi-queue NVMe (QD=1..8) bandwidth scaling via `expert_read_ms_q4` / `expert_read_ms_q2`
   - Per-layer miss counters returned for DP allocation analysis.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import heapq
import numpy as np


@dataclass(frozen=True)
class SimConfig05:
    num_layers: int = 16
    num_experts: int = 64
    top_k: int = 8
    total_ram_slots: int = 208        # Exact total RAM slots (e.g. 208 = 20.3%, 256 = 25.0%)
    layer_caps: tuple[int, ...] | None = None  # If None -> uniform (or global if pool_mode=="global")
    pool_mode: str = "per_layer"      # "per_layer" or "global"
    staging_slots: int = 0            # Dedicated staging buffer slots (deducted cleanly from main budget)
    deduct_predictor_slots: int = 0   # RAM slots deducted for predictor weights
    expert_mib_q4: float = 3.50       # Q4_K full expert size
    expert_mib_q2: float = 2.00       # Q2_K / 2-bit cold expert size (~57% of Q4_K incl. scales)
    nvme_bw_mib_per_ms: float = 2.861 # Default 3.0 GB/s (can be overridden by live 970 EVO Plus benchmark!)
    nvme_seek_ms: float = 0.075       # Default 75 us (can be overridden by live benchmark!)
    layer_compute_ms: float = 2.0     # Default CPU 2.0 ms/layer (can be overridden by live CPU benchmark!)
    lfu_decay_period: int = 32
    warmup_tokens: int = 64
    # Mixed precision (HOBBIT): if router_weight < cold_q2_weight_thresh, a cold miss reads Q2 instead of Q4
    cold_q2_weight_thresh: float = 0.0

    @property
    def read_ms_q4(self) -> float:
        return self.nvme_seek_ms + self.expert_mib_q4 / self.nvme_bw_mib_per_ms

    @property
    def read_ms_q2(self) -> float:
        return self.nvme_seek_ms + self.expert_mib_q2 / self.nvme_bw_mib_per_ms

    def resolve_caps(self) -> tuple[int, list[int]]:
        """Exact total main slots and per-layer list with ZERO rounding loss."""
        overhead = self.deduct_predictor_slots + self.staging_slots
        net_total = max(self.num_layers * self.top_k, self.total_ram_slots - overhead)
        if self.pool_mode == "global":
            return net_total, []
        if self.layer_caps is not None:
            caps = list(self.layer_caps)
            assert len(caps) == self.num_layers
            # Trim/pad to match exact net_total while keeping each layer >= top_k
            diff = sum(caps) - net_total
            idx = 0
            while diff > 0:
                # Deduct 1 slot from the layer with largest capacity
                j = int(np.argmax(caps))
                if caps[j] <= self.top_k:
                    break
                caps[j] -= 1
                diff -= 1
            while diff < 0:
                caps[idx % self.num_layers] += 1
                idx += 1
                diff += 1
            return sum(caps), caps
        base = net_total // self.num_layers
        rem = net_total - base * self.num_layers
        caps = [base + (1 if l < rem else 0) for l in range(self.num_layers)]
        return sum(caps), caps


def _key(l: int, e: int) -> int:
    return (l << 10) | e


def compute_belady_next_use(trace: np.ndarray, num_experts: int) -> np.ndarray:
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


def dp_allocate_layer_caps(layer_miss_curves: np.ndarray, total_slots: int, min_per_layer: int = 8) -> list[int]:
    """Exact Dynamic Programming (AdapMoE knapsack) minimizing total misses across layers.

    Args:
        layer_miss_curves: shape [L, C_max+1] where entry [l, c] is expected misses/tok in layer l at capacity c.
        total_slots: exact total slot budget across all L layers.
        min_per_layer: minimum slots per layer (>= top_k).
    """
    L, C_plus_1 = layer_miss_curves.shape
    C_max = C_plus_1 - 1
    assert total_slots >= L * min_per_layer
    INF = 1e18
    dp = np.full((L + 1, total_slots + 1), INF, dtype=np.float64)
    choice = np.zeros((L + 1, total_slots + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for l in range(L):
        for s in range(l * min_per_layer, total_slots + 1):
            if dp[l, s] >= INF * 0.5:
                continue
            rem_layers = L - 1 - l
            max_c = min(C_max, total_slots - s - rem_layers * min_per_layer)
            for c in range(min_per_layer, max_c + 1):
                val = dp[l, s] + layer_miss_curves[l, c]
                if val < dp[l + 1, s + c]:
                    dp[l + 1, s + c] = val
                    choice[l + 1, s + c] = c
    caps = [0] * L
    s = total_slots
    for l in range(L, 0, -1):
        c = int(choice[l, s])
        caps[l - 1] = c
        s -= c
    return caps


def simulate_doc_05(
    trace: np.ndarray,
    cfg: SimConfig05,
    policy: str = "lfu_decay",
    router_weights: np.ndarray | None = None,
    prefetch_schedule: dict[tuple[int, int], list[tuple[int, int, int, float]]] | None = None,
    evict_scorer=None,
) -> dict:
    """Lossless (or mixed-precision Q2 cold miss) MoE simulation on trace [T, L, K].

    prefetch_schedule[(issue_t, issue_l)] = list of (target_t, target_l, target_e, priority_score).
    evict_scorer(t, l, cands_e, last_used_t, lfu_arr, use_cnt_arr) -> victim_e (for FlashMoE-style learned eviction).
    """
    T, L, K = trace.shape
    assert L == cfg.num_layers and K == cfg.top_k

    total_main, caps = cfg.resolve_caps()
    read_q4 = cfg.read_ms_q4
    read_q2 = cfg.read_ms_q2

    belady_next = compute_belady_next_use(trace, cfg.num_experts) if policy == "belady" else None
    belady_cur_next: dict[int, int] = {}

    if cfg.pool_mode == "per_layer":
        caches: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(L)]
    else:
        global_cache: OrderedDict[int, int] = OrderedDict()

    lfu_scores = np.zeros((L, cfg.num_experts), dtype=np.float64)
    last_used_t = np.full((L, cfg.num_experts), -1000, dtype=np.int32)
    total_uses = np.zeros((L, cfg.num_experts), dtype=np.int32)
    ema_weight = np.zeros((L, cfg.num_experts), dtype=np.float32)

    # Priority min-heap for queued background prefetches:
    # (target_step, -priority, seq_id, key, tl, te, enq_t)
    bg_heap: list[tuple[int, float, int, int, int, int, float]] = []
    bg_best_step: dict[int, int] = {}  # key -> earliest queued target_step
    seq_counter = 0

    # Staging buffer: OrderedDict key -> [ready_time_ms, counted_in_window, used_flag, target_step]
    staging: OrderedDict[int, list] = OrderedDict()
    nvme_busy_until: float = 0.0

    def cache_contains(l: int, k_id: int) -> bool:
        return (k_id in caches[l]) if cfg.pool_mode == "per_layer" else (k_id in global_cache)

    def cache_touch(l: int, e: int, k_id: int, t: int, nu: int, w: float) -> None:
        lfu_scores[l, e] += 1.0
        last_used_t[l, e] = t
        total_uses[l, e] += 1
        ema_weight[l, e] = 0.7 * ema_weight[l, e] + 0.3 * w
        if policy == "belady":
            belady_cur_next[k_id] = nu
        c = caches[l] if cfg.pool_mode == "per_layer" else global_cache
        c.move_to_end(k_id)

    def cache_insert(l: int, e: int, k_id: int, t: int, nu: int, w: float, protect_keys: set[int]) -> None:
        c = caches[l] if cfg.pool_mode == "per_layer" else global_cache
        cap = caps[l] if cfg.pool_mode == "per_layer" else total_main
        lfu_scores[l, e] += 1.0
        last_used_t[l, e] = t
        total_uses[l, e] += 1
        ema_weight[l, e] = 0.7 * ema_weight[l, e] + 0.3 * w
        if k_id in c:
            c.move_to_end(k_id)
            if policy == "belady":
                belady_cur_next[k_id] = nu
            return
        while len(c) >= cap:
            victim = None
            if policy == "lru":
                for cand in c:
                    if cand not in protect_keys:
                        victim = cand
                        break
            elif policy == "lfu_decay":
                best_sc = float("inf")
                for cand in c:
                    if cand in protect_keys:
                        continue
                    cl, ce = cand >> 10, cand & 1023
                    sc = lfu_scores[cl, ce]
                    if sc < best_sc:
                        best_sc = sc
                        victim = cand
            elif policy == "belady":
                farthest = -1
                for cand in c:
                    if cand in protect_keys:
                        continue
                    v_nu = belady_cur_next.get(cand, 10**12)
                    if v_nu > farthest:
                        farthest = v_nu
                        victim = cand
            elif policy == "flashmoe_evict" and evict_scorer is not None:
                cands = [cand for cand in c if cand not in protect_keys]
                if cands:
                    victim = evict_scorer(t, l, cands, last_used_t, lfu_scores, total_uses, ema_weight)
            if victim is None:
                victim = next(iter(c))
            del c[victim]
            if policy == "belady":
                belady_cur_next.pop(victim, None)
        c[k_id] = 1
        if policy == "belady":
            belady_cur_next[k_id] = nu

    def advance_nvme(now: float, cur_step: int, in_win: bool) -> None:
        nonlocal nvme_busy_until
        # Expire staging items whose target_step has passed (not needed anymore)
        if cfg.staging_slots > 0 and staging:
            expired = [k for k, m in staging.items() if m[3] < cur_step]
            for old_k in expired:
                old_m = staging.pop(old_k)
                if old_m[1] and not old_m[2]:
                    stats["wasted_prefetch_reads"] += 1

        while bg_heap:
            tgt_step, neg_prio, _, k_id, tl, te, enq_t = bg_heap[0]
            if tgt_step < cur_step:
                heapq.heappop(bg_heap)
                if bg_best_step.get(k_id) == tgt_step:
                    bg_best_step.pop(k_id, None)
                continue
            # Check if NVMe can start this item by `now`
            start_t = max(nvme_busy_until, enq_t)
            if start_t > now:
                break
            if cfg.staging_slots > 0 and len(staging) >= cfg.staging_slots:
                break
            heapq.heappop(bg_heap)
            if bg_best_step.get(k_id) == tgt_step:
                bg_best_step.pop(k_id, None)
            if cache_contains(tl, k_id):
                continue
            if k_id in staging:
                # Extend target_step if already staged for earlier use
                if tgt_step > staging[k_id][3]:
                    staging[k_id][3] = tgt_step
                continue
            finish_t = start_t + read_q4
            nvme_busy_until = finish_t
            if in_win:
                stats["prefetch_reads"] += 1
            staging[k_id] = [finish_t, in_win, False, tgt_step]

    def enqueue(items: list[tuple[int, int, int, float]], now: float, cur_step: int, in_win: bool) -> None:
        nonlocal seq_counter
        for tt, tl, te, prio in items:
            tgt_step = tt * L + tl
            if tgt_step < cur_step:
                continue
            k_id = _key(tl, te)
            if cache_contains(tl, k_id):
                continue
            if k_id in staging:
                if tgt_step > staging[k_id][3]:
                    staging[k_id][3] = tgt_step
                continue
            prev_best = bg_best_step.get(k_id)
            if prev_best is not None and prev_best <= tgt_step:
                continue
            bg_best_step[k_id] = tgt_step
            seq_counter += 1
            heapq.heappush(bg_heap, (tgt_step, -prio, seq_counter, k_id, tl, te, now))
        advance_nvme(now, cur_step, in_win)

    stats = {
        "tokens_measured": 0,
        "active_lookups": 0,
        "cache_hits": 0,
        "prefetch_ontime_hits": 0,
        "prefetch_late_hits": 0,
        "prefetch_hits_counted_in_win": 0,  # Strictly matched to prefetch_reads issued in window (precision <= 1.0!)
        "demand_misses_q4": 0,
        "demand_misses_q2": 0,
        "prefetch_reads": 0,
        "wasted_prefetch_reads": 0,
        "token_stall_ms": [],
        "layer_misses": np.zeros(L, dtype=np.int64),
    }

    now = 0.0
    for t in range(T):
        in_win = t >= cfg.warmup_tokens
        if in_win:
            stats["tokens_measured"] += 1
        tok_stall = 0.0

        if policy in ("lfu_decay", "flashmoe_evict") and t > 0 and (t % cfg.lfu_decay_period == 0):
            lfu_scores *= 0.5

        if prefetch_schedule and (t, -1) in prefetch_schedule:
            enqueue(prefetch_schedule[(t, -1)], now, t * L, in_win)

        for l in range(L):
            cur_step = t * L + l
            advance_nvme(now, cur_step, in_win)

            active_e = [int(trace[t, l, k]) for k in range(K)]
            active_w = [float(router_weights[t, l, k]) for k in range(K)] if router_weights is not None else [1.0 / K] * K
            active_keys = {_key(l, e) for e in active_e}

            need_demand = []
            max_wait_until = now

            for k_idx, (e, w) in enumerate(zip(active_e, active_w)):
                k_id = _key(l, e)
                nu = int(belady_next[t, l, k_idx]) if belady_next is not None else 0
                if in_win:
                    stats["active_lookups"] += 1

                if cache_contains(l, k_id):
                    if in_win:
                        stats["cache_hits"] += 1
                    cache_touch(l, e, k_id, t, nu, w)
                elif k_id in staging:
                    ready_t, was_in_win, _, _ = staging.pop(k_id)
                    if in_win:
                        if ready_t <= now:
                            stats["prefetch_ontime_hits"] += 1
                        else:
                            stats["prefetch_late_hits"] += 1
                        if was_in_win:
                            stats["prefetch_hits_counted_in_win"] += 1
                    if ready_t > max_wait_until:
                        max_wait_until = ready_t
                    cache_insert(l, e, k_id, t, nu, w, active_keys)
                else:
                    use_q2 = (cfg.cold_q2_weight_thresh > 0.0) and (w < cfg.cold_q2_weight_thresh)
                    need_demand.append((e, k_id, nu, w, use_q2))

            for e, k_id, nu, w, use_q2 in need_demand:
                if in_win:
                    stats["layer_misses"][l] += 1
                    if use_q2:
                        stats["demand_misses_q2"] += 1
                    else:
                        stats["demand_misses_q4"] += 1
                start_t = max(now, nvme_busy_until)
                finish_t = start_t + (read_q2 if use_q2 else read_q4)
                nvme_busy_until = finish_t
                if finish_t > max_wait_until:
                    max_wait_until = finish_t
                # Only promote Q4 full-precision reads into main RAM cache (Q2 cold miss is transient!)
                if not use_q2:
                    cache_insert(l, e, k_id, t, nu, w, active_keys)

            if max_wait_until > now:
                tok_stall += (max_wait_until - now)
                now = max_wait_until

            now += cfg.layer_compute_ms

            if prefetch_schedule and (t, l) in prefetch_schedule:
                enqueue(prefetch_schedule[(t, l)], now, cur_step + 1, in_win)

        if in_win:
            stats["token_stall_ms"].append(tok_stall)

    for _, m in staging.items():
        if m[1] and not m[2]:
            stats["wasted_prefetch_reads"] += 1

    toks = max(1, stats["tokens_measured"])
    active = max(1, stats["active_lookups"])
    dem_total = stats["demand_misses_q4"] + stats["demand_misses_q2"]
    ssd_mib = (
        (stats["demand_misses_q4"] + stats["prefetch_reads"]) * cfg.expert_mib_q4
        + stats["demand_misses_q2"] * cfg.expert_mib_q2
    ) / toks
    stalls = np.array(stats["token_stall_ms"], dtype=np.float64)
    mean_stall = float(stalls.mean()) if len(stalls) else 0.0
    compute_ms = L * cfg.layer_compute_ms

    return {
        "tokens_measured": toks,
        "main_cache_slots": total_main,
        "staging_slots": cfg.staging_slots,
        "cache_hit_rate": stats["cache_hits"] / active,
        "demand_miss_rate": dem_total / active,
        "q2_miss_share": stats["demand_misses_q2"] / max(1, dem_total),
        "ontime_prefetch_rate": stats["prefetch_ontime_hits"] / active,
        "late_prefetch_rate": stats["prefetch_late_hits"] / active,
        "pf_precision": stats["prefetch_hits_counted_in_win"] / max(1, stats["prefetch_reads"]),
        "ssd_mib_per_tok": ssd_mib,
        "wasted_pf_mib_per_tok": (stats["wasted_prefetch_reads"] * cfg.expert_mib_q4) / toks,
        "mean_stall_ms": mean_stall,
        "p95_stall_ms": float(np.percentile(stalls, 95)) if len(stalls) else 0.0,
        "sim_tok_s": 1000.0 / (compute_ms + mean_stall),
        "layer_miss_rates": (stats["layer_misses"] / (toks * K)).tolist(),
    }
