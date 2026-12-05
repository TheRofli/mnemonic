"""Realistic Step 0.5 v2 discrete-event NVMe + RAM cache simulator.

Upgrades over step05_sim.py (keeping step05_sim.py untouched for historical reproducibility):
1. Realistic NVMe processor-sharing queue (max_qd = 1, 2, 4; optional max_bg_qd cap):
   - Matches real Samsung 970 EVO Plus Direct I/O measurements (local_hw_bench.json):
     QD1 pays real single-read latency (1.399 ms @ 3.50 MiB, 0.783 ms @ 1.75 MiB),
     QD2 shares ~3.30-3.35 GB/s with real single_op_p50 (~2.17 ms / ~1.09 ms).
   - Non-preemptible in-flight background prefetches (realistic Win32 ReadFile behavior);
     strict demand priority for queued (not-yet-started) operations.
2. Intra-layer expert pipelining (exec_mode="pipelined"):
   - Layer compute splits into Attention+Router (attn_frac * layer_compute_ms) followed by
     K=8 commutative routed experts ((1 - attn_frac) / K * layer_compute_ms each).
   - After Router reveals exact top-K (100% precision, RA=1.00x), misses are dispatched to NVMe
     immediately while CPU computes already-cached hit experts and pipelines each miss on arrival.
3. Shared global execution scratchpad + LFU Admission Control (cache bypass):
   - Deducts `scratchpad_slots` (e.g. 8 global slots) cleanly from `total_ram_slots`!
   - Cold one-shot misses execute in the shared scratchpad and ONLY evict a main-cache resident
     if admission criterion passes (e.g. TinyLFU score-compare or 2-hit probation).
4. Fixed mixed-precision Q3/Q2 cold miss handling:
   - Cold low-weight misses still update LFU counters in scratchpad; if an expert becomes hot
     enough to be admitted into RAM cache, it is fetched at full Q4 precision (physically honest:
     never magically promotes a Q2/Q3 read into a Q4 RAM slot without reading Q4 bytes).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import heapq
import numpy as np


@dataclass(frozen=True)
class NVMeProfile:
    """Calibrated directly from local_hw_bench.json (Samsung 970 EVO Plus 1TB D:, direct I/O)."""
    # QD1 linear fit: 3.50 MiB -> 1.3991 ms, 1.75 MiB -> 0.7832 ms
    qd1_seek_ms: float = 0.1673
    qd1_bw_mib_ms: float = 2.8414
    # QD2 linear fit: 3.50 MiB -> 1.0972 ms eff (2.194 ms pair), 1.75 MiB -> 0.5570 ms eff
    qd2_seek_ms: float = 0.0168
    qd2_bw_mib_ms: float = 3.2395
    # QD4 linear fit: 3.50 MiB -> 1.0992 ms eff, 1.75 MiB -> 0.5515 ms eff
    qd4_seek_ms: float = 0.0038
    qd4_bw_mib_ms: float = 3.1952

    def read_ms_qd1(self, size_mib: float) -> float:
        return self.qd1_seek_ms + size_mib / self.qd1_bw_mib_ms

    def read_ms_eff(self, size_mib: float, active_qd: int) -> float:
        if active_qd <= 1:
            return self.qd1_seek_ms + size_mib / self.qd1_bw_mib_ms
        if active_qd == 2:
            return self.qd2_seek_ms + size_mib / self.qd2_bw_mib_ms
        return self.qd4_seek_ms + size_mib / self.qd4_bw_mib_ms


@dataclass(frozen=True)
class SimConfigV2:
    num_layers: int = 16
    num_experts: int = 64
    top_k: int = 8
    total_ram_slots: int = 208          # Exact total RAM budget (main + scratchpad + staging)
    layer_caps: tuple[int, ...] | None = None
    staging_slots: int = 0              # Dedicated prefetch staging slots (deducted from total_ram_slots)
    scratchpad_slots: int = 0           # Global transient execution scratchpad (0 = legacy forced-insert; 8 = bypass)
    expert_mib_q4: float = 3.50         # Q4_K full expert size
    expert_mib_cold: float = 2.625      # Cold miss quantized size (Q3=2.625 MiB, Q2=1.75 MiB)
    cold_quant_weight_thresh: float = 0.0  # If > 0 and w < thresh and not admitted -> read expert_mib_cold
    layer_compute_ms: float = 2.25      # Ryzen 7 5800XT OLMoE Q4 (~36.0 ms/tok)
    attn_frac: float = 0.25             # OLMoE exact param share: Attn 16.78M / (16.78M + 50.33M) = 25.0%
    shared_expert_frac: float = 0.0     # Always-resident shared expert share (e.g. ~0.07 on Qwen3.6-35B-A3B)
    exec_mode: str = "pipelined"        # "legacy_monolithic" | "monolithic" | "pipelined"
    max_qd: int = 2                     # Hardware queue depth (1, 2, 4)
    max_bg_qd: int | None = None        # Optional cap on simultaneous in-flight background prefetches (<= max_qd)
    admission: str = "always"           # "always" | "lfu_ge" | "lfu_gt" | "lfu_2hit"
    lfu_decay_period: int = 32
    warmup_tokens: int = 64
    nvme: NVMeProfile = NVMeProfile()

    def resolve_caps(self) -> tuple[int, list[int]]:
        """Exact main cache slot budget with zero rounding loss.

        Invariant: sum(caps) + scratchpad_slots + staging_slots == total_ram_slots
        (unless total_ram_slots < min_required).
        """
        overhead = self.staging_slots + self.scratchpad_slots
        min_per_layer = 0 if self.scratchpad_slots >= self.top_k else self.top_k
        net_total = max(self.num_layers * min_per_layer, self.total_ram_slots - overhead)

        if self.layer_caps is not None:
            caps = list(self.layer_caps)
            assert len(caps) == self.num_layers
            # Enforce min_per_layer
            for l in range(self.num_layers):
                if caps[l] < min_per_layer:
                    caps[l] = min_per_layer
            diff = sum(caps) - net_total
            while diff > 0:
                j = int(np.argmax(caps))
                if caps[j] <= min_per_layer:
                    break
                caps[j] -= 1
                diff -= 1
            idx = 0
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


def dp_allocate_layer_caps(layer_cost_curves: np.ndarray, total_slots: int, min_per_layer: int = 8) -> list[int]:
    """Exact Dynamic Programming (knapsack) minimizing sum_l layer_cost_curves[l, c_l]."""
    L, C_plus_1 = layer_cost_curves.shape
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
                val = dp[l, s] + layer_cost_curves[l, c]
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


class _NVMeOp:
    __slots__ = ("k_id", "l", "e", "size_mib", "is_demand", "is_cold_quant", "in_win", "tgt_step", "progress", "was_bg_started")

    def __init__(self, k_id: int, l: int, e: int, size_mib: float, is_demand: bool, is_cold_quant: bool, in_win: bool, tgt_step: int):
        self.k_id = k_id
        self.l = l
        self.e = e
        self.size_mib = size_mib
        self.is_demand = is_demand
        self.is_cold_quant = is_cold_quant
        self.in_win = in_win
        self.tgt_step = tgt_step
        self.progress = 0.0
        self.was_bg_started = not is_demand


def simulate_doc_v2(
    trace: np.ndarray,
    cfg: SimConfigV2,
    policy: str = "lfu_decay",
    router_weights: np.ndarray | None = None,
    prefetch_schedule: dict[tuple[int, int], list[tuple[int, int, int, float]]] | None = None,
) -> dict:
    """Realistic MoE CPU+NVMe discrete-event simulation on trace [T, L, K]."""
    T, L, K = trace.shape
    assert L == cfg.num_layers and K == cfg.top_k
    assert cfg.exec_mode in ("legacy_monolithic", "monolithic", "pipelined")
    assert cfg.admission in ("always", "lfu_ge", "lfu_gt", "lfu_2hit", "lfu_soft")
    if cfg.admission != "always":
        assert cfg.scratchpad_slots >= K, "Admission control (bypass) requires scratchpad_slots >= top_k!"

    total_main, caps = cfg.resolve_caps()
    max_bg_qd = cfg.max_qd if cfg.max_bg_qd is None else min(cfg.max_qd, cfg.max_bg_qd)

    attn_ms = 0.0 if cfg.exec_mode == "legacy_monolithic" else (cfg.layer_compute_ms * cfg.attn_frac)
    shared_ms = 0.0 if cfg.exec_mode == "legacy_monolithic" else (cfg.layer_compute_ms * cfg.shared_expert_frac)
    ffn_ms = cfg.layer_compute_ms - attn_ms - shared_ms
    expert_ms = ffn_ms / K

    belady_next = compute_belady_next_use(trace, cfg.num_experts) if policy == "belady" else None
    belady_cur_next: dict[int, int] = {}

    caches: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(L)]
    lfu_scores = np.zeros((L, cfg.num_experts), dtype=np.float64)

    # NVMe device state (continuous processor-sharing queue)
    sim_t = 0.0
    active_ops: list[_NVMeOp] = []
    active_by_key: dict[int, _NVMeOp] = {}
    demand_q: deque[_NVMeOp] = deque()
    demand_queued_keys: set[int] = set()
    # bg_heap: (tgt_step, -prio, seq, k_id, tl, te, in_win)
    bg_heap: list[tuple[int, float, int, int, int, int, bool]] = []
    bg_best_step: dict[int, int] = {}
    seq_counter = 0

    # Completed prefetches waiting in staging buffer: k_id -> [ready_t, was_in_win, used_flag, tgt_step]
    staging_ready: OrderedDict[int, list] = OrderedDict()
    # Completed demand reads waiting for CPU to consume in current layer: k_id -> ready_t
    demand_ready: dict[int, float] = {}

    stats = {
        "tokens_measured": 0,
        "active_lookups": 0,
        "cache_hits": 0,
        "prefetch_ontime_hits": 0,
        "prefetch_late_hits": 0,
        "prefetch_hits_counted_in_win": 0,
        "demand_misses_q4": 0,
        "demand_misses_cold": 0,
        "prefetch_reads": 0,
        "wasted_prefetch_reads": 0,
        "bypassed_misses": 0,
        "admitted_misses": 0,
        "token_stall_ms": [],
        "layer_misses": np.zeros(L, dtype=np.int64),
        "layer_stall_ms": np.zeros(L, dtype=np.float64),
    }

    def find_victim(l: int, protect_keys: set[int]) -> tuple[int | None, float]:
        c = caches[l]
        if policy == "lru":
            for cand in c:
                if cand not in protect_keys:
                    return cand, 0.0
            return None, 0.0
        elif policy == "lfu_decay":
            best_sc = float("inf")
            victim = None
            for cand in c:
                if cand in protect_keys:
                    continue
                ce = cand & 1023
                sc = lfu_scores[l, ce]
                if sc < best_sc:
                    best_sc = sc
                    victim = cand
            return victim, best_sc
        elif policy == "belady":
            farthest = -1
            victim = None
            for cand in c:
                if cand in protect_keys:
                    continue
                v_nu = belady_cur_next.get(cand, 10**12)
                if v_nu > farthest:
                    farthest = v_nu
                    victim = cand
            return victim, float(farthest)
        return None, 0.0

    def would_admit(l: int, e: int, new_score: float, nu: int, protect_keys: set[int]) -> bool:
        cap = caps[l]
        if cap <= 0:
            return False
        if len(caches[l]) < cap:
            return True
        if cfg.admission == "always":
            return True
        if policy == "belady":
            victim, farthest = find_victim(l, protect_keys)
            return (victim is not None) and (nu < farthest)
        victim, v_sc = find_victim(l, protect_keys)
        if victim is None:
            return False
        if cfg.admission == "lfu_ge":
            return new_score >= v_sc
        if cfg.admission == "lfu_gt":
            return new_score > v_sc
        if cfg.admission == "lfu_2hit":
            return (new_score >= 2.0) and (new_score >= v_sc)
        if cfg.admission == "lfu_soft":
            return new_score >= 0.5 * v_sc
        return True

    def cache_touch(l: int, e: int, k_id: int, nu: int) -> None:
        lfu_scores[l, e] += 1.0
        if policy == "belady":
            belady_cur_next[k_id] = nu
        caches[l].move_to_end(k_id)

    def cache_maybe_insert(l: int, e: int, k_id: int, nu: int, protect_keys: set[int], allow_insert: bool, in_win: bool) -> bool:
        """Update frequency and insert into main cache if permitted by admission control."""
        lfu_scores[l, e] += 1.0
        new_sc = lfu_scores[l, e]
        c = caches[l]
        cap = caps[l]
        if k_id in c:
            c.move_to_end(k_id)
            if policy == "belady":
                belady_cur_next[k_id] = nu
            return True
        if not allow_insert or cap <= 0:
            if in_win:
                stats["bypassed_misses"] += 1
            return False
        if len(c) < cap:
            c[k_id] = 1
            if policy == "belady":
                belady_cur_next[k_id] = nu
            if in_win:
                stats["admitted_misses"] += 1
            return True

        # Cache is full: check admission policy
        admit = True
        victim = None
        if cfg.admission != "always":
            if policy == "belady":
                victim, farthest = find_victim(l, protect_keys)
                admit = (victim is not None) and (nu < farthest)
            else:
                victim, v_sc = find_victim(l, protect_keys)
                if victim is None:
                    admit = False
                elif cfg.admission == "lfu_ge":
                    admit = new_sc >= v_sc
                elif cfg.admission == "lfu_gt":
                    admit = new_sc > v_sc
                elif cfg.admission == "lfu_2hit":
                    admit = (new_sc >= 2.0) and (new_sc >= v_sc)
                elif cfg.admission == "lfu_soft":
                    admit = new_sc >= 0.5 * v_sc
        if not admit:
            if in_win:
                stats["bypassed_misses"] += 1
            return False

        while len(c) >= cap:
            if victim is None or victim not in c:
                victim, _ = find_victim(l, protect_keys)
            if victim is None:
                victim = next(iter(c))
            del c[victim]
            if policy == "belady":
                belady_cur_next.pop(victim, None)
            victim = None
        c[k_id] = 1
        if policy == "belady":
            belady_cur_next[k_id] = nu
        if in_win:
            stats["admitted_misses"] += 1
        return True

    def count_inflight_bg() -> int:
        return sum(1 for op in active_ops if not op.is_demand)

    def staging_occupancy() -> int:
        return len(staging_ready) + count_inflight_bg()

    def expire_staging(cur_step: int) -> None:
        if staging_ready:
            expired = [k for k, m in staging_ready.items() if m[3] < cur_step]
            for old_k in expired:
                old_m = staging_ready.pop(old_k)
                if old_m[1] and not old_m[2]:
                    stats["wasted_prefetch_reads"] += 1

    def dispatch_nvme(cur_step: int, cur_in_win: bool) -> None:
        """Fill free NVMe QD slots: strict demand priority first, then bg prefetches up to max_bg_qd."""
        while len(active_ops) < cfg.max_qd and demand_q:
            op = demand_q.popleft()
            demand_queued_keys.discard(op.k_id)
            active_ops.append(op)
            active_by_key[op.k_id] = op

        while len(active_ops) < cfg.max_qd and bg_heap:
            if count_inflight_bg() >= max_bg_qd:
                break
            if cfg.staging_slots <= 0 or staging_occupancy() >= cfg.staging_slots:
                break
            tgt_step, neg_prio, _, k_id, tl, te, _ = bg_heap[0]
            if tgt_step < cur_step:
                heapq.heappop(bg_heap)
                if bg_best_step.get(k_id) == tgt_step:
                    bg_best_step.pop(k_id, None)
                continue
            heapq.heappop(bg_heap)
            if bg_best_step.get(k_id) == tgt_step:
                bg_best_step.pop(k_id, None)
            if k_id in caches[tl] or k_id in active_by_key or k_id in demand_queued_keys:
                continue
            if k_id in staging_ready:
                if tgt_step > staging_ready[k_id][3]:
                    staging_ready[k_id][3] = tgt_step
                continue
            op = _NVMeOp(k_id, tl, te, cfg.expert_mib_q4, is_demand=False, is_cold_quant=False, in_win=cur_in_win, tgt_step=tgt_step)
            active_ops.append(op)
            active_by_key[k_id] = op
            if cur_in_win:
                stats["prefetch_reads"] += 1

    def _complete_op(op: _NVMeOp, done_t: float, min_bg_step: int) -> None:
        active_by_key.pop(op.k_id, None)
        if op.is_demand:
            demand_ready[op.k_id] = done_t
        else:
            if op.tgt_step < min_bg_step:
                # Completed AFTER its target layer already ran its router -> immediately discard & count wasted!
                if op.in_win:
                    stats["wasted_prefetch_reads"] += 1
            else:
                staging_ready[op.k_id] = [done_t, op.in_win, False, op.tgt_step]

    def nvme_advance_to(target_t: float, min_bg_step: int, cur_in_win: bool) -> None:
        nonlocal sim_t
        if target_t < sim_t:
            return
        while True:
            dispatch_nvme(min_bg_step, cur_in_win)
            if not active_ops:
                sim_t = target_t
                return
            k_act = len(active_ops)
            rates = [1.0 / (k_act * cfg.nvme.read_ms_eff(op.size_mib, k_act)) for op in active_ops]
            dt_next = min((1.0 - op.progress) / r for op, r in zip(active_ops, rates))
            if sim_t + dt_next <= target_t + 1e-12:
                sim_t += dt_next
                still_active = []
                for op, r in zip(active_ops, rates):
                    op.progress += dt_next * r
                    if op.progress >= 1.0 - 1e-9:
                        _complete_op(op, sim_t, min_bg_step)
                    else:
                        still_active.append(op)
                active_ops[:] = still_active
                # Continue loop to dispatch queued ops at exact `sim_t`
            else:
                dt = target_t - sim_t
                for op, r in zip(active_ops, rates):
                    op.progress += dt * r
                sim_t = target_t
                return

    def nvme_advance_until_any_ready(needed_keys: set[int], min_bg_step: int, cur_in_win: bool) -> float:
        """Advance NVMe until at least one key in `needed_keys` completes and lands in `demand_ready`."""
        nonlocal sim_t
        while not (needed_keys & demand_ready.keys()):
            dispatch_nvme(min_bg_step, cur_in_win)
            assert active_ops, f"Deadlock waiting for {needed_keys}"
            k_act = len(active_ops)
            rates = [1.0 / (k_act * cfg.nvme.read_ms_eff(op.size_mib, k_act)) for op in active_ops]
            dt_next = min((1.0 - op.progress) / r for op, r in zip(active_ops, rates))
            sim_t += dt_next
            still_active = []
            for op, r in zip(active_ops, rates):
                op.progress += dt_next * r
                if op.progress >= 1.0 - 1e-9:
                    _complete_op(op, sim_t, min_bg_step)
                else:
                    still_active.append(op)
            active_ops[:] = still_active
        return sim_t

    def enqueue_bg(items: list[tuple[int, int, int, float]], cur_step: int, in_win: bool) -> None:
        nonlocal seq_counter
        if cfg.staging_slots <= 0:
            return
        for tt, tl, te, prio in items:
            tgt_step = tt * L + tl
            if tgt_step < cur_step:
                continue
            k_id = _key(tl, te)
            if k_id in caches[tl]:
                continue
            if k_id in staging_ready:
                if tgt_step > staging_ready[k_id][3]:
                    staging_ready[k_id][3] = tgt_step
                continue
            if k_id in active_by_key:
                op = active_by_key[k_id]
                if not op.is_demand and tgt_step > op.tgt_step:
                    op.tgt_step = tgt_step
                continue
            prev_best = bg_best_step.get(k_id)
            if prev_best is not None and prev_best <= tgt_step:
                continue
            bg_best_step[k_id] = tgt_step
            seq_counter += 1
            heapq.heappush(bg_heap, (tgt_step, -prio, seq_counter, k_id, tl, te, in_win))
        dispatch_nvme(cur_step, in_win)

    now = 0.0
    for t in range(T):
        in_win = t >= cfg.warmup_tokens
        if in_win:
            stats["tokens_measured"] += 1
        tok_stall = 0.0

        if policy == "lfu_decay" and t > 0 and (t % cfg.lfu_decay_period == 0):
            lfu_scores *= 0.5

        if prefetch_schedule and (t, -1) in prefetch_schedule:
            nvme_advance_to(now, t * L, in_win)
            enqueue_bg(prefetch_schedule[(t, -1)], t * L, in_win)

        for l in range(L):
            cur_step = t * L + l
            layer_start_t = now
            nvme_advance_to(now, cur_step, in_win)
            expire_staging(cur_step)

            # 1. Attention + Router phase (runs BEFORE routed MoE experts are needed!)
            if attn_ms > 0.0:
                now += attn_ms
                nvme_advance_to(now, cur_step, in_win)

            active_e = [int(trace[t, l, k]) for k in range(K)]
            active_w = [float(router_weights[t, l, k]) for k in range(K)] if router_weights is not None else [1.0 / K] * K
            active_keys = {_key(l, e) for e in active_e}
            # Protect current layer's keys only when no shared scratchpad exists!
            protect_keys = set() if cfg.scratchpad_slots >= K else active_keys

            # 2. Router lookup: classify each of K active experts
            ready_now: list[tuple[int, int, int, str, bool]] = []  # (e, k_id, nu, kind, allow_insert)
            pending_wait: dict[int, tuple[int, int, str, bool]] = {}  # k_id -> (e, nu, kind, allow_insert)

            for k_idx, (e, w) in enumerate(zip(active_e, active_w)):
                k_id = _key(l, e)
                nu = int(belady_next[t, l, k_idx]) if belady_next is not None else 0
                if in_win:
                    stats["active_lookups"] += 1

                if k_id in caches[l]:
                    if in_win:
                        stats["cache_hits"] += 1
                    cache_touch(l, e, k_id, nu)
                    ready_now.append((e, k_id, nu, "hit", False))
                elif k_id in staging_ready:
                    ready_t, was_in_win, _, _ = staging_ready.pop(k_id)
                    if in_win:
                        stats["prefetch_ontime_hits"] += 1
                        if was_in_win:
                            stats["prefetch_hits_counted_in_win"] += 1
                    ready_now.append((e, k_id, nu, "pf_ontime", True))
                elif k_id in active_by_key:
                    # Already in-flight as a background prefetch -> upgrade to demand (late prefetch hit!)
                    op = active_by_key[k_id]
                    op.is_demand = True
                    if in_win:
                        stats["prefetch_late_hits"] += 1
                        if op.in_win:
                            stats["prefetch_hits_counted_in_win"] += 1
                    pending_wait[k_id] = (e, nu, "pf_late", True)
                else:
                    # Demand miss! Decide Q4 vs cold-quant honestly:
                    # If cold_quant is enabled AND weight < thresh:
                    # check if this expert WOULD be admitted into RAM cache; if yes, fetch Q4 so RAM stays Q4!
                    pred_score = lfu_scores[l, e] + 1.0
                    can_admit = would_admit(l, e, pred_score, nu, protect_keys)
                    use_cold = (cfg.cold_quant_weight_thresh > 0.0) and (w < cfg.cold_quant_weight_thresh)
                    if use_cold and cfg.scratchpad_slots >= K and can_admit:
                        # Hot enough to enter RAM -> fetch full Q4 so cache stays Q4!
                        use_cold = False
                    elif use_cold and cfg.scratchpad_slots < K:
                        # Legacy non-bypass Q3/Q2: transient if cold, cannot promote into Q4 cache
                        pass

                    size_mib = cfg.expert_mib_cold if use_cold else cfg.expert_mib_q4
                    allow_ins = (not use_cold)
                    if in_win:
                        stats["layer_misses"][l] += 1
                        if use_cold:
                            stats["demand_misses_cold"] += 1
                        else:
                            stats["demand_misses_q4"] += 1
                    op = _NVMeOp(k_id, l, e, size_mib, is_demand=True, is_cold_quant=use_cold, in_win=in_win, tgt_step=cur_step)
                    demand_q.append(op)
                    demand_queued_keys.add(k_id)
                    pending_wait[k_id] = (e, nu, "demand", allow_ins)

            # Router for layer l has now decided exact top-K -> expire unused layer-l staging slots immediately
            # and restrict future background prefetches to layers > l (min_bg_step = cur_step + 1)!
            ffn_bg_step = cur_step + 1
            expire_staging(ffn_bg_step)

            # Dispatch newly queued demand misses immediately at `now`
            dispatch_nvme(ffn_bg_step, in_win)

            # 3. Execute K experts: monolithic vs intra-layer pipelined!
            if cfg.exec_mode in ("legacy_monolithic", "monolithic"):
                # Wait for ALL pending experts before computing ANY FFN expert
                while pending_wait:
                    done_k = [k for k in pending_wait if k in demand_ready]
                    if done_k:
                        for k_id in done_k:
                            demand_ready.pop(k_id)
                            e, nu, kind, allow_ins = pending_wait.pop(k_id)
                            cache_maybe_insert(l, e, k_id, nu, protect_keys, allow_ins, in_win)
                    else:
                        t_done = nvme_advance_until_any_ready(set(pending_wait.keys()), ffn_bg_step, in_win)
                        if t_done > now:
                            now = t_done
                for e, k_id, nu, kind, allow_ins in ready_now:
                    if kind != "hit":
                        cache_maybe_insert(l, e, k_id, nu, protect_keys, allow_ins, in_win)
                # Compute shared + all K routed experts monolithically
                now += shared_ms + ffn_ms
                nvme_advance_to(now, ffn_bg_step, in_win)
            else:
                # PIPELINED: compute always-resident shared expert + all ready hits WHILE NVMe reads misses!
                if shared_ms > 0.0:
                    now += shared_ms
                    nvme_advance_to(now, ffn_bg_step, in_win)
                for e, k_id, nu, kind, allow_ins in ready_now:
                    if kind != "hit":
                        cache_maybe_insert(l, e, k_id, nu, protect_keys, allow_ins, in_win)
                    now += expert_ms
                    nvme_advance_to(now, ffn_bg_step, in_win)

                # Consume & compute missed experts one by one as they arrive!
                while pending_wait:
                    nvme_advance_to(now, ffn_bg_step, in_win)
                    done_k = [k for k in pending_wait if k in demand_ready]
                    if not done_k:
                        t_done = nvme_advance_until_any_ready(set(pending_wait.keys()), ffn_bg_step, in_win)
                        if t_done > now:
                            now = t_done
                        done_k = [k for k in pending_wait if k in demand_ready]
                    # Compute one arrived expert per step so remaining misses overlap with its CPU compute!
                    k_id = done_k[0]
                    demand_ready.pop(k_id)
                    e, nu, kind, allow_ins = pending_wait.pop(k_id)
                    cache_maybe_insert(l, e, k_id, nu, protect_keys, allow_ins, in_win)
                    now += expert_ms
                    nvme_advance_to(now, ffn_bg_step, in_win)

            layer_stall = (now - layer_start_t) - cfg.layer_compute_ms
            if layer_stall < 0.0 and layer_stall > -1e-9:
                layer_stall = 0.0
            tok_stall += layer_stall
            if in_win:
                stats["layer_stall_ms"][l] += layer_stall

            # 4. Post-layer-l prefetch trigger (hidden_states[l+1] is now ready!)
            if prefetch_schedule and (t, l) in prefetch_schedule:
                enqueue_bg(prefetch_schedule[(t, l)], cur_step + 1, in_win)

        if in_win:
            stats["token_stall_ms"].append(tok_stall)

    # Flush remaining in-flight & staged unused prefetches
    for op in active_ops:
        if not op.is_demand and op.in_win:
            stats["wasted_prefetch_reads"] += 1
    for _, m in staging_ready.items():
        if m[1] and not m[2]:
            stats["wasted_prefetch_reads"] += 1

    toks = max(1, stats["tokens_measured"])
    active = max(1, stats["active_lookups"])
    dem_total = stats["demand_misses_q4"] + stats["demand_misses_cold"]
    ssd_mib = (
        (stats["demand_misses_q4"] + stats["prefetch_reads"]) * cfg.expert_mib_q4
        + stats["demand_misses_cold"] * cfg.expert_mib_cold
    ) / toks
    stalls = np.array(stats["token_stall_ms"], dtype=np.float64)
    mean_stall = float(stalls.mean()) if len(stalls) else 0.0
    compute_ms = L * cfg.layer_compute_ms

    # Strict accounting assertions
    rate_sum = (
        stats["cache_hits"] + dem_total + stats["prefetch_ontime_hits"] + stats["prefetch_late_hits"]
    ) / active
    assert abs(rate_sum - 1.0) < 1e-9, f"Rate accounting mismatch: {rate_sum}"
    pf_prec = stats["prefetch_hits_counted_in_win"] / max(1, stats["prefetch_reads"])
    assert 0.0 <= pf_prec <= 1.0 + 1e-9, f"Invalid pf_precision: {pf_prec}"

    return {
        "tokens_measured": toks,
        "main_cache_slots": total_main,
        "scratchpad_slots": cfg.scratchpad_slots,
        "staging_slots": cfg.staging_slots,
        "total_ram_used": total_main + cfg.scratchpad_slots + cfg.staging_slots,
        "cache_hit_rate": stats["cache_hits"] / active,
        "demand_miss_rate": dem_total / active,
        "cold_quant_miss_share": stats["demand_misses_cold"] / max(1, dem_total),
        "ontime_prefetch_rate": stats["prefetch_ontime_hits"] / active,
        "late_prefetch_rate": stats["prefetch_late_hits"] / active,
        "pf_precision": pf_prec,
        "ssd_mib_per_tok": ssd_mib,
        "wasted_pf_mib_per_tok": (stats["wasted_prefetch_reads"] * cfg.expert_mib_q4) / toks,
        "bypass_rate_on_misses": stats["bypassed_misses"] / max(1, stats["bypassed_misses"] + stats["admitted_misses"]),
        "mean_stall_ms": mean_stall,
        "p50_stall_ms": float(np.percentile(stalls, 50)) if len(stalls) else 0.0,
        "p95_stall_ms": float(np.percentile(stalls, 95)) if len(stalls) else 0.0,
        "p99_stall_ms": float(np.percentile(stalls, 99)) if len(stalls) else 0.0,
        "mean_total_ms": compute_ms + mean_stall,
        "sim_tok_s": 1000.0 / (compute_ms + mean_stall),
        "layer_miss_rates": (stats["layer_misses"] / (toks * K)).tolist(),
        "layer_stall_ms": (stats["layer_stall_ms"] / toks).tolist(),
    }


def paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 2000, seed: int = 20261205) -> dict:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    ma, mb = a[idx].mean(axis=1), b[idx].mean(axis=1)
    diff = ma - mb
    rel = np.where(ma > 1e-12, (ma - mb) / ma, 0.0)
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff_ms": float(a.mean() - b.mean()),
        "diff_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "rel_reduction": float((a.mean() - b.mean()) / max(1e-12, a.mean())),
        "rel_ci95": [float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))],
    }
