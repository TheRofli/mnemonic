#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_moe_ssd_role {
    GGML_MOE_SSD_ROLE_UP      = 0,
    GGML_MOE_SSD_ROLE_GATE    = 1,
    GGML_MOE_SSD_ROLE_DOWN    = 2,
    GGML_MOE_SSD_ROLE_GATE_UP = 3,
};

// Callback registered by ggml-cpu to repack hot-cached slices in-place (e.g., Q4_K -> Q4_K_8x8).
typedef bool (*ggml_moe_ssd_repack_fn)(int ggml_type, int64_t ne0, int64_t ne1, void * data, size_t data_bytes);

// Returns true if LLAMA_MOE_SSD_MB > 0 (or "auto") or configured via CLI --moe-ssd-mb.
GGML_API bool ggml_moe_ssd_is_enabled(void);

// Returns true if a primary MoE model is currently finalized and active (protects against draft/MTP reset).
GGML_API bool ggml_moe_ssd_is_active(void);

// CLI / programmatic configuration (pass budget_mb = -1 for automatic safe RAM sizing).
GGML_API void ggml_moe_ssd_set_budget_mb(int64_t budget_mb);
GGML_API void ggml_moe_ssd_set_prefetch(bool enable);
GGML_API void ggml_moe_ssd_set_stats(bool enable);
GGML_API void ggml_moe_ssd_set_repack_enable(bool enable);
GGML_API void ggml_moe_ssd_set_repack_fn(ggml_moe_ssd_repack_fn fn);

// Reset / release any previous model state before loading a new model.
GGML_API void ggml_moe_ssd_reset(void);

// Register a routed expert 3D weight tensor (skipped from mmap/RAM allocation).
GGML_API void ggml_moe_ssd_register_expert_tensor(
    const struct ggml_tensor * tensor,
    int layer_idx,
    int role,
    const char * file_path,
    uint64_t abs_offset,
    uint64_t single_exp_bytes,
    int n_experts);

// Register resident router, router bias, attn_norm, and post-attention norm tensors for Naive0.5L prefetch.
GGML_API void ggml_moe_ssd_register_router(int layer_idx, const struct ggml_tensor * gate_inp);
GGML_API void ggml_moe_ssd_register_router_bias(int layer_idx, const struct ggml_tensor * exp_probs_b);
GGML_API void ggml_moe_ssd_register_attn_norm(int layer_idx, const struct ggml_tensor * attn_norm);
GGML_API void ggml_moe_ssd_register_post_norm(int layer_idx, const struct ggml_tensor * post_norm);

// Upload host-RAM mirrors when router/post_norm live on GPU (enables safe GPU+CPU+SSD hybrid!).
GGML_API void ggml_moe_ssd_set_host_router(int layer_idx, const float * gate_inp_f32, size_t n_floats);
GGML_API void ggml_moe_ssd_set_host_post_norm(int layer_idx, const float * post_norm_f32, size_t n_floats);

// Allocate fixed VirtualAlloc slab pool, open Win32 Direct I/O handles, launch IOCP worker.
GGML_API void ggml_moe_ssd_finalize(void);

// Fast check whether a ggml_tensor is backed by the MoE SSD streaming cache.
GGML_API bool ggml_moe_ssd_has_tensor(const struct ggml_tensor * tensor);

// Called by ith == 0 BEFORE ggml_barrier in ggml_compute_forward_mul_mat_id.
// Prepares cache hits/misses, dispatches async Direct I/O, and computes execution order.
GGML_API void ggml_moe_ssd_prepare_op(
    const struct ggml_tensor * src0,
    int64_t n_tokens,
    const int64_t * matrix_row_counts,
    int n_as);

// Called by ALL threads AFTER ggml_barrier to read the immutable op execution plan.
GGML_API void ggml_moe_ssd_get_op_plan(
    const int ** order_out,
    const uint8_t ** is_ring_miss_out,
    int * n_active_out);

// Called by ALL threads for decode experts & cached prefill hits.
// Fast path: 1 atomic acquire load (~2 ns). Slow path: waits for IOCP completion of this slice.
GGML_API const char * ggml_moe_ssd_wait_slice_ptr(const struct ggml_tensor * src0, int expert_id, int ith);

// Must be called AFTER ggml_moe_ssd_wait_slice_ptr: returns true if the slice was repacked to 8x8 layout.
GGML_API bool ggml_moe_ssd_is_slice_repacked(const struct ggml_tensor * src0, int expert_id);

// Called by ith == 0 between two barriers ONLY when is_ring_miss[oi] == 1 (prefill miss).
GGML_API void ggml_moe_ssd_prefill_acquire(
    const struct ggml_tensor * src0,
    int oi);

// Called by ALL threads after second barrier to read the shared prefill expert pointer.
GGML_API const char * ggml_moe_ssd_prefill_current(void);

// Called by ALL threads AFTER computing experts: returns true if a barrier + finish_op is needed.
GGML_API bool ggml_moe_ssd_needs_finish(void);

// Called by ith == 0 AFTER trailing barrier to promote staging hits and unpin layer slots.
GGML_API void ggml_moe_ssd_finish_op(const struct ggml_tensor * src0, int64_t n_tokens);

// Called by ith == 0 right before GGML_OP_MUL on attn_norm-<il> or fused RMS_NORM+MUL to trigger Naive0.5L prefetch.
GGML_API void ggml_moe_ssd_maybe_prefetch_attn_norm(const struct ggml_tensor * mul_tensor);
GGML_API void ggml_moe_ssd_maybe_prefetch_rms_norm_mul(const struct ggml_tensor * rms_node, const struct ggml_tensor * mul_w);
// In GPU+CPU hybrid mode (attn_norm runs on GPU), trigger inter-layer Naive1L prefetch for il+1 from CPU src1.
GGML_API void ggml_moe_ssd_maybe_prefetch_next_layer(const struct ggml_tensor * src0, const struct ggml_tensor * src1, int64_t n_tokens);
// Trigger Naive0.5L prefetch on explicit pre-attention hidden tensors tagged "moe_ssd_pf05-<il>" (supports 1..8 tokens).
GGML_API void ggml_moe_ssd_maybe_prefetch_hidden(const struct ggml_tensor * hidden_node);

// Called by ith == 0 right after GGML_OP_ARGSORT on moe_ssd_topk-<il>-<k> to dispatch misses
// BEFORE shared_expert (ffn_shexp) runs, overlapping ~0.25 ms of resident compute with NVMe!
GGML_API void ggml_moe_ssd_maybe_dispatch_exact_topk(const struct ggml_tensor * argsort_tensor);

// Print summary telemetry if LLAMA_MOE_SSD_STATS=1 and shutdown cleanly.
GGML_API void ggml_moe_ssd_print_stats(void);

// Sliding-window cache hit+prefetch rate in [0.0, 1.0] (returns 1.0 when inactive or before warmup).
// Used by Hit-Rate-Gated Adaptive MTP to suppress speculative fan-out on cold SSD working sets.
GGML_API float ggml_moe_ssd_get_recent_hit_rate(void);

// Batch query whether each expert id in `ids[0..n-1]` is currently hot in RAM cache or staging slots.
// Used by Cache-Aware Runtime Turbo Tail-Skip to keep hot RAM experts while pruning cold SSD tail misses.
GGML_API void ggml_moe_ssd_query_hot_mask(int layer_idx, const int32_t * ids, int n, uint8_t * is_hot_out);

// Early-dispatch pruned top-K experts (ignoring -1 entries) right after tail-skip, restoring ffn_shexp I/O overlap.
GGML_API void ggml_moe_ssd_dispatch_pruned_topk(int layer_idx, const int32_t * pruned_ids, int k, int n_tokens, size_t nb1);

#ifdef __cplusplus
}
#endif
