#include "ggml-moe-ssd.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

static constexpr uint64_t ALIGN_4K        = 4096ULL;
static constexpr int      MAX_SLICES      = 4;
static constexpr int      N_STAGING_SLOTS = 16;
static constexpr int      N_PREFILL_RING  = 12;
static constexpr int      N_IO_WORKERS    = 4;
static constexpr int      LFU_DECAY_STEPS = 32;

static constexpr ULONG_PTR IOCP_KEY_STOP     = 1;
static constexpr ULONG_PTR IOCP_KEY_KICK     = 2;
static constexpr ULONG_PTR IOCP_KEY_PREFETCH = 3;
static constexpr ULONG_PTR IOCP_KEY_IO_DONE  = 4;

static inline uint64_t pad_4k(uint64_t x) {
    return (x + ALIGN_4K - 1ULL) & ~(ALIGN_4K - 1ULL);
}

static inline uint64_t now_ns() {
    using clock = std::chrono::steady_clock;
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
               clock::now().time_since_epoch())
        .count();
}

static void pretouch_pages(void * base, size_t size_bytes) {
    volatile uint8_t * p = (volatile uint8_t *) base;
    for (size_t off = 0; off < size_bytes; off += ALIGN_4K) {
        p[off] = 0;
    }
}

struct TensorMeta {
    int      layer_idx = -1;
    int      role      = -1; // 0..3
    int      slice_idx = -1; // 0..n_slices-1
    int      file_idx  = -1;
    uint64_t abs_off   = 0;
    uint64_t exp_bytes = 0;
    int      n_experts = 0;
};

struct Slot {
    uint8_t * slice_buf[MAX_SLICES]      = {nullptr, nullptr, nullptr, nullptr};
    uint8_t * slice_data_ptr[MAX_SLICES] = {nullptr, nullptr, nullptr, nullptr};
    uint64_t  slice_alloc[MAX_SLICES]    = {0, 0, 0, 0};

    int      owner_layer = -1;
    int      expert_id   = -1;
    uint64_t pin_gen     = 0;
    bool     is_staging  = false;
    bool     pinned      = false;

    std::atomic<bool> slice_ready[MAX_SLICES];
    std::atomic<bool> slice_repacked[MAX_SLICES];
    std::atomic<int>  inflight_slices{0};

    Slot() {
        for (int s = 0; s < MAX_SLICES; ++s) {
            slice_ready[s].store(false, std::memory_order_relaxed);
            slice_repacked[s].store(false, std::memory_order_relaxed);
        }
    }
    Slot(const Slot &) = delete;
    Slot & operator=(const Slot &) = delete;
};

struct PrefillRingSlot {
    uint8_t *         buf      = nullptr;
    uint8_t *         data_ptr = nullptr;
    uint64_t          alloc    = 0;
    std::atomic<bool> ready{false};
    std::atomic<int>  inflight{0};
};

// One individual Direct I/O slice request submitted to Win32 Overlapped + IOCP
struct IoSliceReq {
    OVERLAPPED        ov{};
    int               layer_idx       = -1;
    int               expert_id       = -1;
    int               slice_idx       = 0;
    uint32_t          min_valid_bytes = 0;
    bool              is_bg           = false;
    bool              is_prefill_ring = false;
    int8_t            drive           = 0;   // 0 the model's drive, 1 the mirror (v9.1.1: in-flight count per drive)
    Slot *            slot            = nullptr;
    PrefillRingSlot * ring_slot       = nullptr;
};

struct QueuedSlice {
    int    layer_idx       = -1;
    int    expert_id       = -1;
    int    slice_idx       = 0;
    Slot * slot            = nullptr;
    bool   is_bg           = false;
    bool   is_prefill_warm = false;
    bool   is_profile_warm = false;
};

struct LayerState {
    int      layer_idx = -1;
    int      n_experts = 0;
    int      n_slices  = 0;
    int      role_to_slice[MAX_SLICES] = {-1, -1, -1, -1};
    uint32_t all_roles_mask            = 0;

    int      slice_file_idx[MAX_SLICES]  = {-1, -1, -1, -1};
    uint64_t slice_base_off[MAX_SLICES]  = {0, 0, 0, 0};
    uint64_t slice_exp_bytes[MAX_SLICES] = {0, 0, 0, 0};
    uint64_t slice_alloc[MAX_SLICES]     = {0, 0, 0, 0};
    int      slice_type[MAX_SLICES]      = {0, 0, 0, 0};
    int64_t  slice_ne0[MAX_SLICES]       = {0, 0, 0, 0};
    int64_t  slice_ne1[MAX_SLICES]       = {0, 0, 0, 0};
    uint64_t slot_stride                 = 0;

    // Resident pointers for Naive0.5L (and compact INT8 host mirrors when dense layers live on GPU!)
    const ggml_tensor *  gate_inp    = nullptr;
    const ggml_tensor *  exp_probs_b = nullptr;
    const ggml_tensor *  attn_norm   = nullptr;
    const ggml_tensor *  post_norm   = nullptr;
    std::vector<int8_t>  host_gate_inp_i8;
    std::vector<float>   host_gate_scales;
    std::vector<float>   host_post_norm;

    // Main cache (per-layer LFU-decay)
    int                          cap = 0;
    std::vector<Slot *>          slots;
    std::vector<int>             expert_to_slot; // [n_experts] -> main slot index or -1
    std::vector<float>           lfu_freq;       // [n_experts]
    std::vector<uint64_t>        last_use;       // [n_experts]
    std::vector<uint64_t>        profile_counts; // [n_experts] cumulative activations for .prof dump
    uint64_t                     token_clock          = 0;
    uint64_t                     pin_gen              = 0;
    bool                         prefill_warm_planned = false;

    // Per-token active state across up -> gate -> down ops
    bool                                pre_dispatched   = false;
    bool                                batch_decode_active = false;
    uint32_t                            active_role_mask = 0;
    std::vector<int>                    active_experts;
    std::vector<Slot *>                 active_slot_map; // [n_experts] -> Slot* (main or staging)
    std::vector<std::pair<int, Slot *>> pending_promotions;
};

struct Engine {
    bool     checked_env         = false;
    int64_t  budget_mb           = 0;     // 0 = disabled, -1 = auto, >0 = explicit MiB
    bool     cli_budget_set      = false;
    bool     cli_prefetch_set    = false;
    bool     cli_stats_set       = false;
    bool     cli_repack_set      = false;
    bool     prefetch_enable     = true;
    bool     repack_enable       = false; // Clang AVX2 raw Q4_K is ~98.4% of 8x8 & avoids miss-path repack stalls; opt-in via --moe-ssd-repack 1
    bool     use_1l_prefetch     = false; // auto-enabled on gpu_hybrid or fast-conv <=128-expert models (e.g. LFM2.5)
    int      pf_1l_override      = -1;    // -1 = auto, 0 = force 0.5L, 1 = force 1L
    ggml_moe_ssd_repack_fn repack_fn = nullptr;
    int      pf_k_override       = 0;
    int      pf_max_experts      = 2; // up to 2 predicted experts (6 slices = 3slice_QD6, prec ~94-96%, RA ~1.01-1.02x!)
    int      max_inflight_slices = 6; // 6 slices = 3slice_QD6 (3.32 GB/s!), phase-first ordered!
    int      max_bg_slices       = 3; // 1 predicted expert = 3 slices (3slice_QD3 = 3.26 GB/s)
    int      prefill_qd          = 6; // Wave-ready QD=6 prefill ring (saturates PCIe 3.0/4.0 NVMe!)
    int      prefill_lfu_mode    = 1; // 1 = v6.1 bounded recency-weighted prefill warmup, 0 = legacy v6.0
    int      admit_filter_mode   = 0; // 0 = always admit (v6.1), 1 = TinyLFU (freq >= min_victim), 2 = strict (freq > min_victim)
    bool     tail_skip_active    = false; // True when LLAMA_MOE_TAIL_TAU, TAIL_TOPP, or TAIL_COLD_TOPP is set
    bool     print_stats         = false;
    bool     finalized           = false;
    bool     atexit_reg          = false;
    bool     gpu_hybrid          = false;
    std::string profile_load_path;
    std::string profile_dump_path;
    // mnemonic v8.1 routing trace (LLAMA_MOE_TRACE=path): one record per decode step and MoE layer,
    // u16 layer, u16 n_tokens, u16 n_active, u16 expert ids[n_active]; the file starts with "MTR1"
    std::string trace_path;
    FILE *      trace_fp = nullptr;
    std::vector<HANDLE> mirror_handles;           // second-drive copies (INVALID_HANDLE_VALUE = none)
    int                 mirror_permille = 500;    // share of slice reads served by the mirror

    // v9.1.1 partial mirror (the second-drive accelerator): a sparse copy of a model file that holds only some expert
    // slices; its unallocated ranges would read as zeros, so a read goes there only if it lies inside an allocated range
    // (listed once at open). Such a slice is read from the drive with fewer slices in flight.
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> mirror_ranges;   // per file, sorted [begin, end); empty: whole file
    std::atomic<int> inflight_drive[2] = { {0}, {0} };
    std::atomic<uint64_t> stat_bytes_mirror{0};

    bool mirror_has(int file_idx, uint64_t off, uint64_t len) const {
        const auto & rg = mirror_ranges[file_idx];
        if (rg.empty()) return true;
        auto it = std::upper_bound(rg.begin(), rg.end(), std::make_pair(off, UINT64_MAX));
        if (it == rg.begin()) return false;
        --it;
        return off >= it->first && off + len <= it->second;
    }

    HANDLE pick_handle(int file_idx, int layer_idx, int expert_id, int slice_idx, uint64_t off, uint64_t len, int8_t * drive) {
        *drive = 0;
        HANDLE m = (size_t) file_idx < mirror_handles.size() ? mirror_handles[file_idx] : INVALID_HANDLE_VALUE;
        if (m == INVALID_HANDLE_VALUE || mirror_permille <= 0) return file_handles[file_idx];
        bool use_mirror;
        if (!mirror_ranges[file_idx].empty()) {
            if (!mirror_has(file_idx, off, len)) return file_handles[file_idx];
            use_mirror = inflight_drive[1].load(std::memory_order_relaxed) <= inflight_drive[0].load(std::memory_order_relaxed);
        } else {
            uint32_t h = (uint32_t) layer_idx * 2654435761u ^ (uint32_t) expert_id * 40503u ^ (uint32_t) slice_idx * 2246822519u;
            h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
            use_mirror = (int) (h % 1000u) < mirror_permille;
        }
        if (!use_mirror) return file_handles[file_idx];
        *drive = 1;
        stat_bytes_mirror.fetch_add(len, std::memory_order_relaxed);
        return m;
    }

    static bool query_allocated_ranges(const std::string & path, uint64_t size, std::vector<std::pair<uint64_t, uint64_t>> & out) {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (wlen <= 0) return false;
        std::wstring w((size_t) wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wlen);
        HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        FILE_ALLOCATED_RANGE_BUFFER in{};
        in.FileOffset.QuadPart = 0;
        in.Length.QuadPart     = (LONGLONG) size;
        std::vector<FILE_ALLOCATED_RANGE_BUFFER> buf(8192);
        bool ok = true;
        for (;;) {
            DWORD got = 0;
            BOOL  r   = DeviceIoControl(h, FSCTL_QUERY_ALLOCATED_RANGES, &in, sizeof(in), buf.data(),
                                        (DWORD) (buf.size() * sizeof(buf[0])), &got, nullptr);
            DWORD err = r ? 0 : GetLastError();
            if (!r && err != ERROR_MORE_DATA) { ok = false; break; }
            size_t n = got / sizeof(buf[0]);
            for (size_t i = 0; i < n; ++i) {
                uint64_t b = (uint64_t) buf[i].FileOffset.QuadPart, e = b + (uint64_t) buf[i].Length.QuadPart;
                if (!out.empty() && out.back().second >= b) out.back().second = std::max(out.back().second, e);
                else out.push_back({ b, e });
            }
            if (r || n == 0) { ok = r != 0; break; }
            const LONGLONG next = buf[n - 1].FileOffset.QuadPart + buf[n - 1].Length.QuadPart;
            if (next >= (LONGLONG) size) break;
            in.FileOffset.QuadPart = next;
            in.Length.QuadPart     = (LONGLONG) size - next;
        }
        CloseHandle(h);
        return ok;
    }

    std::vector<std::string> file_paths;
    std::vector<HANDLE>      file_handles;
    HANDLE                   h_iocp = nullptr;

    std::unordered_map<const ggml_tensor *, TensorMeta> tensor_map;
    std::unordered_map<const ggml_tensor *, int>        attn_norm_to_layer;
    std::vector<LayerState>                             layers;

    // Slab allocations via VirtualAlloc
    void * slab_main    = nullptr;
    size_t slab_main_sz = 0;
    void * slab_stg     = nullptr;
    size_t slab_stg_sz  = 0;
    void * slab_pf_ring = nullptr;
    size_t slab_pf_sz   = 0;

    std::vector<std::unique_ptr<Slot>> all_slots;
    Slot *                             staging_slots[N_STAGING_SLOTS] = {};
    PrefillRingSlot                    prefill_ring[N_PREFILL_RING];

    // Strict lock order: cache_mu -> io_mu -> wait_mu
    std::mutex              cache_mu;
    std::mutex              io_mu;
    std::deque<QueuedSlice> demand_q;
    std::deque<QueuedSlice> bg_q;
    int                     inflight_demand_slices = 0;
    int                     inflight_bg_slices     = 0;

    std::mutex              wait_mu;
    std::condition_variable ready_cv;
    std::atomic<int>        waiters{0};

    std::vector<std::thread> workers;
    std::atomic<bool>        worker_running{false};

    // Naive0.5L / Naive1L prefetch mailbox (supports 1..8 batch-decode tokens)
    std::mutex            pf_mail_mu;
    int                   pf_mail_layer   = -1;
    int                   pf_mail_n_tok   = 1;
    bool                  pf_mail_raw_rms = false;
    float                 pf_mail_eps     = 1e-6f;
    std::vector<float>    pf_mail_h;
    std::atomic<uint64_t> pf_mail_gen{0};
    uint64_t              pf_mail_seen   = 0;
    int                   pf_k_effective = 3;
    int                   pf_gate_k      = 0;     // optional extended scan rank for confidence-gated prefetch
    float                 pf_margin      = -1.0f; // >=0 enables margin gating for ranks [pf_k_effective .. pf_gate_k-1]

    // Active mul_mat_id op plan (written by ith==0 before barrier, read-only after!)
    std::vector<int>     op_order;
    std::vector<uint8_t> op_is_ring_miss;
    int                  op_n_active      = 0;
    int                  op_first_miss_oi = 0;
    int                  op_n_misses      = 0;
    int                  op_layer_idx     = -1;
    int                  op_slice_idx     = -1;
    bool                 op_is_decode     = false;
    bool                 op_needs_finish  = false;
    const char *         op_prefill_ptr   = nullptr;
    std::vector<Slot *>  op_slot_for_expert;

    // Telemetry
    std::atomic<uint64_t> stat_decode_layers{0};
    std::atomic<uint64_t> stat_decode_lookups{0};
    std::atomic<uint64_t> stat_decode_hits{0};
    std::atomic<uint64_t> stat_decode_misses{0};
    std::atomic<uint64_t> stat_pf_issued{0};
    std::atomic<uint64_t> stat_pf_hits{0};
    std::atomic<uint64_t> stat_pf_ontime{0};
    std::atomic<uint64_t> stat_pf_late{0};
    std::atomic<uint64_t> stat_bytes_demand{0};
    std::atomic<uint64_t> stat_bytes_pf{0};
    std::atomic<uint64_t> stat_bytes_prefill{0};
    std::atomic<uint64_t> stat_wait_ns_decode{0};
    std::atomic<uint64_t> stat_wait_ns_prefill{0};
    std::atomic<uint64_t> stat_t_early_ns{0};
    std::atomic<uint64_t> stat_t_prep_ns{0};
    std::atomic<uint64_t> stat_t_fin_ns{0};
    std::atomic<uint64_t> stat_t_readfile_ns{0};
    std::atomic<uint64_t> stat_early_calls{0};
    std::atomic<uint64_t> stat_repacked_slices{0};
    std::atomic<uint64_t> stat_admit_bypass{0};
    std::atomic<uint64_t> stat_batch_decode_steps{0};
    std::atomic<uint64_t> stat_decode_tokens_sum{0};
    std::atomic<uint64_t> stat_last_live_tok{0};
    std::atomic<uint64_t> stat_last_prof_tok{0};
    std::atomic<int>      stat_first_role{-1};
    std::atomic<int>      recent_hit_ema_bps{10000}; // 0..10000 -> [0.0, 1.0] EMA of decode hit+pf rate
    int                   first_moe_layer     = -1;
    int                   n_moe_layers_active = 0;

    static HANDLE open_direct_io_file_utf8(const std::string & path, DWORD * last_err_out) {
        auto try_open_cp = [&](UINT cp, DWORD flags) -> HANDLE {
            int wlen = MultiByteToWideChar(cp, flags, path.c_str(), -1, nullptr, 0);
            if (wlen <= 0) return INVALID_HANDLE_VALUE;
            std::wstring wpath((size_t) wlen, L'\0');
            if (MultiByteToWideChar(cp, flags, path.c_str(), -1, wpath.data(), wlen) <= 0) {
                return INVALID_HANDLE_VALUE;
            }
            return CreateFileW(
                wpath.c_str(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr,
                OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                nullptr);
        };
        HANDLE h = try_open_cp(CP_UTF8, MB_ERR_INVALID_CHARS);
        if (h == INVALID_HANDLE_VALUE) {
            DWORD utf8_err = GetLastError();
            h = try_open_cp(CP_ACP, 0);
            if (h == INVALID_HANDLE_VALUE && last_err_out) {
                *last_err_out = utf8_err ? utf8_err : GetLastError();
            }
        }
        return h;
    }

    void maybe_emit_live_stats() {
        if (!print_stats || n_moe_layers_active <= 0) return;
        const uint64_t lookups = stat_decode_lookups.load(std::memory_order_relaxed);
        if (lookups == 0) return;
        const uint64_t tok_sum = stat_decode_tokens_sum.load(std::memory_order_relaxed);
        const uint64_t cur_tok = tok_sum / (uint64_t) std::max(1, n_moe_layers_active);
        uint64_t last = stat_last_live_tok.load(std::memory_order_relaxed);
        if (cur_tok < last + 32ULL) return;
        if (!stat_last_live_tok.compare_exchange_strong(last, cur_tok, std::memory_order_acq_rel)) return;

        const double   n_toks   = (double) tok_sum / (double) std::max(1, n_moe_layers_active);
        const uint64_t hits     = stat_decode_hits.load(std::memory_order_relaxed);
        const uint64_t pf_hit   = stat_pf_hits.load(std::memory_order_relaxed);
        const double   dem_mib  = stat_bytes_demand.load(std::memory_order_relaxed) / (1024.0 * 1024.0);
        const double   pf_mib   = stat_bytes_pf.load(std::memory_order_relaxed) / (1024.0 * 1024.0);
        const double   wait_ms  = stat_wait_ns_decode.load(std::memory_order_relaxed) / 1e6;
        const double   hit_pct  = 100.0 * (double) hits / (double) lookups;
        const double   eff_hit  = 100.0 * (double) (hits + pf_hit) / (double) lookups;

        std::fprintf(stderr,
                     "[moe-ssd LIVE] toks=%.1f hit_pf=%.1f%% main_hit=%.1f%% wait=%.2fms ssd=%.1fMiB/t\n",
                     n_toks, eff_hit, hit_pct,
                     wait_ms / std::max(1.0, n_toks),
                     (dem_mib + pf_mib) / std::max(1.0, n_toks));
        std::fflush(stderr);

        // Periodic atomic .prof flush so llama-server (stopped via TerminateProcess on Windows) always persists learned profiles!
        if (!profile_dump_path.empty() && cur_tok >= 128ULL) {
            uint64_t last_p = stat_last_prof_tok.load(std::memory_order_relaxed);
            if ((last_p == 0ULL || cur_tok >= last_p + 512ULL) &&
                stat_last_prof_tok.compare_exchange_strong(last_p, cur_tok, std::memory_order_acq_rel)) {
                dump_profile_if_requested();
            }
        }
    }

    void init_env() {
        if (checked_env) return;
        checked_env = true;
        if (!cli_budget_set) {
            if (const char * v = std::getenv("LLAMA_MOE_SSD_MB")) {
                if (_stricmp(v, "auto") == 0) {
                    budget_mb = -1;
                } else {
                    budget_mb = std::strtoll(v, nullptr, 10);
                }
            }
        }
        if (!cli_prefetch_set) {
            if (const char * v = std::getenv("LLAMA_MOE_SSD_PREFETCH")) {
                prefetch_enable = (std::atoi(v) != 0);
            }
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PF_K")) {
            pf_k_override = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PF_MAX")) {
            int m = std::atoi(v);
            if (m >= 1 && m <= 8) pf_max_experts = m;
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_SLICE_QD")) {
            int q = std::atoi(v);
            if (q >= 2 && q <= 16) max_inflight_slices = q;
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_BG_QD")) {
            int b = std::atoi(v);
            if (b >= 1 && b <= 12) max_bg_slices = b;
        }
        if (!cli_stats_set) {
            if (const char * v = std::getenv("LLAMA_MOE_SSD_STATS")) {
                print_stats = (std::atoi(v) != 0);
            }
        }
        if (!cli_repack_set) {
            if (const char * v = std::getenv("LLAMA_MOE_SSD_REPACK")) {
                repack_enable = (std::atoi(v) != 0);
            }
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PF_1L")) {
            pf_1l_override = (std::atoi(v) != 0) ? 1 : 0;
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PF_GATE_K")) {
            int gk = std::atoi(v);
            if (gk >= 2 && gk <= 30) pf_gate_k = gk;
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PF_MARGIN")) {
            pf_margin = (float) std::atof(v);
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PREFILL_QD")) {
            int pqd = std::atoi(v);
            if (pqd >= 1 && pqd <= 10) prefill_qd = pqd;
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PREFILL_LFU_MODE")) {
            prefill_lfu_mode = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_ADMIT_FILTER")) {
            admit_filter_mode = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_PROFILE")) {
            if (v[0] != '\0') profile_load_path = v;
        }
        if (const char * v = std::getenv("LLAMA_MOE_SSD_DUMP_PROFILE")) {
            if (v[0] != '\0') profile_dump_path = v;
        }
        if (const char * v = std::getenv("LLAMA_MOE_TRACE")) {
            if (v[0] != '\0') trace_path = v;
        }
        {
            const char * t_tau   = std::getenv("LLAMA_MOE_TAIL_TAU");
            const char * t_topp  = std::getenv("LLAMA_MOE_TAIL_TOPP");
            const char * t_ctopp = std::getenv("LLAMA_MOE_TAIL_COLD_TOPP");
            float tau_v   = (t_tau   && t_tau[0])   ? (float) std::atof(t_tau)   : 0.0f;
            float topp_v  = (t_topp  && t_topp[0])  ? (float) std::atof(t_topp)  : 0.0f;
            float ctopp_v = (t_ctopp && t_ctopp[0]) ? (float) std::atof(t_ctopp) : 0.0f;
            tail_skip_active = (tau_v > 0.0f) || (topp_v > 0.0f && topp_v < 1.0f) || (ctopp_v > 0.0f && ctopp_v < 1.0f);
        }
    }

    int get_or_add_file(const char * path) {
        std::string s(path);
        for (size_t i = 0; i < file_paths.size(); ++i) {
            if (file_paths[i] == s) return (int) i;
        }
        file_paths.push_back(std::move(s));
        return (int) file_paths.size() - 1;
    }

    LayerState & ensure_layer(int il) {
        if ((int) layers.size() <= il) {
            int old_n = (int) layers.size();
            layers.resize(il + 1);
            for (int i = old_n; i <= il; ++i) {
                layers[i].layer_idx = i;
            }
        }
        return layers[il];
    }

    // Issue ONE individual slice Direct I/O read WITHOUT holding cache_mu or io_mu!
    void issue_slice_read_unlocked(const QueuedSlice & qs) {
        LayerState & L    = layers[qs.layer_idx];
        Slot *       slot = qs.slot;
        const int    s    = qs.slice_idx;
        const int    e    = qs.expert_id;

        uint64_t raw_off     = L.slice_base_off[s] + (uint64_t) e * L.slice_exp_bytes[s];
        uint64_t aligned_off = raw_off & ~(ALIGN_4K - 1ULL);
        uint32_t pad_head    = (uint32_t) (raw_off - aligned_off);
        uint32_t aligned_len = (uint32_t) pad_4k(pad_head + L.slice_exp_bytes[s]);

        slot->slice_data_ptr[s] = slot->slice_buf[s] + pad_head;

        auto * req = new IoSliceReq();
        std::memset(&req->ov, 0, sizeof(OVERLAPPED));
        req->ov.Offset       = (DWORD) (aligned_off & 0xFFFFFFFFULL);
        req->ov.OffsetHigh   = (DWORD) (aligned_off >> 32);
        req->layer_idx       = qs.layer_idx;
        req->expert_id       = e;
        req->slice_idx       = s;
        req->min_valid_bytes = (uint32_t) (pad_head + L.slice_exp_bytes[s]);
        req->is_bg           = qs.is_bg;
        req->is_prefill_ring = false;
        req->slot            = slot;

        if (qs.is_bg) {
            stat_bytes_pf.fetch_add(aligned_len, std::memory_order_relaxed);
        } else if (qs.is_prefill_warm) {
            stat_bytes_prefill.fetch_add(aligned_len, std::memory_order_relaxed);
        } else if (!qs.is_profile_warm) {
            stat_bytes_demand.fetch_add(aligned_len, std::memory_order_relaxed);
        }

        HANDLE hFile = pick_handle(L.slice_file_idx[s], qs.layer_idx, e, s, aligned_off, aligned_len, &req->drive);
        inflight_drive[req->drive].fetch_add(1, std::memory_order_relaxed);
        const uint64_t rf_t0 = now_ns();
        BOOL ok = ReadFile(hFile, slot->slice_buf[s], aligned_len, nullptr, &req->ov);
        stat_t_readfile_ns.fetch_add(now_ns() - rf_t0, std::memory_order_relaxed);
        if (!ok) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                std::fprintf(stderr, "[moe-ssd] FATAL ReadFile err=%lu (layer=%d exp=%d slice=%d off=%llu len=%u)\n",
                             err, qs.layer_idx, e, s, (unsigned long long) aligned_off, aligned_len);
                std::abort();
            }
        }
    }

    // Pop ONE slice at a time under io_mu (demand_q strictly before bg_q!) so multiple
    // IOCP worker threads execute ReadFile() concurrently even under Windows high-mem-load!
    void pump_queue_unlocked() {
        while (true) {
            QueuedSlice qs;
            bool has_work = false;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (inflight_demand_slices + inflight_bg_slices < max_inflight_slices) {
                    if (!demand_q.empty()) {
                        qs = demand_q.front();
                        demand_q.pop_front();
                        inflight_demand_slices++;
                        has_work = true;
                    } else if (!bg_q.empty()) {
                        qs = bg_q.front();
                        bg_q.pop_front();
                        inflight_bg_slices++;
                        has_work = true;
                    }
                }
            }
            if (!has_work) break;
            issue_slice_read_unlocked(qs);
        }
    }

    void kick_workers(int n_items) {
        int kicks = std::min(N_IO_WORKERS, std::max(1, n_items));
        for (int i = 0; i < kicks; ++i) {
            PostQueuedCompletionStatus(h_iocp, 0, IOCP_KEY_KICK, nullptr);
        }
    }

    // Submit a single-slice Direct I/O read into a prefill ring slot (called from ith==0)
    void submit_prefill_ring_read(int layer_idx, int slice_idx, int expert_id, PrefillRingSlot * rslot) {
        LayerState & L = layers[layer_idx];
        uint64_t raw_off     = L.slice_base_off[slice_idx] + (uint64_t) expert_id * L.slice_exp_bytes[slice_idx];
        uint64_t aligned_off = raw_off & ~(ALIGN_4K - 1ULL);
        uint32_t pad_head    = (uint32_t) (raw_off - aligned_off);
        uint32_t aligned_len = (uint32_t) pad_4k(pad_head + L.slice_exp_bytes[slice_idx]);

        rslot->data_ptr = rslot->buf + pad_head;
        rslot->ready.store(false, std::memory_order_release);
        rslot->inflight.store(1, std::memory_order_release);

        auto * req = new IoSliceReq();
        std::memset(&req->ov, 0, sizeof(OVERLAPPED));
        req->ov.Offset       = (DWORD) (aligned_off & 0xFFFFFFFFULL);
        req->ov.OffsetHigh   = (DWORD) (aligned_off >> 32);
        req->layer_idx       = layer_idx;
        req->expert_id       = expert_id;
        req->slice_idx       = slice_idx;
        req->min_valid_bytes = (uint32_t) (pad_head + L.slice_exp_bytes[slice_idx]);
        req->is_prefill_ring = true;
        req->ring_slot       = rslot;

        HANDLE hFile = pick_handle(L.slice_file_idx[slice_idx], layer_idx, expert_id, slice_idx, aligned_off, aligned_len, &req->drive);
        inflight_drive[req->drive].fetch_add(1, std::memory_order_relaxed);
        BOOL ok = ReadFile(hFile, rslot->buf, aligned_len, nullptr, &req->ov);
        if (!ok) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                std::fprintf(stderr, "[moe-ssd] FATAL prefill ReadFile err=%lu\n", err);
                std::abort();
            }
        }
        stat_bytes_prefill.fetch_add(aligned_len, std::memory_order_relaxed);
    }

    static float dot_f32_avx2(const float * a, const float * b, int n) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m256 a0 = _mm256_loadu_ps(a + i);
            __m256 b0 = _mm256_loadu_ps(b + i);
            __m256 a1 = _mm256_loadu_ps(a + i + 8);
            __m256 b1 = _mm256_loadu_ps(b + i + 8);
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 hi  = _mm256_extractf128_ps(acc0, 1);
        __m128 lo  = _mm256_castps256_ps128(acc0);
        __m128 sum = _mm_add_ps(lo, hi);
        sum = _mm_hadd_ps(sum, sum);
        sum = _mm_hadd_ps(sum, sum);
        float res = _mm_cvtss_f32(sum);
        for (; i < n; ++i) {
            res += a[i] * b[i];
        }
        return res;
    }

    static float dot_i8_f32_avx2(const int8_t * q, const float * b, int n) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m128i q8 = _mm_loadu_si128((const __m128i *) (q + i));
            __m256  a0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            __m256  a1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8)));
            __m256  b0 = _mm256_loadu_ps(b + i);
            __m256  b1 = _mm256_loadu_ps(b + i + 8);
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        __m128 hi  = _mm256_extractf128_ps(acc0, 1);
        __m128 lo  = _mm256_castps256_ps128(acc0);
        __m128 sum = _mm_add_ps(lo, hi);
        sum = _mm_hadd_ps(sum, sum);
        sum = _mm_hadd_ps(sum, sum);
        float res = _mm_cvtss_f32(sum);
        for (; i < n; ++i) {
            res += (float) q[i] * b[i];
        }
        return res;
    }

    // Runs on dedicated background IOCP thread (~25 us/tok!) — supports 1..8 batch-decode tokens & confidence gating.
    void handle_naive05l_prefetch() {
        int                il       = -1;
        int                n_tok    = 1;
        bool               need_rms = false;
        float              eps      = 1e-6f;
        std::vector<float> h_buf;
        {
            std::lock_guard<std::mutex> lk(pf_mail_mu);
            uint64_t g = pf_mail_gen.load(std::memory_order_acquire);
            if (g == pf_mail_seen) return;
            pf_mail_seen = g;
            il           = pf_mail_layer;
            n_tok        = pf_mail_n_tok;
            need_rms     = pf_mail_raw_rms;
            eps          = pf_mail_eps;
            h_buf        = pf_mail_h;
        }
        if (il <= 0 || il >= (int) layers.size()) return; // skip layer 0 (low recall)
        if (n_tok < 1 || n_tok > 8) return;
        LayerState & L = layers[il];
        if (!L.gate_inp) return;
        const bool    use_i8 = !L.host_gate_inp_i8.empty();
        const float * W      = (!use_i8 && !gpu_hybrid && L.gate_inp->data  && L.gate_inp->type  == GGML_TYPE_F32) ? (const float *) L.gate_inp->data  : nullptr;
        const float * nw     = !L.host_post_norm.empty() ? L.host_post_norm.data()
                             : (!gpu_hybrid && L.post_norm && L.post_norm->data && L.post_norm->type == GGML_TYPE_F32 ? (const float *) L.post_norm->data : nullptr);
        if (!use_i8 && !W) return;
        if (L.post_norm && !nw) return;

        const int hidden = (int) L.gate_inp->ne[0];
        const int n_exp  = (int) L.gate_inp->ne[1];
        if ((int) h_buf.size() != n_tok * hidden || n_exp != L.n_experts) return;
        if (use_i8 && (L.host_gate_inp_i8.size() < (size_t) hidden * (size_t) n_exp || (int) L.host_gate_scales.size() < n_exp)) return;
        if (!L.host_post_norm.empty() && L.host_post_norm.size() < (size_t) hidden) return;

        const float * bias_p = (!gpu_hybrid && L.exp_probs_b && L.exp_probs_b->data &&
                                L.exp_probs_b->type == GGML_TYPE_F32 && (int) L.exp_probs_b->ne[0] >= n_exp)
            ? (const float *) L.exp_probs_b->data : nullptr;

        const int k_base = std::min(std::min(pf_k_effective, n_exp), 31);
        const bool use_gate = (pf_margin >= 0.0f && pf_gate_k > k_base && pf_gate_k < n_exp);
        const int k_scan = use_gate ? std::min(pf_gate_k + 1, std::min(n_exp, 32)) : k_base;

        // Collect candidate experts across all 1..8 tokens in the batch (ranked by token votes then best rank/score)
        struct Cand {
            int   e;
            int   votes;
            int   best_rank;
            float best_val;
        };
        std::vector<Cand> cands;
        cands.reserve((size_t) k_scan * (size_t) n_tok);

        for (int t = 0; t < n_tok; ++t) {
            float * ht = h_buf.data() + (size_t) t * hidden;
            if (need_rms) {
                double sum_sq = 0.0;
                for (int i = 0; i < hidden; ++i) {
                    sum_sq += (double) ht[i] * (double) ht[i];
                }
                const float inv_rms = 1.0f / std::sqrt((float) (sum_sq / (double) hidden) + eps);
                if (nw) {
                    for (int i = 0; i < hidden; ++i) ht[i] = ht[i] * inv_rms * nw[i];
                } else {
                    for (int i = 0; i < hidden; ++i) ht[i] = ht[i] * inv_rms;
                }
            } else if (nw) {
                for (int i = 0; i < hidden; ++i) ht[i] *= nw[i];
            }

            int   top_id[32];
            float top_val[32];
            for (int k = 0; k < k_scan; ++k) {
                top_id[k]  = -1;
                top_val[k] = -1e30f;
            }
            for (int e = 0; e < n_exp; ++e) {
                float v = use_i8
                    ? dot_i8_f32_avx2(L.host_gate_inp_i8.data() + (size_t) e * hidden, ht, hidden) * L.host_gate_scales[e]
                    : dot_f32_avx2(W + (size_t) e * hidden, ht, hidden);
                if (bias_p) {
                    v = (1.0f / (1.0f + std::exp(-v))) + bias_p[e];
                }
                if (v > top_val[k_scan - 1]) {
                    int pos = k_scan - 1;
                    while (pos > 0 && v > top_val[pos - 1]) {
                        top_val[pos] = top_val[pos - 1];
                        top_id[pos]  = top_id[pos - 1];
                        --pos;
                    }
                    top_val[pos] = v;
                    top_id[pos]  = e;
                }
            }
            const float v_cut = use_gate ? top_val[k_scan - 1] : -1e30f;
            const int   k_lim = use_gate ? (k_scan - 1) : k_base;
            for (int k = 0; k < k_lim; ++k) {
                int e = top_id[k];
                if (e < 0) continue;
                if (k >= k_base && (top_val[k] - v_cut) < pf_margin) continue;
                bool found = false;
                for (auto & c : cands) {
                    if (c.e == e) {
                        c.votes++;
                        if (k < c.best_rank) c.best_rank = k;
                        if (top_val[k] > c.best_val) c.best_val = top_val[k];
                        found = true;
                        break;
                    }
                }
                if (!found) cands.push_back(Cand{e, 1, k, top_val[k]});
            }
        }
        if (cands.empty()) return;
        if (n_tok > 1) {
            std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) {
                if (a.votes != b.votes) return a.votes > b.votes;
                if (a.best_rank != b.best_rank) return a.best_rank < b.best_rank;
                return a.best_val > b.best_val;
            });
        }

        // Strict lock hierarchy: cache_mu -> io_mu, enqueue into bg_q and wake all IOCP workers!
        int n_bg = 0;
        {
            std::lock_guard<std::mutex> clk(cache_mu);
            std::lock_guard<std::mutex> ilk(io_mu);
            if ((!use_1l_prefetch && !demand_q.empty()) || !bg_q.empty() || inflight_bg_slices > 0) {
                return;
            }

            std::vector<std::pair<int, Slot *>> chosen_list;
            const int pf_cap = pf_max_experts; // up to pf_max_experts predicted experts (demand_q strictly preempts bg_q!)
            for (size_t ci = 0; ci < cands.size() && (int) chosen_list.size() < pf_cap; ++ci) {
                if (!use_1l_prefetch && inflight_demand_slices + ((int) chosen_list.size() + 1) * L.n_slices > max_inflight_slices) {
                    break;
                }
                int e = cands[ci].e;
                if (e < 0) continue;
                if (L.expert_to_slot[e] >= 0) continue;
                bool in_stg = false;
                for (int s = 0; s < N_STAGING_SLOTS; ++s) {
                    if (staging_slots[s]->owner_layer == il && staging_slots[s]->expert_id == e) {
                        in_stg = true;
                        break;
                    }
                }
                if (in_stg) continue;

                Slot * stg = nullptr;
                for (int s = 0; s < N_STAGING_SLOTS; ++s) {
                    Slot * cand = staging_slots[s];
                    if (!cand->pinned && cand->inflight_slices.load(std::memory_order_acquire) == 0) {
                        bool fits = true;
                        for (int sl = 0; sl < L.n_slices; ++sl) {
                            if (cand->slice_alloc[sl] < L.slice_alloc[sl]) { fits = false; break; }
                        }
                        if (!fits) continue;
                        bool already_picked = false;
                        for (auto & p : chosen_list) {
                            if (p.second == cand) { already_picked = true; break; }
                        }
                        if (!already_picked) {
                            stg = cand;
                            break;
                        }
                    }
                }
                if (!stg) break;
                stg->owner_layer = il;
                stg->expert_id   = e;
                stg->inflight_slices.store(L.n_slices, std::memory_order_release);
                for (int s = 0; s < L.n_slices; ++s) {
                    stg->slice_ready[s].store(false, std::memory_order_release);
                    stg->slice_repacked[s].store(false, std::memory_order_release);
                }
                stat_pf_issued.fetch_add(1, std::memory_order_relaxed);
                chosen_list.emplace_back(e, stg);
            }
            if (chosen_list.empty()) return;

            // Queue GATE -> GATE_UP -> UP -> DOWN phase-first into bg_q
            const int role_prio[4] = {
                GGML_MOE_SSD_ROLE_GATE, GGML_MOE_SSD_ROLE_GATE_UP,
                GGML_MOE_SSD_ROLE_UP, GGML_MOE_SSD_ROLE_DOWN
            };
            for (int rp = 0; rp < 4; ++rp) {
                int s = L.role_to_slice[role_prio[rp]];
                if (s < 0) continue;
                for (auto & [e, stg] : chosen_list) {
                    bg_q.push_back(QueuedSlice{il, e, s, stg, /*is_bg=*/true, /*is_prefill_warm=*/false});
                    n_bg++;
                }
            }
        }
        // Wake sibling IOCP workers + pump from this worker in parallel!
        if (n_bg > 1) {
            kick_workers(n_bg - 1);
        }
        pump_queue_unlocked();
    }

    void worker_loop() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        while (true) {
            DWORD        nbytes = 0;
            ULONG_PTR    key    = 0;
            LPOVERLAPPED pOv    = nullptr;

            BOOL ok = GetQueuedCompletionStatus(h_iocp, &nbytes, &key, &pOv, INFINITE);

            if (key == IOCP_KEY_STOP) {
                break;
            }
            if (key == IOCP_KEY_KICK) {
                pump_queue_unlocked();
                continue;
            }
            if (key == IOCP_KEY_PREFETCH) {
                handle_naive05l_prefetch();
                continue;
            }
            if (pOv != nullptr) {
                IoSliceReq * req = CONTAINING_RECORD(pOv, IoSliceReq, ov);
                if (!ok || nbytes < req->min_valid_bytes) {
                    DWORD err = GetLastError();
                    std::fprintf(stderr,
                                 "[moe-ssd] FATAL IOCP completion err=%lu ok=%d got=%lu need>=%u (layer=%d exp=%d slice=%d)\n",
                                 err, (int) ok, (unsigned long) nbytes, req->min_valid_bytes,
                                 req->layer_idx, req->expert_id, req->slice_idx);
                    std::abort();
                }
                inflight_drive[req->drive].fetch_sub(1, std::memory_order_relaxed);

                if (req->is_prefill_ring) {
                    PrefillRingSlot * rs = req->ring_slot;
                    rs->ready.store(true, std::memory_order_release);
                    rs->inflight.fetch_sub(1, std::memory_order_acq_rel);
                    delete req;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (waiters.load(std::memory_order_seq_cst) > 0) {
                        std::lock_guard<std::mutex> wlk(wait_mu);
                        ready_cv.notify_all();
                    }
                } else {
                    Slot *     slot   = req->slot;
                    const int  lidx   = req->layer_idx;
                    const int  sidx   = req->slice_idx;
                    const bool was_bg = req->is_bg;
                    delete req;

                    bool repacked = false;
                    if (repack_enable && repack_fn != nullptr && lidx >= 0 && lidx < (int) layers.size()) {
                        const LayerState & L = layers[lidx];
                        repacked = repack_fn(L.slice_type[sidx], L.slice_ne0[sidx], L.slice_ne1[sidx],
                                             slot->slice_data_ptr[sidx], (size_t) L.slice_exp_bytes[sidx]);
                        if (repacked) {
                            stat_repacked_slices.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    slot->slice_repacked[sidx].store(repacked, std::memory_order_release);
                    slot->slice_ready[sidx].store(true, std::memory_order_release);
                    slot->inflight_slices.fetch_sub(1, std::memory_order_acq_rel);

                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (waiters.load(std::memory_order_seq_cst) > 0) {
                        std::lock_guard<std::mutex> wlk(wait_mu);
                        ready_cv.notify_all();
                    }

                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        if (was_bg) {
                            inflight_bg_slices--;
                        } else {
                            inflight_demand_slices--;
                        }
                    }
                    pump_queue_unlocked();
                }
            }
        }
    }

    bool should_admit_locked(const LayerState & L, int e) const {
        if (admit_filter_mode <= 0) return true;
        float min_freq = 1e30f;
        for (const Slot * s : L.slots) {
            if (s->expert_id < 0) return true; // cache still warming up
            if (s->pin_gen == L.pin_gen) continue;
            if (s->inflight_slices.load(std::memory_order_acquire) > 0) continue;
            float f = L.lfu_freq[s->expert_id];
            if (f < min_freq) min_freq = f;
        }
        if (min_freq > 1e20f) return true;
        return admit_filter_mode >= 2 ? (L.lfu_freq[e] > min_freq) : (L.lfu_freq[e] >= min_freq);
    }

    Slot * pick_victim_locked(LayerState & L) {
        for (int attempt = 0; attempt < 10000; ++attempt) {
            for (Slot * s : L.slots) {
                if (s->expert_id < 0 && s->pin_gen != L.pin_gen &&
                    s->inflight_slices.load(std::memory_order_acquire) == 0) {
                    return s;
                }
            }
            Slot *   best_s    = nullptr;
            float    best_freq = 1e30f;
            uint64_t best_lru  = UINT64_MAX;
            for (Slot * s : L.slots) {
                if (s->pin_gen == L.pin_gen) continue;
                if (s->inflight_slices.load(std::memory_order_acquire) > 0) continue;
                int      e = s->expert_id;
                float    f = L.lfu_freq[e];
                uint64_t t = L.last_use[e];
                if (f < best_freq || (f == best_freq && t < best_lru)) {
                    best_freq = f;
                    best_lru  = t;
                    best_s    = s;
                }
            }
            if (best_s) {
                if (best_s->expert_id >= 0) {
                    L.expert_to_slot[best_s->expert_id] = -1;
                    best_s->expert_id = -1;
                }
                return best_s;
            }
            _mm_pause();
        }
        return nullptr;
    }

    int slot_index_in_layer(const LayerState & L, const Slot * s) const {
        for (size_t i = 0; i < L.slots.size(); ++i) {
            if (L.slots[i] == s) return (int) i;
        }
        return -1;
    }

    void wait_until_slot_slice_ready(Slot * slot, int slice_idx, bool is_decode, int ith) {
        if (slot->slice_ready[slice_idx].load(std::memory_order_acquire)) {
            return;
        }
        const bool     track = (ith == 0);
        const uint64_t t0    = track ? now_ns() : 0;
        waiters.fetch_add(1, std::memory_order_seq_cst);

        for (int sp = 0; sp < 64; ++sp) {
            if (slot->slice_ready[slice_idx].load(std::memory_order_acquire)) {
                goto done;
            }
            _mm_pause();
        }
        {
            std::unique_lock<std::mutex> lk(wait_mu);
            while (!slot->slice_ready[slice_idx].load(std::memory_order_acquire)) {
                ready_cv.wait_for(lk, std::chrono::milliseconds(1), [&] {
                    return slot->slice_ready[slice_idx].load(std::memory_order_acquire);
                });
            }
        }
    done:
        waiters.fetch_sub(1, std::memory_order_acq_rel);
        if (track) {
            uint64_t dt = now_ns() - t0;
            if (is_decode) {
                stat_wait_ns_decode.fetch_add(dt, std::memory_order_relaxed);
            } else {
                stat_wait_ns_prefill.fetch_add(dt, std::memory_order_relaxed);
            }
        }
    }

    void wait_until_ring_ready(PrefillRingSlot * rs) {
        if (rs->ready.load(std::memory_order_acquire)) return;
        waiters.fetch_add(1, std::memory_order_seq_cst);
        const uint64_t t0 = now_ns();
        for (int sp = 0; sp < 64; ++sp) {
            if (rs->ready.load(std::memory_order_acquire)) goto done;
            _mm_pause();
        }
        {
            std::unique_lock<std::mutex> lk(wait_mu);
            while (!rs->ready.load(std::memory_order_acquire)) {
                ready_cv.wait_for(lk, std::chrono::milliseconds(1), [&] {
                    return rs->ready.load(std::memory_order_acquire);
                });
            }
        }
    done:
        stat_wait_ns_prefill.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        waiters.fetch_sub(1, std::memory_order_acq_rel);
    }

    // Shared helper: classify & dispatch decode top-K misses in phase-first order (UP -> GATE -> DOWN).
    // Called either early right after router top-K (before ffn_shexp!) or on first mul_mat_id op.
    void dispatch_decode_layer_experts(
            LayerState & L,
            const std::vector<int> & active_ids,
            int first_slice_idx,
            std::vector<int> * hits_ready_out,
            std::vector<int> * pf_inflight_out,
            std::vector<int> * demand_misses_out) {
        L.active_experts = active_ids;
        L.pending_promotions.clear();
        L.token_clock++;
        L.pin_gen++;
        stat_decode_layers.fetch_add(1, std::memory_order_relaxed);

        if ((L.token_clock % LFU_DECAY_STEPS) == 0) {
            for (int e = 0; e < L.n_experts; ++e) {
                L.lfu_freq[e] *= 0.5f;
            }
        }

        std::vector<std::pair<int, Slot *>> miss_slots;
        {
            std::lock_guard<std::mutex> clk(cache_mu);
            // Pass 1: pin all cached main hits first
            for (int e : L.active_experts) {
                L.lfu_freq[e] += 1.0f;
                L.last_use[e] = L.token_clock;
                if (!L.profile_counts.empty()) L.profile_counts[e] += 1ULL;
                int sidx = L.expert_to_slot[e];
                if (sidx >= 0) {
                    L.slots[sidx]->pin_gen = L.pin_gen;
                }
            }

            // Pass 2: classify hits, staging hits, and demand misses
            int layer_lookups = 0;
            int layer_hit_or_pf = 0;
            for (int e : L.active_experts) {
                stat_decode_lookups.fetch_add(1, std::memory_order_relaxed);
                layer_lookups++;
                int sidx = L.expert_to_slot[e];
                if (sidx >= 0) {
                    Slot * s = L.slots[sidx];
                    L.active_slot_map[e] = s;
                    stat_decode_hits.fetch_add(1, std::memory_order_relaxed);
                    layer_hit_or_pf++;
                    if (hits_ready_out && pf_inflight_out) {
                        if (s->slice_ready[first_slice_idx].load(std::memory_order_acquire)) {
                            hits_ready_out->push_back(e);
                        } else {
                            pf_inflight_out->push_back(e);
                        }
                    }
                    continue;
                }

                // Check global staging slots for Naive0.5L hit!
                Slot * found_stg = nullptr;
                for (int si = 0; si < N_STAGING_SLOTS; ++si) {
                    Slot * cand = staging_slots[si];
                    if (cand->owner_layer == L.layer_idx && cand->expert_id == e) {
                        found_stg = cand;
                        break;
                    }
                }

                if (found_stg) {
                    found_stg->pinned    = true;
                    L.active_slot_map[e] = found_stg;
                    L.pending_promotions.emplace_back(e, found_stg);
                    stat_pf_hits.fetch_add(1, std::memory_order_relaxed);
                    layer_hit_or_pf++;
                    if (found_stg->slice_ready[first_slice_idx].load(std::memory_order_acquire)) {
                        stat_pf_ontime.fetch_add(1, std::memory_order_relaxed);
                        if (hits_ready_out) hits_ready_out->push_back(e);
                    } else {
                        stat_pf_late.fetch_add(1, std::memory_order_relaxed);
                        if (pf_inflight_out) pf_inflight_out->push_back(e);
                    }
                    continue;
                }

                // True demand miss
                stat_decode_misses.fetch_add(1, std::memory_order_relaxed);
                Slot * bypass_stg = nullptr;
                if (!should_admit_locked(L, e)) {
                    for (int pass = 0; pass < 2 && !bypass_stg; ++pass) {
                        for (int si = 0; si < N_STAGING_SLOTS; ++si) {
                            Slot * cand = staging_slots[si];
                            if (cand->pinned || cand->inflight_slices.load(std::memory_order_acquire) != 0) continue;
                            if (pass == 0 && cand->owner_layer >= 0) continue; // prefer completely unused staging slots
                            if (pass == 1 && cand->owner_layer == L.layer_idx + 1) continue; // never clobber next-layer prefetch!
                            bool fits = true;
                            for (int sl = 0; sl < L.n_slices; ++sl) {
                                if (cand->slice_alloc[sl] < L.slice_alloc[sl]) { fits = false; break; }
                            }
                            if (fits) {
                                bypass_stg = cand;
                                break;
                            }
                        }
                    }
                }
                if (bypass_stg) {
                    bypass_stg->pinned      = true;
                    bypass_stg->owner_layer = L.layer_idx;
                    bypass_stg->expert_id   = e;
                    bypass_stg->pin_gen     = L.pin_gen;
                    bypass_stg->inflight_slices.store(L.n_slices, std::memory_order_release);
                    for (int sl = 0; sl < L.n_slices; ++sl) {
                        bypass_stg->slice_ready[sl].store(false, std::memory_order_release);
                        bypass_stg->slice_repacked[sl].store(false, std::memory_order_release);
                    }
                    L.active_slot_map[e] = bypass_stg;
                    L.pending_promotions.emplace_back(e, bypass_stg);
                    stat_admit_bypass.fetch_add(1, std::memory_order_relaxed);
                    if (demand_misses_out) demand_misses_out->push_back(e);
                    miss_slots.emplace_back(e, bypass_stg);
                    continue;
                }

                Slot * victim = pick_victim_locked(L);
                if (!victim) {
                    std::fprintf(stderr, "[moe-ssd] FATAL no victim slot in layer %d\n", L.layer_idx);
                    std::abort();
                }
                int v_idx = slot_index_in_layer(L, victim);
                victim->expert_id = e;
                victim->pin_gen   = L.pin_gen;
                victim->inflight_slices.store(L.n_slices, std::memory_order_release);
                for (int sl = 0; sl < L.n_slices; ++sl) {
                    victim->slice_ready[sl].store(false, std::memory_order_release);
                    victim->slice_repacked[sl].store(false, std::memory_order_release);
                }
                L.expert_to_slot[e]  = v_idx;
                L.active_slot_map[e] = victim;
                if (demand_misses_out) demand_misses_out->push_back(e);
                miss_slots.emplace_back(e, victim);
            }
            if (layer_lookups > 0) {
                const int cur_bps = (layer_hit_or_pf * 10000) / layer_lookups;
                const int old_bps = recent_hit_ema_bps.load(std::memory_order_relaxed);
                const int new_bps = (old_bps * 96 + cur_bps * 4) / 100;
                recent_hit_ema_bps.store(new_bps, std::memory_order_relaxed);
            }
        }

        // PHASE-FIRST DISPATCH: UP -> GATE -> DOWN across all missed experts!
        if (!miss_slots.empty()) {
            int phase_slices[MAX_SLICES];
            int n_ph = 0;
            if (first_slice_idx >= 0 && first_slice_idx < L.n_slices) {
                phase_slices[n_ph++] = first_slice_idx;
            }
            const int other_roles[4] = {
                GGML_MOE_SSD_ROLE_GATE, GGML_MOE_SSD_ROLE_GATE_UP,
                GGML_MOE_SSD_ROLE_UP, GGML_MOE_SSD_ROLE_DOWN
            };
            for (int r = 0; r < 4; ++r) {
                int s = L.role_to_slice[other_roles[r]];
                if (s >= 0 && s != first_slice_idx) {
                    phase_slices[n_ph++] = s;
                }
            }

            int n_pushed = 0;
            {
                std::lock_guard<std::mutex> ilk(io_mu);
                for (int pi = 0; pi < n_ph; ++pi) {
                    int s = phase_slices[pi];
                    for (auto & [e, slot] : miss_slots) {
                        demand_q.push_back(QueuedSlice{L.layer_idx, e, s, slot, /*is_bg=*/false, /*is_prefill_warm=*/false});
                        n_pushed++;
                    }
                }
            }
            // Wake all IOCP workers in parallel (zero ReadFile() stalls on compute ith==0!)
            kick_workers(n_pushed);
        }
    }

    void dump_profile_if_requested() {
        if (profile_dump_path.empty() || !finalized) return;
        const std::string tmp_path = profile_dump_path + ".tmp";
        FILE * fp = std::fopen(tmp_path.c_str(), "w");
        if (!fp) {
            std::fprintf(stderr, "[moe-ssd] WARN: failed to open profile dump path '%s'\n", tmp_path.c_str());
            return;
        }
        int n_written_layers = 0;
        int max_exp = 0;
        for (const auto & L : layers) {
            if (L.n_slices > 0) {
                n_written_layers++;
                max_exp = std::max(max_exp, L.n_experts);
            }
        }
        std::fprintf(fp, "MNEME_PROF_V1 %d %d\n", n_written_layers, max_exp);  // file-format magic, unchanged since v5
        for (const auto & L : layers) {
            if (L.n_slices == 0 || L.profile_counts.empty()) continue;
            std::vector<std::pair<uint64_t, int>> ranked;
            ranked.reserve((size_t) L.n_experts);
            for (int e = 0; e < L.n_experts; ++e) {
                if (L.profile_counts[e] > 0) ranked.emplace_back(L.profile_counts[e], e);
            }
            std::sort(ranked.begin(), ranked.end(),
                      [](const auto & a, const auto & b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
            std::fprintf(fp, "L %d %d %zu", L.layer_idx, L.n_experts, ranked.size());
            for (const auto & kv : ranked) {
                std::fprintf(fp, " %d:%llu", kv.second, (unsigned long long) kv.first);
            }
            std::fprintf(fp, "\n");
        }
        std::fclose(fp);
        MoveFileExA(tmp_path.c_str(), profile_dump_path.c_str(), MOVEFILE_REPLACE_EXISTING);
        std::fprintf(stderr, "[moe-ssd] PROFILE dumped (%d layers) -> %s\n", n_written_layers, profile_dump_path.c_str());
    }

    void load_profile_and_prepin() {
        if (profile_load_path.empty()) return;
        FILE * fp = std::fopen(profile_load_path.c_str(), "r");
        if (!fp) {
            std::fprintf(stderr, "[moe-ssd] WARN: profile file not found: %s\n", profile_load_path.c_str());
            return;
        }
        char header[64] = {};
        int hdr_layers = 0, hdr_max_exp = 0;
        if (std::fscanf(fp, "%63s %d %d", header, &hdr_layers, &hdr_max_exp) != 3 ||
            (std::strcmp(header, "MNEME_PROF_V1") != 0 && std::strcmp(header, "MNEMO_PROF_V1") != 0)) {
            std::fprintf(stderr, "[moe-ssd] WARN: invalid profile header in %s\n", profile_load_path.c_str());
            std::fclose(fp);
            return;
        }

        struct PinRead {
            int      file_idx;
            uint64_t file_off;
            QueuedSlice qs;
            uint64_t aligned_len;
        };
        std::vector<PinRead> reads;
        int total_experts_pinned = 0;
        uint64_t total_bytes = 0;

        char tag[16] = {};
        while (std::fscanf(fp, "%15s", tag) == 1) {
            if (std::strcmp(tag, "L") != 0) break;
            int il = -1, n_exp = 0, n_items = 0;
            if (std::fscanf(fp, "%d %d %d", &il, &n_exp, &n_items) != 3) break;
            std::vector<std::pair<int, uint64_t>> pairs;
            pairs.reserve((size_t) std::max(0, n_items));
            for (int k = 0; k < n_items; ++k) {
                int eid = -1;
                unsigned long long cnt = 0;
                if (std::fscanf(fp, " %d:%llu", &eid, &cnt) != 2) break;
                pairs.emplace_back(eid, (uint64_t) cnt);
            }
            if (il < 0 || il >= (int) layers.size()) continue;
            LayerState & L = layers[il];
            if (L.n_slices == 0 || L.n_experts != n_exp || L.cap <= 0) continue;

            uint64_t max_cnt = 1;
            for (const auto & kv : pairs) {
                if (kv.second > max_cnt) max_cnt = kv.second;
            }
            int slot_i = 0;
            for (const auto & kv : pairs) {
                if (slot_i >= L.cap) break;
                int e = kv.first;
                if (e < 0 || e >= L.n_experts || L.expert_to_slot[e] >= 0) continue;
                Slot * s = L.slots[slot_i];
                s->owner_layer = il;
                s->expert_id   = e;
                s->inflight_slices.store(L.n_slices, std::memory_order_release);
                for (int sl = 0; sl < L.n_slices; ++sl) {
                    s->slice_ready[sl].store(false, std::memory_order_release);
                    s->slice_repacked[sl].store(false, std::memory_order_release);
                    uint64_t raw_off = L.slice_base_off[sl] + (uint64_t) e * L.slice_exp_bytes[sl];
                    uint64_t al_off  = raw_off & ~(ALIGN_4K - 1ULL);
                    uint64_t al_len  = pad_4k((raw_off - al_off) + L.slice_exp_bytes[sl]);
                    reads.push_back(PinRead{
                        L.slice_file_idx[sl],
                        al_off,
                        QueuedSlice{il, e, sl, s, /*is_bg=*/false, /*is_prefill_warm=*/false, /*is_profile_warm=*/true},
                        al_len
                    });
                    total_bytes += al_len;
                }
                L.expert_to_slot[e] = slot_i;
                L.lfu_freq[e]       = 0.75f + 2.25f * ((float) kv.second / (float) max_cnt);
                L.last_use[e]       = 0;
                slot_i++;
                total_experts_pinned++;
            }
            if (slot_i > 0) {
                L.prefill_warm_planned = true;
            }
        }
        std::fclose(fp);
        if (reads.empty()) return;

        // Sort strictly by (file_idx, file_off) to stream sequentially from NVMe at peak bandwidth!
        std::sort(reads.begin(), reads.end(), [](const PinRead & a, const PinRead & b) {
            if (a.file_idx != b.file_idx) return a.file_idx < b.file_idx;
            return a.file_off < b.file_off;
        });

        const uint64_t t0 = now_ns();
        const int saved_qd = max_inflight_slices;
        max_inflight_slices = std::max(saved_qd, 16);
        {
            std::lock_guard<std::mutex> ilk(io_mu);
            for (const auto & r : reads) {
                demand_q.push_back(r.qs);
            }
        }
        kick_workers(N_IO_WORKERS);
        drain_all_io(60000);
        max_inflight_slices = saved_qd;
        const double ms = (double) (now_ns() - t0) / 1e6;
        const double mib = (double) total_bytes / (1024.0 * 1024.0);
        const double gbs = (ms > 0.0) ? ((double) total_bytes / (ms * 1e6)) : 0.0;
        std::fprintf(stderr,
                     "[moe-ssd] PROFILE pre-pinned %d experts (%.1f MiB) in %.1f ms (%.2f GB/s) from %s\n",
                     total_experts_pinned, mib, ms, gbs, profile_load_path.c_str());
    }

    void drain_all_io(int max_wait_ms = 500) {
        const uint64_t t0 = now_ns();
        while (true) {
            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                busy = (inflight_demand_slices > 0 || inflight_bg_slices > 0 || !demand_q.empty() || !bg_q.empty());
            }
            for (int r = 0; r < N_PREFILL_RING; ++r) {
                if (prefill_ring[r].inflight.load(std::memory_order_acquire) > 0) busy = true;
            }
            if (!busy) break;
            if ((int) ((now_ns() - t0) / 1000000ULL) >= max_wait_ms) {
                // F5 safety guard: avoid infinite loop in DLL_PROCESS_DETACH if ExitProcess killed workers!
                for (HANDLE h : file_handles) {
                    if (h && h != INVALID_HANDLE_VALUE) CancelIoEx(h, nullptr);
                }
                for (HANDLE h : mirror_handles) {
                    if (h && h != INVALID_HANDLE_VALUE) CancelIoEx(h, nullptr);
                }
                break;
            }
            Sleep(1);
        }
    }

    void shutdown_and_clear() {
        if (worker_running.load()) {
            drain_all_io();
            for (size_t i = 0; i < workers.size(); ++i) {
                PostQueuedCompletionStatus(h_iocp, 0, IOCP_KEY_STOP, nullptr);
            }
            for (auto & t : workers) {
                if (t.joinable()) t.join();
            }
            workers.clear();
            worker_running.store(false);
        }
        if (h_iocp) {
            CloseHandle(h_iocp);
            h_iocp = nullptr;
        }
        for (HANDLE h : file_handles) {
            if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        for (HANDLE h : mirror_handles) {
            if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        mirror_handles.clear();
        file_handles.clear();
        file_paths.clear();

        if (slab_main)    { VirtualFree(slab_main,    0, MEM_RELEASE); slab_main    = nullptr; slab_main_sz = 0; }
        if (slab_stg)     { VirtualFree(slab_stg,     0, MEM_RELEASE); slab_stg     = nullptr; slab_stg_sz  = 0; }
        if (slab_pf_ring) { VirtualFree(slab_pf_ring, 0, MEM_RELEASE); slab_pf_ring = nullptr; slab_pf_sz   = 0; }

        all_slots.clear();
        for (int s = 0; s < N_STAGING_SLOTS; ++s) staging_slots[s] = nullptr;
        layers.clear();
        tensor_map.clear();
        attn_norm_to_layer.clear();
        demand_q.clear();
        bg_q.clear();
        inflight_demand_slices = 0;
        inflight_bg_slices     = 0;
        finalized              = false;
        gpu_hybrid             = false;
    }
};

static Engine g_eng;

static void moe_ssd_atexit() {
    if (g_eng.trace_fp) { std::fclose(g_eng.trace_fp); g_eng.trace_fp = nullptr; }
    g_eng.dump_profile_if_requested();
    ggml_moe_ssd_print_stats();
    g_eng.shutdown_and_clear();
}

} // namespace

extern "C" {

bool ggml_moe_ssd_is_enabled(void) {
    g_eng.init_env();
    return g_eng.budget_mb != 0;
}

bool ggml_moe_ssd_is_active(void) {
    return g_eng.finalized;
}

void ggml_moe_ssd_set_budget_mb(int64_t budget_mb) {
    g_eng.cli_budget_set = true;
    g_eng.budget_mb      = budget_mb;
}

void ggml_moe_ssd_set_prefetch(bool enable) {
    g_eng.cli_prefetch_set = true;
    g_eng.prefetch_enable  = enable;
}

void ggml_moe_ssd_set_stats(bool enable) {
    g_eng.cli_stats_set = true;
    g_eng.print_stats   = enable;
}

void ggml_moe_ssd_set_repack_enable(bool enable) {
    g_eng.cli_repack_set = true;
    g_eng.repack_enable  = enable;
}

void ggml_moe_ssd_set_repack_fn(ggml_moe_ssd_repack_fn fn) {
    g_eng.repack_fn = fn;
}

void ggml_moe_ssd_reset(void) {
    g_eng.init_env();
    g_eng.shutdown_and_clear();
    g_eng.stat_decode_layers   = 0;
    g_eng.stat_decode_lookups  = 0;
    g_eng.stat_decode_hits     = 0;
    g_eng.stat_decode_misses   = 0;
    g_eng.stat_pf_issued       = 0;
    g_eng.stat_pf_hits         = 0;
    g_eng.stat_pf_ontime       = 0;
    g_eng.stat_pf_late         = 0;
    g_eng.stat_bytes_demand    = 0;
    g_eng.stat_bytes_pf        = 0;
    g_eng.stat_bytes_prefill   = 0;
    g_eng.stat_wait_ns_decode  = 0;
    g_eng.stat_wait_ns_prefill = 0;
    g_eng.stat_t_early_ns      = 0;
    g_eng.stat_t_prep_ns       = 0;
    g_eng.stat_t_fin_ns        = 0;
    g_eng.stat_t_readfile_ns      = 0;
    g_eng.stat_early_calls        = 0;
    g_eng.stat_repacked_slices    = 0;
    g_eng.stat_admit_bypass       = 0;
    g_eng.stat_batch_decode_steps = 0;
    g_eng.stat_decode_tokens_sum  = 0;
    g_eng.stat_last_live_tok      = 0;
    g_eng.stat_first_role         = -1;
    g_eng.recent_hit_ema_bps      = 10000;
    g_eng.first_moe_layer         = -1;
    g_eng.n_moe_layers_active     = 0;
}

void ggml_moe_ssd_register_expert_tensor(
        const struct ggml_tensor * tensor,
        int layer_idx,
        int role,
        const char * file_path,
        uint64_t abs_offset,
        uint64_t single_exp_bytes,
        int n_experts) {
    if (!tensor || layer_idx < 0 || role < 0 || role >= MAX_SLICES) return;
    int fidx = g_eng.get_or_add_file(file_path);

    LayerState & L = g_eng.ensure_layer(layer_idx);
    L.n_experts = n_experts;
    int sidx = L.role_to_slice[role];
    if (sidx < 0) {
        sidx = L.n_slices++;
        L.role_to_slice[role] = sidx;
        L.all_roles_mask |= (1u << role);
    }
    L.slice_file_idx[sidx]  = fidx;
    L.slice_base_off[sidx]  = abs_offset;
    L.slice_exp_bytes[sidx] = single_exp_bytes;
    L.slice_alloc[sidx]     = pad_4k(ALIGN_4K + single_exp_bytes);
    L.slice_type[sidx]      = (int) tensor->type;
    L.slice_ne0[sidx]       = tensor->ne[0];
    L.slice_ne1[sidx]       = tensor->ne[1];

    TensorMeta tm;
    tm.layer_idx = layer_idx;
    tm.role      = role;
    tm.slice_idx = sidx;
    tm.file_idx  = fidx;
    tm.abs_off   = abs_offset;
    tm.exp_bytes = single_exp_bytes;
    tm.n_experts = n_experts;
    g_eng.tensor_map[tensor] = tm;
}

void ggml_moe_ssd_register_router(int layer_idx, const struct ggml_tensor * gate_inp) {
    if (layer_idx < 0 || !gate_inp) return;
    g_eng.ensure_layer(layer_idx).gate_inp = gate_inp;
}

void ggml_moe_ssd_register_router_bias(int layer_idx, const struct ggml_tensor * exp_probs_b) {
    if (layer_idx < 0 || !exp_probs_b) return;
    g_eng.ensure_layer(layer_idx).exp_probs_b = exp_probs_b;
}

void ggml_moe_ssd_register_attn_norm(int layer_idx, const struct ggml_tensor * attn_norm) {
    if (layer_idx < 0 || !attn_norm) return;
    g_eng.ensure_layer(layer_idx).attn_norm = attn_norm;
    g_eng.attn_norm_to_layer[attn_norm]     = layer_idx;
}

void ggml_moe_ssd_register_post_norm(int layer_idx, const struct ggml_tensor * post_norm) {
    if (layer_idx < 0 || !post_norm) return;
    g_eng.ensure_layer(layer_idx).post_norm = post_norm;
}

void ggml_moe_ssd_set_host_router(int layer_idx, const float * gate_inp_f32, size_t n_floats) {
    if (layer_idx < 0 || !gate_inp_f32 || n_floats == 0) return;
    LayerState & L = g_eng.ensure_layer(layer_idx);
    // Symmetric per-row INT8 quantization (4x smaller RAM & 4x less DDR4 bandwidth during Naive1L prefetch!)
    const int hidden = (L.gate_inp && L.gate_inp->ne[0] > 0) ? (int) L.gate_inp->ne[0] : 0;
    const int n_exp  = (hidden > 0) ? (int) (n_floats / (size_t) hidden) : 0;
    if (hidden > 0 && n_exp > 0 && (size_t) hidden * (size_t) n_exp == n_floats) {
        L.host_gate_inp_i8.resize(n_floats);
        L.host_gate_scales.resize(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            const float * row = gate_inp_f32 + (size_t) e * hidden;
            int8_t *      dst = L.host_gate_inp_i8.data() + (size_t) e * hidden;
            float amax = 0.0f;
            for (int i = 0; i < hidden; ++i) {
                float a = std::fabs(row[i]);
                if (a > amax) amax = a;
            }
            const float scale     = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            const float inv_scale = amax > 0.0f ? (127.0f / amax) : 0.0f;
            L.host_gate_scales[e] = scale;
            for (int i = 0; i < hidden; ++i) {
                int q = (int) std::lrintf(row[i] * inv_scale);
                dst[i] = (int8_t) std::max(-127, std::min(127, q));
            }
        }
    }
    g_eng.gpu_hybrid = true;
}

void ggml_moe_ssd_set_host_post_norm(int layer_idx, const float * post_norm_f32, size_t n_floats) {
    if (layer_idx < 0 || !post_norm_f32 || n_floats == 0) return;
    g_eng.ensure_layer(layer_idx).host_post_norm.assign(post_norm_f32, post_norm_f32 + n_floats);
    g_eng.gpu_hybrid = true;
}

void ggml_moe_ssd_finalize(void) {
    if (!ggml_moe_ssd_is_enabled() || g_eng.layers.empty() || g_eng.finalized) return;

    g_eng.h_iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, N_IO_WORKERS);
    if (!g_eng.h_iocp) {
        std::fprintf(stderr, "[moe-ssd] FATAL CreateIoCompletionPort failed err=%lu\n", GetLastError());
        std::abort();
    }
    g_eng.file_handles.resize(g_eng.file_paths.size(), INVALID_HANDLE_VALUE);
    for (size_t i = 0; i < g_eng.file_paths.size(); ++i) {
        DWORD open_err = 0;
        HANDLE h = Engine::open_direct_io_file_utf8(g_eng.file_paths[i], &open_err);
        if (h == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "[moe-ssd] FATAL CreateFileW(%s) failed err=%lu\n",
                         g_eng.file_paths[i].c_str(), open_err ? open_err : GetLastError());
            std::abort();
        }
        if (!CreateIoCompletionPort(h, g_eng.h_iocp, IOCP_KEY_IO_DONE, 0)) {
            std::fprintf(stderr, "[moe-ssd] FATAL attach IOCP failed err=%lu\n", GetLastError());
            std::abort();
        }
        g_eng.file_handles[i] = h;
    }

    // mnemonic v8.1 dual-drive reads: LLAMA_MOE_SSD_MIRROR_DIR holds byte-identical copies of the model files on a second
    // drive; LLAMA_MOE_SSD_MIRROR_FRAC (0..1, default 0.5) of the expert slices are read from there, spread by a hash of
    // (layer, expert, slice) so both drives serve every layer in parallel. A copy whose size differs is ignored.
    g_eng.mirror_handles.assign(g_eng.file_paths.size(), INVALID_HANDLE_VALUE);
    g_eng.mirror_ranges.assign(g_eng.file_paths.size(), {});
    if (const char * md = std::getenv("LLAMA_MOE_SSD_MIRROR_DIR")) {
        if (md[0] != '\0') {
            if (const char * mf = std::getenv("LLAMA_MOE_SSD_MIRROR_FRAC")) {
                g_eng.mirror_permille = std::clamp((int) std::lround(std::atof(mf) * 1000.0), 0, 1000);
            }
            int n_ok = 0, n_partial = 0;
            uint64_t partial_bytes = 0;
            for (size_t i = 0; i < g_eng.file_paths.size(); ++i) {
                const std::string & src = g_eng.file_paths[i];
                size_t slash = src.find_last_of("\\/");
                std::string mpath = std::string(md) + "\\" + (slash == std::string::npos ? src : src.substr(slash + 1));
                WIN32_FILE_ATTRIBUTE_DATA a{}, b{};
                if (!GetFileAttributesExA(src.c_str(), GetFileExInfoStandard, &a) ||
                    !GetFileAttributesExA(mpath.c_str(), GetFileExInfoStandard, &b) ||
                    a.nFileSizeHigh != b.nFileSizeHigh || a.nFileSizeLow != b.nFileSizeLow) {
                    std::fprintf(stderr, "[moe-ssd] mirror: no identical copy of %s in %s\n", src.c_str(), md);
                    continue;
                }
                // a copy older than the model file is of an earlier download of it
                if (CompareFileTime(&b.ftLastWriteTime, &a.ftLastWriteTime) < 0) {
                    std::fprintf(stderr, "[moe-ssd] mirror: %s is older than the model file, not used\n", mpath.c_str());
                    continue;
                }
                // a sparse copy (the second-drive accelerator) holds only some slices: list what it holds
                const uint64_t fsize = ((uint64_t) a.nFileSizeHigh << 32) | a.nFileSizeLow;
                std::vector<std::pair<uint64_t, uint64_t>> rg;
                if ((b.dwFileAttributes & FILE_ATTRIBUTE_SPARSE_FILE) != 0) {
                    if (!Engine::query_allocated_ranges(mpath, fsize, rg)) {
                        std::fprintf(stderr, "[moe-ssd] mirror: cannot list the ranges of %s, not used\n", mpath.c_str());
                        continue;
                    }
                    // a sparse copy with no hole cannot tell its copied bytes from zeros that were written to extend it
                    if (rg.empty() || (rg.size() == 1 && rg[0].first == 0 && rg[0].second >= fsize)) {
                        std::fprintf(stderr, "[moe-ssd] mirror: %s is sparse but %s, not used\n", mpath.c_str(),
                                     rg.empty() ? "empty" : "has no hole");
                        continue;
                    }
                }
                DWORD open_err = 0;
                HANDLE h = Engine::open_direct_io_file_utf8(mpath, &open_err);
                if (h == INVALID_HANDLE_VALUE) continue;
                if (!CreateIoCompletionPort(h, g_eng.h_iocp, IOCP_KEY_IO_DONE, 0)) { CloseHandle(h); continue; }
                g_eng.mirror_handles[i] = h;
                uint64_t held = 0;
                for (const auto & r : rg) held += r.second - r.first;
                if (!rg.empty()) {
                    n_partial++;
                    partial_bytes += held;
                }
                g_eng.mirror_ranges[i] = std::move(rg);
                n_ok++;
            }
            std::fprintf(stderr, "[moe-ssd] mirror: %d/%zu files in %s (%d partial, %.2f GiB of slices), %.0f%% of slice reads of a whole copy go there\n",
                         n_ok, g_eng.file_paths.size(), md, n_partial, partial_bytes / 1073741824.0, g_eng.mirror_permille / 10.0);
        }
    }

    int      n_moe_layers                = 0;
    uint64_t sum_slot_stride             = 0;
    uint64_t max_slice_alloc[MAX_SLICES] = {0, 0, 0, 0};
    uint64_t max_single_slice            = 0;
    int      max_n_experts               = 0;

    g_eng.first_moe_layer = -1;
    for (auto & L : g_eng.layers) {
        if (L.n_slices == 0) continue;
        if (g_eng.first_moe_layer < 0) g_eng.first_moe_layer = L.layer_idx;
        n_moe_layers++;
        L.slot_stride = 0;
        for (int s = 0; s < L.n_slices; ++s) {
            L.slot_stride += L.slice_alloc[s];
            max_slice_alloc[s] = std::max(max_slice_alloc[s], L.slice_alloc[s]);
            max_single_slice   = std::max(max_single_slice, L.slice_alloc[s]);
        }
        sum_slot_stride += L.slot_stride;
        max_n_experts = std::max(max_n_experts, L.n_experts);
    }
    if (n_moe_layers == 0) return;
    g_eng.n_moe_layers_active = n_moe_layers;

    uint64_t stg_stride = 0;
    for (int s = 0; s < MAX_SLICES; ++s) stg_stride += max_slice_alloc[s];
    g_eng.slab_stg_sz = (size_t) stg_stride * N_STAGING_SLOTS;
    g_eng.slab_stg    = VirtualAlloc(nullptr, g_eng.slab_stg_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!g_eng.slab_stg) std::abort();

    g_eng.slab_pf_sz   = (size_t) max_single_slice * N_PREFILL_RING;
    g_eng.slab_pf_ring = VirtualAlloc(nullptr, g_eng.slab_pf_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!g_eng.slab_pf_ring) std::abort();

    for (int r = 0; r < N_PREFILL_RING; ++r) {
        g_eng.prefill_ring[r].buf   = (uint8_t *) g_eng.slab_pf_ring + (size_t) r * max_single_slice;
        g_eng.prefill_ring[r].alloc = max_single_slice;
    }

    int64_t resolved_budget_mb = g_eng.budget_mb;
    const uint64_t max_model_pool_bytes = (uint64_t) max_n_experts * sum_slot_stride + g_eng.slab_stg_sz + g_eng.slab_pf_sz;
    if (resolved_budget_mb < 0) {
        // AUTO safe RAM sizing: query live AvailPhys AFTER non-routed weights are already loaded,
        // leaving ~2200 MiB headroom for KV cache + compute scratchpad + Windows OS (zero Memory Compression!).
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        const int64_t avail_mb     = (int64_t) (ms.ullAvailPhys / (1024ULL * 1024ULL));
        const int64_t max_model_mb = (int64_t) ((max_model_pool_bytes + 1024ULL * 1024ULL - 1) / (1024ULL * 1024ULL));
        resolved_budget_mb = std::max<int64_t>(750, std::min<int64_t>(avail_mb - 2200, max_model_mb));
        std::fprintf(stderr,
                     "[moe-ssd] AUTO budget: avail_phys=%lld MiB (post non-routed load) - 2200 MiB reserve -> %lld MiB\n",
                     (long long) avail_mb, (long long) resolved_budget_mb);
    }

    const uint64_t total_budget_bytes = (uint64_t) resolved_budget_mb * 1024ULL * 1024ULL;
    const uint64_t overhead_bytes     = g_eng.slab_stg_sz + g_eng.slab_pf_sz;
    const uint64_t main_budget_bytes  = total_budget_bytes > overhead_bytes ? (total_budget_bytes - overhead_bytes) : 0;

    int slots_per_layer = (int) (main_budget_bytes / sum_slot_stride);
    slots_per_layer     = std::max(18, std::min(slots_per_layer, max_n_experts));

    g_eng.slab_main_sz = (size_t) slots_per_layer * (size_t) sum_slot_stride;
    g_eng.slab_main    = VirtualAlloc(nullptr, g_eng.slab_main_sz, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!g_eng.slab_main) std::abort();

    // Pre-touch all VirtualAlloc pages once so zero demand-zero page faults occur during Direct I/O DMA!
    pretouch_pages(g_eng.slab_stg,     g_eng.slab_stg_sz);
    pretouch_pages(g_eng.slab_pf_ring, g_eng.slab_pf_sz);
    pretouch_pages(g_eng.slab_main,    g_eng.slab_main_sz);

    uint8_t * stg_cur = (uint8_t *) g_eng.slab_stg;
    // Find the first MoE layer's slice_alloc as the common size-class so staging slots 0..5
    // can O(1) zero-copy swap with 92.5% of layers, while slots 6..7 hold max_slice_alloc!
    uint64_t common_slice_alloc[MAX_SLICES] = {0, 0, 0, 0};
    for (const auto & L : g_eng.layers) {
        if (L.n_slices > 0) {
            for (int s = 0; s < L.n_slices; ++s) common_slice_alloc[s] = L.slice_alloc[s];
            break;
        }
    }
    for (int i = 0; i < N_STAGING_SLOTS; ++i) {
        auto sp        = std::make_unique<Slot>();
        sp->is_staging = true;
        uint8_t * p    = stg_cur;
        const bool use_common = (i < N_STAGING_SLOTS / 2);
        for (int s = 0; s < MAX_SLICES; ++s) {
            sp->slice_buf[s]   = p;
            sp->slice_alloc[s] = (use_common && common_slice_alloc[s] > 0) ? common_slice_alloc[s] : max_slice_alloc[s];
            p += max_slice_alloc[s]; // stride stays max_slice_alloc so pointer math never overlaps!
        }
        g_eng.staging_slots[i] = sp.get();
        g_eng.all_slots.push_back(std::move(sp));
        stg_cur += stg_stride;
    }

    uint8_t * main_cur = (uint8_t *) g_eng.slab_main;
    for (auto & L : g_eng.layers) {
        if (L.n_slices == 0) continue;
        L.cap = std::min(slots_per_layer, L.n_experts);
        L.slots.reserve(L.cap);
        L.expert_to_slot.assign(L.n_experts, -1);
        L.lfu_freq.assign(L.n_experts, 0.0f);
        L.last_use.assign(L.n_experts, 0);
        L.profile_counts.assign(L.n_experts, 0ULL);
        L.active_slot_map.assign(L.n_experts, nullptr);
        for (int i = 0; i < L.cap; ++i) {
            auto sp         = std::make_unique<Slot>();
            sp->owner_layer = L.layer_idx;
            sp->is_staging  = false;
            uint8_t * p     = main_cur;
            for (int s = 0; s < L.n_slices; ++s) {
                sp->slice_buf[s]   = p;
                sp->slice_alloc[s] = L.slice_alloc[s];
                p += L.slice_alloc[s];
            }
            L.slots.push_back(sp.get());
            g_eng.all_slots.push_back(std::move(sp));
            main_cur += L.slot_stride;
        }
    }

    g_eng.op_order.resize(max_n_experts);
    g_eng.op_is_ring_miss.resize(max_n_experts);
    g_eng.op_slot_for_expert.assign(max_n_experts, nullptr);

    bool has_router_bias = false;
    for (const auto & L : g_eng.layers) {
        if (L.exp_probs_b != nullptr) { has_router_bias = true; break; }
    }
    const double cache_pct = 100.0 * (double) slots_per_layer / std::max(1, max_n_experts);
    // Auto-profiler (mnemo v5.4): zero-config optimal prefetch selection by GGUF architecture!
    //  - Sigmoid+bias fast-layer MoE (MiniCPM5, 160 experts top-16): Naive1L (k=8, m=2, RA~1.1x)
    //  - Small-expert fast-conv MoE (LFM2.5 <=128 experts): Naive1L (batch_decode enabled!)
    //  - Heavy-attention large-expert MoE (Qwen3-Next 512 / Qwen3.6 256): Naive0.5L (k=3..4)
    g_eng.pf_k_effective   = g_eng.pf_k_override > 0 ? g_eng.pf_k_override : (has_router_bias ? 8 : (cache_pct >= 20.0 ? 3 : 4));
    g_eng.use_1l_prefetch  = (g_eng.pf_1l_override >= 0) ? (g_eng.pf_1l_override != 0)
                                                         : (g_eng.gpu_hybrid || has_router_bias || max_n_experts <= 128 || g_eng.attn_norm_to_layer.empty());

    g_eng.worker_running.store(true);
    g_eng.workers.reserve(N_IO_WORKERS);
    for (int wi = 0; wi < N_IO_WORKERS; ++wi) {
        g_eng.workers.emplace_back([] { g_eng.worker_loop(); });
    }
    g_eng.finalized = true;
    g_eng.load_profile_and_prepin();

    if (!g_eng.atexit_reg) {
        g_eng.atexit_reg = true;
        std::atexit(moe_ssd_atexit);
    }

    const double total_mib = (g_eng.slab_main_sz + g_eng.slab_stg_sz + g_eng.slab_pf_sz) / (1024.0 * 1024.0);
    std::fprintf(stderr,
                 "[moe-ssd] v5 (mnemo) ACTIVE (%s): layers=%d experts=%d slots/layer=%d (%.1f%%) | VirtualAlloc=%.1f MiB "
                 "(main=%.1f + stg=%.1f + ring=%.1f) | slice_QD=%d (workers=%d) | repack8x8=%s | %s=%s (k=%d, hooks=%zu)\n",
                 g_eng.gpu_hybrid ? "GPU+CPU hybrid" : "CPU-only",
                 n_moe_layers, max_n_experts, slots_per_layer, cache_pct, total_mib,
                 g_eng.slab_main_sz / (1024.0 * 1024.0),
                 g_eng.slab_stg_sz / (1024.0 * 1024.0),
                 g_eng.slab_pf_sz / (1024.0 * 1024.0),
                 g_eng.max_inflight_slices, N_IO_WORKERS,
                 (g_eng.repack_enable && g_eng.repack_fn != nullptr) ? "ON" : "OFF",
                 g_eng.use_1l_prefetch ? "Naive1L" : "Naive0.5L",
                 g_eng.prefetch_enable ? "ON" : "OFF", g_eng.pf_k_effective,
                 g_eng.attn_norm_to_layer.size());
}

bool ggml_moe_ssd_has_tensor(const struct ggml_tensor * tensor) {
    if (!tensor || g_eng.tensor_map.empty()) return false;
    return g_eng.tensor_map.find(tensor) != g_eng.tensor_map.end();
}

void ggml_moe_ssd_prepare_op(
        const struct ggml_tensor * src0,
        int64_t n_tokens,
        const int64_t * matrix_row_counts,
        int n_as) {
    auto it = g_eng.tensor_map.find(src0);
    if (it == g_eng.tensor_map.end()) return;
    const uint64_t prep_t0 = now_ns();
    const TensorMeta & tm = it->second;
    LayerState &       L  = g_eng.layers[tm.layer_idx];
    int n_unique_active = 0;
    if (n_tokens > 1 && n_tokens <= 8) {
        for (int e = 0; e < n_as; ++e) {
            if (matrix_row_counts[e] > 0) n_unique_active++;
        }
    }
    const bool use_decode_path = (n_tokens == 1) ||
                                 (n_tokens <= 8 && (L.batch_decode_active || n_unique_active <= L.cap - 2));

    if (use_decode_path && L.active_role_mask == 0 && g_eng.stat_first_role.load() < 0) {
        g_eng.stat_first_role.store(tm.role);
    }

    g_eng.op_layer_idx    = tm.layer_idx;
    g_eng.op_slice_idx    = tm.slice_idx;
    g_eng.op_is_decode    = use_decode_path;
    g_eng.op_n_active     = 0;
    g_eng.op_n_misses     = 0;
    g_eng.op_needs_finish = false;

    if (use_decode_path) {
        // ---- DECODE / SPECULATIVE BATCH-DECODE PATH (1 <= n_tokens <= 8): LFU + Phase-First QD=6 ----
        const bool is_first_op = (L.active_role_mask == 0) || ((L.active_role_mask & (1u << tm.role)) != 0);
        if (is_first_op && !g_eng.trace_path.empty()) {
            if (!g_eng.trace_fp) {
                g_eng.trace_fp = std::fopen(g_eng.trace_path.c_str(), "wb");
                if (g_eng.trace_fp) std::fwrite("MTR1", 1, 4, g_eng.trace_fp);
            }
            if (g_eng.trace_fp) {
                uint16_t rec[3 + 512];
                int na = 0;
                for (int e = 0; e < n_as && na < 512; ++e) {
                    if (matrix_row_counts[e] > 0) rec[3 + na++] = (uint16_t) e;
                }
                rec[0] = (uint16_t) tm.layer_idx;
                rec[1] = (uint16_t) n_tokens;
                rec[2] = (uint16_t) na;
                if (tm.layer_idx == g_eng.first_moe_layer) std::fflush(g_eng.trace_fp);   // survive a hard kill
                std::fwrite(rec, sizeof(uint16_t), (size_t) (3 + na), g_eng.trace_fp);
            }
        }
        if (is_first_op) {
            L.batch_decode_active = (n_tokens > 1);
            g_eng.stat_decode_tokens_sum.fetch_add((uint64_t) n_tokens, std::memory_order_relaxed);
            if (n_tokens > 1) {
                g_eng.stat_batch_decode_steps.fetch_add(1, std::memory_order_relaxed);
            }
            if (tm.layer_idx == g_eng.first_moe_layer) {
                g_eng.maybe_emit_live_stats();
            }
        }

        if (is_first_op && L.pre_dispatched) {
            // Early dispatch ALREADY ran right after router top-K (before ffn_shexp!)!
            L.pre_dispatched   = false;
            L.active_role_mask = (1u << tm.role);
            std::vector<int> ready_now;
            std::vector<int> still_loading;
            for (int e : L.active_experts) {
                Slot * s = L.active_slot_map[e];
                g_eng.op_slot_for_expert[e] = s;
                if (s->slice_ready[tm.slice_idx].load(std::memory_order_acquire)) {
                    ready_now.push_back(e);
                } else {
                    still_loading.push_back(e);
                }
            }
            int pos = 0;
            for (int e : ready_now)     { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
            for (int e : still_loading) { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
            g_eng.op_n_active = pos;
        } else if (is_first_op) {
            L.active_role_mask = (1u << tm.role);
            std::vector<int> active_ids;
            for (int e = 0; e < n_as; ++e) {
                if (matrix_row_counts[e] > 0) active_ids.push_back(e);
            }
            std::vector<int> hits_ready, pf_inflight, demand_misses;
            g_eng.dispatch_decode_layer_experts(L, active_ids, tm.slice_idx, &hits_ready, &pf_inflight, &demand_misses);
            for (int e : L.active_experts) {
                g_eng.op_slot_for_expert[e] = L.active_slot_map[e];
            }
            int pos = 0;
            for (int e : hits_ready)    { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
            for (int e : pf_inflight)   { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
            for (int e : demand_misses) { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
            g_eng.op_n_active = pos;
        } else {
            L.active_role_mask |= (1u << tm.role);
            std::vector<int> ready_now;
            std::vector<int> still_loading;
            for (int e : L.active_experts) {
                Slot * s = L.active_slot_map[e];
                g_eng.op_slot_for_expert[e] = s;
                if (s->slice_ready[tm.slice_idx].load(std::memory_order_acquire)) {
                    ready_now.push_back(e);
                } else {
                    still_loading.push_back(e);
                }
            }
            int pos = 0;
            for (int e : ready_now)     { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
            for (int e : still_loading) { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
            g_eng.op_n_active = pos;
        }

        if (L.active_role_mask == L.all_roles_mask) {
            g_eng.op_needs_finish = true;
        }
        g_eng.stat_t_prep_ns.fetch_add(now_ns() - prep_t0, std::memory_order_relaxed);
    } else {
        // ---- PREFILL PATH (n_tokens > 1): Warm top-cap hottest prompt experts directly in main cache! ----
        L.active_role_mask = 0;
        std::vector<int>                    hits_ready;
        std::vector<std::pair<int, Slot *>> warm_load;
        std::vector<int>                    ring_misses;

        {
            std::lock_guard<std::mutex> clk(g_eng.cache_mu);
            // Record prefill expert activations once per layer (slice_idx == 0) for .prof dumping
            if (tm.slice_idx == 0 && !L.profile_counts.empty()) {
                for (int e = 0; e < n_as; ++e) {
                    if (matrix_row_counts[e] > 0) {
                        L.profile_counts[e] += (uint64_t) matrix_row_counts[e];
                    }
                }
            }
            // On first prefill when cache is cold, reserve all cap slots for the hottest prompt experts!
            if (L.token_clock == 0 && !L.prefill_warm_planned) {
                L.prefill_warm_planned = true;
                std::vector<std::pair<int64_t, int>> ranked;
                int64_t max_cnt = 1;
                for (int e = 0; e < n_as; ++e) {
                    if (matrix_row_counts[e] > 0) {
                        ranked.emplace_back(matrix_row_counts[e], e);
                        if (matrix_row_counts[e] > max_cnt) max_cnt = matrix_row_counts[e];
                    }
                }
                std::sort(ranked.begin(), ranked.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
                int n_warm = std::min(L.cap, (int) ranked.size());
                for (int i = 0; i < n_warm; ++i) {
                    int e = ranked[i].second;
                    Slot * s = L.slots[i];
                    s->expert_id = e;
                    for (int sl = 0; sl < L.n_slices; ++sl) {
                        s->slice_ready[sl].store(false, std::memory_order_release);
                        s->slice_repacked[sl].store(false, std::memory_order_release);
                    }
                    L.expert_to_slot[e] = i;
                    if (g_eng.prefill_lfu_mode != 0) {
                        // v6.1 bounded seed [0.5 .. 2.0] so early decode tokens (+1.0) immediately outrank stale prefill noise!
                        L.lfu_freq[e] = 0.5f + 1.5f * ((float) ranked[i].first / (float) max_cnt);
                    } else {
                        L.lfu_freq[e] = std::sqrt((float) ranked[i].first);
                    }
                    L.last_use[e] = 0;
                }
            } else if (L.token_clock == 0) {
                if (g_eng.prefill_lfu_mode != 0) {
                    // v6.1 recency-weighted bounded warmup across multi-ubatch 4K-32K prefills:
                    // decay earlier ubatch frequencies so prompt-tail experts dominate decode start!
                    int64_t max_cnt = 1;
                    for (int e = 0; e < n_as; ++e) {
                        if (matrix_row_counts[e] > max_cnt) max_cnt = matrix_row_counts[e];
                    }
                    const float inv_max = 1.0f / (float) max_cnt;
                    for (int e = 0; e < n_as; ++e) {
                        L.lfu_freq[e] *= 0.65f;
                        if (matrix_row_counts[e] > 0) {
                            L.lfu_freq[e] += 0.85f * ((float) matrix_row_counts[e] * inv_max);
                        }
                    }
                } else {
                    // Legacy v6.0 accumulation
                    for (int e = 0; e < n_as; ++e) {
                        if (matrix_row_counts[e] > 0) {
                            L.lfu_freq[e] += 0.25f * std::sqrt((float) matrix_row_counts[e]);
                        }
                    }
                }
            }

            for (int e = 0; e < n_as; ++e) {
                if (matrix_row_counts[e] <= 0) continue;
                int sidx = L.expert_to_slot[e];
                if (sidx >= 0) {
                    Slot * s = L.slots[sidx];
                    g_eng.op_slot_for_expert[e] = s;
                    if (s->slice_ready[tm.slice_idx].load(std::memory_order_acquire)) {
                        hits_ready.push_back(e);
                    } else {
                        s->inflight_slices.fetch_add(1, std::memory_order_acq_rel);
                        warm_load.emplace_back(e, s);
                    }
                } else {
                    ring_misses.push_back(e);
                }
            }
        }

        // Enqueue warm-cache prefill slice reads directly into main slots at full QD=6 via IOCP worker!
        if (!warm_load.empty()) {
            {
                std::lock_guard<std::mutex> ilk(g_eng.io_mu);
                for (auto & [e, s] : warm_load) {
                    g_eng.demand_q.push_back(QueuedSlice{tm.layer_idx, e, tm.slice_idx, s, /*is_bg=*/false, /*is_prefill_warm=*/true});
                }
            }
            g_eng.kick_workers((int) warm_load.size());
        }

        int pos = 0;
        for (int e : hits_ready)   { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
        for (auto & [e, _] : warm_load) { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 0; pos++; }
        g_eng.op_first_miss_oi = pos;
        g_eng.op_n_misses      = (int) ring_misses.size();
        for (int e : ring_misses)  { g_eng.op_order[pos] = e; g_eng.op_is_ring_miss[pos] = 1; pos++; }
        g_eng.op_n_active     = pos;
        g_eng.op_needs_finish = (g_eng.op_n_misses > 0 || !warm_load.empty());

        const int preload = std::min(g_eng.prefill_qd, g_eng.op_n_misses);
        for (int mi = 0; mi < preload; ++mi) {
            int e = g_eng.op_order[g_eng.op_first_miss_oi + mi];
            g_eng.submit_prefill_ring_read(tm.layer_idx, tm.slice_idx, e, &g_eng.prefill_ring[mi % N_PREFILL_RING]);
        }
    }
}

void ggml_moe_ssd_get_op_plan(
        const int ** order_out,
        const uint8_t ** is_ring_miss_out,
        int * n_active_out) {
    *order_out        = g_eng.op_order.data();
    *is_ring_miss_out = g_eng.op_is_ring_miss.data();
    *n_active_out     = g_eng.op_n_active;
}

const char * ggml_moe_ssd_wait_slice_ptr(const struct ggml_tensor * src0, int expert_id, int ith) {
    (void) src0;
    Slot *    s    = g_eng.op_slot_for_expert[expert_id];
    const int sidx = g_eng.op_slice_idx;
    if (!s->slice_ready[sidx].load(std::memory_order_acquire)) {
        g_eng.wait_until_slot_slice_ready(s, sidx, g_eng.op_is_decode, ith);
    }
    return (const char *) s->slice_data_ptr[sidx];
}

bool ggml_moe_ssd_is_slice_repacked(const struct ggml_tensor * src0, int expert_id) {
    (void) src0;
    Slot *    s    = g_eng.op_slot_for_expert[expert_id];
    const int sidx = g_eng.op_slice_idx;
    return s != nullptr && s->slice_repacked[sidx].load(std::memory_order_acquire);
}

void ggml_moe_ssd_prefill_acquire(const struct ggml_tensor * src0, int oi) {
    (void) src0;
    const int         miss_idx = oi - g_eng.op_first_miss_oi;
    const int         r_cur    = miss_idx % N_PREFILL_RING;
    PrefillRingSlot * cur      = &g_eng.prefill_ring[r_cur];

    g_eng.wait_until_ring_ready(cur);

    const int next_mi = miss_idx + g_eng.prefill_qd;
    if (next_mi < g_eng.op_n_misses) {
        const int r_nxt  = next_mi % N_PREFILL_RING;
        int       next_e = g_eng.op_order[g_eng.op_first_miss_oi + next_mi];
        g_eng.submit_prefill_ring_read(g_eng.op_layer_idx, g_eng.op_slice_idx, next_e, &g_eng.prefill_ring[r_nxt]);
    }
    g_eng.op_prefill_ptr = (const char *) cur->data_ptr;
}

const char * ggml_moe_ssd_prefill_current(void) {
    return g_eng.op_prefill_ptr;
}

bool ggml_moe_ssd_needs_finish(void) {
    return g_eng.op_needs_finish;
}

void ggml_moe_ssd_finish_op(const struct ggml_tensor * src0, int64_t n_tokens) {
    (void) n_tokens;
    auto it = g_eng.tensor_map.find(src0);
    if (it == g_eng.tensor_map.end()) return;
    LayerState & L = g_eng.layers[it->second.layer_idx];

    if (g_eng.op_is_decode) {
        const uint64_t fin_t0 = now_ns();
        if (!L.pending_promotions.empty()) {
            // F1 fix: wait for staging slice completions OUTSIDE cache_mu using ready_cv (zero mutex-spin!)
            for (auto & prom : L.pending_promotions) {
                Slot * stg = prom.second;
                if (stg->inflight_slices.load(std::memory_order_acquire) > 0) {
                    g_eng.waiters.fetch_add(1, std::memory_order_seq_cst);
                    {
                        std::unique_lock<std::mutex> wlk(g_eng.wait_mu);
                        while (stg->inflight_slices.load(std::memory_order_acquire) > 0) {
                            g_eng.ready_cv.wait_for(wlk, std::chrono::milliseconds(1), [stg] {
                                return stg->inflight_slices.load(std::memory_order_acquire) == 0;
                            });
                        }
                    }
                    g_eng.waiters.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
            std::lock_guard<std::mutex> clk(g_eng.cache_mu);
            for (auto & [e, stg] : L.pending_promotions) {
                if (L.expert_to_slot[e] < 0 && g_eng.should_admit_locked(L, e)) {
                    Slot * victim = g_eng.pick_victim_locked(L);
                    if (victim) {
                        int v_idx = g_eng.slot_index_in_layer(L, victim);
                        bool can_swap = true;
                        for (int s = 0; s < L.n_slices; ++s) {
                            if (victim->slice_alloc[s] != stg->slice_alloc[s]) {
                                can_swap = false;
                                break;
                            }
                        }
                        if (can_swap) {
                            // O(1) zero-copy pointer swap! (0 memcpy!)
                            for (int s = 0; s < L.n_slices; ++s) {
                                std::swap(victim->slice_buf[s], stg->slice_buf[s]);
                                std::swap(victim->slice_data_ptr[s], stg->slice_data_ptr[s]);
                                const bool stg_rep = stg->slice_repacked[s].load(std::memory_order_acquire);
                                victim->slice_repacked[s].store(stg_rep, std::memory_order_release);
                                stg->slice_repacked[s].store(false, std::memory_order_release);
                                victim->slice_ready[s].store(true, std::memory_order_release);
                            }
                        } else {
                            // Rare fallback only when layer slice size differs (e.g., 3/40 Q6_K layers)
                            for (int s = 0; s < L.n_slices; ++s) {
                                std::memcpy(victim->slice_buf[s], stg->slice_data_ptr[s], L.slice_exp_bytes[s]);
                                victim->slice_data_ptr[s] = victim->slice_buf[s];
                                const bool stg_rep = stg->slice_repacked[s].load(std::memory_order_acquire);
                                victim->slice_repacked[s].store(stg_rep, std::memory_order_release);
                                victim->slice_ready[s].store(true, std::memory_order_release);
                            }
                        }
                        victim->expert_id   = e;
                        victim->pin_gen     = L.pin_gen;
                        L.expert_to_slot[e] = v_idx;
                    }
                }
                stg->pinned      = false;
                stg->owner_layer = -1;
                stg->expert_id   = -1;
            }
            L.pending_promotions.clear();
        }
        L.active_role_mask    = 0;
        L.batch_decode_active = false;
        g_eng.stat_t_fin_ns.fetch_add(now_ns() - fin_t0, std::memory_order_relaxed);
    } else {
        // F1 fix: wait for prefill ring & warm-load completions via ready_cv instead of tight io_mu spin!
        for (int r = 0; r < N_PREFILL_RING; ++r) {
            if (g_eng.prefill_ring[r].inflight.load(std::memory_order_acquire) > 0) {
                g_eng.waiters.fetch_add(1, std::memory_order_seq_cst);
                {
                    std::unique_lock<std::mutex> wlk(g_eng.wait_mu);
                    while (g_eng.prefill_ring[r].inflight.load(std::memory_order_acquire) > 0) {
                        g_eng.ready_cv.wait_for(wlk, std::chrono::milliseconds(1), [&] {
                            return g_eng.prefill_ring[r].inflight.load(std::memory_order_acquire) == 0;
                        });
                    }
                }
                g_eng.waiters.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
        // Drain any remaining warmed-slot reads for this prefill pass
        g_eng.waiters.fetch_add(1, std::memory_order_seq_cst);
        while (true) {
            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(g_eng.io_mu);
                busy = (g_eng.inflight_demand_slices > 0 || !g_eng.demand_q.empty());
            }
            if (!busy) break;
            std::unique_lock<std::mutex> wlk(g_eng.wait_mu);
            g_eng.ready_cv.wait_for(wlk, std::chrono::milliseconds(1));
        }
        g_eng.waiters.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void ggml_moe_ssd_maybe_prefetch_attn_norm(const struct ggml_tensor * mul_tensor) {
    if (!g_eng.finalized || !g_eng.prefetch_enable || g_eng.use_1l_prefetch) return;
    if (!mul_tensor || mul_tensor->ne[1] != 1) return;

    // Fast pointer lookup against registered blk.<il>.attn_norm.weight tensors!
    int il = -1;
    const struct ggml_tensor * norm_in = nullptr;
    if (mul_tensor->src[1]) {
        auto it = g_eng.attn_norm_to_layer.find(mul_tensor->src[1]);
        if (it != g_eng.attn_norm_to_layer.end()) {
            il      = it->second;
            norm_in = mul_tensor->src[0];
        }
    }
    if (il <= 0 && mul_tensor->src[0]) {
        auto it = g_eng.attn_norm_to_layer.find(mul_tensor->src[0]);
        if (it != g_eng.attn_norm_to_layer.end()) {
            il      = it->second;
            norm_in = mul_tensor->src[1];
        }
    }
    if (il <= 0 || !norm_in || norm_in->type != GGML_TYPE_F32 || !norm_in->data) return;

    const int hidden = (int) norm_in->ne[0];
    {
        std::lock_guard<std::mutex> lk(g_eng.pf_mail_mu);
        g_eng.pf_mail_layer   = il;
        g_eng.pf_mail_n_tok   = 1;
        g_eng.pf_mail_raw_rms = false;
        g_eng.pf_mail_eps     = 1e-6f;
        g_eng.pf_mail_h.resize(hidden);
        std::memcpy(g_eng.pf_mail_h.data(), norm_in->data, (size_t) hidden * sizeof(float));
        g_eng.pf_mail_gen.fetch_add(1, std::memory_order_release);
    }
    PostQueuedCompletionStatus(g_eng.h_iocp, 0, IOCP_KEY_PREFETCH, nullptr);
}

void ggml_moe_ssd_maybe_prefetch_rms_norm_mul(const struct ggml_tensor * rms_node, const struct ggml_tensor * mul_w) {
    if (!g_eng.finalized || !g_eng.prefetch_enable || g_eng.use_1l_prefetch) return;
    if (!rms_node || !mul_w || rms_node->ne[1] != 1) return;

    auto it = g_eng.attn_norm_to_layer.find(mul_w);
    if (it == g_eng.attn_norm_to_layer.end()) return;
    const int il = it->second;
    if (il <= 0) return;

    const struct ggml_tensor * x_in = rms_node->src[0];
    if (!x_in || x_in->type != GGML_TYPE_F32 || !x_in->data) return;

    float eps = 1e-6f;
    std::memcpy(&eps, rms_node->op_params, sizeof(float));
    const int hidden = (int) x_in->ne[0];

    {
        std::lock_guard<std::mutex> lk(g_eng.pf_mail_mu);
        g_eng.pf_mail_layer   = il;
        g_eng.pf_mail_n_tok   = 1;
        g_eng.pf_mail_raw_rms = true;
        g_eng.pf_mail_eps     = eps;
        g_eng.pf_mail_h.resize(hidden);
        std::memcpy(g_eng.pf_mail_h.data(), x_in->data, (size_t) hidden * sizeof(float));
        g_eng.pf_mail_gen.fetch_add(1, std::memory_order_release);
    }
    PostQueuedCompletionStatus(g_eng.h_iocp, 0, IOCP_KEY_PREFETCH, nullptr);
}

void ggml_moe_ssd_maybe_prefetch_next_layer(const struct ggml_tensor * src0, const struct ggml_tensor * src1, int64_t n_tokens) {
    if (!g_eng.finalized || !g_eng.prefetch_enable || !g_eng.use_1l_prefetch) return;
    if (n_tokens < 1 || n_tokens > 8 || !src0 || !src1 || src1->type != GGML_TYPE_F32 || !src1->data) return;
    // F4 fix: on 256-expert HC models (qwen4exp, no attn_norm), low-precision (~32%) Naive1L hurts MTP by +12.5%;
    // automatically suppress Naive1L on large-expert HC models during speculative batch_decode,
    // while ALLOWING batch-decode Naive1L on <=128-expert models (e.g. LFM2.5 + DSpark)!
    auto it = g_eng.tensor_map.find(src0);
    if (it == g_eng.tensor_map.end()) return;
    const TensorMeta & tm = it->second;
    if (tm.role != GGML_MOE_SSD_ROLE_GATE && tm.role != GGML_MOE_SSD_ROLE_GATE_UP) return;
    if (tm.n_experts > 128 && g_eng.attn_norm_to_layer.empty() &&
        (n_tokens > 1 || g_eng.stat_batch_decode_steps.load(std::memory_order_relaxed) > (uint64_t) (4 * std::max<size_t>(1, g_eng.layers.size())))) {
        return;
    }
    const int next_il = tm.layer_idx + 1;
    if (next_il <= 0 || next_il >= (int) g_eng.layers.size()) return;
    const LayerState & Lnext = g_eng.layers[next_il];
    if (!Lnext.gate_inp) return;
    const bool has_w = !Lnext.host_gate_inp_i8.empty() || (!g_eng.gpu_hybrid && Lnext.gate_inp->data && Lnext.gate_inp->type == GGML_TYPE_F32);
    if (!has_w) return;
    const int hidden = (int) Lnext.gate_inp->ne[0];
    if ((int) src1->ne[0] != hidden) return;
    const int n_tok_avail = (src1->ne[2] >= n_tokens) ? (int) n_tokens : ((src1->ne[1] >= n_tokens) ? (int) n_tokens : 1);
    const size_t tok_stride = (src1->ne[2] >= n_tokens && n_tok_avail > 1) ? src1->nb[2] : src1->nb[1];

    {
        std::lock_guard<std::mutex> lk(g_eng.pf_mail_mu);
        g_eng.pf_mail_layer   = next_il;
        g_eng.pf_mail_n_tok   = n_tok_avail;
        g_eng.pf_mail_raw_rms = true; // re-normalize cur(il) with post_norm(il+1)
        g_eng.pf_mail_eps     = 1e-6f;
        g_eng.pf_mail_h.resize((size_t) n_tok_avail * hidden);
        const uint8_t * base = (const uint8_t *) src1->data;
        for (int t = 0; t < n_tok_avail; ++t) {
            std::memcpy(g_eng.pf_mail_h.data() + (size_t) t * hidden, base + (size_t) t * tok_stride, (size_t) hidden * sizeof(float));
        }
        g_eng.pf_mail_gen.fetch_add(1, std::memory_order_release);
    }
    PostQueuedCompletionStatus(g_eng.h_iocp, 0, IOCP_KEY_PREFETCH, nullptr);
}

void ggml_moe_ssd_maybe_prefetch_hidden(const struct ggml_tensor * hidden_node) {
    if (!g_eng.finalized || !g_eng.prefetch_enable || g_eng.use_1l_prefetch) return;
    if (!hidden_node || hidden_node->type != GGML_TYPE_F32 || !hidden_node->data) return;
    if (std::strncmp(hidden_node->name, "moe_ssd_pf05-", 13) != 0) return;
    const int il = std::atoi(hidden_node->name + 13);
    if (il <= 0 || il >= (int) g_eng.layers.size()) return;
    const int n_tok = (int) hidden_node->ne[1];
    if (n_tok < 1 || n_tok > 8) return;
    const LayerState & L = g_eng.layers[il];
    if (!L.gate_inp) return;
    const int hidden = (int) L.gate_inp->ne[0];
    if ((int) hidden_node->ne[0] != hidden) return;

    {
        std::lock_guard<std::mutex> lk(g_eng.pf_mail_mu);
        g_eng.pf_mail_layer   = il;
        g_eng.pf_mail_n_tok   = n_tok;
        g_eng.pf_mail_raw_rms = false; // already mixed/normalized pre-attention stream (e.g. qwen4exp hc_attn)
        g_eng.pf_mail_eps     = 1e-6f;
        g_eng.pf_mail_h.resize((size_t) n_tok * hidden);
        const uint8_t * base = (const uint8_t *) hidden_node->data;
        for (int t = 0; t < n_tok; ++t) {
            std::memcpy(g_eng.pf_mail_h.data() + (size_t) t * hidden, base + (size_t) t * hidden_node->nb[1], (size_t) hidden * sizeof(float));
        }
        g_eng.pf_mail_gen.fetch_add(1, std::memory_order_release);
    }
    PostQueuedCompletionStatus(g_eng.h_iocp, 0, IOCP_KEY_PREFETCH, nullptr);
}

void ggml_moe_ssd_maybe_dispatch_exact_topk(const struct ggml_tensor * argsort_tensor) {
    if (!g_eng.finalized || g_eng.tail_skip_active || !argsort_tensor || argsort_tensor->ne[1] < 1 || argsort_tensor->ne[1] > 8) return;
    if (argsort_tensor->name[0] != 'm' || std::strncmp(argsort_tensor->name, "moe_ssd_topk-", 13) != 0) return;

    int il = -1, k = 0;
    if (std::sscanf(argsort_tensor->name + 13, "%d-%d", &il, &k) != 2) return;
    if (il < 0 || il >= (int) g_eng.layers.size() || k <= 0 || k > argsort_tensor->ne[0]) return;
    LayerState & L = g_eng.layers[il];
    if (L.n_slices == 0 || L.pre_dispatched) return;

    const uint8_t * base = (const uint8_t *) argsort_tensor->data;
    if (!base) return;
    const int n_tok = (int) argsort_tensor->ne[1];
    std::vector<int> active_ids;
    active_ids.reserve((size_t) k * (size_t) n_tok);
    for (int t = 0; t < n_tok; ++t) {
        const int32_t * ids = (const int32_t *) (base + (size_t) t * argsort_tensor->nb[1]);
        for (int i = 0; i < k; ++i) {
            int e = (int) ids[i];
            if (e >= 0 && e < L.n_experts) {
                if (std::find(active_ids.begin(), active_ids.end(), e) == active_ids.end()) {
                    active_ids.push_back(e);
                }
            }
        }
    }
    if (active_ids.empty()) return;
    if (n_tok > 1 && (int) active_ids.size() > L.cap - 2) return;

    // First op in ggml_swiglu_split(gate, up) is GATE (or GATE_UP if merged, else UP)
    int first_s = L.role_to_slice[GGML_MOE_SSD_ROLE_GATE];
    if (first_s < 0) first_s = L.role_to_slice[GGML_MOE_SSD_ROLE_GATE_UP];
    if (first_s < 0) first_s = L.role_to_slice[GGML_MOE_SSD_ROLE_UP];
    if (first_s < 0) first_s = 0;

    const uint64_t early_t0 = now_ns();
    g_eng.stat_early_calls.fetch_add(1, std::memory_order_relaxed);
    L.active_role_mask = 0;
    g_eng.dispatch_decode_layer_experts(L, active_ids, first_s, nullptr, nullptr, nullptr);
    L.pre_dispatched = true;
    g_eng.stat_t_early_ns.fetch_add(now_ns() - early_t0, std::memory_order_relaxed);
}

void ggml_moe_ssd_print_stats(void) {
    if (!g_eng.finalized || !g_eng.print_stats) return;
    const uint64_t lookups = g_eng.stat_decode_lookups.load();
    if (lookups == 0) return;

    const int      n_layers = std::max(1, (int) g_eng.layers.size());
    const uint64_t tok_sum  = g_eng.stat_decode_tokens_sum.load();
    const double   n_toks   = tok_sum > 0 ? ((double) tok_sum / (double) n_layers)
                                          : ((double) g_eng.stat_decode_layers.load() / (double) n_layers);
    const uint64_t hits     = g_eng.stat_decode_hits.load();
    const uint64_t pf_iss   = g_eng.stat_pf_issued.load();
    const uint64_t pf_hit   = g_eng.stat_pf_hits.load();
    const uint64_t pf_on    = g_eng.stat_pf_ontime.load();
    const uint64_t pf_late  = g_eng.stat_pf_late.load();
    const double   dem_mib  = g_eng.stat_bytes_demand.load() / (1024.0 * 1024.0);
    const double   pf_mib   = g_eng.stat_bytes_pf.load() / (1024.0 * 1024.0);
    const double   pre_gib  = g_eng.stat_bytes_prefill.load() / (1024.0 * 1024.0 * 1024.0);
    const double   wait_ms  = g_eng.stat_wait_ns_decode.load() / 1e6;
    const double   pre_w_ms = g_eng.stat_wait_ns_prefill.load() / 1e6;

    const double hit_pct    = 100.0 * (double) hits / (double) lookups;
    const double eff_hit    = 100.0 * (double) (hits + pf_hit) / (double) lookups;
    const double pf_prec    = pf_iss > 0 ? 100.0 * (double) pf_hit / (double) pf_iss : 0.0;
    const double useful_mib = dem_mib + (pf_iss > 0 ? pf_mib * ((double) pf_hit / (double) pf_iss) : 0.0);
    const double ra         = useful_mib > 0.0 ? (dem_mib + pf_mib) / useful_mib : 1.0;

    std::fprintf(stderr,
                 "\n[moe-ssd STATS] decode_toks=%.1f (batch_steps=%llu) | main_hit=%.1f%% | hit+pf=%.1f%% | "
                 "pf_issued=%llu pf_hit=%llu (prec=%.1f%%, ontime=%llu, late=%llu) | "
                 "decode_SSD=%.1f MiB/tok (RA=%.3fx) | decode_wait=%.2f ms/tok | "
                 "prefill_SSD=%.2f GiB (wait=%.1f ms, qd=%d) | repacked8x8=%llu | bypass=%llu\n"
                 "[moe-ssd PROF] early=%.2f ms/tok (%llu calls) | prep=%.2f | fin=%.2f | ReadFile=%.2f ms/tok | first_role=%d\n",
                 n_toks, (unsigned long long) (g_eng.stat_batch_decode_steps.load() / (uint64_t) n_layers),
                 hit_pct, eff_hit,
                 (unsigned long long) pf_iss, (unsigned long long) pf_hit, pf_prec,
                 (unsigned long long) pf_on, (unsigned long long) pf_late,
                 (dem_mib + pf_mib) / std::max(1.0, n_toks), ra,
                 wait_ms / std::max(1.0, n_toks),
                 pre_gib, pre_w_ms, g_eng.prefill_qd,
                 (unsigned long long) g_eng.stat_repacked_slices.load(),
                 (unsigned long long) g_eng.stat_admit_bypass.load(),
                 (g_eng.stat_t_early_ns.load() / 1e6) / std::max(1.0, n_toks),
                 (unsigned long long) g_eng.stat_early_calls.load(),
                 (g_eng.stat_t_prep_ns.load() / 1e6) / std::max(1.0, n_toks),
                 (g_eng.stat_t_fin_ns.load() / 1e6) / std::max(1.0, n_toks),
                 (g_eng.stat_t_readfile_ns.load() / 1e6) / std::max(1.0, n_toks),
                 g_eng.stat_first_role.load());
}

float ggml_moe_ssd_get_recent_hit_rate(void) {
    if (!g_eng.finalized) return 1.0f;
    // Wait until at least 2 decode steps (~2 * n_moe_layers) before gating MTP
    const uint64_t min_layers = (uint64_t) std::max(4, 2 * g_eng.n_moe_layers_active);
    if (g_eng.stat_decode_layers.load(std::memory_order_relaxed) < min_layers) return 1.0f;
    return (float) g_eng.recent_hit_ema_bps.load(std::memory_order_relaxed) / 10000.0f;
}

void ggml_moe_ssd_query_hot_mask(int layer_idx, const int32_t * ids, int n, uint8_t * is_hot_out) {
    if (!ids || !is_hot_out || n <= 0) return;
    if (!g_eng.finalized || layer_idx < 0 || layer_idx >= (int) g_eng.layers.size()) {
        std::memset(is_hot_out, 1, (size_t) n);
        return;
    }
    const LayerState & L = g_eng.layers[layer_idx];
    if (L.n_slices == 0 || L.expert_to_slot.empty()) {
        std::memset(is_hot_out, 1, (size_t) n);
        return;
    }
    std::lock_guard<std::mutex> clk(g_eng.cache_mu);
    for (int i = 0; i < n; ++i) {
        int e = (int) ids[i];
        if (e < 0 || e >= L.n_experts) {
            is_hot_out[i] = 0;
            continue;
        }
        if (L.expert_to_slot[e] >= 0) {
            is_hot_out[i] = 1;
            continue;
        }
        uint8_t in_stg = 0;
        for (int si = 0; si < N_STAGING_SLOTS; ++si) {
            const Slot * cand = g_eng.staging_slots[si];
            if (cand && cand->owner_layer == layer_idx && cand->expert_id == e) {
                in_stg = 1;
                break;
            }
        }
        is_hot_out[i] = in_stg;
    }
}

void ggml_moe_ssd_dispatch_pruned_topk(int layer_idx, const int32_t * pruned_ids, int k, int n_tokens, size_t nb1) {
    if (!g_eng.finalized || !pruned_ids || k <= 0 || n_tokens < 1 || n_tokens > 8) return;
    if (layer_idx < 0 || layer_idx >= (int) g_eng.layers.size()) return;
    LayerState & L = g_eng.layers[layer_idx];
    if (L.n_slices == 0 || L.pre_dispatched) return;

    const uint8_t * base = (const uint8_t *) pruned_ids;
    std::vector<int> active_ids;
    active_ids.reserve((size_t) k * (size_t) n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        const int32_t * row = (const int32_t *) (base + (size_t) t * nb1);
        for (int i = 0; i < k; ++i) {
            int e = (int) row[i];
            if (e >= 0 && e < L.n_experts) {
                if (std::find(active_ids.begin(), active_ids.end(), e) == active_ids.end()) {
                    active_ids.push_back(e);
                }
            }
        }
    }
    if (active_ids.empty()) return;
    if (n_tokens > 1 && (int) active_ids.size() > L.cap - 2) return;

    int first_s = L.role_to_slice[GGML_MOE_SSD_ROLE_GATE];
    if (first_s < 0) first_s = L.role_to_slice[GGML_MOE_SSD_ROLE_GATE_UP];
    if (first_s < 0) first_s = L.role_to_slice[GGML_MOE_SSD_ROLE_UP];
    if (first_s < 0) first_s = 0;

    const uint64_t early_t0 = now_ns();
    g_eng.stat_early_calls.fetch_add(1, std::memory_order_relaxed);
    L.active_role_mask = 0;
    g_eng.dispatch_decode_layer_experts(L, active_ids, first_s, nullptr, nullptr, nullptr);
    L.pre_dispatched = true;
    g_eng.stat_t_early_ns.fetch_add(now_ns() - early_t0, std::memory_order_relaxed);
}

} // extern "C"

#else // !_WIN32 stub

extern "C" {
bool ggml_moe_ssd_is_enabled(void) { return false; }
bool ggml_moe_ssd_is_active(void) { return false; }
void ggml_moe_ssd_set_budget_mb(int64_t) {}
void ggml_moe_ssd_set_prefetch(bool) {}
void ggml_moe_ssd_set_stats(bool) {}
void ggml_moe_ssd_set_repack_enable(bool) {}
void ggml_moe_ssd_set_repack_fn(ggml_moe_ssd_repack_fn) {}
void ggml_moe_ssd_reset(void) {}
void ggml_moe_ssd_register_expert_tensor(const struct ggml_tensor *, int, int, const char *, uint64_t, uint64_t, int) {}
void ggml_moe_ssd_register_router(int, const struct ggml_tensor *) {}
void ggml_moe_ssd_register_router_bias(int, const struct ggml_tensor *) {}
void ggml_moe_ssd_register_attn_norm(int, const struct ggml_tensor *) {}
void ggml_moe_ssd_register_post_norm(int, const struct ggml_tensor *) {}
void ggml_moe_ssd_set_host_router(int, const float *, size_t) {}
void ggml_moe_ssd_set_host_post_norm(int, const float *, size_t) {}
void ggml_moe_ssd_finalize(void) {}
bool ggml_moe_ssd_has_tensor(const struct ggml_tensor *) { return false; }
void ggml_moe_ssd_prepare_op(const struct ggml_tensor *, int64_t, const int64_t *, int) {}
void ggml_moe_ssd_get_op_plan(const int **, const uint8_t **, int *) {}
const char * ggml_moe_ssd_wait_slice_ptr(const struct ggml_tensor *, int, int) { return nullptr; }
bool ggml_moe_ssd_is_slice_repacked(const struct ggml_tensor *, int) { return false; }
void ggml_moe_ssd_prefill_acquire(const struct ggml_tensor *, int) {}
const char * ggml_moe_ssd_prefill_current(void) { return nullptr; }
bool ggml_moe_ssd_needs_finish(void) { return false; }
void ggml_moe_ssd_finish_op(const struct ggml_tensor *, int64_t) {}
void ggml_moe_ssd_maybe_prefetch_attn_norm(const struct ggml_tensor *) {}
void ggml_moe_ssd_maybe_prefetch_rms_norm_mul(const struct ggml_tensor *, const struct ggml_tensor *) {}
void ggml_moe_ssd_maybe_prefetch_next_layer(const struct ggml_tensor *, const struct ggml_tensor *, int64_t) {}
void ggml_moe_ssd_maybe_dispatch_exact_topk(const struct ggml_tensor *) {}
void ggml_moe_ssd_print_stats(void) {}
float ggml_moe_ssd_get_recent_hit_rate(void) { return 1.0f; }
void ggml_moe_ssd_query_hot_mask(int, const int32_t *, int n, uint8_t * is_hot_out) {
    if (is_hot_out && n > 0) std::memset(is_hot_out, 1, (size_t) n);
}
void ggml_moe_ssd_dispatch_pruned_topk(int, const int32_t *, int, int, size_t) {}
}

#endif
