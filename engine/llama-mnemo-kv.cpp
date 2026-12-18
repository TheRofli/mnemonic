#include "llama-mnemo-kv.h"
#include "llama-mnemo-kv-vk.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <unistd.h>
#endif

namespace {

float env_float(const char * name, float def, float lo, float hi) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return def;
    float x = static_cast<float>(std::atof(v));
    if (std::isnan(x) || std::isinf(x)) return def;
    return std::clamp(x, lo, hi);
}

int32_t env_int(const char * name, int32_t def, int32_t lo, int32_t hi) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return def;
    int32_t x = static_cast<int32_t>(std::atoi(v));
    return std::clamp(x, lo, hi);
}

std::string build_default_slab_path(const void * tag) {
    const char * explicit_path = std::getenv("LLAMA_MNEMO_KV_SLAB");
    if (explicit_path && explicit_path[0]) {
        return std::string(explicit_path);
    }
    std::string dir;
    const char * dir_env = std::getenv("LLAMA_MNEMO_KV_DIR");
    if (dir_env && dir_env[0]) {
        dir = dir_env;
    } else {
#ifdef _WIN32
        const char * tmp = std::getenv("TEMP");
        dir = (tmp && tmp[0]) ? tmp : ".";
#else
        dir = "/tmp";
#endif
    }
    while (!dir.empty() && (dir.back() == '\\' || dir.back() == '/')) {
        dir.pop_back();
    }
#ifdef _WIN32
    unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
    char sep = '\\';
#else
    unsigned long pid = static_cast<unsigned long>(getpid());
    char sep = '/';
#endif
    char buf[128];
    std::snprintf(buf, sizeof(buf), "mnemo_kv_slab_%lu_%llx.bin", pid, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(tag)));
    return dir + sep + buf;
}

void remove_file_utf8(const std::string & path) {
    if (path.empty()) return;
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen > 0) {
        std::wstring wp(static_cast<size_t>(wlen - 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wp.data(), wlen);
        DeleteFileW(wp.c_str());
        return;
    }
    DeleteFileA(path.c_str());
#else
    std::remove(path.c_str());
#endif
}

} // namespace

static void llama_mnemo_kv_custom_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ud = static_cast<llama_mnemo_kv_layer_ud *>(userdata);
    if (!ud || !ud->state || !ud->state->handle) return;
    auto * st = ud->state;
    if (st->vk_gpu) {
        st->vk_gpu->sync_gpu_to_cpu_layer(ud->dense_layer);
    }

    const ggml_tensor * q_t   = dst->src[0];
    const ggml_tensor * k_t   = dst->src[1];
    const ggml_tensor * v_t   = dst->src[2];
    const ggml_tensor * pos_t = dst->src[3];

    if (!q_t || !k_t || !v_t || !pos_t || !q_t->data || !k_t->data || !v_t->data || !pos_t->data || !dst->data) {
        return;
    }

    const int32_t * meta = static_cast<const int32_t *>(pos_t->data);
    const int32_t pos0     = meta[0];
    const int32_t n_tokens = meta[1];
    if (n_tokens <= 0 || pos0 < 0) return;

    const float * q_ptr = static_cast<const float *>(q_t->data);
    const float * k_ptr = static_cast<const float *>(k_t->data);
    const float * v_ptr = static_cast<const float *>(v_t->data);
    float * out_ptr     = static_cast<float *>(dst->data);

    const ggml_tensor * aux_t = dst->src[4];
    int rc = 0;
    if (aux_t && aux_t->data && aux_t->type == GGML_TYPE_I32) {
        const int32_t * sel_ptr = static_cast<const int32_t *>(aux_t->data);
        const int32_t n_sel_per_tok = static_cast<int32_t>(aux_t->ne[0]);
        rc = mnemo_kv_step_batch_qsa_mt_fp32(
            st->handle,
            ud->dense_layer,
            pos0,
            n_tokens,
            q_ptr,
            k_ptr,
            v_ptr,
            out_ptr,
            ud->kq_scale,
            st->dense_threshold,
            sel_ptr,
            n_sel_per_tok,
            ith,
            nth
        );
    } else if (aux_t && aux_t->data && aux_t->type == GGML_TYPE_F32) {
        const float * sinks_ptr = static_cast<const float *>(aux_t->data);
        rc = mnemo_kv_step_batch_sinks_mt_fp32(
            st->handle,
            ud->dense_layer,
            pos0,
            n_tokens,
            q_ptr,
            k_ptr,
            v_ptr,
            out_ptr,
            ud->kq_scale,
            st->dense_threshold,
            sinks_ptr,
            ith,
            nth
        );
    } else {
        rc = mnemo_kv_step_batch_mt_fp32(
            st->handle,
            ud->dense_layer,
            pos0,
            n_tokens,
            q_ptr,
            k_ptr,
            v_ptr,
            out_ptr,
            ud->kq_scale,
            st->dense_threshold,
            ith,
            nth
        );
    }
    if (ith != 0) return;
    if (st->vk_gpu) {
        st->vk_gpu->on_cpu_step(ud->dense_layer);
    }
    if (rc != 0) {
        LLAMA_LOG_ERROR("[mnemo-kv] step_batch failed (rc=%d, layer=%d, pos0=%d, n_tokens=%d, cur_len=%d)\n",
            rc, ud->dense_layer, pos0, n_tokens, mnemo_kv_seq_len(st->handle, ud->dense_layer));
        std::memset(out_ptr, 0, ggml_nbytes(dst));
        return;
    }

    // Track pure decode attend/IO ms cleanly across multi-turn prompts (MTP/DFlash2 verify <= 8 counts as decode!)
    if (ud->dense_layer == st->num_layers - 1) {
        mnemo_kv_stats_t s{};
        mnemo_kv_get_stats(st->handle, &s);
        if (n_tokens > 8) {
            st->last_total_attend_ms = s.total_attend_ms;
            st->last_total_io_ms     = s.total_io_wait_ms;
        } else {
            st->decode_attend_ms += std::max(0.0, s.total_attend_ms - st->last_total_attend_ms);
            st->decode_io_ms     += std::max(0.0, s.total_io_wait_ms - st->last_total_io_ms);
            st->last_total_attend_ms = s.total_attend_ms;
            st->last_total_io_ms     = s.total_io_wait_ms;
            st->decode_steps += 1;
            if ((st->decode_steps % 32) == 0) {
                double hit_pct = s.total_page_requests > 0
                    ? (100.0 * static_cast<double>(s.ram_hits) / static_cast<double>(s.total_page_requests))
                    : 100.0;
                double ssd_rd_mb = static_cast<double>(s.ssd_bytes_read) / (1024.0 * 1024.0);
                double ssd_wr_mb = static_cast<double>(s.ssd_bytes_written) / (1024.0 * 1024.0);
                double avg_attn = st->decode_attend_ms / static_cast<double>(std::max<uint64_t>(1, st->decode_steps));
                double avg_io   = st->decode_io_ms / static_cast<double>(std::max<uint64_t>(1, st->decode_steps));
                std::fprintf(stderr,
                    "[mnemo-kv LIVE] ctx=%d ram_hit=%.1f%% pf_rd=%llu sync_rd=%llu ssd_rd=%.1fMiB ssd_wr=%.1fMiB attn=%.2fms/t io_wait=%.2fms/t avgP=%.1f cov_exp=%llu cov_warn=%llu uncov=%.3f/%.3f\n",
                    pos0 + 1, hit_pct,
                    static_cast<unsigned long long>(s.async_prefetch_hits),
                    static_cast<unsigned long long>(s.sync_ssd_reads),
                    ssd_rd_mb, ssd_wr_mb, avg_attn, avg_io,
                    s.avg_selected_pages,
                    static_cast<unsigned long long>(s.coverage_expansions),
                    static_cast<unsigned long long>(s.coverage_warnings),
                    s.last_uncovered_mass_mean, s.last_uncovered_mass_worst);
                std::fflush(stderr);
                static const bool prof_on = [] { const char * e = std::getenv("LLAMA_MNEMO_KV_PROF"); return e && std::atoi(e) != 0; }();
                if (prof_on) {
                    // per decode step (one graph eval, all mnemo-kv layers), mean over the last 32 steps
                    static mnemo_kv_profile_t prev{};
                    mnemo_kv_profile_t pr{};
                    mnemo_kv_get_profile(st->handle, &pr);
                    const double n = 32.0;
                    std::fprintf(stderr,
                        "[mnemo-kv PROF] ms/step: total=%.2f prep=%.2f score=%.2f select+io=%.2f spans=%.2f attend=%.2f post=%.2f | calls/step=%.1f quest=%.1f reuse=%.1f inflight=%.1f\n",
                        (pr.total_ms - prev.total_ms) / n, (pr.prep_ms - prev.prep_ms) / n, (pr.score_ms - prev.score_ms) / n,
                        (pr.select_ms - prev.select_ms) / n, (pr.spans_ms - prev.spans_ms) / n, (pr.attend_ms - prev.attend_ms) / n,
                        (pr.post_ms - prev.post_ms) / n, (pr.calls - prev.calls) / n, (pr.quest_calls - prev.quest_calls) / n,
                        (pr.reuse_calls - prev.reuse_calls) / n, (pr.inflight_calls - prev.inflight_calls) / n);
                    std::fflush(stderr);
                    prev = pr;
                }
            }
        }
    }
}

bool llama_mnemo_kv_env_enabled() {
    const char * v = std::getenv("LLAMA_MNEMO_KV");
    return v != nullptr && std::atoi(v) != 0;
}

llama_mnemo_kv_bridge::llama_mnemo_kv_bridge(
    int32_t num_layers,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_seq_len,
    float   rope_theta
) : state_(std::make_unique<llama_mnemo_kv_state>()) {
    auto * st = state_.get();
    st->num_layers      = num_layers;
    st->num_q_heads     = num_q_heads;
    st->num_kv_heads    = num_kv_heads;
    st->head_dim        = head_dim;
    st->max_seq_len     = max_seq_len;
    st->ram_fraction    = env_float("LLAMA_MNEMO_KV_RAM_FRAC", 0.20f, 0.05f, 1.0f);
    st->budget_frac     = env_float("LLAMA_MNEMO_KV_BUDGET", 0.125f, 0.02f, 1.0f);
    st->dense_threshold = env_int("LLAMA_MNEMO_KV_DENSE_THRESH", 2048, 0, 1048576);
    st->quest_alpha     = env_float("LLAMA_MNEMO_KV_ALPHA", 0.25f, 0.01f, 1.0f);
    st->cofetch         = env_int("LLAMA_MNEMO_KV_COFETCH", 1, 0, 1);
    st->cross_step_pf   = env_int("LLAMA_MNEMO_KV_PREFETCH", 1, 0, 1);
    st->adaptive_top_p   = env_float("LLAMA_MNEMO_KV_ADAPTIVE_TOPP", 0.0f, 0.0f, 0.9995f);
    st->min_budget_frac  = env_float("LLAMA_MNEMO_KV_MIN_BUDGET", 0.04f, 0.005f, 1.0f);
    st->step_reuse       = env_int("LLAMA_MNEMO_KV_STEP_REUSE", 4, 1, 16);
    st->max_budget_pages = env_int("LLAMA_MNEMO_KV_MAX_PAGES", 0, 0, 16384);
    st->min_budget_pages = env_int("LLAMA_MNEMO_KV_MIN_PAGES", 0, 0, 4096);
    st->max_ram_pages    = env_int("LLAMA_MNEMO_KV_MAX_RAM_PAGES", 0, 0, 16384);
    st->hier_quest       = env_int("LLAMA_MNEMO_KV_HIER", 1, 0, 1);
    st->reuse_cos        = env_float("LLAMA_MNEMO_KV_REUSE_COS", st->step_reuse > 1 ? 0.85f : 0.0f, 0.0f, 0.995f);
    st->reuse_min_cos    = env_float("LLAMA_MNEMO_KV_REUSE_MIN_COS", 0.0f, -1.0f, 0.995f);
    st->coverage_target  = env_float("LLAMA_MNEMO_KV_COV_TARGET", 0.0f, 0.0f, 0.995f);
    st->expand_max_pages = env_int("LLAMA_MNEMO_KV_EXPAND_MAX", 0, 0, 16384);
    st->enable_hadamard  = env_int("LLAMA_MNEMO_KV_HADAMARD", 0, 0, 1);
    st->page_frac        = env_float("LLAMA_MNEMO_KV_PAGE_FRAC", 0.0f, 0.0f, 1.0f);
    {
        const char * qenv = std::getenv("LLAMA_MNEMO_KV_QUANT");
        if (qenv && (std::strcmp(qenv, "k8v4") == 0 || std::strcmp(qenv, "K8V4") == 0 || std::strcmp(qenv, "q4") == 0 || std::strcmp(qenv, "2") == 0)) {
            st->kv_quant_mode = ((head_dim % 32) == 0) ? MNEMO_KV_QUANT_K8V4 : MNEMO_KV_QUANT_FP16;
        } else if (qenv && (std::strcmp(qenv, "q8_0") == 0 || std::strcmp(qenv, "Q8_0") == 0 || std::strcmp(qenv, "1") == 0)) {
            st->kv_quant_mode = ((head_dim % 32) == 0) ? MNEMO_KV_QUANT_Q8_0 : MNEMO_KV_QUANT_FP16;
        } else {
            st->kv_quant_mode = MNEMO_KV_QUANT_FP16;
        }
    }

    // v3.0 runs directly on ggml's own worker threads (n_tasks = GGML_N_TASKS_MAX), so SpinThreadPool spawns 0 extra OS threads!
    // Keep a single head group (hgs = num_kv_heads) for K8V4 so external zero-copy slabs (Vulkan C4 v5) bind cleanly
    // and 8KV x 32 x 208B = 52 KiB stays an exact 4K multiple without splitting into two 28 KiB padded groups.
    int32_t hgs = num_kv_heads;
    if (st->kv_quant_mode != MNEMO_KV_QUANT_K8V4 &&
        num_kv_heads > 4 && (num_kv_heads % 4) == 0 && (2ULL * 4 * 32 * head_dim * 2) >= 65536ULL) {
        hgs = 4;
    }

    mnemo_kv_config_t cfg;
    mnemo_kv_default_config(&cfg);
    cfg.num_layers                 = num_layers;
    cfg.num_q_heads                = num_q_heads;
    cfg.num_kv_heads               = num_kv_heads;
    cfg.head_dim                   = head_dim;
    cfg.page_tokens                = 32;
    cfg.max_seq_len                = max_seq_len;
    cfg.head_group_size            = hgs;
    cfg.attn_budget_frac           = st->budget_frac;
    cfg.sink_pages                 = 2;
    cfg.recent_pages               = 4;
    cfg.ram_fraction               = st->ram_fraction;
    cfg.eviction_mode              = MNEMO_KV_EVICT_AUTO;
    // v3.0 runs directly on ggml's own worker threads (n_tasks = GGML_N_TASKS_MAX), so SpinThreadPool spawns 0 extra OS threads!
    // v5.1: LLAMA_MNEMO_KV_DECODE_THREADS=N > the graph's threads runs decode attention on the engine's pool of N threads
    cfg.num_threads                = env_int("LLAMA_MNEMO_KV_DECODE_THREADS", 1, 1, 32);
    cfg.rope_theta                 = (rope_theta > 0.0f) ? rope_theta : 1000000.0f;
    cfg.quest_alpha                = st->quest_alpha;
    cfg.enable_successor_cofetch   = st->cofetch;
    cfg.enable_cross_step_prefetch = st->cross_step_pf;
    cfg.kv_quant_mode              = st->kv_quant_mode;
    cfg.adaptive_top_p             = st->adaptive_top_p;
    cfg.min_budget_frac            = st->min_budget_frac;
    cfg.step_reuse_interval        = st->step_reuse;
    cfg.max_budget_pages           = st->max_budget_pages;
    cfg.min_budget_pages           = st->min_budget_pages;
    cfg.max_ram_pages              = st->max_ram_pages;
    cfg.enable_hierarchical_quest  = st->hier_quest;
    cfg.reuse_cosine_thresh        = st->reuse_cos;
    cfg.reuse_min_head_cosine      = st->reuse_min_cos;
    cfg.coverage_target            = st->coverage_target;
    cfg.expand_max_pages           = st->expand_max_pages;
    cfg.enable_hadamard            = st->enable_hadamard;
    cfg.page_frac                  = st->page_frac;

    if (st->ram_fraction < 0.999f) {
        st->slab_path = build_default_slab_path(st);
        st->owns_slab = (std::getenv("LLAMA_MNEMO_KV_SLAB") == nullptr);
        cfg.nvme_slab_path = st->slab_path.c_str();
    } else {
        cfg.nvme_slab_path = nullptr;
    }

    st->handle = mnemo_kv_create(&cfg);
    if (!st->handle) {
        LLAMA_LOG_ERROR("[mnemo-kv] failed to create engine (L=%d Q=%d KV=%d d=%d ctx=%d slab=%s)\n",
            num_layers, num_q_heads, num_kv_heads, head_dim, max_seq_len,
            st->slab_path.empty() ? "<pure-ram>" : st->slab_path.c_str());
        if (st->owns_slab) remove_file_utf8(st->slab_path);
        return;
    }

    st->layer_uds.resize(static_cast<size_t>(num_layers));
    for (int32_t i = 0; i < num_layers; ++i) {
        st->layer_uds[i] = { st, i, 0.0f };
    }

    if (llama_mnemo_kv_vk::is_state_eligible(*st)) {
        llama_mnemo_kv_vk::register_global_handler(llama_mnemo_kv_custom_op);
        st->vk_gpu = std::make_unique<llama_mnemo_kv_vk>(st);
    }

    const size_t full_kv_bytes = static_cast<size_t>(2) * num_layers * num_kv_heads * head_dim * max_seq_len * 2;
    const size_t k_vb          = (st->kv_quant_mode == MNEMO_KV_QUANT_FP16) ? static_cast<size_t>(head_dim * 2) : static_cast<size_t>((head_dim / 32) * 34);
    const size_t v_vb          = (st->kv_quant_mode == MNEMO_KV_QUANT_K8V4) ? static_cast<size_t>((head_dim / 32) * 18) : k_vb;
    const size_t raw_chunk     = static_cast<size_t>(hgs) * cfg.page_tokens * (k_vb + v_vb);
    const size_t disk_chunk    = (raw_chunk + 4095ULL) & ~4095ULL;
    const int32_t total_pages = (max_seq_len + cfg.page_tokens - 1) / cfg.page_tokens;
    int32_t est_ram_pages = total_pages;
    if (st->ram_fraction < 0.999f) {
        int32_t desired = static_cast<int32_t>(std::lround(total_pages * st->ram_fraction));
        if (st->max_ram_pages > 0) desired = std::min(desired, st->max_ram_pages);
        est_ram_pages = std::clamp(desired, cfg.sink_pages + cfg.recent_pages + 2, total_pages);
    }
    const size_t ram_kv_bytes  = static_cast<size_t>(num_layers) * (num_kv_heads / hgs) * est_ram_pages * disk_chunk + (full_kv_bytes / 32);
    const size_t page_kib      = disk_chunk / 1024;
    const char * qname         = (st->kv_quant_mode == MNEMO_KV_QUANT_K8V4) ? "K8V4" : (st->kv_quant_mode == MNEMO_KV_QUANT_Q8_0 ? "Q8_0" : "FP16");

    std::fprintf(stderr,
        "[mnemo-kv v4.1] ACTIVE: %dL %dQ/%dKV d=%d ctx=%d quant=%s page=%zuKiB ram=%.0f%%(cap=%d) B=%.1f%%(maxP=%d,expP=%d,minP=%d,frac=%.4f) cov=%.2f adapt=%.2f hier=%d reuse=%d(cos=%.2f,minC=%.2f) alpha=%.2f | RAM~%.1fMiB (vs %.1fMiB FP16) | slab=%s\n",
        num_layers, num_q_heads, num_kv_heads, head_dim, max_seq_len,
        qname,
        page_kib, st->ram_fraction * 100.0f, st->max_ram_pages,
        st->budget_frac * 100.0f, st->max_budget_pages, st->expand_max_pages, st->min_budget_pages, st->page_frac,
        st->coverage_target, st->adaptive_top_p, st->hier_quest, st->step_reuse, st->reuse_cos, st->reuse_min_cos,
        st->quest_alpha,
        ram_kv_bytes / (1024.0 * 1024.0), full_kv_bytes / (1024.0 * 1024.0),
        st->slab_path.empty() ? "PURE-RAM" : st->slab_path.c_str());
    std::fflush(stderr);
}

llama_mnemo_kv_bridge::~llama_mnemo_kv_bridge() {
    if (!state_) return;
    if (state_->vk_gpu) {
        state_->vk_gpu->sync_gpu_to_cpu();
    }
    if (state_->handle) {
        mnemo_kv_stats_t s{};
        mnemo_kv_get_stats(state_->handle, &s);
        int32_t final_len = mnemo_kv_seq_len(state_->handle, 0);
        double hit_pct = s.total_page_requests > 0
            ? (100.0 * static_cast<double>(s.ram_hits) / static_cast<double>(s.total_page_requests))
            : 100.0;
        std::fprintf(stderr,
            "[mnemo-kv] summary: final_ctx=%d reqs=%llu ram_hit=%.1f%% pf_rd=%llu sync_rd=%llu ssd_rd=%.1fMiB ssd_wr=%.1fMiB attend=%.1fms io_wait=%.1fms avgP=%.1f cov_exp=%llu cov_warn=%llu uncov=%.3f/%.3f policy=%s\n",
            final_len,
            static_cast<unsigned long long>(s.total_page_requests),
            hit_pct,
            static_cast<unsigned long long>(s.async_prefetch_hits),
            static_cast<unsigned long long>(s.sync_ssd_reads),
            static_cast<double>(s.ssd_bytes_read) / (1024.0 * 1024.0),
            static_cast<double>(s.ssd_bytes_written) / (1024.0 * 1024.0),
            s.total_attend_ms,
            s.total_io_wait_ms,
            s.avg_selected_pages,
            static_cast<unsigned long long>(s.coverage_expansions),
            static_cast<unsigned long long>(s.coverage_warnings),
            s.last_uncovered_mass_mean,
            s.last_uncovered_mass_worst,
            s.active_eviction_policy == 2 ? "S3-FIFO" : "LRU");
        std::fflush(stderr);
        mnemo_kv_destroy(state_->handle);
        state_->handle = nullptr;
    }
    state_->vk_gpu.reset();
    if (state_->owns_slab && !state_->slab_path.empty()) {
        remove_file_utf8(state_->slab_path);
    }
}

bool llama_mnemo_kv_bridge::is_valid() const {
    return state_ && state_->handle != nullptr;
}

void llama_mnemo_kv_bridge::set_cur_pos(int32_t pos0, int32_t n_tokens) const {
    if (!state_) return;
    state_->cur_pos0     = pos0;
    state_->cur_n_tokens = n_tokens;
    if (state_->vk_gpu && n_tokens > 8 && state_->vk_gpu->is_gpu_active()) {
        state_->vk_gpu->sync_gpu_to_cpu();
    }
}

void llama_mnemo_kv_bridge::reset() {
    if (state_ && state_->handle) {
        if (state_->vk_gpu) state_->vk_gpu->on_reset();
        mnemo_kv_reset(state_->handle);
        state_->decode_steps = 0;
        state_->last_total_attend_ms = 0.0;
        state_->last_total_io_ms = 0.0;
        state_->decode_attend_ms = 0.0;
        state_->decode_io_ms = 0.0;
    }
}

void llama_mnemo_kv_bridge::truncate(int32_t new_seq_len) {
    if (state_ && state_->handle) {
        if (state_->vk_gpu) state_->vk_gpu->on_truncate(new_seq_len);
        mnemo_kv_truncate(state_->handle, new_seq_len);
    }
}

bool llama_mnemo_kv_bridge::state_save(std::vector<uint8_t> & out) const {
    if (!state_ || !state_->handle) return false;
    if (state_->vk_gpu) state_->vk_gpu->sync_gpu_to_cpu();
    void * buf = nullptr; size_t n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = mnemo_kv_save_state(state_->handle, &buf, &n);
    if (rc != 0) {
        LLAMA_LOG_WARN("[mnemo-kv] state_save failed rc=%d\n", rc);
        return false;
    }
    out.assign(static_cast<uint8_t *>(buf), static_cast<uint8_t *>(buf) + n);
    mnemo_kv_free_buffer(buf);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    LLAMA_LOG_INFO("[mnemo-kv] state_save: %.1f MiB in %.1f ms\n", n / 1048576.0, ms);
    return true;
}

bool llama_mnemo_kv_bridge::state_load(const uint8_t * data, size_t size) {
    if (!state_ || !state_->handle) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const int rc = mnemo_kv_load_state(state_->handle, data, size);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != 0) {
        LLAMA_LOG_WARN("[mnemo-kv] state_load failed rc=%d (%.1f ms)\n", rc, ms);
        return false;
    }
    if (state_->vk_gpu) state_->vk_gpu->on_state_load();
    LLAMA_LOG_INFO("[mnemo-kv] state_load: %.1f MiB in %.1f ms\n", size / 1048576.0, ms);
    return true;
}

ggml_tensor * llama_mnemo_kv_bridge::build_attn_op(
    ggml_context * ctx,
    ggml_tensor  * q_cur,
    ggml_tensor  * k_cur,
    ggml_tensor  * v_cur,
    ggml_tensor  * pos_meta,
    float          kq_scale,
    int32_t        dense_layer_idx,
    ggml_tensor  * sinks
) {
    if (!state_ || !state_->handle || dense_layer_idx < 0 || dense_layer_idx >= state_->num_layers) {
        return nullptr;
    }
    ggml_tensor * q_c = (q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur)) ? q_cur : ggml_cont(ctx, q_cur);
    ggml_tensor * k_c = (k_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(k_cur)) ? k_cur : ggml_cont(ctx, k_cur);
    ggml_tensor * v_c = (v_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(v_cur)) ? v_cur : ggml_cont(ctx, v_cur);

    auto & ud = state_->layer_uds[static_cast<size_t>(dense_layer_idx)];
    ud.kq_scale = kq_scale;

    const int64_t n_tokens = q_c->ne[2];
    const int64_t out_dim  = static_cast<int64_t>(state_->num_q_heads) * state_->head_dim;

    if (sinks != nullptr) {
        ggml_tensor * s_c = (sinks->type == GGML_TYPE_F32 && ggml_is_contiguous(sinks)) ? sinks : ggml_cont(ctx, sinks);
        ggml_tensor * args[5] = { q_c, k_c, v_c, pos_meta, s_c };
        return ggml_custom_4d(
            ctx,
            GGML_TYPE_F32,
            out_dim, n_tokens, 1, 1,
            args, 5,
            llama_mnemo_kv_custom_op,
            /*n_tasks=*/GGML_N_TASKS_MAX,
            &ud
        );
    }

    ggml_tensor * args[4] = { q_c, k_c, v_c, pos_meta };
    ggml_tensor * out = ggml_custom_4d(
        ctx,
        GGML_TYPE_F32,
        out_dim, n_tokens, 1, 1,
        args, 4,
        llama_mnemo_kv_custom_op,
        /*n_tasks=*/GGML_N_TASKS_MAX,
        &ud
    );
    return out;
}

ggml_tensor * llama_mnemo_kv_bridge::build_attn_op_qsa(
    ggml_context * ctx,
    ggml_tensor  * q_cur,
    ggml_tensor  * k_cur,
    ggml_tensor  * v_cur,
    ggml_tensor  * pos_meta,
    ggml_tensor  * sel_idx,
    float          kq_scale,
    int32_t        dense_layer_idx
) {
    if (!state_ || !state_->handle || dense_layer_idx < 0 || dense_layer_idx >= state_->num_layers) {
        return nullptr;
    }
    ggml_tensor * q_c   = (q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur)) ? q_cur : ggml_cont(ctx, q_cur);
    ggml_tensor * k_c   = (k_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(k_cur)) ? k_cur : ggml_cont(ctx, k_cur);
    ggml_tensor * v_c   = (v_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(v_cur)) ? v_cur : ggml_cont(ctx, v_cur);
    ggml_tensor * sel_c = (sel_idx->type == GGML_TYPE_I32 && ggml_is_contiguous(sel_idx)) ? sel_idx : ggml_cont(ctx, sel_idx);

    auto & ud = state_->layer_uds[static_cast<size_t>(dense_layer_idx)];
    ud.kq_scale = kq_scale;

    const int64_t n_tokens = q_c->ne[2];
    const int64_t out_dim  = static_cast<int64_t>(state_->num_q_heads) * state_->head_dim;

    ggml_tensor * args[5] = { q_c, k_c, v_c, pos_meta, sel_c };
    ggml_tensor * out = ggml_custom_4d(
        ctx,
        GGML_TYPE_F32,
        out_dim, n_tokens, 1, 1,
        args, 5,
        llama_mnemo_kv_custom_op,
        /*n_tasks=*/GGML_N_TASKS_MAX,
        &ud
    );
    return out;
}
