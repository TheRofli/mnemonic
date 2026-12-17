#include "llama-mec.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_mec {
    struct layer {
        bool cached = false;
        std::vector<ggml_tensor *> w;    // expert tensors in system memory: gate_up or gate/up, then down
        std::vector<ggml_tensor *> bank; // device banks, one per w: [ne0, ne1, n_slots]
        ggml_tensor * slot_map = nullptr; // I32 [1, n_expert]: bank slot or -1
        ggml_tensor * miss_map = nullptr; // I32 [1, n_expert]: the expert if not in the bank, else -1
        int32_t n_slots = 0;
        size_t  expert_bytes = 0;         // bytes of one expert over all of w
        std::vector<int32_t> slot_of;     // [n_expert] host mirror of slot_map
        std::vector<int32_t> miss_of;     // [n_expert] host mirror of miss_map
        std::vector<int32_t> expert_in;   // [n_slots]
        std::vector<float>   score;       // [n_expert] decayed number of windows in which the expert was used
    };

    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> bank_of;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> alias_of; // I32 [nb2/4, n_expert] alias of the bytes of w
    ggml_context_ptr ctx_alias;
    bool gather = true;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    int64_t max_tokens = 8;
    // prompt ubatches of at least this many tokens copy each layer's experts to the device once (get_rows of the raw
    // bytes) and multiply there; smaller ones read the experts in system memory directly (0: always direct)
    int64_t prompt_copy_min = 128;
    ggml_tensor * arange = nullptr; // I32 [n_expert]: 0 .. n_expert-1
    size_t  bank_bytes = 0;
    int64_t n_expert   = 0;
    ggml_backend_dev_t dev = nullptr;

    // dynamic part: the graph records the clock of the last use of every selected expert (set_rows), the host reads it
    // every `window` decode steps and swaps the experts whose decayed use beats the coldest cached ones
    bool dynamic = true;
    ggml_context_ptr ctx_dyn;
    ggml_backend_buffer_ptr buf_dyn;
    ggml_tensor * last_used = nullptr; // F32 [1, n_layer*n_expert]
    ggml_tensor * clock     = nullptr; // F32 [1, 1]
    float   clock_value = 0.0f;        // kept alive for the async upload
    int64_t steps       = 0;
    int64_t window      = 8;
    float   decay       = 0.95f;
    float   hysteresis  = 0.75f;
    int32_t max_swaps_layer = 8;    // window 8, 8 / layer, 128 / tick: 54.0 tok/s vs 52.7 at 4 / 48 (Qwen4 UD-Q4_K_XL, 6.2 GB)
    int32_t max_swaps_tick  = 128;
    float   last_check  = 0.0f;
    std::vector<float> last_used_host;

    // prefill: the selected experts of each large ubatch are logged (F32 ids), counted on the host, and the first decode
    // step after a prompt reorders the banks to the prompt's experts in one large swap
    ggml_tensor * plog = nullptr;      // F32 [n_used*plog_tokens, n_layer]
    int64_t plog_tokens  = 2048;
    int64_t plog_pending = 0;          // ids per layer to read at the next tick
    bool    prompt_seen  = false;
    int64_t n_used       = 0;
    std::vector<float> plog_host;
    std::vector<std::vector<float>> prompt_count; // [n_layer][n_expert]
    int32_t max_swaps_prompt = 2048;
    // learned profile, written every few hundred decode steps (LLAMA_MEC_PROF_OUT)
    std::string prof_out;
    // stats
    int64_t stat_windows = 0, stat_used = 0, stat_used_cached = 0, stat_swaps = 0;
};

static std::mutex g_mec_mutex;
static std::map<const llama_model *, std::unique_ptr<llama_mec>> g_mec;
static std::map<const llama_model *, bool> g_mec_tried;

static bool mec_is_sysmem(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr) {
        return false;
    }
    const char * name = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
    const size_t n = strlen(name);
    return n >= 7 && strcmp(name + n - 7, "_Sysmem") == 0;
}

// MNEME_PROF_V1 n_layer n_expert, then per layer: "L il n_expert n_nonzero e:count ..."
static std::vector<std::vector<double>> mec_read_profile(const char * path, size_t n_layer, int64_t n_expert) {
    std::vector<std::vector<double>> res;
    FILE * f = path ? fopen(path, "r") : nullptr;
    if (f == nullptr) {
        return res;
    }
    res.assign(n_layer, std::vector<double>(n_expert, 0.0));
    char head[64] = {};
    int nl = 0, ne = 0;
    if (fscanf(f, "%63s %d %d", head, &nl, &ne) != 3 || strcmp(head, "MNEME_PROF_V1") != 0) {
        fclose(f);
        res.clear();
        return res;
    }
    char tag[8];
    while (fscanf(f, "%7s", tag) == 1) {
        if (strcmp(tag, "L") != 0) {
            break;
        }
        int il = 0, n_e = 0, n_nz = 0;
        if (fscanf(f, "%d %d %d", &il, &n_e, &n_nz) != 3) {
            break;
        }
        for (int i = 0; i < n_nz; ++i) {
            int e = 0;
            double c = 0;
            if (fscanf(f, "%d:%lf", &e, &c) != 2) {
                break;
            }
            if (il >= 0 && (size_t) il < n_layer && e >= 0 && e < n_expert) {
                res[il][e] = c;
            }
        }
    }
    fclose(f);
    return res;
}

static void mec_copy_expert(ggml_context * vctx, ggml_tensor * w, int32_t e, ggml_tensor * bank, int32_t s, int32_t n) {
    ggml_tensor * src = ggml_view_3d(vctx, w,    w->ne[0],    w->ne[1],    n, w->nb[1],    w->nb[2],    (size_t) e*w->nb[2]);
    ggml_tensor * dst = ggml_view_3d(vctx, bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], (size_t) s*bank->nb[2]);
    ggml_backend_view_init(src);
    ggml_backend_view_init(dst);
    ggml_backend_tensor_copy(src, dst);
}

static std::unique_ptr<llama_mec> mec_build(const llama_model & model) {
    const char * mib_env = getenv("LLAMA_MEC_MIB");
    const double mib = mib_env ? atof(mib_env) : 0.0;
    if (mib <= 0.0) {
        return nullptr;
    }
    auto mec = std::make_unique<llama_mec>();
    if (const char * v = getenv("LLAMA_MEC_MAX_TOKENS")) {
        mec->max_tokens = std::max<int64_t>(1, atoll(v));
    }
    if (const char * v = getenv("LLAMA_MEC_PROMPT_COPY")) { mec->prompt_copy_min = std::max<int64_t>(0, atoll(v)); }
    if (const char * v = getenv("LLAMA_MEC_DYNAMIC"))    { mec->dynamic = atoi(v) != 0; }
    if (const char * v = getenv("LLAMA_MEC_GATHER"))     { mec->gather = atoi(v) != 0; }
    if (const char * v = getenv("LLAMA_MEC_WINDOW"))     { mec->window = std::max<int64_t>(1, atoll(v)); }
    if (const char * v = getenv("LLAMA_MEC_DECAY"))      { mec->decay = (float) atof(v); }
    if (const char * v = getenv("LLAMA_MEC_HYST"))       { mec->hysteresis = (float) atof(v); }
    if (const char * v = getenv("LLAMA_MEC_SWAPS"))      { mec->max_swaps_tick = std::max(0, atoi(v)); }
    if (const char * v = getenv("LLAMA_MEC_SWAPS_LAYER")) { mec->max_swaps_layer = std::max(0, atoi(v)); }
    if (const char * v = getenv("LLAMA_MEC_SWAPS_PROMPT")) { mec->max_swaps_prompt = std::max(0, atoi(v)); }
    if (const char * v = getenv("LLAMA_MEC_PROF_OUT"))   { mec->prof_out = v; }
    mec->n_used = model.hparams.n_expert_used_max();

    const size_t n_layer = model.layers.size();
    mec->layers.resize(n_layer);
    ggml_backend_buffer_type_t dev_buft = nullptr;
    int64_t n_expert = 0;
    for (size_t il = 0; il < n_layer; ++il) {
        const llama_layer & L = model.layers[il];
        std::vector<ggml_tensor *> w;
        for (ggml_tensor * t : { L.ffn_gate_up_exps, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps }) {
            if (t != nullptr) {
                w.push_back(t);
            }
        }
        if (w.empty() || !std::all_of(w.begin(), w.end(), mec_is_sysmem)) {
            continue;
        }
        bool ok = true;
        for (ggml_tensor * t : w) {
            ok = ok && ggml_is_contiguous(t) && t->ne[2] == w[0]->ne[2];
        }
        if (!ok) {
            continue;
        }
        if (dev_buft == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w[0]->buffer));
            dev_buft = dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
            mec->dev = dev;
        }
        auto & ml = mec->layers[il];
        ml.w = w;
        for (ggml_tensor * t : w) {
            ml.expert_bytes += t->nb[2];
        }
        n_expert = std::max<int64_t>(n_expert, w[0]->ne[2]);
    }
    if (dev_buft == nullptr) {
        LLAMA_LOG_WARN("%s: no layer keeps its experts in a _Sysmem buffer (use -ot exps=Vulkan0_Sysmem), cache is off\n", __func__);
        return nullptr;
    }

    // initial hot set: the experts with the most uses per byte over all layers, from the profile
    const char * prof_path = getenv("LLAMA_MEC_PROF");
    auto prof = mec_read_profile(prof_path, n_layer, n_expert);
    struct cand { double score; int32_t il; int32_t e; };
    std::vector<cand> cands;
    for (size_t il = 0; il < n_layer; ++il) {
        const auto & ml = mec->layers[il];
        if (ml.w.empty()) {
            continue;
        }
        const int64_t ne = ml.w[0]->ne[2];
        for (int64_t e = 0; e < ne; ++e) {
            // without a profile every layer gets the same share of its experts (round robin by expert index): a layer
            // without a bank is never cached, its matmuls read system memory over PCIe and nothing swaps in later
            // (Qwen3.8 UD-Q2_K_XL: the smallest-expert layers took the whole budget, 32 of 39 layers uncached, 10.5 tok/s)
            double c = prof.empty() ? 1.0/(1.0 + (double) e) : prof[il][e];
            cands.push_back({ c/(double) ml.expert_bytes, (int32_t) il, (int32_t) e });
        }
    }
    std::stable_sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) { return a.score > b.score; });

    size_t budget = (size_t) (mib*1024.0*1024.0);
    // never ask for more than the device has free (VK_EXT_memory_budget; the context has reserved its compute buffers
    // without the cache already) less the prompt copy of the largest expert tensor and a headroom for the draft context
    // and the driver: past it Windows pages buffers out of VRAM and decode falls by a third or more (the VRAM cliff, with
    // less than ~800 MiB left at the end: Qwen4 Q4 + MTP 73 tok/s at a 6400 MiB bank, 46 at 7200; Qwen3.8 Q2 + MTP 26
    // at 3600, 17 at 4000). LLAMA_MEC_RESERVE_MIB: the headroom (default 1100), < 0: no cap
    {
        const char * rv = getenv("LLAMA_MEC_RESERVE_MIB");
        const double headroom_mib = rv ? atof(rv) : 1100.0;
        size_t copy_bytes = 0;
        if (mec->gather && mec->prompt_copy_min > 0) {
            for (const auto & ml : mec->layers) {
                for (ggml_tensor * t : ml.w) {
                    copy_bytes = std::max(copy_bytes, ggml_nbytes(t));
                }
            }
        }
        const double reserve_mib = headroom_mib + copy_bytes/1048576.0;
        size_t vfree = 0, vtotal = 0;
        if (mec->dev != nullptr) {
            ggml_backend_dev_memory(mec->dev, &vfree, &vtotal);
        }
        LLAMA_LOG_INFO("%s: device memory %.0f MiB free of %.0f MiB before the banks, reserve %.0f MiB\n", __func__,
            vfree/1048576.0, vtotal/1048576.0, headroom_mib >= 0.0 ? reserve_mib : -1.0);
        if (headroom_mib >= 0.0 && vtotal > 0 && vfree > 0) {
            const size_t reserve = (size_t) (reserve_mib*1048576.0);
            const size_t cap = vfree > reserve ? vfree - reserve : 0;
            if (budget > cap) {
                LLAMA_LOG_WARN("%s: bank budget %.0f MiB cut to %.0f MiB, the free device memory less the reserve\n",
                    __func__, budget/1048576.0, cap/1048576.0);
                budget = cap;
            }
        }
    }
    const size_t align  = ggml_backend_buft_get_alignment(dev_buft);
    std::vector<std::vector<int32_t>> picked(n_layer);
    size_t used = 0;
    // a floor of n_used slots per layer first (when the budget allows it for every layer), so that a profile with an
    // empty or cold layer still leaves that layer a bank the dynamic swaps can fill
    {
        size_t floor_bytes = 0;
        for (size_t il = 0; il < n_layer; ++il) {
            floor_bytes += mec->layers[il].w.empty() ? 0 : mec->layers[il].expert_bytes*(size_t) mec->n_used;
        }
        if (mec->n_used > 0 && floor_bytes + 4*align*n_layer < budget/2) {
            std::vector<int32_t> left(n_layer, 0);
            for (size_t il = 0; il < n_layer; ++il) {
                left[il] = mec->layers[il].w.empty() ? 0 : (int32_t) mec->n_used;
            }
            for (const cand & c : cands) {
                if (left[c.il] > 0) {
                    left[c.il]--;
                    used += mec->layers[c.il].expert_bytes;
                    picked[c.il].push_back(c.e);
                }
            }
        }
    }
    for (const cand & c : cands) {
        const size_t b = mec->layers[c.il].expert_bytes;
        if (used + b + 4*align > budget) {
            continue;
        }
        if (std::find(picked[c.il].begin(), picked[c.il].end(), c.e) != picked[c.il].end()) {
            continue;
        }
        used += b;
        picked[c.il].push_back(c.e);
    }

    // tensors: the banks of the layers with picked experts, the maps of every layer with experts in system memory
    size_t n_tensors = 0;
    for (size_t il = 0; il < n_layer; ++il) {
        if (!picked[il].empty()) {
            n_tensors += mec->layers[il].w.size() + 2;
        }
    }
    if (n_tensors == 0) {
        LLAMA_LOG_WARN("%s: budget %.0f MiB holds no expert, cache is off\n", __func__, budget/1048576.0);
        return nullptr;
    }
    ggml_init_params ip = { (n_tensors + 1)*ggml_tensor_overhead(), nullptr, true };
    mec->ctx.reset(ggml_init(ip));
    for (size_t il = 0; il < n_layer; ++il) {
        auto & ml = mec->layers[il];
        if (picked[il].empty()) {
            continue;
        }
        std::sort(picked[il].begin(), picked[il].end());
        ml.cached  = true;
        ml.n_slots = (int32_t) picked[il].size();
        for (ggml_tensor * t : ml.w) {
            ggml_tensor * b = ggml_new_tensor_3d(mec->ctx.get(), t->type, t->ne[0], t->ne[1], ml.n_slots);
            GGML_ASSERT(b->nb[1] == t->nb[1] && b->nb[2] == t->nb[2]);
            ggml_format_name(b, "mec.%s", t->name);
            ml.bank.push_back(b);
            mec->bank_of[t] = b;
        }
        const int64_t ne = ml.w[0]->ne[2];
        ml.slot_map = ggml_new_tensor_2d(mec->ctx.get(), GGML_TYPE_I32, 1, ne);
        ml.miss_map = ggml_new_tensor_2d(mec->ctx.get(), GGML_TYPE_I32, 1, ne);
        ggml_format_name(ml.slot_map, "mec.slot_map-%zu", il);
        ggml_format_name(ml.miss_map, "mec.miss_map-%zu", il);
    }
    mec->arange = ggml_new_tensor_1d(mec->ctx.get(), GGML_TYPE_I32, n_expert);
    ggml_set_name(mec->arange, "mec.arange");
    mec->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mec->ctx.get(), dev_buft));
    if (!mec->buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate %.1f MiB of expert banks\n", __func__, used/1024.0/1024.0);
        return nullptr;
    }
    ggml_backend_buffer_set_usage(mec->buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    mec->bank_bytes = ggml_backend_buffer_get_size(mec->buf.get());
    mec->n_expert   = n_expert;
    {
        std::vector<int32_t> ar((size_t) n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            ar[(size_t) e] = (int32_t) e;
        }
        ggml_backend_tensor_set(mec->arange, ar.data(), 0, ar.size()*sizeof(int32_t));
    }

    if (mec->dynamic) {
        ggml_init_params dp = { 4*ggml_tensor_overhead(), nullptr, true };
        mec->ctx_dyn.reset(ggml_init(dp));
        mec->last_used = ggml_new_tensor_2d(mec->ctx_dyn.get(), GGML_TYPE_F32, 1, (int64_t) n_layer*n_expert);
        mec->clock     = ggml_new_tensor_2d(mec->ctx_dyn.get(), GGML_TYPE_F32, 1, 1);
        mec->plog      = ggml_new_tensor_2d(mec->ctx_dyn.get(), GGML_TYPE_F32, mec->n_used*mec->plog_tokens, (int64_t) n_layer);
        ggml_set_name(mec->last_used, "mec.last_used");
        ggml_set_name(mec->clock, "mec.clock");
        ggml_set_name(mec->plog, "mec.prompt_log");
        mec->buf_dyn.reset(ggml_backend_alloc_ctx_tensors_from_buft(mec->ctx_dyn.get(), dev_buft));
        if (!mec->buf_dyn) {
            mec->dynamic = false;
        } else {
            ggml_backend_buffer_clear(mec->buf_dyn.get(), 0);
            mec->last_used_host.assign((size_t) n_layer*n_expert, 0.0f);
            mec->plog_host.assign((size_t) ggml_nelements(mec->plog), 0.0f);
            mec->prompt_count.assign(n_layer, std::vector<float>(n_expert, 0.0f));
        }
    }

    // raw-byte aliases of the system memory experts, for the gather of the misses (mul_mat_vec_id only: ubatch <= 8)
    if (mec->gather && mec->max_tokens <= 8) {
        size_t n_alias = 0;
        for (const auto & ml : mec->layers) {
            n_alias += ml.cached ? ml.w.size() : 0;
        }
        ggml_init_params ap = { (n_alias + 1)*ggml_tensor_overhead(), nullptr, true };
        mec->ctx_alias.reset(ggml_init(ap));
        for (const auto & ml : mec->layers) {
            if (!ml.cached) {
                continue;
            }
            for (ggml_tensor * t : ml.w) {
                if (t->nb[2] % 4 != 0 || t->nb[1]*t->ne[1] != t->nb[2]) {
                    continue;
                }
                ggml_tensor * a = ggml_new_tensor_2d(mec->ctx_alias.get(), GGML_TYPE_I32, (int64_t) (t->nb[2]/4), t->ne[2]);
                ggml_format_name(a, "mec.raw.%s", t->name);
                if (ggml_backend_tensor_alloc(t->buffer, a, t->data) == GGML_STATUS_SUCCESS) {
                    mec->alias_of[t] = a;
                }
            }
        }
    } else {
        mec->gather = false;
    }

    // fill the banks: runs of consecutive experts are copied together
    const auto t0 = std::chrono::steady_clock::now();
    ggml_init_params vp = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr vctx(ggml_init(vp));
    int32_t n_cached = 0, n_layers_cached = 0;
    for (size_t il = 0; il < n_layer; ++il) {
        auto & ml = mec->layers[il];
        if (!ml.cached) {
            continue;
        }
        const int64_t ne = ml.w[0]->ne[2];
        ml.slot_of.assign(ne, -1);
        ml.expert_in = picked[il];
        for (int32_t s = 0; s < ml.n_slots; ++s) {
            ml.slot_of[picked[il][s]] = s;
        }
        for (int32_t s = 0; s < ml.n_slots; ) {
            int32_t n = 1;
            while (s + n < ml.n_slots && picked[il][s + n] == picked[il][s] + n) {
                n++;
            }
            for (size_t ip = 0; ip < ml.w.size(); ++ip) {
                ggml_reset(vctx.get());
                mec_copy_expert(vctx.get(), ml.w[ip], picked[il][s], ml.bank[ip], s, n);
            }
            s += n;
        }
        ml.miss_of.assign(ne, -1);
        for (int64_t e = 0; e < ne; ++e) {
            ml.miss_of[e] = ml.slot_of[e] < 0 ? (int32_t) e : -1;
        }
        ggml_backend_tensor_set(ml.slot_map, ml.slot_of.data(), 0, ne*sizeof(int32_t));
        ggml_backend_tensor_set(ml.miss_map, ml.miss_of.data(), 0, ne*sizeof(int32_t));
        // prior of the dynamic scores: the profile share, scaled so that a cached expert keeps its slot for a while
        ml.score.assign(ne, 0.0f);
        if (!prof.empty()) {
            double mx = 0.0;
            for (int64_t e = 0; e < ne; ++e) {
                mx = std::max(mx, prof[il][e]);
            }
            for (int64_t e = 0; e < ne && mx > 0.0; ++e) {
                ml.score[e] = (float) (4.0*prof[il][e]/mx);
            }
        } else {
            for (int32_t s = 0; s < ml.n_slots; ++s) {
                ml.score[picked[il][s]] = 1.0f;
            }
        }
        n_cached += ml.n_slots;
        n_layers_cached++;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    size_t total_bytes = 0;
    int64_t total_experts = 0;
    for (const auto & ml : mec->layers) {
        if (!ml.w.empty()) {
            total_bytes   += ml.expert_bytes*ml.w[0]->ne[2];
            total_experts += ml.w[0]->ne[2];
        }
    }
    LLAMA_LOG_INFO("%s: %s banks %.1f MiB: %d experts in %d layers (%.1f%% of %lld, %.1f%% of %.1f MiB), filled in %.0f ms, profile %s, ubatch <= %lld, prompt copy >= %lld\n",
        __func__, ggml_backend_buft_name(dev_buft), mec->bank_bytes/1024.0/1024.0, n_cached, n_layers_cached,
        100.0*n_cached/std::max<int64_t>(1, total_experts), (long long) total_experts, 100.0*used/std::max<size_t>(1, total_bytes), total_bytes/1024.0/1024.0,
        ms, prof.empty() ? "none" : prof_path, (long long) mec->max_tokens, (long long) (mec->gather ? mec->prompt_copy_min : 0));
    return mec;
}

llama_mec * llama_mec_init(const llama_model & model) {
    std::lock_guard<std::mutex> lock(g_mec_mutex);
    auto it = g_mec.find(&model);
    if (it != g_mec.end()) {
        return it->second.get();
    }
    if (g_mec_tried[&model]) {
        return nullptr;
    }
    g_mec_tried[&model] = true;
    auto mec = mec_build(model);
    if (!mec) {
        return nullptr;
    }
    llama_mec * res = mec.get();
    g_mec[&model] = std::move(mec);
    return res;
}

const llama_mec * llama_mec_get(const llama_model & model) {
    std::lock_guard<std::mutex> lock(g_mec_mutex);
    auto it = g_mec.find(&model);
    return it != g_mec.end() ? it->second.get() : nullptr;
}

void llama_mec_free(const llama_model & model) {
    std::lock_guard<std::mutex> lock(g_mec_mutex);
    g_mec.erase(&model);
    g_mec_tried.erase(&model);
}

bool llama_mec_lookup(const llama_mec * mec, ggml_context * ctx, int il, ggml_tensor * selected_experts, ggml_tensor ** slots, ggml_tensor ** miss, ggml_tensor ** upd) {
    *upd = nullptr;
    if (mec == nullptr || il < 0 || (size_t) il >= mec->layers.size() || !mec->layers[il].cached) {
        return false;
    }
    const int64_t n_used   = selected_experts->ne[0];
    const int64_t n_tokens = selected_experts->ne[1];
    if (n_tokens < 1) {
        return false;
    }
    if (n_tokens > mec->max_tokens) {
        // a prompt ubatch reads the experts from system memory; its selected experts are logged for the next rebalance
        if (mec->dynamic && mec->plog != nullptr && n_used == mec->n_used) {
            const int64_t n_rec = std::min<int64_t>(n_used*n_tokens, mec->plog->ne[0]);
            ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx, selected_experts);
            ids = ggml_view_1d(ctx, ggml_reshape_1d(ctx, ids, n_used*n_tokens), n_rec, 0);
            *upd = ggml_cpy(ctx, ids, ggml_view_1d(ctx, mec->plog, n_rec, (size_t) il*mec->plog->nb[1]));
        }
        return false;
    }
    const auto & ml = mec->layers[il];
    ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx, selected_experts);
    ids = ggml_reshape_1d(ctx, ids, n_used*n_tokens);
    *slots = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ml.slot_map, ids), n_used, n_tokens);
    *miss  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ml.miss_map, ids), n_used, n_tokens);
    if (mec->dynamic) {
        // last_used[il][e] = clock for every selected expert e
        ggml_tensor * dst  = ggml_view_2d(ctx, mec->last_used, 1, mec->n_expert, mec->last_used->nb[1], (size_t) il*mec->n_expert*mec->last_used->nb[1]);
        ggml_tensor * rows = ggml_repeat_4d(ctx, mec->clock, 1, n_used*n_tokens, 1, 1);
        *upd = ggml_set_rows(ctx, dst, rows, ids);
    }
    return true;
}

// swaps expert e (system memory) into the bank slot of the cached expert v: async device copies, host maps updated
static void mec_swap(llama_mec * mec, ggml_backend_t backend, ggml_context * vctx, llama_mec::layer & ml, int32_t e, int32_t v) {
    const int32_t s = ml.slot_of[v];
    for (size_t ip = 0; ip < ml.w.size(); ++ip) {
        ggml_reset(vctx);
        ggml_tensor * w = ml.w[ip];
        ggml_tensor * b = ml.bank[ip];
        ggml_tensor * src = ggml_view_3d(vctx, w, w->ne[0], w->ne[1], 1, w->nb[1], w->nb[2], (size_t) e*w->nb[2]);
        ggml_tensor * dst = ggml_view_3d(vctx, b, b->ne[0], b->ne[1], 1, b->nb[1], b->nb[2], (size_t) s*b->nb[2]);
        ggml_backend_view_init(src);
        ggml_backend_view_init(dst);
        ggml_backend_tensor_copy_async(backend, backend, src, dst);
    }
    ml.slot_of[v] = -1;
    ml.miss_of[v] = v;
    ml.slot_of[e] = s;
    ml.miss_of[e] = -1;
    ml.expert_in[s] = e;
    mec->stat_swaps++;
}

// swaps the k hottest missed experts of a layer for its coldest cached ones while they beat them by the hysteresis
static int32_t mec_swap_layer(llama_mec * mec, ggml_backend_t backend, ggml_context * vctx, llama_mec::layer & ml, int32_t k_max) {
    struct cand { float score; int32_t e; };
    std::vector<cand> hot, cold;
    const int64_t ne = ml.w[0]->ne[2];
    for (int64_t e = 0; e < ne; ++e) {
        (ml.slot_of[e] < 0 ? hot : cold).push_back({ ml.score[e], (int32_t) e });
    }
    const int32_t k = std::min<int32_t>({ k_max, (int32_t) hot.size(), (int32_t) cold.size() });
    if (k <= 0) {
        return 0;
    }
    std::partial_sort(hot.begin(),  hot.begin()  + k, hot.end(),  [](const cand & a, const cand & b) { return a.score > b.score; });
    std::partial_sort(cold.begin(), cold.begin() + k, cold.end(), [](const cand & a, const cand & b) { return a.score < b.score; });
    int32_t n = 0;
    for (int32_t i = 0; i < k; ++i) {
        if (hot[i].score <= cold[i].score + mec->hysteresis) {
            break;
        }
        mec_swap(mec, backend, vctx, ml, hot[i].e, cold[i].e);
        n++;
    }
    if (n > 0) {
        ggml_backend_tensor_set_async(backend, ml.slot_map, ml.slot_of.data(), 0, ne*sizeof(int32_t));
        ggml_backend_tensor_set_async(backend, ml.miss_map, ml.miss_of.data(), 0, ne*sizeof(int32_t));
    }
    return n;
}

// the decayed scores as a profile for the next session (MNEME_PROF_V1, counts = score*100)
static void mec_save_profile(llama_mec * mec) {
    if (mec->prof_out.empty()) {
        return;
    }
    const std::string tmp = mec->prof_out + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (f == nullptr) {
        return;
    }
    fprintf(f, "MNEME_PROF_V1 %zu %lld\n", mec->layers.size(), (long long) mec->n_expert);
    for (size_t il = 0; il < mec->layers.size(); ++il) {
        const auto & ml = mec->layers[il];
        if (!ml.cached) {
            continue;
        }
        std::vector<std::pair<long long, int>> r;
        for (size_t e = 0; e < ml.score.size(); ++e) {
            const long long c = std::llround(ml.score[e]*100.0f);
            if (c > 0) {
                r.emplace_back(c, (int) e);
            }
        }
        std::sort(r.begin(), r.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        fprintf(f, "L %zu %zu %zu", il, ml.score.size(), r.size());
        for (const auto & [c, e] : r) {
            fprintf(f, " %d:%lld", e, c);
        }
        fprintf(f, "\n");
    }
    fclose(f);
    std::remove(mec->prof_out.c_str());
    std::rename(tmp.c_str(), mec->prof_out.c_str());
}

// every `window` decode steps: read the clocks of the last uses, update the decayed scores, swap hot missed experts in
static void mec_rebalance(llama_mec * mec, ggml_backend_t backend) {
    ggml_backend_tensor_get(mec->last_used, mec->last_used_host.data(), 0, ggml_nbytes(mec->last_used));
    const float since = mec->last_check;
    mec->last_check = mec->clock_value;

    ggml_init_params vp = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr vctx(ggml_init(vp));
    int32_t swaps_left = mec->max_swaps_tick;
    for (size_t il = 0; il < mec->layers.size(); ++il) {
        auto & ml = mec->layers[il];
        if (!ml.cached) {
            continue;
        }
        const int64_t ne = ml.w[0]->ne[2];
        const float * lu = mec->last_used_host.data() + il*mec->n_expert;
        for (int64_t e = 0; e < ne; ++e) {
            const bool used = lu[e] > since;
            ml.score[e] = ml.score[e]*mec->decay + (used ? 1.0f : 0.0f);
            if (used) {
                mec->stat_used++;
                mec->stat_used_cached += ml.slot_of[e] >= 0;
            }
        }
        if (swaps_left > 0) {
            swaps_left -= mec_swap_layer(mec, backend, vctx.get(), ml, std::min(mec->max_swaps_layer, swaps_left));
        }
    }
    mec->stat_windows++;
    if (mec->stat_windows % 64 == 0) {
        LLAMA_LOG_WARN("llama_mec: %lld decode steps, experts used in the last windows: %.1f%% cached, %lld swaps\n",
            (long long) mec->steps, 100.0*mec->stat_used_cached/std::max<int64_t>(1, mec->stat_used), (long long) mec->stat_swaps);
        mec->stat_used = mec->stat_used_cached = 0;
        mec_save_profile(mec);
    }
}

// the selected experts of the last prompt ubatch, logged by its graph
static void mec_read_prompt_log(llama_mec * mec) {
    ggml_backend_tensor_get(mec->plog, mec->plog_host.data(), 0, ggml_nbytes(mec->plog));
    const int64_t row = mec->plog->ne[0];
    for (size_t il = 0; il < mec->layers.size(); ++il) {
        if (!mec->layers[il].cached) {
            continue;
        }
        const float * ids = mec->plog_host.data() + il*row;
        auto & cnt = mec->prompt_count[il];
        for (int64_t i = 0; i < mec->plog_pending; ++i) {
            const int e = (int) ids[i];
            if (e >= 0 && e < (int) cnt.size()) {
                cnt[e] += 1.0f;
            }
        }
    }
    mec->plog_pending = 0;
    mec->prompt_seen  = true;
}

// first decode step after a prompt: half of each score comes from the prompt's expert counts, then one large swap
static void mec_rebalance_prompt(llama_mec * mec, ggml_backend_t backend) {
    ggml_init_params vp = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr vctx(ggml_init(vp));
    const float top = 1.0f/(1.0f - mec->decay); // the score of an expert used in every window
    int32_t swaps = 0;
    for (size_t il = 0; il < mec->layers.size() && swaps < mec->max_swaps_prompt; ++il) {
        auto & ml = mec->layers[il];
        if (!ml.cached) {
            continue;
        }
        auto & cnt = mec->prompt_count[il];
        const float mx = *std::max_element(cnt.begin(), cnt.end());
        if (mx <= 0.0f) {
            continue;
        }
        for (size_t e = 0; e < cnt.size(); ++e) {
            ml.score[e] = 0.5f*ml.score[e] + 0.5f*top*cnt[e]/mx;
            cnt[e] = 0.0f;
        }
        swaps += mec_swap_layer(mec, backend, vctx.get(), ml, std::min<int32_t>(ml.n_slots, mec->max_swaps_prompt - swaps));
    }
    mec->prompt_seen = false;
    LLAMA_LOG_WARN("llama_mec: prompt rebalance: %d experts swapped in\n", swaps);
}

bool llama_mec_tick(const llama_model & model, ggml_backend_t backend, int64_t n_tokens) {
    llama_mec * mec = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mec_mutex);
        auto it = g_mec.find(&model);
        mec = it != g_mec.end() ? it->second.get() : nullptr;
    }
    if (mec == nullptr || backend == nullptr || ggml_backend_get_device(backend) != mec->dev) {
        return false;
    }
    if (!mec->dynamic || n_tokens < 1) {
        return true;
    }
    if (mec->plog_pending > 0) {
        mec_read_prompt_log(mec);
    }
    if (n_tokens > mec->max_tokens) {
        mec->plog_pending = std::min<int64_t>(mec->n_used*n_tokens, mec->plog->ne[0]);
        return true;
    }
    if (mec->prompt_seen) {
        mec_rebalance_prompt(mec, backend);
    }
    mec->steps++;
    if (mec->steps % mec->window == 0) {
        mec_rebalance(mec, backend);
    }
    mec->clock_value = (float) mec->steps;
    ggml_backend_tensor_set_async(backend, mec->clock, &mec->clock_value, 0, sizeof(float));
    return true;
}

ggml_tensor * llama_mec_bank(const llama_mec * mec, const ggml_tensor * w) {
    if (mec == nullptr) {
        return nullptr;
    }
    auto it = mec->bank_of.find(w);
    return it != mec->bank_of.end() ? it->second : nullptr;
}

// must match GGML_VK_MUL_MAT_ID_POS_IDS_MAGIC in ggml-vulkan-types.h
static constexpr int32_t LLAMA_MEC_POS_IDS_MAGIC = 0x4D454331;

ggml_tensor * llama_mec_mul_mat_prompt(const llama_mec * mec, ggml_context * ctx, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids) {
    if (mec == nullptr || !mec->gather || mec->prompt_copy_min <= 0 || mec->arange == nullptr || ids->ne[1] < mec->prompt_copy_min) {
        return nullptr;
    }
    auto it = mec->alias_of.find(w);
    if (it == mec->alias_of.end() || w->ne[2] != mec->arange->ne[0]) {
        return nullptr;
    }
    // one copy of the layer's experts over PCIe, then the same mul_mat_id on the device copy (bit-exact): a large ubatch
    // read the experts in system memory once per token tile instead
    ggml_tensor * raw = ggml_get_rows(ctx, it->second, mec->arange); // I32 [nb2/4, n_expert]
    ggml_tensor * g   = ggml_view_as_type_3d(ctx, raw, w->type, w->ne[0], w->ne[1], w->ne[2], 0);
    return ggml_mul_mat_id(ctx, g, cur, ids);
}

ggml_tensor * llama_mec_mul_mat_miss(const llama_mec * mec, ggml_context * ctx, ggml_tensor * w, ggml_tensor * cur, ggml_tensor * miss) {
    if (mec == nullptr || !mec->gather || miss->ne[1] > 8) {
        return nullptr;
    }
    auto it = mec->alias_of.find(w);
    if (it == mec->alias_of.end()) {
        return nullptr;
    }
    const int64_t n_ids = miss->ne[0]*miss->ne[1];
    ggml_tensor * flat = ggml_reshape_1d(ctx, ggml_is_contiguous(miss) ? miss : ggml_cont(ctx, miss), n_ids);
    ggml_tensor * raw  = ggml_get_rows(ctx, it->second, flat); // I32 [nb2/4, n_ids]: the bytes of the missed experts
    ggml_tensor * g    = ggml_view_as_type_3d(ctx, raw, w->type, w->ne[0], w->ne[1], n_ids, 0);
    ggml_tensor * res  = ggml_mul_mat_id(ctx, g, cur, miss);
    res->op_params[15] = LLAMA_MEC_POS_IDS_MAGIC;
    return res;
}
