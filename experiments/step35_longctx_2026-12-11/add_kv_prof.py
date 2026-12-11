"""Stage 0 diagnostics in mnemo-kv: wall time of each phase of the multithreaded step (seen by thread 0) and counts of
Quest / reuse / in-flight steps, through a new C call mnemo_kv_get_profile (the stats struct stays as it is, so the
v5.0.0 ABI is unchanged). llama-mnemo-kv.cpp prints it with LLAMA_MNEMO_KV_PROF=1 every 32 decode steps."""
from pathlib import Path
S = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\src")

def edit(p, pairs):
    raw = p.read_bytes(); t = raw.decode("utf-8"); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
    for a, b in pairs:
        assert t.count(a) == 1, (p.name, a[:70])
        t = t.replace(a, b)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes(t.encode("utf-8")); print("edited", p.name)

edit(S / "mnemo_kv/include/mnemo_kv/mnemo_kv.h", [
    ("MNEMO_KV_API void mnemo_kv_get_stats(const mnemo_kv_handle_t* h, mnemo_kv_stats_t* out_stats);",
     """MNEMO_KV_API void mnemo_kv_get_stats(const mnemo_kv_handle_t* h, mnemo_kv_stats_t* out_stats);

/* v5.1: where the time of the multithreaded step goes (wall time seen by thread 0, cumulative since create). */
typedef struct mnemo_kv_profile {
    uint64_t calls;          /* step_batch_*_mt calls with nth > 1 */
    uint64_t quest_calls;    /* calls that scored pages */
    uint64_t reuse_calls;    /* calls that reused the previous step's pages */
    uint64_t inflight_calls; /* calls served by the cross-step prefetch */
    double   prep_ms;        /* phase 0: checks, Hadamard, fp16 conversion, reuse decision */
    double   score_ms;       /* phase 1: page scoring on all threads */
    double   select_ms;      /* phase 2: final selection, cache lookups and synchronous NVMe reads (io_wait included) */
    double   spans_ms;       /* phase 2: building the attention spans */
    double   attend_ms;      /* phase 3: attention on all threads */
    double   post_ms;        /* inverse Hadamard, appending the new tokens, launching prefetch */
    double   total_ms;       /* whole call */
} mnemo_kv_profile_t;
MNEMO_KV_API void mnemo_kv_get_profile(const mnemo_kv_handle_t* h, mnemo_kv_profile_t* out_profile);"""),
])

edit(S / "mnemo_kv/include/mnemo_kv/kv_engine.hpp", [
    ("    mnemo_kv_stats_t get_stats() const { return stats_; }",
     "    mnemo_kv_stats_t get_stats() const { return stats_; }\n    mnemo_kv_profile_t get_profile() const { return prof_; }"),
    ("    mnemo_kv_stats_t stats_{};", "    mnemo_kv_stats_t stats_{};\n    mnemo_kv_profile_t prof_{};\n    std::chrono::steady_clock::time_point mt_tp_[4];"),
])

edit(S / "mnemo_kv/mnemo_kv_c_api.cpp", [
    ("""MNEMO_KV_API void mnemo_kv_get_stats(const mnemo_kv_handle_t* h, mnemo_kv_stats_t* out_stats) {
    if (h && out_stats) *out_stats = h->engine.get_stats();
}""",
     """MNEMO_KV_API void mnemo_kv_get_stats(const mnemo_kv_handle_t* h, mnemo_kv_stats_t* out_stats) {
    if (h && out_stats) *out_stats = h->engine.get_stats();
}

MNEMO_KV_API void mnemo_kv_get_profile(const mnemo_kv_handle_t* h, mnemo_kv_profile_t* out_profile) {
    if (h && out_profile) *out_profile = h->engine.get_profile();
}"""),
])

ms = "std::chrono::duration<double, std::milli>"
edit(S / "mnemo_kv/kv_engine.cpp", [
    # entry
    ("""    // ---- Phase 0 (ith == 0): Validate, convert batch K/V, prepare parallel Quest ----
    if (ith == 0) {
        mt_rc_ = 0;""",
     """    // ---- Phase 0 (ith == 0): Validate, convert batch K/V, prepare parallel Quest ----
    if (ith == 0) {
        mt_tp_[0] = std::chrono::steady_clock::now();
        mt_rc_ = 0;"""),
    # after phase 0
    ("""    mt_barrier_.wait(nth);
    if (mt_rc_ != 0) return mt_rc_;

    // ---- Phase 1 (ALL nth threads)""",
     f"""    mt_barrier_.wait(nth);
    if (mt_rc_ != 0) return mt_rc_;
    if (ith == 0) {{
        mt_tp_[1] = std::chrono::steady_clock::now();
        prof_.calls += 1;
        prof_.prep_ms += {ms}(mt_tp_[1] - mt_tp_[0]).count();
        if (mt_need_quest_) prof_.quest_calls += 1;
        if (mt_reuse_step_) prof_.reuse_calls += 1;
        if (mt_reuse_inflight_) prof_.inflight_calls += 1;
    }}

    // ---- Phase 1 (ALL nth threads)"""),
    # start of phase 2
    ("""    // ---- Phase 2 (ith == 0): Finalize page selection, cache lookup, NVMe I/O, peak-first spans ----
    if (ith == 0) {""",
     f"""    // ---- Phase 2 (ith == 0): Finalize page selection, cache lookup, NVMe I/O, peak-first spans ----
    if (ith == 0) {{
        mt_tp_[2] = std::chrono::steady_clock::now();
        prof_.score_ms += {ms}(mt_tp_[2] - mt_tp_[1]).count();"""),
    # before spans
    ("""        mt_ta0_ = std::chrono::steady_clock::now();
        build_peak_first_spans(layer, mt_prior_complete_, mt_prior_tail_, mt_sel_pages_, mt_sel_slots_, mt_dense_temp_bufs_, mt_group_spans_);
    }
    mt_barrier_.wait(nth);""",
     f"""        mt_ta0_ = std::chrono::steady_clock::now();
        prof_.select_ms += {ms}(mt_ta0_ - mt_tp_[2]).count();
        build_peak_first_spans(layer, mt_prior_complete_, mt_prior_tail_, mt_sel_pages_, mt_sel_slots_, mt_dense_temp_bufs_, mt_group_spans_);
    }}
    mt_barrier_.wait(nth);
    if (ith == 0) {{
        mt_tp_[3] = std::chrono::steady_clock::now();
        prof_.spans_ms += {ms}(mt_tp_[3] - mt_ta0_).count();
    }}"""),
    # after attention
    ("""    run_attend_worker(n_tokens, q_eff_mt, out_fp32, kq_scale, mt_group_spans_, attn_sinks_fp32, ith, nth);
    mt_barrier_.wait(nth);

    // v4.2 Inverse""",
     f"""    run_attend_worker(n_tokens, q_eff_mt, out_fp32, kq_scale, mt_group_spans_, attn_sinks_fp32, ith, nth);
    mt_barrier_.wait(nth);
    if (ith == 0) {{
        const auto now = std::chrono::steady_clock::now();
        prof_.attend_ms += {ms}(now - mt_tp_[3]).count();
        mt_tp_[3] = now;
    }}

    // v4.2 Inverse"""),
    # end
    ("""            prefetch_next_cross_step(layer);
        }
    }
    mt_barrier_.wait(nth);
    return mt_rc_;
}""",
     f"""            prefetch_next_cross_step(layer);
        }}
    }}
    mt_barrier_.wait(nth);
    if (ith == 0) {{
        const auto now = std::chrono::steady_clock::now();
        prof_.post_ms  += {ms}(now - mt_tp_[3]).count();
        prof_.total_ms += {ms}(now - mt_tp_[0]).count();
    }}
    return mt_rc_;
}}"""),
])

# llama-mnemo-kv.cpp: print the profile per decode step
p = S / "llama-mnemo-kv.cpp"
raw = p.read_bytes(); t = raw.decode("utf-8"); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
a = """                std::fflush(stderr);
            }
        }
    }
}"""
b = """                std::fflush(stderr);
                static const bool prof_on = [] { const char * e = std::getenv("LLAMA_MNEMO_KV_PROF"); return e && std::atoi(e) != 0; }();
                if (prof_on) {
                    // per decode step (one graph eval, all mnemo-kv layers), mean over the last 32 steps
                    static mnemo_kv_profile_t prev{};
                    mnemo_kv_profile_t pr{};
                    mnemo_kv_get_profile(st->handle, &pr);
                    const double n = 32.0;
                    std::fprintf(stderr,
                        "[mnemo-kv PROF] ms/step: total=%.2f prep=%.2f score=%.2f select+io=%.2f spans=%.2f attend=%.2f post=%.2f | calls/step=%.1f quest=%.1f reuse=%.1f inflight=%.1f\\n",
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
}"""
assert t.count(a) == 1, "llama-mnemo-kv anchor"
t = t.replace(a, b)
if crlf: t = t.replace("\n", "\r\n")
p.write_bytes(t.encode("utf-8")); print("edited", p.name)
