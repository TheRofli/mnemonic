"""Stage 2a: decode attention on more threads than the graph has. mnemonic runs MiniCPM5 with -t 3 (the MoE is bandwidth
bound and the desktop stays smooth), so mnemo-kv's sparse attention, which is compute bound, ran on 3 threads: 15 ms per
token at 32K. LLAMA_MNEMO_KV_DECODE_THREADS=N gives the engine's own pool N threads (thread 0 of the graph plus N-1
workers, below-normal priority, asleep between layers) for the attention of steps with <= 4 tokens."""
from pathlib import Path
S = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\src")

def edit(p, pairs):
    raw = p.read_bytes(); t = raw.decode("utf-8"); crlf = "\r\n" in t; t = t.replace("\r\n", "\n")
    for a, b in pairs:
        assert t.count(a) == 1, (p.name, a[:70])
        t = t.replace(a, b)
    if crlf: t = t.replace("\n", "\r\n")
    p.write_bytes(t.encode("utf-8")); print("edited", p.name)

edit(S / "mnemo_kv/kv_engine.cpp", [
    ("""    // ---- Phase 3 (ALL nth threads): Parallel GQA sparse attention ----
    const float* q_eff_mt = cfg_.enable_hadamard ? had_q_.data() : q_rot_fp32;
    run_attend_worker(n_tokens, q_eff_mt, out_fp32, kq_scale, mt_group_spans_, attn_sinks_fp32, ith, nth);
    mt_barrier_.wait(nth);""",
     """    // ---- Phase 3 (ALL nth threads): Parallel GQA sparse attention ----
    const float* q_eff_mt = cfg_.enable_hadamard ? had_q_.data() : q_rot_fp32;
    const int32_t pool_n = pool_ ? pool_->size() : 1;
    if (n_tokens <= 4 && pool_n > nth) {
        // v5.1: decode attention is compute bound and the graph may have few threads (-t 3): thread 0 runs it on the
        // engine's own pool (num_threads), the other graph threads wait at the barrier
        if (ith == 0) {
            pool_->parallel_for(pool_n, [&](int32_t t0, int32_t t1) {
                for (int32_t t = t0; t < t1; ++t) {
                    run_attend_worker(n_tokens, q_eff_mt, out_fp32, kq_scale, mt_group_spans_, attn_sinks_fp32, t, pool_n);
                }
            });
        }
    } else {
        run_attend_worker(n_tokens, q_eff_mt, out_fp32, kq_scale, mt_group_spans_, attn_sinks_fp32, ith, nth);
    }
    mt_barrier_.wait(nth);"""),
])

edit(S / "llama-mnemo-kv.cpp", [
    ("""    // v3.0 runs directly on ggml's own worker threads (n_tasks = GGML_N_TASKS_MAX), so SpinThreadPool spawns 0 extra OS threads!
    cfg.num_threads                = 1;""",
     """    // v3.0 runs directly on ggml's own worker threads (n_tasks = GGML_N_TASKS_MAX), so SpinThreadPool spawns 0 extra OS threads!
    // v5.1: LLAMA_MNEMO_KV_DECODE_THREADS=N > the graph's threads runs decode attention on the engine's pool of N threads
    cfg.num_threads                = env_int("LLAMA_MNEMO_KV_DECODE_THREADS", 1, 1, 32);"""),
])
