"""Stage 0 diagnostics: GGML_SCHED_PROF=N times every split of every graph (input copies and compute, each followed by
a synchronize) and prints, every N graphs, the mean per graph by backend plus the slowest splits of the last graph.
The synchronizes change the timing a little; the point is to see where the time and the host->device bytes go."""
from pathlib import Path
p = Path(r"D:\Research\moe-ssd-cpu\third_party\llama.cpp\ggml\src\ggml-backend.cpp")
t = p.read_bytes().decode("utf-8")
crlf = "\r\n" in t
t = t.replace("\r\n", "\n")

HELPER = r'''
// ---- mnemonic: GGML_SCHED_PROF=N split profiler (diagnostics only) ----
struct ggml_sched_prof_split { double ms; double copy_ms; size_t in_bytes; int backend; int n_nodes; const char * first; const char * last; };
struct ggml_sched_prof_acc {
    const void * sched = nullptr;
    int n_graphs = 0;
    double compute_ms[GGML_SCHED_MAX_BACKENDS] = {0};
    double copy_ms[GGML_SCHED_MAX_BACKENDS] = {0};
    double in_mb[GGML_SCHED_MAX_BACKENDS] = {0};
    double w_mb[GGML_SCHED_MAX_BACKENDS] = {0};
    int n_splits[GGML_SCHED_MAX_BACKENDS] = {0};
    std::vector<ggml_sched_prof_split> last;
};
static int ggml_sched_prof_every() {
    static const int v = [] { const char * e = getenv("GGML_SCHED_PROF"); return e ? atoi(e) : 0; }();
    return v;
}
static ggml_sched_prof_acc * ggml_sched_prof_get(const void * sched) {
    static ggml_sched_prof_acc accs[8];
    for (auto & a : accs) { if (a.sched == sched) return &a; }
    for (auto & a : accs) { if (a.sched == nullptr) { a.sched = sched; return &a; } }
    return &accs[0];
}
static double ggml_sched_prof_now_ms() { return ggml_time_us() / 1000.0; }
'''

anchor = "static void ggml_backend_sched_copy_input(ggml_backend_sched_t sched, struct ggml_backend_sched_split * split, struct ggml_tensor * input) {"
assert t.count(anchor) == 1
t = t.replace(anchor, HELPER + "\n" + anchor)

# per split: time the copies and the compute
a = """    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
"""
b = """    int prev_backend_id = -1;
    const int prof_every = ggml_sched_prof_every();
    ggml_sched_prof_acc * prof = prof_every > 0 ? ggml_sched_prof_get(sched) : nullptr;
    if (prof) prof->last.clear();

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        double prof_t0 = 0.0;
        size_t prof_in = 0, prof_w = 0;
        if (prof) {
            for (int i = 0; i < sched->n_backends; i++) ggml_backend_synchronize(sched->backends[i]);
            prof_t0 = ggml_sched_prof_now_ms();
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                struct ggml_tensor * input = split->inputs[input_id];
                if (!sched->hv_tensor_requires_copy[hash_id(input)]) continue;
                if (ggml_backend_sched_is_host_weight(input)) prof_w += ggml_nbytes(input); else prof_in += ggml_nbytes(input);
            }
        }
"""
assert t.count(a) == 1
t = t.replace(a, b)

a2 = """        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {"""
b2 = """        double prof_t1 = 0.0;
        if (prof) {
            for (int i = 0; i < sched->n_backends; i++) ggml_backend_synchronize(sched->backends[i]);
            prof_t1 = ggml_sched_prof_now_ms();
        }
        if (!sched->callback_eval) {
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
            if (prof) {
                ggml_backend_synchronize(split_backend);
                const double t2 = ggml_sched_prof_now_ms();
                prof->compute_ms[split_backend_id] += t2 - prof_t1;
                prof->copy_ms[split_backend_id]    += prof_t1 - prof_t0;
                prof->in_mb[split_backend_id]      += prof_in / 1048576.0;
                prof->w_mb[split_backend_id]       += prof_w / 1048576.0;
                prof->n_splits[split_backend_id]   += 1;
                const int nn = split->graph.n_nodes;
                prof->last.push_back({ t2 - prof_t1, prof_t1 - prof_t0, prof_in, split_backend_id, nn,
                                       nn > 0 ? split->graph.nodes[0]->name : "", nn > 0 ? split->graph.nodes[nn - 1]->name : "" });
            }
        } else {"""
assert t.count(a2) == 1
t = t.replace(a2, b2)

a3 = """        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
}"""
b3 = """        prev_backend_id = split_backend_id;
    }

    if (prof && ++prof->n_graphs % prof_every == 0) {
        const double n = prof->n_graphs;
        double tot = 0.0;
        for (int i = 0; i < sched->n_backends; i++) tot += prof->compute_ms[i] + prof->copy_ms[i];
        fprintf(stderr, "[sched-prof %p] graphs=%d splits=%d total=%.2f ms/graph\\n", (const void *) sched, prof->n_graphs, sched->n_splits, tot / n);
        for (int i = 0; i < sched->n_backends; i++) {
            if (prof->n_splits[i] == 0) continue;
            fprintf(stderr, "[sched-prof]   %-10s compute=%.2f ms copy-in=%.2f ms in=%.2f MiB weights=%.2f MiB splits=%.1f per graph\\n",
                ggml_backend_name(sched->backends[i]), prof->compute_ms[i] / n, prof->copy_ms[i] / n, prof->in_mb[i] / n,
                prof->w_mb[i] / n, prof->n_splits[i] / n);
        }
        std::vector<ggml_sched_prof_split> top = prof->last;
        std::sort(top.begin(), top.end(), [](const ggml_sched_prof_split & x, const ggml_sched_prof_split & y) { return x.ms + x.copy_ms > y.ms + y.copy_ms; });
        for (size_t k = 0; k < top.size() && k < 8; k++) {
            fprintf(stderr, "[sched-prof]   top%zu %-8s %.3f ms (+%.3f copy, %.2f MiB in) nodes=%d %s .. %s\\n", k, ggml_backend_name(sched->backends[top[k].backend]),
                top[k].ms, top[k].copy_ms, top[k].in_bytes / 1048576.0, top[k].n_nodes, top[k].first, top[k].last);
        }
        fflush(stderr);
        for (int i = 0; i < sched->n_backends; i++) { prof->compute_ms[i] = prof->copy_ms[i] = prof->in_mb[i] = prof->w_mb[i] = 0; prof->n_splits[i] = 0; }
        prof->n_graphs = 0;
    }

    return GGML_STATUS_SUCCESS;
}"""
assert t.count(a3) == 1
t = t.replace(a3, b3)
if crlf: t = t.replace("\n", "\r\n")
p.write_bytes(t.encode("utf-8"))
print("ok")
