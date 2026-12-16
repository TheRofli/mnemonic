// mnemonic: checks the expert gather of the expert cache on the Vulkan backend:
// mul_mat_id(view_as_type(get_rows(raw alias of w, ids)), x, ids) with positional ids == mul_mat_id(w, x, ids), bit for bit
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    const ggml_type type = argc > 1 ? (ggml_type) atoi(argv[1]) : GGML_TYPE_Q4_K;
    const int64_t K = 2048, M = 512, E = 32, n_used = 8, n_tok = argc > 2 ? atoi(argv[2]) : 1;

    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "no vulkan\n"); return 1; }
    ggml_backend_buffer_type_t sys = ggml_backend_vk_sysmem_buffer_type(0);
    ggml_backend_buffer_type_t dev = ggml_backend_vk_buffer_type(0);

    ggml_init_params wp = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_3d(wctx, type, K, M, E);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, sys);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f(K*M*E);
    for (auto & v : f) v = nd(rng);
    std::vector<uint8_t> q(ggml_nbytes(w));
    ggml_quantize_chunk(type, f.data(), q.data(), 0, M*E, K, nullptr);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
    ggml_init_params ap = { 2*ggml_tensor_overhead(), nullptr, true };
    ggml_context * actx = ggml_init(ap);
    ggml_tensor * raw = ggml_new_tensor_2d(actx, GGML_TYPE_I32, w->nb[2]/4, E);
    if (ggml_backend_tensor_alloc(wbuf, raw, w->data) != GGML_STATUS_SUCCESS) { fprintf(stderr, "alias failed\n"); return 1; }

    ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ictx = ggml_init(ip);
    ggml_tensor * x   = ggml_new_tensor_3d(ictx, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ictx, GGML_TYPE_I32, n_used, n_tok);
    ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors_from_buft(ictx, dev);
    (void) ibuf;
    std::vector<float> xv(K*n_tok);
    for (auto & v : xv) v = nd(rng);
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size()*4);
    std::vector<int32_t> iv(n_used*n_tok);
    for (size_t i = 0; i < iv.size(); ++i) iv[i] = (i % 3 == 1) ? -1 : (int32_t) ((i*7 + 3) % E);
    ggml_backend_tensor_set(ids, iv.data(), 0, iv.size()*4);

    ggml_init_params gp = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * ref = ggml_mul_mat_id(gctx, w, x, ids);
    ggml_tensor * flat = ggml_reshape_1d(gctx, ids, n_used*n_tok);
    ggml_tensor * g = ggml_get_rows(gctx, raw, flat);
    ggml_tensor * gv = ggml_view_as_type_3d(gctx, g, type, K, M, n_used*n_tok, 0);
    ggml_tensor * tst = ggml_mul_mat_id(gctx, gv, x, ids);
    tst->op_params[15] = 0x4D454331;
    ggml_set_output(ref); ggml_set_output(tst); ggml_set_output(g);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, tst);
    ggml_gallocr_t ga = ggml_gallocr_new(dev);
    ggml_gallocr_alloc_graph(ga, gf);
    ggml_backend_graph_compute(be, gf);

    std::vector<float> r(ggml_nelements(ref)), t(ggml_nelements(tst));
    ggml_backend_tensor_get(ref, r.data(), 0, r.size()*4);
    ggml_backend_tensor_get(tst, t.data(), 0, t.size()*4);
    std::vector<uint8_t> gb(ggml_nbytes(g));
    ggml_backend_tensor_get(g, gb.data(), 0, gb.size());
    int bad_rows = 0;
    for (int64_t i = 0; i < n_used*n_tok; ++i) {
        if (iv[i] < 0) continue;
        if (memcmp(gb.data() + i*w->nb[2], q.data() + iv[i]*w->nb[2], w->nb[2]) != 0) {
            bad_rows++;
            size_t first = 0, nbad = 0;
            for (size_t k = 0; k < w->nb[2]; ++k) {
                if (gb[i*w->nb[2] + k] != q[iv[i]*w->nb[2] + k]) { if (nbad == 0) first = k; nbad++; }
            }
            printf("  row %lld (expert %d): first bad byte %zu of %zu, %zu bad bytes\n", (long long) i, iv[i], first, (size_t) w->nb[2], nbad);
        }
    }
    int64_t diff = 0; double maxd = 0, maxr = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (memcmp(&r[i], &t[i], 4) != 0) diff++;
        maxd = std::max(maxd, (double) std::fabs(r[i] - t[i]));
        maxr = std::max(maxr, (double) std::fabs(r[i]));
    }
    printf("type %s n_tok %lld: gathered rows wrong %d, outputs differing %lld of %zu, max |d| %g (max |ref| %g)\n",
        ggml_type_name(type), (long long) n_tok, bad_rows, (long long) diff, r.size(), maxd, maxr);
    printf("ref[0..3] %g %g %g %g  tst[0..3] %g %g %g %g\n", r[0], r[1], r[2], r[3], t[0], t[1], t[2], t[3]);
    return diff == 0 && bad_rows == 0 ? 0 : 2;
}
