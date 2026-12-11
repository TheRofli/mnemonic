// Microbenchmark of mnemo-kv's decode attention kernel (sparse_gqa_attend_group_avx2, K8V4) on synthetic pages shaped
// like MiniCPM5's (32 Q / 2 KV heads, d 128, 32-token pages, both KV heads in one page group).
// Usage: attn_bench <pages> <q_std> <reps>
#include <mnemo_kv/avx2_kernels.hpp>
#include <mnemo_kv/types.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace mnemo_kv;

static uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  e = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return static_cast<uint16_t>(sign);
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t h = sign | (static_cast<uint32_t>(e) << 10) | (m >> 13);
    if (m & 0x1000u) h++;
    return static_cast<uint16_t>(h);
}

int main(int argc, char** argv) {
    const int   P     = argc > 1 ? std::atoi(argv[1]) : 130;
    const float q_std = argc > 2 ? static_cast<float>(std::atof(argv[2])) : 1.0f;
    const int   reps  = argc > 3 ? std::atoi(argv[3]) : 200;
    const int n_kv = 2, gqa = 16, n_qh = n_kv * gqa, d = 128, nb = d / 32, pt = 32, hgs = 2;
    const size_t k_plane = static_cast<size_t>(hgs) * pt * nb * sizeof(BlockQ8KV);
    const size_t v_plane = static_cast<size_t>(hgs) * pt * nb * sizeof(BlockQ4KV);
    const size_t chunk   = 16384;
    if (k_plane + v_plane > chunk) { std::printf("chunk too small\n"); return 1; }

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> store(static_cast<size_t>(P) * chunk);
    for (int p = 0; p < P; ++p) {
        uint8_t* base = store.data() + static_cast<size_t>(p) * chunk;
        auto* kb = reinterpret_cast<BlockQ8KV*>(base);
        for (int i = 0; i < hgs * pt * nb; ++i) {
            kb[i].scale_fp16 = f2h(0.02f);
            for (int j = 0; j < 32; ++j) kb[i].qs[j] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, nd(rng) * 50.0f)));
        }
        auto* vb = reinterpret_cast<BlockQ4KV*>(base + k_plane);
        for (int i = 0; i < hgs * pt * nb; ++i) {
            vb[i].scale_fp16 = f2h(0.05f);
            for (int j = 0; j < 16; ++j) vb[i].qs[j] = static_cast<uint8_t>((1 + rng() % 15) | ((1 + rng() % 15) << 4));
        }
    }
    std::vector<PageSpan> spans(P);
    for (int p = 0; p < P; ++p) spans[p] = {store.data() + static_cast<size_t>(p) * chunk, pt};

    std::vector<float> q(static_cast<size_t>(n_qh) * d), o(static_cast<size_t>(n_qh) * d), o_ref(o.size());
    for (auto& x : q) x = nd(rng) * q_std;
    std::vector<uint16_t> bk(static_cast<size_t>(n_kv) * d), bv(bk.size());
    for (auto& x : bk) x = f2h(nd(rng) * 0.3f);
    for (auto& x : bv) x = f2h(nd(rng) * 0.3f);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));

    // one decode step of one layer: every KV head, its 16 query heads split into q_sub jobs (as run_attend_worker does)
    auto run = [&](int q_sub) {
        for (int kh = 0; kh < n_kv; ++kh) {
            for (int sub = 0; sub < q_sub; ++sub) {
                const int q0 = gqa * sub / q_sub, q1 = gqa * (sub + 1) / q_sub, n_q = q1 - q0;
                const float* qp[32]; float* op[32]; int32_t it[32];
                for (int i = 0; i < n_q; ++i) {
                    const int qh = kh * gqa + q0 + i;
                    qp[i] = q.data() + static_cast<size_t>(qh) * d;
                    op[i] = o.data() + static_cast<size_t>(qh) * d;
                    it[i] = 1;
                }
                sparse_gqa_attend_group_avx2(qp, op, it, n_q, MNEMO_KV_QUANT_K8V4, kh % hgs, hgs, pt, d, kq_scale,
                                             spans.data(), P, bk.data(), bv.data(), n_kv, kh, nullptr, false);
            }
        }
    };
    int subs[] = {1, 2, 4, 8};
    run(1); o_ref = o;
    for (int s : subs) {
        run(s);
        double maxdiff = 0.0;
        for (size_t i = 0; i < o.size(); ++i) maxdiff = std::max(maxdiff, static_cast<double>(std::fabs(o[i] - o_ref[i])));
        for (int w = 0; w < 5; ++w) run(s);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) run(s);
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
        std::printf("pages=%d q_std=%.1f q_sub=%d (n_q=%d): %.1f us per layer-step (1 thread), %.2f ns per key x q-head, maxdiff vs q_sub 1 %.2e\n",
                    P, q_std, s, gqa / s, us, us * 1000.0 / (static_cast<double>(P) * pt * n_qh), maxdiff);
    }
#ifdef AB_SPLITK
    // split-K: each KV head's pages in n_chunks parts with all 16 query heads, parts merged as the engine does
    std::vector<float> po, pm, pl;
    auto run_sk = [&](int n_chunks) {
        po.assign(static_cast<size_t>(n_kv) * n_chunks * gqa * d, 0.0f);
        pm.assign(static_cast<size_t>(n_kv) * n_chunks * gqa, 0.0f); pl = pm;
        for (int kh = 0; kh < n_kv; ++kh) {
            for (int c = 0; c < n_chunks; ++c) {
                const int j = kh * n_chunks + c, s0 = P * c / n_chunks, s1 = P * (c + 1) / n_chunks;
                const float* qp[32]; float* op[32]; int32_t it[32];
                for (int i = 0; i < gqa; ++i) {
                    qp[i] = q.data() + static_cast<size_t>(kh * gqa + i) * d;
                    op[i] = po.data() + (static_cast<size_t>(j) * gqa + i) * d;
                    it[i] = 1;
                }
                sparse_gqa_attend_group_avx2(qp, op, it, gqa, MNEMO_KV_QUANT_K8V4, kh % hgs, hgs, pt, d, kq_scale,
                                             spans.data() + s0, s1 - s0, c == 0 ? bk.data() : nullptr, c == 0 ? bv.data() : nullptr,
                                             n_kv, kh, nullptr, false, pm.data() + static_cast<size_t>(j) * gqa, pl.data() + static_cast<size_t>(j) * gqa);
            }
            for (int i = 0; i < gqa; ++i) {
                float mx = -1e30f, L = 0.0f, coef[64];
                for (int c = 0; c < n_chunks; ++c) { const size_t ix = static_cast<size_t>(kh * n_chunks + c) * gqa + i; if (pl[ix] > 0 && pm[ix] > mx) mx = pm[ix]; }
                for (int c = 0; c < n_chunks; ++c) { const size_t ix = static_cast<size_t>(kh * n_chunks + c) * gqa + i; coef[c] = pl[ix] > 0 ? std::exp(pm[ix] - mx) : 0.0f; L += pl[ix] * coef[c]; }
                float* oo = o.data() + static_cast<size_t>(kh * gqa + i) * d;
                for (int e = 0; e < d; ++e) {
                    float acc = 0.0f;
                    for (int c = 0; c < n_chunks; ++c) acc += po[(static_cast<size_t>(kh * n_chunks + c) * gqa + i) * d + e] * coef[c];
                    oo[e] = acc / L;
                }
            }
        }
    };
    for (int ch : {1, 2, 4, 8}) {
        run_sk(ch);
        double maxdiff = 0.0;
        for (size_t i = 0; i < o.size(); ++i) maxdiff = std::max(maxdiff, static_cast<double>(std::fabs(o[i] - o_ref[i])));
        for (int w = 0; w < 5; ++w) run_sk(ch);
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) run_sk(ch);
        auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
        std::printf("split-K chunks=%d (%d jobs of 16 q): %.1f us per layer-step (1 thread), maxdiff vs ref %.2e\n", ch, n_kv * ch, us, maxdiff);
    }
#endif
    double cs = 0.0; for (float x : o) cs += x;
    std::printf("checksum %.6f\n", cs);
    return 0;
}
