// Read bandwidth of main memory: N threads each stream over their slice of a 4 GiB buffer with AVX2 loads.
#include <immintrin.h>
#define NOMINMAX
#include <windows.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <algorithm>
static volatile long long sink;
static long long read_slice(const __m256i* p, size_t n) {
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (size_t i = 0; i + 4 <= n; i += 4) {
        a = _mm256_xor_si256(a, _mm256_load_si256(p + i));
        b = _mm256_xor_si256(b, _mm256_load_si256(p + i + 1));
        c = _mm256_xor_si256(c, _mm256_load_si256(p + i + 2));
        d = _mm256_xor_si256(d, _mm256_load_si256(p + i + 3));
    }
    a = _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d));
    return _mm256_extract_epi64(a, 0) ^ _mm256_extract_epi64(a, 3);
}
int main(int argc, char** argv) {
    size_t bytes = (size_t)4 << 30;
    auto* buf = (__m256i*)_aligned_malloc(bytes, 64);
    size_t n = bytes / 32;
    std::vector<std::thread> init;
    for (int t = 0; t < 16; ++t) init.emplace_back([=] { for (size_t i = n * t / 16; i < n * (t + 1) / 16; ++i) buf[i] = _mm256_set1_epi64x((long long)i); });
    for (auto& th : init) th.join();
    int counts[] = {1, 2, 3, 4, 6, 8, 12, 16};
    for (int nt : counts) {
        double best = 0;
        for (int rep = 0; rep < 4; ++rep) {
            std::vector<std::thread> ths;
            std::vector<long long> r(nt);
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int t = 0; t < nt; ++t) ths.emplace_back([&, t] { r[t] = read_slice(buf + n * t / nt, n / nt); });
            for (auto& th : ths) th.join();
            double s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            for (auto v : r) sink ^= v;
            best = std::max(best, bytes / s / 1e9);
        }
        printf("threads %2d  read %.1f GB/s\n", nt, best);
    }
    return 0;
}
