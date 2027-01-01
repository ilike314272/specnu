// The inner loops of leaf.h.
#include <immintrin.h>
#include "leaf.h"

namespace {

// N accumulators in registers: the compiler keeps the members of this recursion there.
template <int N, bool LANES>
void block(size_t count, const double* base, const int64_t* off, const double* e, double* out, size_t step) {
    __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0, a8 = a0,
            a9 = a0, a10 = a0, a11 = a0;
    for (size_t j = 0; j < count; j++) {
        const double* b = (const double*)((const char*)base + off[j]);
        const __m256d f = LANES ? _mm256_loadu_pd(e + 4 * j) : _mm256_broadcast_sd(e + j);
#define ROW(i) if constexpr (N > i) a##i = _mm256_fmadd_pd(f, _mm256_loadu_pd(b + 4 * i), a##i);
        ROW(0) ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7) ROW(8) ROW(9) ROW(10) ROW(11)
#undef ROW
    }
#define ROW(i) if constexpr (N > i) { \
        double* o = (double*)((char*)out + i * step); \
        _mm256_storeu_pd(o, _mm256_add_pd(a##i, _mm256_loadu_pd(o))); }
    ROW(0) ROW(1) ROW(2) ROW(3) ROW(4) ROW(5) ROW(6) ROW(7) ROW(8) ROW(9) ROW(10) ROW(11)
#undef ROW
}

template <bool LANES>
void any(size_t count, const double* base, const int64_t* off, const double* e, double* out, size_t step,
         size_t cols) {
    switch (cols) {
#define CASE(n) case n: block<n, LANES>(count, base, off, e, out, step); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) CASE(9) CASE(10) CASE(11) CASE(12)
#undef CASE
    }
}

__m128d sum(__m256d a, __m256d b, __m256d c, __m256d d) {
    const __m256d t = _mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d));
    const __m128d s = _mm_add_pd(_mm256_castpd256_pd128(t), _mm256_extractf128_pd(t, 1));
    return _mm_add_sd(s, _mm_unpackhi_pd(s, s));
}

}  // namespace

void combine1(size_t count, const double* base, const int64_t* off, const double* e, double* out,
                  size_t step, size_t cols) {
    any<false>(count, base, off, e, out, step, cols);
}

void combine4(size_t count, const double* base, const int64_t* off, const double* e, double* out,
                  size_t step, size_t cols) {
    any<true>(count, base, off, e, out, step, cols);
}

void dot3(const double* m, const double* const* v, size_t n, double* out) {
    const double *v0 = v[0], *v1 = v[1], *v2 = v[2];
    __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0, c0 = a0,
            c1 = a0, c2 = a0, c3 = a0;
#define ROW(q, at) { \
        const __m256d x = _mm256_loadu_pd(m + at); \
        a##q = _mm256_fmadd_pd(x, _mm256_loadu_pd(v0 + at), a##q); \
        b##q = _mm256_fmadd_pd(x, _mm256_loadu_pd(v1 + at), b##q); \
        c##q = _mm256_fmadd_pd(x, _mm256_loadu_pd(v2 + at), c##q); }
    size_t k = 0;
    for (; k + 16 <= n; k += 16) { ROW(0, k) ROW(1, k + 4) ROW(2, k + 8) ROW(3, k + 12) }
    for (; k + 4 <= n; k += 4) ROW(0, k)
#undef ROW
    __m128d a = sum(a0, a1, a2, a3), b = sum(b0, b1, b2, b3), c = sum(c0, c1, c2, c3);
    for (; k < n; k++) {
        const __m128d x = _mm_load_sd(m + k);
        a = _mm_fmadd_sd(x, _mm_load_sd(v0 + k), a);
        b = _mm_fmadd_sd(x, _mm_load_sd(v1 + k), b);
        c = _mm_fmadd_sd(x, _mm_load_sd(v2 + k), c);
    }
    out[0] += _mm_cvtsd_f64(a), out[1] += _mm_cvtsd_f64(b), out[2] += _mm_cvtsd_f64(c);
}
