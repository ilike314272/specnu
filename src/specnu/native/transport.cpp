// AVX2/FMA kernel: how far apart are one measured and many calculated spectra on a uniform grid?
//
// The loss is the debiased, unbalanced Sinkhorn divergence for the cost |x - y|. With masses a and b,
// entropy eps and the penalty rho for mass that is created or destroyed (Kullback-Leibler), the fixed
// point of the cross problem is, with K_ij = exp(-|x_i - x_j| / eps) and t = rho / (rho + eps),
//
//     u = (K (b v))^-t,   v = (K (a u))^-t,
//
// and the self problem of a has u = (K (a u))^-t. Three choices make an iteration cheap:
//   * K is applied in O(n) by one recursion in each direction, K c = f + g with
//     f_i = c_i + r f_(i-1), g_i = r (g_(i+1) + c_(i+1)), r = exp(-dx / eps).
//   * rho = (2^k - 1) eps, so t = 1 - 2^-k. With w = s^(2^-k), k square roots, s^-t = w / s. The
//     loss needs the same w: at the optimum exp(-f / rho) = w, hence (Sejourne et al. 2019)
//         S = (rho + eps/2) [sum a (w_aa - w_ab) + sum b (w_bb - w_ba)].
//   * The recursions are serial in x, so a vector holds four different spectra. The recursions of the
//     cross and the self problem run side by side, which hides the latency of the FMA units.
// The result is S / (rho + eps/2).
#include "kernels.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace {

constexpr double TINY = 1e-60;      // K (a u) where no mass is near; its w is as good as 0
constexpr int CHECK = 4;            // iterations between two looks at the convergence

struct Lanes {                      // [n][4] each
    double *a, *u, *v, *p, *s, *t;
};

// s = K (a x), t = K (b y); overwrites nothing else
void apply2(const double* a, const double* x, const double* b, const double* y, double* s, double* t,
            int64_t n, __m256d r) {
    __m256d f = _mm256_setzero_pd(), g = f;
    for (int64_t i = 0; i < 4 * n; i += 4) {
        f = _mm256_fmadd_pd(r, f, _mm256_mul_pd(_mm256_load_pd(a + i), _mm256_load_pd(x + i)));
        g = _mm256_fmadd_pd(r, g, _mm256_mul_pd(_mm256_load_pd(b + i), _mm256_load_pd(y + i)));
        _mm256_store_pd(s + i, f);
        _mm256_store_pd(t + i, g);
    }
    f = g = _mm256_setzero_pd();
    for (int64_t i = 4 * (n - 1); i >= 0; i -= 4) {
        _mm256_store_pd(s + i, _mm256_add_pd(_mm256_load_pd(s + i), f));
        _mm256_store_pd(t + i, _mm256_add_pd(_mm256_load_pd(t + i), g));
        f = _mm256_mul_pd(r, _mm256_fmadd_pd(_mm256_load_pd(a + i), _mm256_load_pd(x + i), f));
        g = _mm256_mul_pd(r, _mm256_fmadd_pd(_mm256_load_pd(b + i), _mm256_load_pd(y + i), g));
    }
}

void apply1(const double* a, const double* x, double* s, int64_t n, __m256d r) {
    __m256d f = _mm256_setzero_pd();
    for (int64_t i = 0; i < 4 * n; i += 4) {
        f = _mm256_fmadd_pd(r, f, _mm256_mul_pd(_mm256_load_pd(a + i), _mm256_load_pd(x + i)));
        _mm256_store_pd(s + i, f);
    }
    f = _mm256_setzero_pd();
    for (int64_t i = 4 * (n - 1); i >= 0; i -= 4) {
        _mm256_store_pd(s + i, _mm256_add_pd(_mm256_load_pd(s + i), f));
        f = _mm256_mul_pd(r, _mm256_fmadd_pd(_mm256_load_pd(a + i), _mm256_load_pd(x + i), f));
    }
}

inline __m256d root(__m256d s, int k) {
    for (; k > 0; k--) s = _mm256_sqrt_pd(s);
    return s;
}

// x = s^-t, or the geometric mean of that and the old x; returns sum mass * s^(2^-k)
template <bool MEAN>
__m256d update(const double* mass, const double* s, double* x, int64_t n, int k) {
    const __m256d tiny = _mm256_set1_pd(TINY);
    __m256d sum = _mm256_setzero_pd();
    for (int64_t i = 0; i < 4 * n; i += 4) {
        const __m256d si = _mm256_max_pd(_mm256_load_pd(s + i), tiny), w = root(si, k);
        __m256d y = _mm256_div_pd(w, si);
        if (MEAN) y = _mm256_sqrt_pd(_mm256_mul_pd(y, _mm256_load_pd(x + i)));
        _mm256_store_pd(x + i, y);
        sum = _mm256_fmadd_pd(_mm256_load_pd(mass + i), w, sum);
    }
    return sum;
}

bool settled(__m256d now, __m256d before, double tol) {
    const __m256d d = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(now, before));
    return _mm256_movemask_pd(_mm256_cmp_pd(d, _mm256_mul_pd(_mm256_set1_pd(tol), now), _CMP_LE_OQ)) == 15;
}

struct Job {
    const double *a, *b;            // a: [m][n], b: [n]
    int64_t n, m;
    double r, tol;
    int k, iterations;
    double* loss;
    volatile long failed;
};

void run(void* ctx, int64_t group) {
    Job& q = *static_cast<Job*>(ctx);
    const int64_t n = q.n;
    double* memory = static_cast<double*>(_aligned_malloc(size_t(n) * 7 * 4 * sizeof(double), 64));
    if (!memory) {
        q.failed = 1;
        return;
    }
    // masses far from every line are denormal numbers, which the FMA units handle in slow microcode
    const unsigned mode = _mm_getcsr();
    _mm_setcsr(mode | 0x8040);      // flush them to zero
    Lanes z;
    double* b = memory;
    double** part[6] = {&z.a, &z.u, &z.v, &z.p, &z.s, &z.t};
    for (int i = 0; i < 6; i++) *part[i] = memory + (i + 1) * 4 * n;
    const int64_t first = 4 * group;
    for (int l = 0; l < 4; l++) {
        const double* a = q.a + n * (first + l < q.m ? first + l : q.m - 1);
        for (int64_t i = 0; i < n; i++) z.a[4 * i + l] = a[i], b[4 * i + l] = q.b[i];
    }
    for (int64_t i = 0; i < 4 * n; i++) z.u[i] = z.v[i] = z.p[i] = 1;
    const __m256d r = _mm256_set1_pd(q.r), zero = _mm256_setzero_pd();

    // b against itself; the same in all lanes
    __m256d bb = zero, before = zero;
    for (int i = 0; i < q.iterations; i++) {
        apply1(b, z.v, z.s, n, r);
        bb = update<true>(b, z.s, z.v, n, q.k);
        if (i % CHECK == CHECK - 1) {
            if (settled(bb, before, q.tol)) break;
            before = bb;
        }
    }
    // the potentials of b alone are a good start for the cross problem
    __m256d aa = zero, ab = zero, ba = zero, old_aa = zero, old_ab = zero, old_ba = zero;
    for (int i = 0; i < q.iterations; i++) {
        apply2(b, z.v, z.a, z.p, z.s, z.t, n, r);
        ab = update<false>(z.a, z.s, z.u, n, q.k);
        aa = update<true>(z.a, z.t, z.p, n, q.k);
        apply1(z.a, z.u, z.s, n, r);
        ba = update<false>(b, z.s, z.v, n, q.k);
        if (i % CHECK == CHECK - 1) {
            if (settled(ab, old_ab, q.tol) && settled(ba, old_ba, q.tol) && settled(aa, old_aa, q.tol)) break;
            old_ab = ab, old_ba = ba, old_aa = aa;
        }
    }
    alignas(32) double out[4];
    _mm256_store_pd(out, _mm256_add_pd(_mm256_sub_pd(aa, ab), _mm256_sub_pd(bb, ba)));
    for (int l = 0; l < 4 && first + l < q.m; l++) q.loss[first + l] = out[l];
    _aligned_free(memory);
    _mm_setcsr(mode);
}

}  // namespace

int sinkhorn_avx2(const double* a, int64_t m, const double* b, int64_t n, double r, int k, int iterations,
                  double tol, double* loss, int threads) {
    Job q = {a, b, n, m, r, tol, k, iterations, loss, 0};
    parallel_for(run, &q, (m + 3) / 4, threads);
    _mm256_zeroupper();
    return q.failed ? NO_MEMORY : OK;
}
