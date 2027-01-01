// Coulomb and exchange matrices from the stored integrals.
#include "abinitio.h"
#include <algorithm>
#include <cstring>

namespace {

double dot(const double* a, const double* b, int64_t n) {
    __m256d s[4] = {_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd()};
    int64_t k = 0;
    for (; k + 16 <= n; k += 16)
        for (int q = 0; q < 4; q++)
            s[q] = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4 * q), _mm256_loadu_pd(b + k + 4 * q), s[q]);
    alignas(32) double y[4];
    _mm256_store_pd(y, _mm256_add_pd(_mm256_add_pd(s[0], s[1]), _mm256_add_pd(s[2], s[3])));
    double out = y[0] + y[1] + y[2] + y[3];
    for (; k < n; k++) out += a[k] * b[k];
    return out;
}

}  // namespace

// J_ij = sum_kl (ij|kl) D_kl and K_ij = sum_kl (ik|jl) D_kl for nd matrices D. Each block (ik|..) is read once
// for both and, because (ik|..) = (ki|..), only for i >= k. The pairs are shared out to a fixed number
// of parts with their own K, added in order: the result does not depend on the number of threads.
EXPORT int ab_jk(int64_t n, const double* eri, int nd, const double* D, int want_k, double* J, double* K, int threads) {
    return guarded([&] {
        constexpr int64_t PARTS = 32;
        const int64_t n2 = n * n, pairs = n * (n + 1) / 2;
        Doubles sum(want_k ? (size_t)(PARTS * nd * n2) : 0, 0.0);
        parallel(PARTS, threads, [&](int64_t part) {
            int64_t i = 0, k = pairs * part / PARTS;
            while (k > i) k -= ++i;                                       // pair number -> i >= k
            for (int64_t p = pairs * part / PARTS; p < pairs * (part + 1) / PARTS; p++) {
                const double* block = eri + (i * n + k) * n2;
                for (int d = 0; d < nd; d++) {
                    const double* x = D + d * n2;
                    double j = 0;
                    if (!want_k) {
                        for (int64_t r = 0; r < n2; r += 4096) j += dot(block + r, x + r, std::min<int64_t>(4096, n2 - r));
                    } else {
                        double* to = &sum[(size_t)((part * nd + d) * n2)];
                        double *ki = to + i * n, *kk = to + k * n;
                        for (int64_t r = 0; r < n; r++) {
                            const double* v[3] = {x + r * n, x + k * n, x + i * n};
                            double s[3] = {0, 0, 0};
                            dot3(block + r * n, v, (size_t)n, s);
                            j += s[0], ki[r] += s[1];
                            if (i != k) kk[r] += s[2];
                        }
                    }
                    J[(d * n + i) * n + k] = J[(d * n + k) * n + i] = j;
                }
                if (++k > i) i++, k = 0;
            }
        });
        if (want_k) {
            std::memset(K, 0, (size_t)(nd * n2) * sizeof(double));
            for (int64_t part = 0; part < PARTS; part++)
                for (int64_t x = 0; x < nd * n2; x++) K[x] += sum[(size_t)(part * nd * n2 + x)];
        }
        return (int)OK;
    });
}
