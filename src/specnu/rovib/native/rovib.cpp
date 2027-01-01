// Compiled kernels of specnu.rovib. Every function has a numpy or Python twin that gives the same
// numbers; tests compare them. Build: python -m specnu.rovib.native.build
#include <cmath>
#include <cstdint>
#include <cstring>
#include <intrin.h>

#define API extern "C" __declspec(dllexport)

API int rovib_abi() { return 1; }

API int rovib_cpu_ok() {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    bool fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!(fma && osxsave && avx)) return 0;
    if ((_xgetbv(0) & 6) != 6) return 0;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;   // AVX2
}

// Numerov recursion from the wall at `start` towards `stop` (inclusive), step +1 or -1, in the same
// order of operations as numerov._sweep_py. Values are rescaled by 1e150 when they grow beyond it.
API int rovib_numerov_sweep(const double* q, int64_t n, double h2, int64_t start, int64_t stop,
                            int64_t step, double* chi) {
    if (n < 3 || (step != 1 && step != -1) || start < 0 || start >= n || stop < 0 || stop >= n)
        return 1;
    if ((stop - start) * step < 1) return 1;
    const double big = 1e150;
    for (int64_t k = 0; k < n; ++k) chi[k] = 0.0;
    int64_t i = start;
    chi[i] = 0.0;
    chi[i + step] = 1e-30;
    double y_prev = 0.0, y = (1.0 - h2 * q[i + step] / 12.0) * 1e-30;
    i += step;
    while (i != stop) {
        volatile double a = 2.0 * y - y_prev;   // keep Python's order: (2y - y_prev) + (h2 q) chi
        volatile double b = h2 * q[i];
        double y_next = a + b * chi[i];
        i += step;
        chi[i] = y_next / (1.0 - h2 * q[i] / 12.0);
        y_prev = y;
        y = y_next;
        if (std::fabs(chi[i]) > big) {
            int64_t lo = step > 0 ? start : i, hi = step > 0 ? i + 1 : start + 1;
            for (int64_t k = lo; k < hi; ++k) chi[k] /= big;
            y_prev /= big;
            y /= big;
        }
    }
    return 0;
}

// Colbert-Miller sinc-DVR matrix of -d^2/dx^2, n x n, row-major.
API void rovib_sinc_kinetic(int64_t n, double dx, double* out) {
    const double pi2_3 = 3.14159265358979323846 * 3.14159265358979323846 / 3.0, s = 1.0 / (dx * dx);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < n; ++j) {
            int64_t d = i - j;
            double v = d == 0 ? pi2_3 : 2.0 * ((d & 1) ? -1.0 : 1.0) / (double(d) * double(d));
            out[i * n + j] = v * s;
        }
}

// y = (T1 x I x I + I x T2 x I + I x I x T3 + diag(d)) x for k vectors stored as rows of length k:
// x[(a n2 n3 + b n3 + c) k + v]. The T are symmetric, row-major.
API void rovib_dvr3_apply(int64_t n1, int64_t n2, int64_t n3, const double* t1, const double* t2,
                          const double* t3, const double* d, const double* x, double* y, int64_t k) {
    const int64_t s2 = n3 * k, s1 = n2 * n3 * k, total = n1 * s1;
    for (int64_t p = 0; p < n1 * n2 * n3; ++p)
        for (int64_t v = 0; v < k; ++v) y[p * k + v] = d[p] * x[p * k + v];
    // coordinate 1
    for (int64_t a = 0; a < n1; ++a)
        for (int64_t a2 = 0; a2 < n1; ++a2) {
            double t = t1[a * n1 + a2];
            const double* src = x + a2 * s1;
            double* dst = y + a * s1;
            for (int64_t r = 0; r < s1; ++r) dst[r] += t * src[r];
        }
    // coordinate 2
    for (int64_t a = 0; a < n1; ++a)
        for (int64_t b = 0; b < n2; ++b)
            for (int64_t b2 = 0; b2 < n2; ++b2) {
                double t = t2[b * n2 + b2];
                const double* src = x + a * s1 + b2 * s2;
                double* dst = y + a * s1 + b * s2;
                for (int64_t r = 0; r < s2; ++r) dst[r] += t * src[r];
            }
    // coordinate 3
    for (int64_t ab = 0; ab < n1 * n2; ++ab)
        for (int64_t c = 0; c < n3; ++c)
            for (int64_t c2 = 0; c2 < n3; ++c2) {
                double t = t3[c * n3 + c2];
                const double* src = x + ab * s2 + c2 * k;
                double* dst = y + ab * s2 + c * k;
                for (int64_t v = 0; v < k; ++v) dst[v] += t * src[v];
            }
    (void)total;
}
