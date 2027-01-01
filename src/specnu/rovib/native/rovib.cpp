// Compiled kernels of specnu.rovib. Every function has a numpy or Python twin that gives the same
// numbers; tests compare them. Build: python -m specnu.rovib.native.build
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include "../../native/leaf.h"
#include "../../native/pool.h"

#define API extern "C" __declspec(dllexport)

API int rovib_abi() { return 2; }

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

namespace {

// out[i] += sum_j e[j] * base[off[j] / 8 + i], i < n
void sum_rows(int64_t count, const double* base, const int64_t* off, const double* e, double* out, int64_t n) {
    const int64_t whole = n / 4 * 4;
    for (int64_t i = 0; i < whole; i += 1 << 20)
        combine(combine1, (size_t)count, base + i, off, e, out + i, 32, (int)((whole - i < 1 << 20 ? whole - i : 1 << 20) / 4));
    for (int64_t j = 0; whole < n && j < count; ++j)
        for (int64_t i = whole; i < n; ++i) out[i] += e[j] * base[off[j] / 8 + i];
}

struct Product {
    int64_t n1, n2, n3, k;
    const double *t1, *t2, *t3, *d, *x;
    double* y;
    const int64_t *off1, *off2, *off3;                // distances of the vectors that are summed, in bytes
    // y for one pair (a, b) of points of the coordinates 1 and 2
    static void task(void* self, int64_t ab) {
        const Product& p = *(const Product*)self;
        const int64_t n2 = p.n2, n3 = p.n3, k = p.k, row = n3 * k, a = ab / n2, b = ab % n2;
        const double* x = p.x + ab * row;
        double* y = p.y + ab * row;
        for (int64_t c = 0; c < n3; ++c)
            for (int64_t v = 0; v < k; ++v) y[c * k + v] = p.d[ab * n3 + c] * x[c * k + v];
        for (int64_t from = 0; from < row; from += 1024) {          // what stays in the L1 cache
            const int64_t n = row - from < 1024 ? row - from : 1024;
            sum_rows(p.n1, p.x + b * row + from, p.off1, p.t1 + a * p.n1, y + from, n);
            sum_rows(n2, p.x + a * n2 * row + from, p.off2, p.t2 + b * n2, y + from, n);
        }
        if (k == 1) sum_rows(n3, p.t3, p.off3, x, y, n3);           // T3 is symmetric
        else
            for (int64_t c = 0; c < n3; ++c) sum_rows(n3, x, p.off3, p.t3 + c * n3, y + c * k, k);
    }
};

}  // namespace

// y = (T1 x I x I + I x T2 x I + I x I x T3 + diag(d)) x for k vectors stored as rows of length k:
// x[(a n2 n3 + b n3 + c) k + v]. The T are symmetric, row-major. threads = 0: the P-cores. Every element of y is
// calculated by one thread in the same way, so the result does not depend on their number.
API int rovib_dvr3_product(int64_t n1, int64_t n2, int64_t n3, const double* t1, const double* t2, const double* t3,
                           const double* d, const double* x, double* y, int64_t k, int threads) {
    if (n1 < 0 || n2 < 0 || n3 < 0 || k < 0) return 1;
    if (!n1 || !n2 || !n3 || !k) return 0;
    int64_t* off = new (std::nothrow) int64_t[(size_t)(n1 + n2 + n3)];
    if (!off) return 2;
    for (int64_t i = 0; i < n1; ++i) off[i] = i * n2 * n3 * k * 8;
    for (int64_t i = 0; i < n2; ++i) off[n1 + i] = i * n3 * k * 8;
    for (int64_t i = 0; i < n3; ++i) off[n1 + n2 + i] = i * (k == 1 ? n3 : k) * 8;
    Product p{n1, n2, n3, k, t1, t2, t3, d, x, y, off, off + n1, off + n1 + n2};
    if (n1 * n2 * n3 * k * (n1 + n2 + n3) < 200000) threads = 1;     // less than 50 microseconds
    parallel_for(Product::task, &p, n1 * n2, threads > 0 ? threads : p_core_threads());
    delete[] off;
    return 0;
}

// The same on one thread, as older versions of the Python part call it.
API void rovib_dvr3_apply(int64_t n1, int64_t n2, int64_t n3, const double* t1, const double* t2,
                          const double* t3, const double* d, const double* x, double* y, int64_t k) {
    rovib_dvr3_product(n1, n2, n3, t1, t2, t3, d, x, y, k, 1);
}

API void rovib_shutdown() { stop_pool(); }
