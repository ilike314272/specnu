// Inner loops shared by the ab initio and the rovibrational kernels (AVX2 and FMA). Versions in MASM
// were not faster than what the compiler makes of these. Nothing needs to be aligned, and every count may be 0.
#pragma once
#include <stddef.h>
#include <stdint.h>

// combine: out[c][k] += sum_j base[off[j] + c*32 bytes][k] * e[j] for c < cols <= 12, k < 4.
// combine1: one factor e[j] for all four lanes; combine4: a factor e[j][k] for each lane.
// dot3: out[i] += sum_k m[k] * v_i[k] for i < 3.
typedef void (*CombineFn)(size_t count, const double* base, const int64_t* off, const double* e, double* out,
                          size_t out_step, size_t cols);
void combine1(size_t, const double*, const int64_t*, const double*, double*, size_t, size_t);
void combine4(size_t, const double*, const int64_t*, const double*, double*, size_t, size_t);
void dot3(const double* m, const double* const* v, size_t n, double* out);

// Any number of columns. Blocks of 12 keep both FMA units busy.
inline void combine(CombineFn fn, size_t count, const double* base, const int64_t* off, const double* e,
                    double* out, size_t out_step, int cols) {
    while (cols > 0) {
        // 13..16 columns go as two blocks of 7 or 8, because short blocks wait for each other
        const int c = cols <= 12 ? cols : cols < 17 ? (cols + 1) / 2 : 12;
        fn(count, base, off, e, out, out_step, c);
        base += 4 * c, out = (double*)((char*)out + c * out_step), cols -= c;
    }
}
