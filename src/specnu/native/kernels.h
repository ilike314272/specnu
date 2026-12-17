// Shared declarations for the specnu native kernels. See kernels.cpp for the method.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define SPECNU_ABI 4

// Options for specnu_voigt_sum and specnu_minmax. 0 uses the faster leaf kernel as measured on an
// i7-12700F: MASM for far (1-3% ahead), C++ for minmax (equal on long slices, ahead on short ones).
enum { SPECNU_CPP = 1, SPECNU_ASM = 2 };

enum Status { OK = 0, BAD_ARGUMENT = 1, NO_AVX2 = 2, NO_MEMORY = 3, NOT_SORTED = 4, NOT_FINITE = 5,
              TOO_MANY = 6, NO_CONVERGENCE = 7 };

// ---- runtime.cpp: compiled for baseline x64, so it is safe to call on any CPU ----
bool cpu_ok();                                              // AVX2 + FMA, enabled by the OS
typedef void (*TaskFn)(void* ctx, int64_t index);
// Runs fn(ctx, 0..tasks-1) on the calling thread plus up to threads-1 pool workers.
void parallel_for(TaskFn fn, void* ctx, int64_t tasks, int threads);
int p_core_threads();                                       // default thread count

// ---- kernels.cpp: compiled with /arch:AVX2, only reached after cpu_ok() ----
int voigt_sum_avx2(double x0, double dx, int64_t n, const double* freq, const double* intensity,
                   int64_t m, double doppler, double lorentz, double* out, int threads, int options);
// The same with a Lorentz half width for every line. Between a ladder of widths the profile is
// interpolated, which is accurate to a few millionths of the height of a line.
int voigt_lines_avx2(double x0, double dx, int64_t n, const double* freq, const double* intensity,
                     const double* lorentz, int64_t m, double doppler, double* out, int threads,
                     int options);
void minmax_avx2(const double* y, int64_t n, int64_t bins, double* lo, double* hi, int threads,
                 int options);

// ---- lines.cpp: compiled with /arch:AVX2 ----
struct Vectors {                // eigenvectors of one block, one per column
    const double* v;            // first element (real part)
    int64_t rows, cols;
    int64_t row_step, col_step; // in doubles
    int64_t imag;               // offset of the imaginary part in doubles, 0 if real
    const double* energy;       // [cols]
    const double* weight;       // [cols], lower state only: the intensity is
};                              //     weight * S * nu * (1 - exp(-nu / kt))
struct Term {                   // weight * CSR matrix, a part of the operator at (row0, col0)
    double weight;
    const int32_t* indptr;
    const int32_t* indices;
    const double* data;
    int64_t rows, row0, col0;
    int64_t group;              // terms of one group interfere; groups add as intensities
};
struct Pair { int64_t lower, upper, first_term, terms; };
struct Lines;                   // the result, in the order of the pairs
int lines_avx2(const Vectors* lower, const Vectors* upper, const Pair* pairs, int64_t n_pairs,
               const Term* terms, double origin, double kt, double cutoff, double noise,
               int64_t max_lines, int threads, int options, Lines** out, int64_t* count, double* best);
void lines_copy(const Lines* r, double* freq, double* intensity, int32_t* pair, int32_t* lower,
                int32_t* upper);
void lines_free(Lines* r);

// ---- blocks.cpp: compiled with /arch:AVX2 ----
struct Block {                  // one Hermitian matrix: H[at[k]] += re[k] + i im[k], at = row * n + column
    int64_t n, count;           // the lower triangle is enough
    const int64_t* at;
    const double* re;
    const double* im;           // null if real
    int64_t e_count, e_sets;    // expectation values of e_sets matrices with e_count elements each
    const int64_t* e_at;
    const double* e_re;         // [e_sets][e_count]
    const double* e_im;         // null if real
    double* energy;             // [n]
    double* vectors;            // [n][n], or [n][n][2] if complex
    double* expect;             // [e_sets][n]
};
// dsyevd and zheevd are those of the LAPACK that scipy has loaded.
int blocks_avx2(const Block* blocks, int64_t count, void* dsyevd, void* zheevd, int threads);

// ---- transport.cpp: compiled with /arch:AVX2 ----
// loss[i]: distance of the spectrum a[i][0..n) from b[0..n), all of unit sum. See transport.cpp.
int sinkhorn_avx2(const double* a, int64_t m, const double* b, int64_t n, double r, int k, int iterations,
                  double tol, double* loss, int threads);

// ---- batch.cpp: compiled with /arch:AVX2 ----
struct BatchBlock {             // H[at[k]] = sum_c re[k][c] * constant[c], and the same for im
    int64_t n, count;
    const int64_t* at;
    const double* re;           // [count][constants]
    const double* im;           // null if real
    double degeneracy;          // 2J + 1
    int64_t g_count;            // elements of the projectors on the nuclear-spin classes, 0 if none
    int64_t g_sets;             // number of classes; g_re is [g_sets][g_count]
    const int64_t* g_at;
    const double* g_re;
    const double* g_im;         // null if real
};
struct BatchState { int64_t blocks, constants; const BatchBlock* block; };
// A trial is a row: constants of both states (once if lower == upper), then the numbers of enum
// Tail. term_weight is [n_terms][7]: a constant part and one part for each of six dipole components,
// mu and the trial's columns second[0..2], which are < 0 if there are none. out is [m][n]; status has
// one Status and log_q the logarithm of the partition function per trial.
enum Tail { ORIGIN, KT, DOPPLER, LORENTZ, MU, LORENTZ_J = MU + 3, LORENTZ_JJ, SATURATION, SPIN,
            TAIL = SPIN + 4 };
void batch_avx2(const BatchState* lower, const BatchState* upper, const Pair* pairs, int64_t n_pairs,
                const Term* terms, const double* term_weight, int64_t n_terms, const double* trials,
                int64_t m, int64_t stride, double strength, double cutoff, double noise, int64_t max_lines,
                double x0, double dx, int64_t n, const int64_t* second, void* dsyevd, void* zheevd,
                double* out, int32_t* status, double* log_q, int threads);

// ---- leaf kernels with a MASM version (kernels.asm) and a C++ twin ----
// far: for each k < 16, acc[k] += sum_j w[j] * u * P(u), u = 1 / ((x[k] - f[j])^2 + coef[0]),
// P(u) = coef[1] + coef[2] u + ... Every coefficient is repeated 4 times and 32-byte aligned,
// and so are x and acc.
typedef void (*FarFn)(const double* x, const double* f, const double* w, size_t count,
                      const double* coef, double* acc);
// minmax: out[0], out[1] = min, max of y[0..n), n >= 16. NaN if any element is NaN.
typedef void (*MinMaxFn)(const double* y, size_t n, double* out);
extern "C" {
void specnu_far0_asm(const double*, const double*, const double*, size_t, const double*, double*);
void specnu_far4_asm(const double*, const double*, const double*, size_t, const double*, double*);
void specnu_minmax_asm(const double*, size_t, double*);
// gemm: c[i][j] += sum_p a[p][i] * b[p][j] for i < 6, j < 8. a and b are packed, b is 32-byte aligned.
void specnu_gemm_asm(size_t kc, const double* a, const double* b, double* c, size_t row_step);
}
