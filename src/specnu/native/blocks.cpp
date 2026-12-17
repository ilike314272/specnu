// Assemble and diagonalise many small Hermitian matrices on the P-cores, without Python's lock.
//
// Each matrix is split into the parts that its nonzero elements connect, each part goes to
// LAPACK's dsyevd or zheevd, and the eigenvectors return in row order. LAPACK is the OpenBLAS
// inside scipy, handed in as function pointers, so nothing has to be linked; it must be limited
// to one thread (core/blas.py). MKL was tried and is only about 10 % faster on these sizes.
#include "kernels.h"
#include <atomic>
#include <immintrin.h>
#include <malloc.h>
#include <string.h>

namespace {

typedef void (*Syevd)(char*, char*, int*, double*, int*, double*, double*, int*, int*, int*, int*);
typedef void (*Heevd)(char*, char*, int*, double*, int*, double*, double*, int*, double*, int*, int*,
                      int*, int*);

struct Job {
    const Block* blocks;
    Syevd syevd;
    Heevd heevd;
    std::atomic<int> status{OK};
};

int root(int* parent, int i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
}

// <v_j| E |v_j> for all columns j at once, element by element of E
void expectations(const Block& b) {
    const int64_t n = b.n, z = b.im ? 2 : 1;
    for (int64_t s = 0; s < b.e_sets; s++) {
        double* e = b.expect + s * n;
        memset(e, 0, (size_t)n * 8);
        const double *re = b.e_re + s * b.e_count, *im = b.e_im ? b.e_im + s * b.e_count : nullptr;
        for (int64_t k = 0; k < b.e_count; k++) {
            if (re[k] == 0 && (!im || im[k] == 0)) continue;
            const double *x = b.vectors + z * (b.e_at[k] / n * n), *y = b.vectors + z * (b.e_at[k] % n * n);
            int64_t j = 0;
            if (z == 1) {
                const __m256d r = _mm256_set1_pd(re[k]);
                for (; j + 4 <= n; j += 4)
                    _mm256_storeu_pd(e + j, _mm256_fmadd_pd(_mm256_mul_pd(r, _mm256_loadu_pd(x + j)),
                                                            _mm256_loadu_pd(y + j), _mm256_loadu_pd(e + j)));
                for (; j < n; j++) e[j] += re[k] * x[j] * y[j];
            } else {
                for (; j < n; j++) {
                    const double cr = x[2 * j] * y[2 * j] + x[2 * j + 1] * y[2 * j + 1];
                    const double ci = x[2 * j] * y[2 * j + 1] - x[2 * j + 1] * y[2 * j];
                    e[j] += re[k] * cr - (im ? im[k] * ci : 0);
                }
            }
        }
    }
}

int solve(const Job& job, const Block& b) {
    const int n = (int)b.n, z = b.im ? 2 : 1;                  // doubles per element
    if (!n) return OK;
    // dsyevd wants 1 + 6n + 2n^2 doubles; zheevd 2n + n^2 complex and 1 + 5n + 2n^2 real
    const size_t nn = (size_t)n * n, lwork = 2 * nn + 6 * (size_t)n + 8, liwork = 5 * (size_t)n + 8;
    const size_t doubles = 2 * z * nn + 2 * lwork + (size_t)n;
    char* mem = (char*)_aligned_malloc(doubles * 8 + (liwork + 2 * (size_t)n) * 4, 64);
    if (!mem) return NO_MEMORY;
    double *H = (double*)mem, *part = H + z * nn, *work = part + z * nn, *rwork = work + lwork,
           *w = rwork + lwork;
    int *iwork = (int*)(w + n), *parent = iwork + liwork, *member = parent + n;
    memset(H, 0, z * nn * 8);
    for (int64_t k = 0; k < b.count; k++) {
        H[z * b.at[k]] += b.re[k];
        if (b.im) H[z * b.at[k] + 1] += b.im[k];
    }
    for (int i = 0; i < n; i++) parent[i] = i;
    for (int64_t k = 0; k < b.count; k++) {
        const int64_t at = b.at[k];
        if (H[z * at] != 0 || (b.im && H[z * at + 1] != 0)) {
            const int i = root(parent, (int)(at / n)), j = root(parent, (int)(at % n));
            if (i < j) parent[j] = i; else parent[i] = j;      // the root is the lowest index
        }
    }
    memset(b.vectors, 0, z * nn * 8);
    int done = 0, status = OK;
    for (int first = 0; first < n && status == OK; first++) {
        if (root(parent, first) != first) continue;
        int m = 0;
        for (int i = first; i < n; i++)
            if (root(parent, i) == first) member[m++] = i;
        for (int i = 0; i < m; i++)         // the lower triangle by rows is LAPACK's upper, conjugated
            for (int j = 0; j <= i; j++)
                memcpy(part + z * ((size_t)i * m + j), H + z * ((size_t)member[i] * n + member[j]), z * 8);
        char v = 'V', u = 'U';
        const size_t mm = (size_t)m * m;
        int info = 0, lw = (int)(b.im ? 2 * (size_t)m + mm : 1 + 6 * (size_t)m + 2 * mm);
        int lrw = (int)(1 + 5 * (size_t)m + 2 * mm), liw = 3 + 5 * m;
        if (m == 1) {
            w[0] = part[0];
            part[0] = 1;
            if (b.im) part[1] = 0;
        } else if (b.im) {
            job.heevd(&v, &u, &m, part, &m, w, work, &lw, rwork, &lrw, iwork, &liw, &info);
        } else {
            job.syevd(&v, &u, &m, part, &m, w, work, &lw, iwork, &liw, &info);
        }
        if (info) status = NO_CONVERGENCE;
        for (int j = 0; j < m; j++) b.energy[done + j] = w[j];
        for (int i = 0; i < m; i++) {
            double* to = b.vectors + z * ((size_t)member[i] * n + done);
            for (int j = 0; j < m; j++) {
                const double* from = part + z * ((size_t)j * m + i);
                to[z * j] = from[0];
                if (b.im) to[z * j + 1] = -from[1];
            }
        }
        done += m;
    }
    _aligned_free(mem);
    if (status == OK) expectations(b);
    return status;
}

void block_task(void* ctx, int64_t i) {
    Job& job = *(Job*)ctx;
    const int s = solve(job, job.blocks[i]);
    if (s != OK) job.status = s;
}

}  // namespace

int blocks_avx2(const Block* blocks, int64_t count, void* dsyevd, void* zheevd, int threads) {
    Job job;
    job.blocks = blocks;
    job.syevd = (Syevd)dsyevd;
    job.heevd = (Heevd)zheevd;
    parallel_for(block_task, &job, count, threads);
    return job.status;
}
