// The line list: intensities of all transitions between two sets of eigenvectors.
//
// For each pair of blocks the amplitudes are A = V_lower^H D V_upper with a sparse dipole operator
// D, and the strength is S = sum over groups of |A|^2. D V_upper is made directly in the packed
// form that the matrix product wants (panels of 8 columns), so it is written once and read from
// the L1 and L2 caches. The product uses a 6x8 FMA kernel (kernels.asm, twin below).
//
// Most levels of a cold sample cannot contribute. The strengths from lower level i to all upper
// levels of a block add up to at most |D^T v_i|^2 (Bessel's inequality), which is cheap to get,
// so a level whose bound times its population is below the cutoff is left out of the product.
// Pairs run in order of falling bound, so the strongest line is known early. The result does not
// depend on the number of threads: what is skipped or dropped on the way is below the final
// cutoff too, and the final filter is applied by the caller.
#include "kernels.h"
#include <atomic>
#include <immintrin.h>
#include <malloc.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct PairLines {
    int64_t count, room;
    double *freq, *intensity;     // one allocation holds all four arrays; freq is its start
    int32_t *lower, *upper;
};
struct Lines {
    int64_t pairs;
    PairLines* of;
};

namespace {

constexpr int MR = 6, NR = 8;
constexpr int64_t KC = 256;       // 256 rows of a panel of 8 are 16 KB: with the 6-panel, half of L1D

typedef void (*GemmFn)(size_t, const double*, const double*, double*, size_t);

void gemm_cpp(size_t kc, const double* a, const double* b, double* c, size_t row_step) {
    __m256d x[MR][2];
    for (auto& r : x) r[0] = r[1] = _mm256_setzero_pd();
    for (size_t p = 0; p < kc; p++, a += MR, b += NR) {
        const __m256d b0 = _mm256_load_pd(b), b1 = _mm256_load_pd(b + 4);
        for (int i = 0; i < MR; i++) {
            const __m256d ai = _mm256_broadcast_sd(a + i);
            x[i][0] = _mm256_fmadd_pd(ai, b0, x[i][0]);
            x[i][1] = _mm256_fmadd_pd(ai, b1, x[i][1]);
        }
    }
    for (int i = 0; i < MR; i++, c += row_step) {
        _mm256_storeu_pd(c, _mm256_add_pd(_mm256_loadu_pd(c), x[i][0]));
        _mm256_storeu_pd(c + 4, _mm256_add_pd(_mm256_loadu_pd(c + 4), x[i][1]));
    }
}

int64_t round_up(int64_t n, int64_t m) { return (n + m - 1) / m * m; }

struct Arena {                    // scratch memory of one thread
    char *base, *at;
    double* take(int64_t n) {
        double* p = (double*)at;
        at += round_up(n * 8, 64);
        return p;
    }
};

struct Job {
    const Vectors *lower, *upper;
    const Pair* pairs;
    const Term* terms;
    double origin, kt, cutoff, noise;
    int64_t max_lines;
    GemmFn gemm;
    Lines* out;
    double** bound;               // [pair][lower level], limit of the intensity of its lines
    double* top;                  // [pair], the largest of them
    int64_t* order;               // pairs by falling limit
    Arena* arenas;
    std::atomic<uint64_t> in_use{0};
    std::atomic<double> best{0};
    std::atomic<int64_t> total{0};
    std::atomic<int> status{OK};

    Arena* enter() {
        for (;;) {
            uint64_t u = in_use.load();
            unsigned long k;
            if (!_BitScanForward64(&k, ~u)) continue;
            if (in_use.compare_exchange_weak(u, u | 1ull << k)) {
                arenas[k].at = arenas[k].base;
                return arenas + k;
            }
        }
    }
    void leave(Arena* a) { in_use.fetch_and(~(1ull << (a - arenas))); }
    void raise_best(double x) {
        double b = best.load(std::memory_order_relaxed);
        while (x > b && !best.compare_exchange_weak(b, x)) {}
    }
    void limits(int64_t k);
    void run(int64_t k, Arena& mem);
    bool scan(int64_t k, const double* S, int64_t step, const int32_t* rows, int64_t n_rows, Arena& mem);
};

int64_t group_count(const Term* t, int64_t n) {
    int64_t g = 0;
    for (int64_t i = 0; i < n; i++) g = t[i].group + 1 > g ? t[i].group + 1 : g;
    return g;
}

void Job::limits(int64_t k) {
    const Pair& p = pairs[k];
    const Vectors &L = lower[p.lower], &U = upper[p.upper];
    double* b = bound[k];
    for (int64_t i = 0; i < L.cols; i++) b[i] = 0;
    top[k] = 0;
    if (!L.cols || !U.cols) return;
    Arena* mem = enter();
    const int64_t cols = round_up(L.cols, 4);
    double* v = mem->take(cols);
    double* acc = mem->take(cols * U.rows);                     // D^T V_lower
    const int64_t groups = group_count(terms + p.first_term, p.terms);
    for (int64_t g = 0; g < groups; g++)
        for (int part = 0; part < (L.imag ? 2 : 1); part++) {
            memset(acc, 0, (size_t)(cols * U.rows) * 8);
            for (int64_t t = p.first_term; t < p.first_term + p.terms; t++) {
                const Term& T = terms[t];
                if (T.group != g) continue;
                for (int64_t r = 0; r < T.rows; r++) {
                    if (T.indptr[r] == T.indptr[r + 1]) continue;
                    const double* src = L.v + (part ? L.imag : 0) + (r + T.row0) * L.row_step;
                    for (int64_t i = 0; i < cols; i++) v[i] = i < L.cols ? src[i * L.col_step] : 0;
                    for (int32_t z = T.indptr[r]; z < T.indptr[r + 1]; z++) {
                        double* a = acc + (T.col0 + T.indices[z]) * cols;
                        const __m256d w = _mm256_set1_pd(T.weight * T.data[z]);
                        for (int64_t i = 0; i < cols; i += 4)
                            _mm256_store_pd(a + i, _mm256_fmadd_pd(w, _mm256_load_pd(v + i), _mm256_load_pd(a + i)));
                    }
                }
            }
            for (int64_t r = 0; r < U.rows; r++)
                for (int64_t i = 0; i < L.cols; i++) b[i] += acc[r * cols + i] * acc[r * cols + i];
        }
    leave(mem);
    double e_top = U.energy[0];
    for (int64_t j = 1; j < U.cols; j++) e_top = U.energy[j] > e_top ? U.energy[j] : e_top;
    for (int64_t i = 0; i < L.cols; i++) {      // times the largest population factor
        const double nu = origin + e_top - L.energy[i];
        b[i] *= nu > 0 ? L.weight[i] * nu * -expm1(-nu / kt) * (1 + 1e-9) : 0;
        top[k] = b[i] > top[k] ? b[i] : top[k];
    }
}

// Six selected vectors side by side, times sign.
void pack_lower(const Vectors& L, int part, double sign, const int32_t* sel, int64_t n, double* out) {
    const double* base = L.v + (part ? L.imag : 0);
    for (int64_t i0 = 0; i0 < n; i0 += MR)
        for (int64_t r = 0; r < L.rows; r++, out += MR) {
            const double* src = base + r * L.row_step;
            for (int64_t i = 0; i < MR; i++) out[i] = i0 + i < n ? sign * src[sel[i0 + i] * L.col_step] : 0;
        }
}

void Job::run(int64_t k, Arena& mem) {
    const Pair& p = pairs[k];
    const Vectors &L = lower[p.lower], &U = upper[p.upper];
    if (!L.cols || !U.cols || !p.terms) return;
    int32_t* sel = (int32_t*)mem.take(L.cols / 2 + 1);
    int64_t n = 0;
    const double least = cutoff * best.load(std::memory_order_relaxed);
    for (int64_t i = 0; i < L.cols; i++)
        if (cutoff == 0 || bound[k][i] > least) sel[n++] = (int32_t)i;
    if (!n) return;

    const int64_t m = round_up(U.cols, NR), rows = round_up(n, MR), panels = m / NR;
    const int lparts = L.imag ? 2 : 1, uparts = U.imag ? 2 : 1;
    double* vu[2] = {};                         // padded copies, real and imaginary part apart
    for (int part = 0; part < uparts; part++) {
        vu[part] = mem.take(m * U.rows);
        const double* base = U.v + (part ? U.imag : 0);
        for (int64_t r = 0; r < U.rows; r++) {
            double* dst = vu[part] + r * m;
            const double* src = base + r * U.row_step;
            if (U.col_step == 1) memcpy(dst, src, (size_t)U.cols * 8);
            else for (int64_t j = 0; j < U.cols; j++) dst[j] = src[j * U.col_step];
            for (int64_t j = U.cols; j < m; j++) dst[j] = 0;
        }
    }
    double *vl[2] = {}, *neg = nullptr;         // A_re = Lr Wr + Li Wi, A_im = Lr Wi - Li Wr
    for (int part = 0; part < lparts; part++) {
        vl[part] = mem.take(rows * L.rows);
        pack_lower(L, part, 1, sel, n, vl[part]);
    }
    if (L.imag) {
        neg = mem.take(rows * L.rows);
        pack_lower(L, 1, -1, sel, n, neg);
    }
    double* w = mem.take(m * L.rows);           // D V_upper in panels: [panel][row][8]
    double* a[2] = {mem.take(rows * m), L.imag || U.imag ? mem.take(rows * m) : nullptr};
    double* S = mem.take(rows * m);
    memset(S, 0, (size_t)(rows * m) * 8);

    const int64_t groups = group_count(terms + p.first_term, p.terms);
    for (int64_t g = 0; g < groups; g++) {
        for (double* x : a) if (x) memset(x, 0, (size_t)(rows * m) * 8);
        for (int part = 0; part < uparts; part++) {
            memset(w, 0, (size_t)(m * L.rows) * 8);
            for (int64_t t = p.first_term; t < p.first_term + p.terms; t++) {
                const Term& T = terms[t];
                if (T.group != g) continue;
                const __m256d tw = _mm256_set1_pd(T.weight);
                for (int64_t q = 0; q < panels; q++) {
                    const double* src = vu[part] + T.col0 * m + q * NR;
                    double* dst = w + (q * L.rows + T.row0) * NR;
                    for (int64_t r = 0; r < T.rows; r++, dst += NR) {
                        __m256d s0 = _mm256_setzero_pd(), s1 = s0;
                        for (int32_t z = T.indptr[r]; z < T.indptr[r + 1]; z++) {
                            const __m256d d = _mm256_broadcast_sd(T.data + z);
                            const double* row = src + T.indices[z] * m;
                            s0 = _mm256_fmadd_pd(d, _mm256_loadu_pd(row), s0);
                            s1 = _mm256_fmadd_pd(d, _mm256_loadu_pd(row + 4), s1);
                        }
                        _mm256_store_pd(dst, _mm256_fmadd_pd(tw, s0, _mm256_load_pd(dst)));
                        _mm256_store_pd(dst + 4, _mm256_fmadd_pd(tw, s1, _mm256_load_pd(dst + 4)));
                    }
                }
            }
            for (int lp = 0; lp < lparts; lp++) {
                const double* left = lp && !part ? neg : vl[lp];
                double* to = a[lp ^ part];
                for (int64_t r0 = 0; r0 < L.rows; r0 += KC) {
                    const size_t kc = (size_t)(L.rows - r0 < KC ? L.rows - r0 : KC);
                    for (int64_t q = 0; q < panels; q++)
                        for (int64_t i = 0; i < rows; i += MR)
                            gemm(kc, left + i * L.rows + r0 * MR, w + (q * L.rows + r0) * NR,
                                 to + i * m + q * NR, (size_t)m);
                }
            }
        }
        for (double* x : a)
            for (int64_t i = 0; x && i < rows * m; i += 4) {
                const __m256d v = _mm256_load_pd(x + i);
                _mm256_store_pd(S + i, _mm256_fmadd_pd(v, v, _mm256_load_pd(S + i)));
            }
    }
    if (!scan(k, S, m, sel, n, mem)) status = NO_MEMORY;
}

bool grow(PairLines& p) {
    const int64_t room = p.room ? 2 * p.room : 64;
    double* f = (double*)malloc((size_t)room * 24);
    if (!f) return false;
    double* s = f + room;
    int32_t *lo = (int32_t*)(s + room), *up = lo + room;
    if (p.count) {
        memcpy(f, p.freq, (size_t)p.count * 8);
        memcpy(s, p.intensity, (size_t)p.count * 8);
        memcpy(lo, p.lower, (size_t)p.count * 4);
        memcpy(up, p.upper, (size_t)p.count * 4);
    }
    free(p.freq);
    p.freq = f; p.intensity = s; p.lower = lo; p.upper = up; p.room = room;
    return true;
}

// Keep the lines that can still matter. The cheap limits x/(1+x) <= 1-exp(-x) <= min(1, x) decide
// about almost all of them, so the exponential is needed only for the rest.
bool Job::scan(int64_t k, const double* S, int64_t step, const int32_t* rows, int64_t n_rows, Arena& mem) {
    const Pair& p = pairs[k];
    const Vectors &L = lower[p.lower], &U = upper[p.upper];
    double* eu = mem.take(step);
    for (int64_t j = 0; j < step; j++) eu[j] = j < U.cols ? origin + U.energy[j] : -HUGE_VAL;
    const __m256d zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1), ikt = _mm256_set1_pd(1 / kt);
    __m256d high = zero, strongest = zero;
    for (int64_t i = 0; i < n_rows; i++) {
        const __m256d el = _mm256_set1_pd(L.energy[rows[i]]), c = _mm256_set1_pd(L.weight[rows[i]]);
        for (int64_t j = 0; j < step; j += 4) {
            const __m256d s = _mm256_load_pd(S + i * step + j);
            const __m256d nu = _mm256_max_pd(_mm256_sub_pd(_mm256_load_pd(eu + j), el), zero);
            const __m256d x = _mm256_mul_pd(nu, ikt), low = _mm256_div_pd(x, _mm256_add_pd(one, x));
            strongest = _mm256_max_pd(s, strongest);
            high = _mm256_max_pd(_mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(c, nu), s), low), high);
        }
    }
    alignas(32) double h[4], t[4];
    _mm256_store_pd(h, high);
    _mm256_store_pd(t, strongest);
    for (int q = 1; q < 4; q++) h[0] = fmax(h[0], h[q]), t[0] = fmax(t[0], t[q]);
    if (!(t[0] > 0)) return true;
    raise_best(h[0] * (1 - 1e-12));

    PairLines& to = out->of[k];
    const __m256d fl = _mm256_set1_pd(noise * t[0]);
    double found = 0;
    for (int64_t i = 0; i < n_rows && to.count <= max_lines; i++) {
        const double e = L.energy[rows[i]], weight = L.weight[rows[i]];
        const double least = cutoff * best.load(std::memory_order_relaxed);
        const __m256d el = _mm256_set1_pd(e), c = _mm256_set1_pd(weight * (1 + 1e-12)),
                      lim = _mm256_set1_pd(least);
        for (int64_t j = 0; j < step; j += 4) {
            const __m256d s = _mm256_load_pd(S + i * step + j);
            const __m256d nu = _mm256_sub_pd(_mm256_load_pd(eu + j), el);
            const __m256d most = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(c, nu), s),
                                               _mm256_min_pd(one, _mm256_mul_pd(nu, ikt)));
            const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(nu, zero, _CMP_GT_OQ),
                _mm256_and_pd(_mm256_cmp_pd(s, fl, _CMP_GT_OQ), _mm256_cmp_pd(most, lim, _CMP_GT_OQ)));
            for (unsigned mask = (unsigned)_mm256_movemask_pd(ok); mask; mask &= mask - 1) {
                const int64_t jj = j + _tzcnt_u32(mask);
                const double f = eu[jj] - e;
                const double x = weight * S[i * step + jj] * f * -expm1(-f / kt);
                if (!(x > least)) continue;
                if (to.count == to.room && !grow(to)) return false;
                to.freq[to.count] = f;
                to.intensity[to.count] = x;
                to.lower[to.count] = rows[i];
                to.upper[to.count++] = (int32_t)jj;
                found = x > found ? x : found;
            }
        }
    }
    raise_best(found);
    if (total.fetch_add(to.count) + to.count > max_lines) status = TOO_MANY;
    return true;
}

void limit_task(void* ctx, int64_t i) { ((Job*)ctx)->limits(i); }

void pair_task(void* ctx, int64_t i) {
    Job& job = *(Job*)ctx;
    const int64_t k = job.order[i];
    if (job.status != OK || (job.cutoff > 0 && !(job.top[k] > job.cutoff * job.best))) return;
    Arena* mem = job.enter();
    job.run(k, *mem);
    job.leave(mem);
}

int falling(void* ctx, const void* a, const void* b) {
    const double* top = (const double*)ctx;
    const int64_t i = *(const int64_t*)a, j = *(const int64_t*)b;
    return top[i] != top[j] ? (top[i] < top[j] ? 1 : -1) : (i > j) - (i < j);
}

}  // namespace

int lines_avx2(const Vectors* lower, const Vectors* upper, const Pair* pairs, int64_t n_pairs,
               const Term* terms, double origin, double kt, double cutoff, double noise,
               int64_t max_lines, int threads, int options, Lines** out, int64_t* count, double* best) {
    *count = 0;
    *best = 0;
    threads = threads < 1 ? 1 : threads > 63 ? 63 : threads;
    int64_t need = 0, levels = 0;
    double work = 0;
    for (int64_t k = 0; k < n_pairs; k++) {
        const Vectors &L = lower[pairs[k].lower], &U = upper[pairs[k].upper];
        const int64_t m = round_up(U.cols, NR), n = round_up(L.cols, MR) + NR;
        const int64_t run = m * (2 * U.rows + L.rows + 3 * n + 2) + n * 3 * L.rows + 2 * n + 1024;
        const int64_t limit = n * (U.rows + 2) + 1024;
        need = run > need ? run : need;
        need = limit > need ? limit : need;
        levels += L.cols;
        work += (double)L.cols * (double)L.rows * (double)U.cols;
    }
    if (work < 2e5) threads = 1;                    // some 50 us: not worth waking anybody
    Job job;
    job.lower = lower; job.upper = upper; job.pairs = pairs; job.terms = terms;
    job.origin = origin; job.kt = kt; job.cutoff = cutoff; job.noise = noise;
    job.max_lines = max_lines;
    job.gemm = options == SPECNU_CPP ? gemm_cpp : specnu_gemm_asm;
    job.out = (Lines*)calloc(1, sizeof(Lines));
    Arena arenas[64] = {};
    job.arenas = arenas;
    const int64_t each = round_up(need * 8, 4096);
    char* scratch = (char*)_aligned_malloc((size_t)(each * threads), 4096);
    char* tables = (char*)calloc((size_t)(levels + 3 * n_pairs + 1), 8);
    if (job.out) job.out->of = (PairLines*)calloc((size_t)n_pairs + 1, sizeof(PairLines));
    if (!job.out || !job.out->of || !scratch || !tables) {
        lines_free(job.out);
        _aligned_free(scratch);
        free(tables);
        return NO_MEMORY;
    }
    job.out->pairs = n_pairs;
    for (int t = 0; t < threads; t++) arenas[t].base = scratch + t * each;
    job.in_use = ~0ull << threads;
    job.top = (double*)tables;
    job.order = (int64_t*)(job.top + n_pairs);
    job.bound = (double**)(job.order + n_pairs);
    double* b = (double*)(job.bound + n_pairs);
    for (int64_t k = 0; k < n_pairs; k++) {
        job.order[k] = k;
        job.bound[k] = b;
        b += lower[pairs[k].lower].cols;
    }
    if (cutoff > 0) {
        parallel_for(limit_task, &job, n_pairs, threads);
        qsort_s(job.order, (size_t)n_pairs, sizeof(int64_t), falling, job.top);
    }
    parallel_for(pair_task, &job, n_pairs, threads);
    _aligned_free(scratch);
    free(tables);
    if (job.status != OK) {
        lines_free(job.out);
        return job.status;
    }
    *out = job.out;
    *count = job.total;
    *best = job.best;
    return OK;
}

void lines_copy(const Lines* r, double* freq, double* intensity, int32_t* pair, int32_t* lower,
                int32_t* upper) {
    for (int64_t k = 0; k < r->pairs; k++) {
        const PairLines& p = r->of[k];
        const size_t n = (size_t)p.count;
        if (!n) continue;
        memcpy(freq, p.freq, n * 8);
        memcpy(intensity, p.intensity, n * 8);
        memcpy(lower, p.lower, n * 4);
        memcpy(upper, p.upper, n * 4);
        for (size_t i = 0; i < n; i++) pair[i] = (int32_t)k;
        freq += n; intensity += n; pair += n; lower += n; upper += n;
    }
}

void lines_free(Lines* r) {
    if (!r) return;
    for (int64_t k = 0; r->of && k < r->pairs; k++) free(r->of[k].freq);
    free(r->of);
    free(r);
}
