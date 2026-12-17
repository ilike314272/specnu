// Whole spectra for many sets of constants at once, for the search and the sampling of a profile fit.
//
// Every Hamiltonian here is linear in its constants, so a block is a list of elements with one
// coefficient per constant. A trial multiplies these by its constants, diagonalises the blocks, forms
// all lines and adds up their profiles, with the same code as a single spectrum (blocks.cpp, lines.cpp,
// kernels.cpp) but on one thread. The trials are what runs in parallel: each P-core works on its own
// spectrum in its own L2 cache, and nobody waits for anybody. A state whose constants did not change
// since the previous trial of the same task is not diagonalised again.
#include "kernels.h"
#include <algorithm>
#include <atomic>
#include <math.h>
#include <new>
#include <stdlib.h>
#include <string.h>

namespace {

struct Line {
    double f, s, width;
    bool operator<(const Line& o) const { return f < o.f; }
};

struct Job {
    const BatchState *lower, *upper;        // the same pointer: one state, rotational lines
    const Pair* pairs;
    int64_t n_pairs;
    const Term* terms;
    const double* term_weight;              // [n_terms][7]: constant part, then per dipole component
    int64_t n_terms;
    const double* trials;
    int64_t m, stride, chunk;
    double strength, cutoff, noise, x0, dx;
    int64_t max_lines, n;
    const int64_t* second;                  // columns of three more dipole components, or < 0
    void *dsyevd, *zheevd;
    double* out;
    int32_t* status;
    double* log_q;
};

// Everything one state needs during a trial.
struct State {
    const BatchState* of = nullptr;
    double* memory = nullptr;
    Block* block = nullptr;
    Vectors* vectors = nullptr;
    double *energy = nullptr, *weight = nullptr, *values = nullptr;
    int64_t levels = 0;
    const double* solved = nullptr;         // the constants that `energy` belongs to

    bool prepare(const BatchState* s) {
        of = s;
        int64_t doubles = 0, classes = 1;
        for (int64_t b = 0; b < s->blocks; b++) {
            const BatchBlock& q = s->block[b];
            const int64_t z = q.im ? 2 : 1;
            levels += q.n;
            classes = q.g_sets > classes ? q.g_sets : classes;
            doubles += z * q.count + z * q.n * q.n;
        }
        memory = (double*)malloc((size_t)(doubles + (2 + classes) * levels + 1) * 8);
        block = (Block*)calloc((size_t)s->blocks + 1, sizeof(Block));
        vectors = (Vectors*)calloc((size_t)s->blocks + 1, sizeof(Vectors));
        if (!memory || !block || !vectors) return false;
        energy = memory;
        weight = energy + levels;
        double *spin = weight + levels, *at = spin + classes * levels;
        int64_t first = 0;
        for (int64_t b = 0; b < s->blocks; b++) {
            const BatchBlock& q = s->block[b];
            const int64_t z = q.im ? 2 : 1;
            Block& k = block[b];
            k.n = q.n; k.count = q.count; k.at = q.at;
            k.re = at; at += q.count;
            if (q.im) k.im = at, at += q.count;
            k.e_sets = q.g_count ? q.g_sets : 0;
            k.e_count = q.g_count; k.e_at = q.g_at; k.e_re = q.g_re; k.e_im = q.g_im;
            k.energy = energy + first;
            k.expect = spin + classes * first;
            k.vectors = at; at += z * q.n * q.n;
            vectors[b] = Vectors{k.vectors, q.n, q.n, z * q.n, z, q.im ? 1 : 0, k.energy, weight + first};
            first += q.n;
        }
        return true;
    }

    void release() {
        free(memory); free(block); free(vectors);
    }

    int solve(const double* c, const Job& job) {
        const int64_t nc = of->constants;
        if (solved && !memcmp(solved, c, (size_t)nc * 8)) return OK;
        for (int64_t b = 0; b < of->blocks; b++) {
            const BatchBlock& q = of->block[b];
            double *re = (double*)block[b].re, *im = (double*)block[b].im;
            for (int64_t k = 0; k < q.count; k++) {
                double x = 0, y = 0;
                for (int64_t j = 0; j < nc; j++) x += q.re[k * nc + j] * c[j];
                re[k] = x;
                if (!im) continue;
                for (int64_t j = 0; j < nc; j++) y += q.im[k * nc + j] * c[j];
                im[k] = y;
            }
        }
        const int status = blocks_avx2(block, of->blocks, job.dsyevd, job.zheevd, 1);
        solved = status == OK ? c : nullptr;
        return status;
    }

    // weight[level] = strength * g * exp(-E / kt) / Q with g from the weights of the spin classes
    bool populate(double kt, double strength, const double* g, double* log_q) {
        double lowest = INFINITY, sum = 0;
        for (int64_t i = 0; i < levels; i++) lowest = energy[i] < lowest ? energy[i] : lowest;
        int64_t i = 0;
        for (int64_t b = 0; b < of->blocks; b++) {
            const BatchBlock& q = of->block[b];
            for (int64_t k = 0; k < q.n; k++, i++) {
                double w = q.g_count ? 0 : 1;
                for (int64_t c = 0; q.g_count && c < q.g_sets; c++) w += g[c] * block[b].expect[c * q.n + k];
                weight[i] = exp(-(energy[i] - lowest) / kt) * w;
                sum += q.degeneracy * weight[i];
            }
        }
        *log_q = log(sum) - lowest / kt;
        if (!(sum > 0)) return false;
        for (i = 0; i < levels; i++) weight[i] *= strength / sum;
        return true;
    }
};

int spectrum(const Job& q, const double* t, State& lo, State& up, Term* terms, double* out, double* log_q) {
    const int64_t ng = q.lower->constants, ne = q.upper == q.lower ? 0 : q.upper->constants;
    const double *e = t + ng, *p = e + ne;      // p: see enum Tail
    for (int64_t i = 0; i < ng + ne + TAIL; i++)
        if (!isfinite(t[i])) return NOT_FINITE;
    const double kt = p[KT], slope = p[LORENTZ_J], curve = p[LORENTZ_JJ], sat = p[SATURATION];
    if (!(kt > 0) || !(p[DOPPLER] >= 0) || !(p[LORENTZ] >= 0) || !(sat >= 0)) return BAD_ARGUMENT;
    int status = lo.solve(t, q);
    if (status == OK && ne) status = up.solve(e, q);
    if (status != OK) return status;
    if (!lo.populate(kt, q.strength, p + SPIN, log_q)) return OK;       // no population, no lines
    for (int64_t k = 0; k < q.n_terms; k++) {
        const double* w = q.term_weight + 7 * k;
        terms[k] = q.terms[k];
        terms[k].weight = w[0] + w[1] * p[MU] + w[2] * p[MU + 1] + w[3] * p[MU + 2];
        for (int j = 0; j < 3; j++)
            if (q.second[j] >= 0) terms[k].weight += w[4 + j] * t[q.second[j]];
    }
    Lines* lines = nullptr;
    int64_t count = 0;
    double best = 0;
    status = lines_avx2(lo.vectors, ne ? up.vectors : lo.vectors, q.pairs, q.n_pairs, terms, p[ORIGIN], kt,
                        q.cutoff, q.noise, q.max_lines, 1, 0, &lines, &count, &best);
    if (status != OK) return status;
    const size_t c = (size_t)count + 1;
    double* f = (double*)malloc(c * (24 + 12 + sizeof(Line)));
    if (!f) {
        lines_free(lines);
        return NO_MEMORY;
    }
    double *s = f + c, *width = s + c;
    Line* list = (Line*)(width + c);
    int32_t* i = (int32_t*)(list + c);
    lines_copy(lines, f, s, i, i + c, i + 2 * c);
    lines_free(lines);
    int64_t kept = 0;
    const bool plain = !slope && !curve && !sat;
    double widest = 0;
    for (int64_t k = 0; k < count; k++) {
        if (!(s[k] > q.cutoff * best)) continue;
        Line line = {f[k], s[k], p[LORENTZ]};
        if (!plain) {           // as core.simulate.line_shapes
            const Pair& pair = q.pairs[i[k]];
            const double g = q.lower->block[pair.lower].degeneracy;
            const double J = 0.5 * (q.upper->block[pair.upper].degeneracy - 1);
            const double pumped = lo.vectors[pair.lower].weight[i[c + k]] * line.f * -expm1(-line.f / kt) * g;
            const double power = sqrt(1 + sat * line.s / pumped);
            line.width += J * slope + J * (J + 1) * curve;
            line.width = (line.width > 0 ? line.width : 0) * power;
            line.s /= power;
            widest = line.width > widest ? line.width : widest;
        }
        list[kept++] = line;
    }
    std::sort(list, list + kept);
    for (int64_t k = 0; k < kept; k++) {
        f[k] = list[k].f, s[k] = list[k].s;
        width[k] = list[k].width > 1e-3 * widest ? list[k].width : 1e-3 * widest;
    }
    if (!kept) status = OK;
    else if (!(p[DOPPLER] + (plain ? p[LORENTZ] : widest) > 0)) status = BAD_ARGUMENT;
    else status = plain ? voigt_sum_avx2(q.x0, q.dx, q.n, f, s, kept, p[DOPPLER], p[LORENTZ], out, 1, 0)
                        : voigt_lines_avx2(q.x0, q.dx, q.n, f, s, width, kept, p[DOPPLER], out, 1, 0);
    free(f);
    return status;
}

void task(void* ctx, int64_t index) {
    const Job& q = *(const Job*)ctx;
    const int64_t first = index * q.chunk, last = first + q.chunk < q.m ? first + q.chunk : q.m;
    State lo, up;
    const bool two = q.upper != q.lower;
    Term* terms = (Term*)malloc((size_t)(q.n_terms + 1) * sizeof(Term));
    const bool ready = lo.prepare(q.lower) && (!two || up.prepare(q.upper)) && terms;
    for (int64_t i = first; i < last; i++) {
        double* out = q.out + i * q.n;
        memset(out, 0, (size_t)q.n * 8);
        q.log_q[i] = 0;
        q.status[i] = ready ? spectrum(q, q.trials + i * q.stride, lo, up, terms, out, q.log_q + i)
                            : NO_MEMORY;
    }
    lo.release();
    up.release();
    free(terms);
}

}  // namespace

void batch_avx2(const BatchState* lower, const BatchState* upper, const Pair* pairs, int64_t n_pairs,
                const Term* terms, const double* term_weight, int64_t n_terms, const double* trials,
                int64_t m, int64_t stride, double strength, double cutoff, double noise, int64_t max_lines,
                double x0, double dx, int64_t n, const int64_t* second, void* dsyevd, void* zheevd,
                double* out, int32_t* status, double* log_q, int threads) {
    Job q = {lower, upper, pairs, n_pairs, terms, term_weight, n_terms, trials, m, stride, 1, strength, cutoff,
             noise, x0, dx, max_lines, n, second, dsyevd, zheevd, out, status, log_q};
    // a few tasks per thread balance the load and still reuse memory and levels
    q.chunk = m / (4 * (int64_t)(threads < 1 ? 1 : threads)) + 1;
    if (threads <= 1) q.chunk = m ? m : 1;
    parallel_for(task, &q, (m + q.chunk - 1) / q.chunk, threads);
}
