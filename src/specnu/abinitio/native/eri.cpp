// Electron-repulsion integrals and their gradient by the McMurchie-Davidson scheme.
//
//   ab_eri_tensor, ab_eri_final    all (ab|cd) over Cartesian or final functions
//   ab_eri_gradient                sum_abcd Gamma_abcd d(ab|cd)/dR for an HF/KS two-particle density
//
// Each task takes one shell pair |cd) and all classes of pairs (ab|. Four primitive pairs of the class,
// whether of one shell pair or of several, go side by side through AVX2 registers. For each group:
//
//   W[h1][cd] = sum_q sum_h2 R[h1 + h2] (-1)^h2 E_q[cd][h2]      over the primitive pairs q of |cd)
//   (ab|cd)   = sum_h1 E_p[ab][h1] W[h1][cd]
//
// Both sums skip the coefficients that are 0 by symmetry, and both are done by the leaf kernels.
// Every task writes to its own part of the result, or to its own buffer that is added up in the order of the
// tasks, so the result does not depend on the number of threads, not even in the last bit.
#include "abinitio.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr size_t GATHER_BYTES = 24 << 10;         // half of the L1 cache

// pos(h1 + h2) for the Hermite functions of both sides, [nh2][nh1], in doubles
typedef std::vector<int32_t> SumTable;

SumTable sum_table(int L1, int L2) {
    const Tables& T = tables();
    SumTable s;
    for (int b = 0; b < nherm(L2); b++)
        for (int a = 0; a < nherm(L1); a++) {
            const Tuv x = T.tuv[a], y = T.tuv[b];
            s.push_back(4 * T.pos[x.t + y.t][x.u + y.u][x.v + y.v]);
        }
    return s;
}

struct Scratch {
    Doubles r, work, gather, W, e;
    std::vector<int64_t> off;
    std::vector<int> begin;
};

// One |cd) against the groups of primitive pairs of one class.
class Quartets {
    const PairClass &X, &Y;
    const PairClass::Pair& ket;
    const SumTable& sum;
    Scratch& s;
    int chunk;                            // primitive pairs of the ket whose integrals are gathered at once
    bool by_h;                            // W[h1][cd] if true, W[cd][h1] if not
public:
    Quartets(const PairClass& X, const PairClass& Y, const PairClass::Pair& ket, const SumTable& sum, Scratch& s, bool by_h)
        : X(X), Y(Y), ket(ket), sum(sum), s(s), by_h(by_h) {
        const int nh1 = X.nh, nh2 = Y.nh, nr = nherm(X.L + Y.L), cols = Y.rows;
        chunk = (int)std::max<size_t>(1, std::min<size_t>(ket.count, GATHER_BYTES / ((size_t)nh1 * nh2 * 32)));
        s.r.resize((size_t)nr * 4), s.work.resize((size_t)nr * 4);
        s.gather.resize((size_t)chunk * nh1 * nh2 * 4);
        s.W.resize((size_t)nh1 * cols * 4);
        // the terms of each column cd: place in `gather` and factor
        s.off.clear(), s.e.clear(), s.begin.clear();
        const Tables& T = tables();
        for (int first = 0; first < ket.count; first += chunk)
            for (int cd = 0; cd < cols; cd++) {
                s.begin.push_back((int)s.off.size());
                for (int q = first; q < std::min(first + chunk, ket.count); q++)
                    for (int n = Y.start[cd]; n < Y.start[cd + 1]; n++) {
                        const int h = Y.h[n];
                        const Tuv x = T.tuv[h];
                        s.off.push_back((int64_t)((q - first) * nh2 + h) * nh1 * 32);
                        s.e.push_back(((x.t + x.u + x.v) & 1 ? -1 : 1) * Y.coef[(size_t)(ket.first + q) * Y.nnz() + n]);
                    }
            }
        s.begin.push_back((int)s.off.size());
    }
    // W for group g of the class
    const double* contract(int g) {
        const int nh1 = X.nh, nh2 = Y.nh, cols = Y.rows, L = X.L + Y.L;
        std::memset(s.W.data(), 0, (size_t)nh1 * cols * 32);
        const __m256d p = _mm256_load_pd(&X.p4[(size_t)g * 4]);
        const double* P = &X.P4[(size_t)g * 12];
        int list = 0;
        for (int first = 0; first < ket.count; first += chunk) {
            const int count = std::min(chunk, ket.count - first);
            for (int c = 0; c < count; c++) {
                const int k = ket.first + first + c;
                const double* Q = &Y.P[(size_t)k * 3];
                const __m256d q = _mm256_set1_pd(Y.p[k]), total = _mm256_add_pd(p, q), pq = _mm256_mul_pd(p, q);
                // 2 pi^(5/2) / (pq sqrt(p + q)) and alpha = pq / (p + q) with one division
                const __m256d root = _mm256_sqrt_pd(total);
                const __m256d inv = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_mul_pd(pq, total));
                const __m256d pref = _mm256_mul_pd(_mm256_set1_pd(2 * 17.493418327624862846), _mm256_mul_pd(inv, root));
                const __m256d alpha = _mm256_mul_pd(_mm256_mul_pd(pq, pq), inv);
                hermite_r4(L, alpha, _mm256_sub_pd(_mm256_load_pd(P), _mm256_set1_pd(Q[0])),
                           _mm256_sub_pd(_mm256_load_pd(P + 4), _mm256_set1_pd(Q[1])),
                           _mm256_sub_pd(_mm256_load_pd(P + 8), _mm256_set1_pd(Q[2])), pref, s.r.data(), s.work.data());
                double* to = &s.gather[(size_t)c * nh2 * nh1 * 4];
                const int32_t* from = sum.data();
                for (int i = nh1 * nh2; i > 0; i--, to += 4, from++)
                    _mm256_store_pd(to, _mm256_load_pd(s.r.data() + *from));
            }
            for (int cd = 0; cd < cols; cd++, list++) {
                const int from = s.begin[list];
                combine(combine1, (size_t)s.begin[list + 1] - from, s.gather.data(), &s.off[from], &s.e[from],
                        s.W.data() + (by_h ? 4 * (size_t)cd : 4 * (size_t)cd * nh1), by_h ? 32 * (size_t)cols : 32, nh1);
            }
        }
        return s.W.data();
    }
};

// Schwarz bounds sqrt(max (ab|ab)) of all pairs.
void schwarz(std::vector<PairClass>& classes, int threads) {
    for (PairClass& X : classes) {
        const SumTable sum = sum_table(X.L, X.L);
        parallel((int64_t)X.pairs.size(), threads, [&](int64_t k) {
            Scratch s;
            PairClass::Pair& pair = X.pairs[k];
            Quartets quartets(X, X, pair, sum, s, true);
            std::vector<double> diagonal(X.rows);
            for (int g = pair.first / 4; g <= (pair.first + pair.count - 1) / 4; g++) {
                const double* W = quartets.contract(g);
                const double* e = &X.coef4[(size_t)g * X.nnz() * 4];
                for (int lane = 0; lane < 4; lane++) {
                    if (X.lane(g, lane) != k) continue;
                    for (int r = 0; r < X.rows; r++)
                        for (int n = X.start[r]; n < X.start[r + 1]; n++)
                            diagonal[r] += e[4 * n + lane] * W[((size_t)X.h[n] * X.rows + r) * 4 + lane];
                }
            }
            double top = 0;
            for (double d : diagonal) top = std::max(top, std::fabs(d));
            pair.q = std::sqrt(top);
        });
    }
}

struct Ket { int cls, pair; };

std::vector<Ket> all_kets(const std::vector<PairClass>& classes) {
    std::vector<Ket> out;
    for (int c = 0; c < (int)classes.size(); c++)
        for (int k = 0; k < (int)classes[c].pairs.size(); k++) out.push_back({c, k});
    return out;
}

// All (ab|cd) with out zeroed. The shell pairs have an order; (ab|cd) is calculated for ab >= cd and
// written to the rows [c][d] of the tensor. Then each row takes the rest from the other rows.
int tensor(const Input& in, double* out, double screen, int threads) {
    std::vector<PairClass> classes = make_classes(in, false, threads);
    schwarz(classes, threads);
    const std::vector<Ket> kets = all_kets(classes);
    const int nc = (int)classes.size();
    const int64_t n = in.n, n2 = n * n;
    std::vector<SumTable> sums;
    for (const auto& X : classes)
        for (const auto& Y : classes) sums.push_back(sum_table(X.L, Y.L));
    parallel((int64_t)kets.size(), threads, [&](int64_t t) {
        thread_local Scratch s;
        thread_local Doubles block, lanes;
        const PairClass& Y = classes[kets[t].cls];
        const PairClass::Pair& ket = Y.pairs[kets[t].pair];
        const Shell &c = in.shells[ket.i], &d = in.shells[ket.j];
        const int ncd = Y.nf;
        for (int x = kets[t].cls; x < nc; x++) {
            const PairClass& X = classes[x];
            const int from = x == kets[t].cls ? kets[t].pair : 0, count = (int)X.pairs.size(), nab = X.nf;
            Quartets quartets(X, Y, ket, sums[(size_t)x * nc + kets[t].cls], s, true);
            block.assign((size_t)(count - from) * nab * ncd, 0.0);
            lanes.resize((size_t)nab * ncd * 4);
            for (int g = X.pairs[from].first / 4; g < X.groups(); g++) {
                double top = 0;
                for (int k = 0; k < 4; k++)
                    if (X.lane(g, k) >= from) top = std::max(top, X.pairs[X.lane(g, k)].q);
                if (top * ket.q < screen) continue;
                const double* W = quartets.contract(g);
                const double* e = &X.coef4[(size_t)g * X.nnz() * 4];
                std::memset(lanes.data(), 0, (size_t)nab * ncd * 32);
                int64_t off[nherm(LMAX / 2)];
                for (int ab = 0; ab < nab; ab++) {
                    const int a0 = X.start[ab], terms = X.start[ab + 1] - a0;
                    for (int i = 0; i < terms; i++) off[i] = (int64_t)X.h[a0 + i] * ncd * 32;
                    combine(combine4, terms, W, off, e + 4 * a0, &lanes[(size_t)ab * ncd * 4], 32, ncd);
                }
                for (int k = 0; k < 4; k++) {
                    const int pair = X.lane(g, k);
                    if (pair < from) continue;
                    double* to = &block[(size_t)(pair - from) * nab * ncd];
                    for (int i = 0; i < nab * ncd; i++) to[i] += lanes[4 * (size_t)i + k];
                }
            }
            for (int k = from; k < count; k++) {
                const Shell &a = in.shells[X.pairs[k].i], &b = in.shells[X.pairs[k].j];
                const double* v = &block[(size_t)(k - from) * nab * ncd];
                for (int p = 0; p < a.nf; p++)
                    for (int q = 0; q < b.nf; q++)
                        for (int r = 0; r < c.nf; r++)
                            for (int w = 0; w < d.nf; w++)
                                out[((c.off + r) * n + d.off + w) * n2 + (a.off + p) * n + b.off + q] = *v++;
            }
        }
    });
    parallel((int64_t)kets.size(), threads, [&](int64_t t) {
        const PairClass::Pair& ket = classes[kets[t].cls].pairs[kets[t].pair];
        const Shell &c = in.shells[ket.i], &d = in.shells[ket.j];
        for (int64_t C = c.off; C < c.off + c.nf; C++)
            for (int64_t D = d.off; D < d.off + d.nf; D++) {
                double* row = out + (C * n + D) * n2;
                for (int64_t u = 0; u < t; u++) {                 // (ab|cd) = (cd|ab)
                    const PairClass::Pair& bra = classes[kets[u].cls].pairs[kets[u].pair];
                    const Shell &a = in.shells[bra.i], &b = in.shells[bra.j];
                    for (int64_t A = a.off; A < a.off + a.nf; A++)
                        for (int64_t B = b.off; B < b.off + b.nf; B++) row[A * n + B] = out[((A * n + B) * n + C) * n + D];
                }
                for (const Shell& a : in.shells)                      // (ba|cd) = (ab|cd)
                    for (int64_t A = a.off; A < a.off + a.nf; A++)
                        for (int64_t B = 0; B < a.off; B++) row[B * n + A] = row[A * n + B];
                if (ket.i != ket.j) std::memcpy(out + (D * n + C) * n2, row, n2 * sizeof(double));
            }
    });
    return OK;
}

// ---------------------------------------------------------------- gradient

// Gradient of E2 = 1/2 sum P_ab P_cd (ab|cd) - kx/2 sum_s P^s_ac P^s_bd (ab|cd). The pairs (ab| carry the
// derivatives by both of their centres; by symmetry the sum over them and all |cd) is half of the total.
int gradient(const Input& in, const int32_t* atom, int natom, const double* P, const double* Pa,
             const double* Pb, double kx, double screen, double* grad, int threads) {
    std::vector<PairClass> bras = make_classes(in, true, threads), classes = make_classes(in, false, threads);
    schwarz(bras, threads);
    schwarz(classes, threads);
    const int nc = (int)classes.size(), ns = (int)in.shells.size();
    const int64_t n = in.n;
    std::vector<SumTable> sums;
    for (const auto& X : bras)
        for (const auto& Y : classes) sums.push_back(sum_table(X.L, Y.L));
    const bool closed = std::memcmp(Pa, Pb, n * n * sizeof(double)) == 0;
    std::vector<double> top((size_t)ns * ns * 3);        // largest elements of the shell blocks of P, Pa, Pb
    for (int i = 0; i < ns; i++)
        for (int j = 0; j < ns; j++)
            for (int m = 0; m < 3; m++) {
                const double* D = m == 0 ? P : m == 1 ? Pa : Pb;
                double x = 0;
                for (int64_t a = in.shells[i].off; a < in.shells[i].off + in.shells[i].nf; a++)
                    for (int64_t b = in.shells[j].off; b < in.shells[j].off + in.shells[j].nf; b++)
                        x = std::max(x, std::fabs(D[a * n + b]));
                top[((size_t)i * ns + j) * 3 + m] = x;
            }
    const std::vector<Ket> kets = all_kets(classes);
    Doubles part(kets.size() * natom * 3, 0.0);
    parallel((int64_t)kets.size(), threads, [&](int64_t t) {
        thread_local Scratch s;
        thread_local Doubles gamma, v;
        const PairClass& Y = classes[kets[t].cls];
        const PairClass::Pair& ket = Y.pairs[kets[t].pair];
        const Shell &c = in.shells[ket.i], &d = in.shells[ket.j];
        const int ncd = Y.nf;
        const bool twice = ket.i != ket.j;
        double* g = &part[(size_t)t * natom * 3];
        for (int x = 0; x < nc; x++) {
            const PairClass& X = bras[x];
            const int nab = X.nf, nh = X.nh;
            Quartets quartets(X, Y, ket, sums[(size_t)x * nc + kets[t].cls], s, false);
            gamma.resize((size_t)nab * ncd * 4), v.resize((size_t)nh * 4);
            int64_t off[ncart(LMAX / 4) * ncart(LMAX / 4)];
            for (int i = 0; i < ncd; i++) off[i] = (int64_t)i * nh * 32;
            int filled[4] = {-2, -2, -2, -2};                   // pairs whose density is in gamma
            for (int group = 0; group < X.groups(); group++) {
                double bound = 0;
                for (int k = 0; k < 4; k++) {
                    if (X.lane(group, k) < 0) continue;
                    const PairClass::Pair& bra = X.pairs[X.lane(group, k)];
                    auto at = [&](int i, int j, int m) { return top[((size_t)i * ns + j) * 3 + m]; };
                    double y = 2 * at(bra.i, bra.j, 0) * at(ket.i, ket.j, 0);
                    for (int m = 1; m < 3; m++)
                        y += kx * (at(bra.i, ket.i, m) * at(bra.j, ket.j, m) + at(bra.i, ket.j, m) * at(bra.j, ket.i, m));
                    bound = std::max(bound, 2 * y * bra.q * ket.q);
                }
                if (bound < screen) continue;
                for (int k = 0; k < 4; k++) {
                    const int pair = X.lane(group, k);
                    if (pair == filled[k]) continue;
                    filled[k] = pair;
                    double* to = gamma.data() + k;
                    if (pair < 0) {
                        for (int i = 0; i < nab * ncd; i++) to[4 * (size_t)i] = 0;
                        continue;
                    }
                    const Shell &a = in.shells[X.pairs[pair].i], &b = in.shells[X.pairs[pair].j];
                    const double half = X.pairs[pair].i == X.pairs[pair].j ? 0.5 : 1.0;
                    for (int64_t A = a.off; A < a.off + a.nf; A++)
                        for (int64_t B = b.off; B < b.off + b.nf; B++) {
                            const double pab = P[A * n + B] * (twice ? 2 : 1);
                            for (int64_t C = c.off; C < c.off + c.nf; C++)
                                for (int64_t D = d.off; D < d.off + d.nf; D++, to += 4) {
                                    double y = 0;
                                    if (kx != 0) {
                                        y = Pa[A * n + C] * Pa[B * n + D];
                                        if (twice) y += Pa[A * n + D] * Pa[B * n + C];
                                        if (closed) y *= 2;
                                        else {
                                            y += Pb[A * n + C] * Pb[B * n + D];
                                            if (twice) y += Pb[A * n + D] * Pb[B * n + C];
                                        }
                                    }
                                    *to = 2 * half * (pab * P[C * n + D] - kx * y);
                                }
                        }
                }
                const double* W = quartets.contract(group);
                const double* e = &X.coef4[(size_t)group * X.nnz() * 4];
                __m256d force[6];
                for (auto& f : force) f = _mm256_setzero_pd();
                for (int ab = 0; ab < nab; ab++) {
                    std::memset(v.data(), 0, (size_t)nh * 32);
                    combine(combine4, ncd, W, off, &gamma[(size_t)ab * ncd * 4], v.data(), 32, nh);
                    for (int k = 0; k < 6; k++) {
                        const int row = ab * 6 + k;
                        __m256d f = force[k];
                        for (int i = X.start[row]; i < X.start[row + 1]; i++)
                            f = _mm256_fmadd_pd(_mm256_load_pd(e + 4 * (size_t)i), _mm256_load_pd(&v[4 * (size_t)X.h[i]]), f);
                        force[k] = f;
                    }
                }
                alignas(32) double f[6][4];
                for (int k = 0; k < 6; k++) _mm256_store_pd(f[k], force[k]);
                for (int k = 0; k < 4; k++) {
                    const int pair = X.lane(group, k);
                    if (pair < 0) continue;
                    double *ga = g + 3 * atom[X.pairs[pair].i], *gb = g + 3 * atom[X.pairs[pair].j];
                    for (int i = 0; i < 3; i++) ga[i] += f[i][k], gb[i] += f[3 + i][k];
                }
            }
        }
    });
    std::fill(grad, grad + natom * 3, 0.0);
    for (size_t t = 0; t < kets.size(); t++)
        for (int k = 0; k < natom * 3; k++) grad[k] += part[t * natom * 3 + k];
    return OK;
}

}  // namespace

// Over normalised Cartesian functions.
EXPORT int ab_eri_tensor(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                         const double* exps, const double* coefs, const double* centers,
                         const double* scales, const int64_t* cart_off, double* out,
                         double screen, int threads) {
    return guarded([&] {
        Input in;
        if (!unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, scales, cart_off, nullptr, nullptr))
            return (int)UNSUPPORTED;
        return tensor(in, out, screen, threads);
    });
}

// Over nf[i] functions of each shell, which trans[nf][ncart] makes from the monomials.
EXPORT int ab_eri_final(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                        const double* exps, const double* coefs, const double* centers, const int32_t* nf,
                        const double* trans, double* out, double screen, int threads) {
    return guarded([&] {
        Input in;
        if (!unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, nullptr, nullptr, nf, trans))
            return (int)UNSUPPORTED;
        return tensor(in, out, screen, threads);
    });
}

// Over normalised Cartesian functions; P, Pa and Pb are symmetric. grad has natom*3 entries and is overwritten.
EXPORT int ab_eri_gradient(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                           const double* exps, const double* coefs, const double* centers,
                           const double* scales, const int64_t* cart_off, const int32_t* atom,
                           int natom, const double* P, const double* Pa, const double* Pb,
                           double kx, double* grad, int threads) {
    return guarded([&] {
        Input in;
        if (!unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, scales, cart_off, nullptr, nullptr) ||
            4 * in.lmax + 2 > LMAX) return (int)UNSUPPORTED;
        return gradient(in, atom, natom, P, Pa, Pb, kx, 1e-14, grad, threads);
    });
}
