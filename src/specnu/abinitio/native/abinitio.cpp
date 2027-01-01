// Tables, Boys function, Hermite Coulomb integrals and the expansions of the shell pairs.
#include "abinitio.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

constexpr int ABI = 2;

// ------------------------------------------------------------------ Boys function
// Below T_MAX the function of the highest order comes from a Taylor series about the nearest point
// of a table, sum_k F_{m+k}(T0) (T0 - T)^k / k!, whose error is below 1e-19, and the others by
// downward recursion. Above, erf(sqrt(T)) is 1, exp(-T) < 1e-24 is left out, and the upward recursion is stable.

constexpr int PER_UNIT = 16, TERMS = 8;
constexpr double T_MAX = 56.0;
constexpr int POINTS = (int)T_MAX * PER_UNIT + 1;
constexpr int WIDTH = LMAX + TERMS + 2;   // exp(-T0), then F_0 ...

struct BoysTable {
    Doubles v;
    BoysTable() : v((size_t)POINTS * WIDTH) {
        for (int i = 0; i < POINTS; i++) {
            const double t = double(i) / PER_UNIT, e = std::exp(-t);
            double* f = v.data() + (size_t)i * WIDTH;
            f[0] = e;
            constexpr int top = WIDTH - 2;
            double term = 1.0 / (2 * top + 1), total = term;
            for (int k = 1; term > 1e-18 * total; k++) {
                term *= 2.0 * t / (2 * top + 2 * k + 1);
                total += term;
            }
            double x = total * e;
            f[1 + top] = x;
            for (int n = top; n > 0; n--) f[n] = x = (2.0 * t * x + e) / (2 * n - 1);
        }
    }
};

// made at the first use, not when the DLL is loaded: this file is compiled for AVX2
const double* boys_table() {
    static const BoysTable table;
    return table.v.data();
}

void transpose(__m256d& a, __m256d& b, __m256d& c, __m256d& d) {
    const __m256d p = _mm256_unpacklo_pd(a, b), q = _mm256_unpackhi_pd(a, b);
    const __m256d r = _mm256_unpacklo_pd(c, d), s = _mm256_unpackhi_pd(c, d);
    a = _mm256_permute2f128_pd(p, r, 0x20), b = _mm256_permute2f128_pd(q, s, 0x20);
    c = _mm256_permute2f128_pd(p, r, 0x31), d = _mm256_permute2f128_pd(q, s, 0x31);
}

}  // namespace

void boys4(int nmax, __m256d t, double* f) {
    static const double inverse_odd[LMAX + 2] = {
        1. / 1, 1. / 3, 1. / 5, 1. / 7, 1. / 9, 1. / 11, 1. / 13, 1. / 15, 1. / 17, 1. / 19, 1. / 21, 1. / 23,
        1. / 25, 1. / 27, 1. / 29, 1. / 31, 1. / 33, 1. / 35, 1. / 37, 1. / 39, 1. / 41, 1. / 43, 1. / 45,
        1. / 47, 1. / 49, 1. / 51};
    const __m256d large = _mm256_cmp_pd(t, _mm256_set1_pd(T_MAX), _CMP_NLT_UQ);      // or NaN
    const int which = _mm256_movemask_pd(large);
    if (which != 15) {
        const __m256d inside = _mm256_andnot_pd(large, t);           // 0 in the other lanes
        const __m128i at = _mm256_cvtpd_epi32(_mm256_mul_pd(inside, _mm256_set1_pd(PER_UNIT)));
        const __m256d d = _mm256_fnmadd_pd(_mm256_set1_pd(-1.0 / PER_UNIT), _mm256_cvtepi32_pd(at),
                                           _mm256_sub_pd(_mm256_setzero_pd(), inside));      // T0 - T
        alignas(16) int i[4];
        _mm_store_si128((__m128i*)i, at);
        const double *row[4], *table = boys_table();
        for (int k = 0; k < 4; k++) row[k] = table + (size_t)i[k] * WIDTH;
        __m256d c[8];
        for (int k = 0; k < 4; k++) {
            c[k] = _mm256_loadu_pd(row[k] + 1 + nmax);
            c[4 + k] = _mm256_loadu_pd(row[k] + 5 + nmax);
        }
        transpose(c[0], c[1], c[2], c[3]);
        transpose(c[4], c[5], c[6], c[7]);
        __m256d s = c[7], x = _mm256_set1_pd(1.0);
        for (int k = 7; k > 0; k--) {
            const __m256d q = _mm256_mul_pd(d, _mm256_set1_pd(1.0 / k));
            s = _mm256_fmadd_pd(s, q, c[k - 1]);
            x = _mm256_fmadd_pd(x, q, _mm256_set1_pd(1.0));
        }
        _mm256_store_pd(f + 4 * nmax, s);
        if (nmax) {
            const __m256d e = _mm256_mul_pd(x, _mm256_setr_pd(row[0][0], row[1][0], row[2][0], row[3][0]));
            const __m256d t2 = _mm256_add_pd(inside, inside);
            for (int n = nmax; n > 0; n--) {
                s = _mm256_mul_pd(_mm256_fmadd_pd(t2, s, e), _mm256_set1_pd(inverse_odd[n - 1]));
                _mm256_store_pd(f + 4 * (n - 1), s);
            }
        }
    }
    if (which) {
        const __m256d half = _mm256_div_pd(_mm256_set1_pd(0.5), _mm256_blendv_pd(_mm256_set1_pd(1.0), t, large));
        __m256d s = _mm256_sqrt_pd(_mm256_mul_pd(_mm256_set1_pd(0.5 * PI), half));
        for (int n = 0;; n++) {
            _mm256_store_pd(f + 4 * n, which == 15 ? s : _mm256_blendv_pd(_mm256_load_pd(f + 4 * n), s, large));
            if (n == nmax) break;
            s = _mm256_mul_pd(s, _mm256_mul_pd(_mm256_set1_pd(2 * n + 1), half));
        }
    }
}

// ------------------------------------------------------------------ Hermite Coulomb integrals

Tables::Tables() {
    for (int n = 0; n <= LMAX; n++)
        for (int t = n; t >= 0; t--)
            for (int u = n - t; u >= 0; u--) {
                const int v = n - t - u;
                pos[t][u][v] = (int)tuv.size();
                tuv.push_back({t, u, v});
            }
    step.resize(tuv.size());
    for (size_t i = 1; i < tuv.size(); i++) {
        const Tuv x = tuv[i];
        Step& s = step[i];
        if (x.v > 0) s = {pos[x.t][x.u][x.v - 1], x.v > 1 ? pos[x.t][x.u][x.v - 2] : 0, 2, x.v - 1.0};
        else if (x.u > 0) s = {pos[x.t][x.u - 1][0], x.u > 1 ? pos[x.t][x.u - 2][0] : 0, 1, x.u - 1.0};
        else s = {pos[x.t - 1][0][0], x.t > 1 ? pos[x.t - 2][0][0] : 0, 0, x.t - 1.0};
    }
    for (int l = 0; l <= LMAX / 2 + 1; l++)
        for (int x = l; x >= 0; x--)
            for (int z = 0; z <= l - x; z++) comps[l].insert(comps[l].end(), {x, l - x - z, z});
}

const Tables& tables() {
    static const Tables t;
    return t;
}

void hermite_r4(int L, __m256d alpha, __m256d x, __m256d y, __m256d z, __m256d pref, double* r, double* work) {
    alignas(32) double f[4 * (LMAX + 1)];
    const __m256d t = _mm256_mul_pd(alpha, _mm256_fmadd_pd(x, x, _mm256_fmadd_pd(y, y, _mm256_mul_pd(z, z))));
    boys4(L, t, f);
    if (L == 0) {
        _mm256_store_pd(r, _mm256_mul_pd(pref, _mm256_load_pd(f)));
        return;
    }
    const __m256d minus2a = _mm256_mul_pd(_mm256_set1_pd(-2.0), alpha);
    __m256d power = pref;
    for (int n = 0; n <= L; n++) {
        _mm256_store_pd(f + 4 * n, _mm256_mul_pd(power, _mm256_load_pd(f + 4 * n)));
        power = _mm256_mul_pd(power, minus2a);
    }
    const __m256d axis[3] = {x, y, z};
    const Tables::Step* step = tables().step.data();
    // the buffers take turns, so that the last one is r
    double *cur = L & 1 ? work : r, *next = L & 1 ? r : work;
    _mm256_store_pd(cur, _mm256_load_pd(f + 4 * L));
    for (int m = 1; m <= L; m++) {
        _mm256_store_pd(next, _mm256_load_pd(f + 4 * (L - m)));
        const int count = nherm(m);
        for (int i = 1; i < 4; i++)                        // order 1 has no second term
            _mm256_store_pd(next + 4 * i, _mm256_mul_pd(axis[i - 1], _mm256_load_pd(cur)));
        for (int i = 4; i < count; i++) {
            const Tables::Step& s = step[i];
            const __m256d a = _mm256_mul_pd(axis[s.axis], _mm256_load_pd(cur + 4 * s.a));
            _mm256_store_pd(next + 4 * i, _mm256_fmadd_pd(_mm256_broadcast_sd(&s.coef), _mm256_load_pd(cur + 4 * s.b), a));
        }
        std::swap(cur, next);
    }
}

// ------------------------------------------------------------------ shells and pairs

bool unpack(Input& in, int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
            const double* exps, const double* coefs, const double* centers, const double* scales,
            const int64_t* cart_off, const int32_t* nf, const double* trans) {
    size_t size = 0;
    for (int i = 0; i < nshell; i++) {
        if (l[i] < 0 || 4 * l[i] > LMAX) return false;
        in.lmax = std::max(in.lmax, l[i]);
        size += (size_t)ncart(l[i]) * ncart(l[i]);
    }
    if (!trans) in.store.assign(size, 0.0);
    const double* at = trans ? trans : in.store.data();
    for (int i = 0; i < nshell; i++) {
        const int nc = ncart(l[i]), rows = trans ? nf[i] : nc;
        if (!trans)
            for (int c = 0; c < nc; c++) in.store[(at - in.store.data()) + (size_t)c * nc + c] = scales[cart_off[i] + c];
        in.shells.push_back({l[i], nprim[i], rows, exps + prim_off[i], coefs + prim_off[i], centers + 3 * i, at, in.n});
        in.n += rows;
        at += (size_t)rows * nc;
    }
    return true;
}

void hermite_e1(int la, int lb, double p, double xpa, double xpb, double* e) {
    const int W = la + lb + 2;
    auto at = [&](int i, int j, int t) -> double& { return e[(i * (lb + 1) + j) * W + t]; };
    std::fill(e, e + (la + 1) * (lb + 1) * W, 0.0);
    at(0, 0, 0) = 1.0;
    const double h = 0.5 / p;
    for (int i = 0; i < la; i++)
        for (int t = 0; t <= i + 1; t++) {
            double v = xpa * at(i, 0, t) + (t + 1) * at(i, 0, t + 1);
            if (t) v += h * at(i, 0, t - 1);
            at(i + 1, 0, t) = v;
        }
    for (int j = 0; j < lb; j++)
        for (int i = 0; i <= la; i++)
            for (int t = 0; t <= i + j + 1; t++) {
                double v = xpb * at(i, j, t) + (t + 1) * at(i, j, t + 1);
                if (t) v += h * at(i, j, t - 1);
                at(i, j + 1, t) = v;
            }
}

namespace {

// Dense expansion coefficients e[row][nh] of one primitive pair, without the exponential factor.
// With `pattern`, 1 is put wherever a coefficient can differ from 0 for some pair of the class.
void expand(const Shell& a, const Shell& b, double ea, double eb, bool deriv, bool pattern, double* e) {
    const Tables& T = tables();
    const int la = a.l, lb = b.l, d = deriv, L = la + lb + d, nh = nherm(L), W = la + lb + 2 * d + 2;
    const double p = ea + eb;
    double one[3][(LMAX / 2 + 2) * (LMAX / 2 + 2) * (LMAX + 4)];
    for (int k = 0; k < 3; k++) {
        const double P = (ea * a.center[k] + eb * b.center[k]) / p;
        if (!pattern) hermite_e1(la + d, lb + d, p, P - a.center[k], P - b.center[k], one[k]);
    }
    // kind 0: the function, 1: its derivative by the centre of a, 2: by the centre of b
    auto factor = [&](int kind, int k, int i, int j, int t) {
        if (pattern) return t <= i + j + (kind ? 1 : 0) ? 1.0 : 0.0;
        auto at = [&](int i, int j) { return one[k][(i * (lb + d + 1) + j) * W + t]; };
        if (kind == 0) return at(i, j);
        if (kind == 1) return 2 * ea * at(i + 1, j) - (i ? i * at(i - 1, j) : 0.0);
        return 2 * eb * at(i, j + 1) - (j ? j * at(i, j - 1) : 0.0);
    };
    const int parts = deriv ? 6 : 1;
    std::fill(e, e + (size_t)a.nf * b.nf * parts * nh, 0.0);
    const int nca = ncart(la), ncb = ncart(lb);
    for (int ca = 0; ca < nca; ca++)
        for (int cb = 0; cb < ncb; cb++) {
            const int *u = &T.comps[la][3 * ca], *v = &T.comps[lb][3 * cb];
            for (int part = 0; part < parts; part++) {
                const int kind = deriv ? part / 3 + 1 : 0, moved = part % 3;
                double f[3][LMAX / 2 + 3];
                int top[3];
                for (int k = 0; k < 3; k++) {
                    const int here = k == moved ? kind : 0;
                    top[k] = u[k] + v[k] + (here ? 1 : 0);
                    for (int t = 0; t <= top[k]; t++) f[k][t] = factor(here, k, u[k], v[k], t);
                }
                for (int x = 0; x < a.nf; x++)
                    for (int y = 0; y < b.nf; y++) {
                        double s = a.trans[x * nca + ca] * b.trans[y * ncb + cb];
                        if (s == 0) continue;
                        if (pattern) s = 1;
                        double* row = e + (((size_t)x * b.nf + y) * parts + part) * nh;
                        for (int t = 0; t <= top[0]; t++)
                            for (int q = 0; q <= top[1]; q++)
                                for (int w = 0; w <= top[2]; w++)
                                    row[T.pos[t][q][w]] += s * f[0][t] * f[1][q] * f[2][w];
                    }
            }
        }
}

}  // namespace

std::vector<PairClass> make_classes(const Input& in, bool deriv, int threads) {
    std::vector<PairClass> out;
    const int ns = (int)in.shells.size();
    for (int i = 0; i < ns; i++)
        for (int j = 0; j <= i; j++) {
            const Shell &a = in.shells[i], &b = in.shells[j];
            PairClass* c = nullptr;
            for (auto& x : out) {
                const PairClass::Pair& q = x.pairs[0];
                // the same transformation as well: Cartesian and pure shells do not mix
                if (x.la == a.l && x.lb == b.l && in.shells[q.i].nf == a.nf && in.shells[q.j].nf == b.nf) c = &x;
            }
            if (!c) {
                out.emplace_back();
                c = &out.back();
                c->la = a.l, c->lb = b.l, c->L = a.l + b.l + (deriv ? 1 : 0), c->nh = nherm(c->L);
                c->nf = a.nf * b.nf, c->rows = c->nf * (deriv ? 6 : 1);
                std::vector<double> e((size_t)c->rows * c->nh);
                expand(a, b, 1, 1, deriv, true, e.data());
                for (int r = 0; r < c->rows; r++) {
                    c->start.push_back((int)c->h.size());
                    for (int h = 0; h < c->nh; h++)
                        if (e[(size_t)r * c->nh + h] != 0) c->h.push_back(h);
                }
                c->start.push_back((int)c->h.size());
            }
            c->pairs.push_back({i, j, 0, 0, 0.0});
        }
    for (PairClass& c : out) {
        const int nnz = c.nnz();
        struct Part { std::vector<double> p, P, coef; };
        std::vector<Part> part(c.pairs.size());
        parallel((int64_t)c.pairs.size(), threads, [&](int64_t k) {
            const Shell &a = in.shells[c.pairs[k].i], &b = in.shells[c.pairs[k].j];
            std::vector<double> e((size_t)c.rows * c.nh);
            double ab2 = 0;
            for (int x = 0; x < 3; x++) ab2 += (a.center[x] - b.center[x]) * (a.center[x] - b.center[x]);
            for (int i = 0; i < a.n; i++)
                for (int j = 0; j < b.n; j++) {
                    const double ea = a.exps[i], eb = b.exps[j], p = ea + eb;
                    const double K = std::exp(-ea * eb / p * ab2) * a.coefs[i] * b.coefs[j];
                    // primitive pairs that cannot contribute 1e-18 to any integral are left out
                    if (std::fabs(K) * std::pow(PI / p, 1.25) < 1e-22 && i + j + 2 < a.n + b.n) continue;
                    expand(a, b, ea, eb, deriv, false, e.data());
                    Part& q = part[k];
                    q.p.push_back(p);
                    for (int x = 0; x < 3; x++) q.P.push_back((ea * a.center[x] + eb * b.center[x]) / p);
                    for (int r = 0; r < c.rows; r++)
                        for (int n = c.start[r]; n < c.start[r + 1]; n++)
                            q.coef.push_back(K * e[(size_t)r * c.nh + c.h[n]]);
                }
        });
        for (size_t k = 0; k < part.size(); k++) {
            c.pairs[k].first = (int)c.p.size(), c.pairs[k].count = (int)part[k].p.size();
            c.owner.insert(c.owner.end(), part[k].p.size(), (int)k);
            c.p.insert(c.p.end(), part[k].p.begin(), part[k].p.end());
            c.P.insert(c.P.end(), part[k].P.begin(), part[k].P.end());
            c.coef.insert(c.coef.end(), part[k].coef.begin(), part[k].coef.end());
        }
        const int groups = (int)(c.p.size() + 3) / 4;
        c.p4.resize((size_t)groups * 4), c.P4.resize((size_t)groups * 12), c.coef4.assign((size_t)groups * nnz * 4, 0.0);
        for (int k = 0; k < groups * 4; k++) {
            const bool real = k < (int)c.p.size();
            const int from = real ? k : (int)c.p.size() - 1, g = k / 4, lane = k % 4;
            c.p4[k] = c.p[from];
            for (int x = 0; x < 3; x++) c.P4[(size_t)g * 12 + x * 4 + lane] = c.P[(size_t)from * 3 + x];
            if (real)
                for (int n = 0; n < nnz; n++) c.coef4[((size_t)g * nnz + n) * 4 + lane] = c.coef[(size_t)k * nnz + n];
        }
    }
    return out;
}

EXPORT int ab_abi() { return ABI; }

EXPORT void ab_shutdown() { stop_pool(); }

// F_n(t) for m arguments: f[n][m], for tests.
EXPORT int ab_boys(int nmax, int64_t m, const double* t, double* f) {
    if (!cpu_ok()) return NO_AVX2;
    if (nmax < 0 || nmax > LMAX) return UNSUPPORTED;
    alignas(32) double x[4], y[4 * (LMAX + 1)];
    for (int64_t i = 0; i < m; i += 4) {
        for (int k = 0; k < 4; k++) x[k] = t[std::min(i + k, m - 1)];
        boys4(nmax, _mm256_load_pd(x), y);
        for (int k = 0; k < 4 && i + k < m; k++)
            for (int n = 0; n <= nmax; n++) f[n * m + i + k] = y[4 * n + k];
    }
    return OK;
}

// The inner loops of leaf.h by themselves, for tests. which: 0 combine1, 1 combine4, 2 dot3 (count = n,
// base = m, v = the three vectors).
EXPORT int ab_leaf(int which, int64_t count, const double* base, const int64_t* off, const double* e,
                   double* out, int64_t step, int64_t cols, const double* const* v) {
    if (!cpu_ok()) return NO_AVX2;
    if (count < 0 || (which != 2 && cols < 1)) return UNSUPPORTED;
    if (which == 2) dot3(base, v, (size_t)count, out);
    else combine(which ? combine4 : combine1, (size_t)count, base, off, e, out, (size_t)step, (int)cols);
    return OK;
}
