// Everything on the grid of density functional theory: basis functions, partition weights, the energy and
// potential of exchange and correlation, and their gradient. The formulas are in specnu/abinitio/dft.py
// and functionals.py. The points are worked through in chunks of fixed size whose results are added in order,
// so the numbers do not depend on the number of threads.
#include "abinitio.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

// exp(x) for x <= 0 within 1 ulp or so; 0 below -708.
__m256d exp4(__m256d x) {
    const __m256d low = _mm256_cmp_pd(x, _mm256_set1_pd(-708.0), _CMP_LT_OQ);
    const __m256d k = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(k, _mm256_set1_pd(0.693147180369123816490), x);        // ln 2 in two parts
    r = _mm256_fnmadd_pd(k, _mm256_set1_pd(1.90821492927058770002e-10), r);
    __m256d s = _mm256_set1_pd(1.0 / 6227020800);                                       // Taylor series to r^13
    static const double c[] = {1.0 / 479001600, 1.0 / 39916800, 1.0 / 3628800, 1.0 / 362880, 1.0 / 40320, 1.0 / 5040,
                               1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0};
    for (double q : c) s = _mm256_fmadd_pd(s, r, _mm256_set1_pd(q));
    const __m256i e = _mm256_slli_epi64(_mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k)), _mm256_set1_epi64x(1023)), 52);
    return _mm256_andnot_pd(low, _mm256_mul_pd(s, _mm256_castsi256_pd(e)));
}

// Functions at m points: out[c * comp * step + point * step + function], c = value (deriv 0), d/dx, d/dy,
// d/dz (1), xx, xy, xz, yy, yz, zz (2).
void functions(const Input& in, int64_t m, const double* points, int deriv, double* out, int64_t comp, int64_t step) {
    const Tables& T = tables();
    const int parts = deriv == 0 ? 1 : deriv == 1 ? 4 : 10;
    // exp(-a r^2) is calculated once for the shells that share centre and exponents, as in the 6-31G sets
    std::vector<int> first(in.shells.size() + 1, 0), source(in.shells.size());
    for (size_t i = 0; i < in.shells.size(); i++) {
        const Shell& s = in.shells[i];
        first[i + 1] = first[i] + s.n, source[i] = (int)i;
        for (size_t j = 0; j < i && source[i] == (int)i; j++) {
            const Shell& t = in.shells[j];
            if (t.n == s.n && !std::memcmp(t.exps, s.exps, s.n * sizeof(double)) && !std::memcmp(t.center, s.center, 24)) source[i] = (int)j;
        }
    }
    Doubles decay((size_t)first.back() * 4);
    for (int64_t g = 0; g < m; g += 4) {
        const int lanes = (int)std::min<int64_t>(4, m - g);
        __m256d place[3];
        for (int k = 0; k < 3; k++) {
            auto q = [&](int i) { return points[3 * (g + std::min(i, lanes - 1)) + k]; };
            place[k] = _mm256_setr_pd(q(0), q(1), q(2), q(3));
        }
        auto store = [&](int64_t part, int64_t f, __m256d v) {
            double* to = out + (part * comp + g) * step + f;
            const __m128d low = _mm256_castpd256_pd128(v), high = _mm256_extractf128_pd(v, 1);
            _mm_storel_pd(to, low);
            if (lanes > 1) _mm_storeh_pd(to + step, low);
            if (lanes > 2) _mm_storel_pd(to + 2 * step, high);
            if (lanes > 3) _mm_storeh_pd(to + 3 * step, high);
        };
        for (size_t at = 0; at < in.shells.size(); at++) {
            const Shell& s = in.shells[at];
            double* stored = &decay[(size_t)first[source[at]] * 4];
            __m256d x[3], r2 = _mm256_setzero_pd();
            for (int k = 0; k < 3; k++) {
                x[k] = _mm256_sub_pd(place[k], _mm256_set1_pd(s.center[k]));
                r2 = _mm256_fmadd_pd(x[k], x[k], r2);
            }
            // R(r^2) = sum c exp(-a r^2), and R1 = 2 dR/d(r^2), R2 = 2 dR1/d(r^2)
            __m256d R = _mm256_setzero_pd(), R1 = R, R2 = R;
            for (int i = 0; i < s.n; i++) {
                // less than exp(-100) does not count
                if (_mm256_movemask_pd(_mm256_cmp_pd(r2, _mm256_set1_pd(100 / s.exps[i]), _CMP_GT_OQ)) == 15) continue;
                if (source[at] == (int)at) _mm256_store_pd(stored + 4 * i, exp4(_mm256_mul_pd(_mm256_set1_pd(-s.exps[i]), r2)));
                const __m256d e = _mm256_mul_pd(_mm256_set1_pd(s.coefs[i]), _mm256_load_pd(stored + 4 * i));
                const __m256d f = _mm256_set1_pd(-2 * s.exps[i]), e1 = _mm256_mul_pd(e, f);
                R = _mm256_add_pd(R, e), R1 = _mm256_add_pd(R1, e1), R2 = _mm256_fmadd_pd(e1, f, R2);
            }
            if (s.l == 0) {                                // the two most frequent cases, written out
                const __m256d t = _mm256_set1_pd(s.trans[0]);
                R = _mm256_mul_pd(R, t), R1 = _mm256_mul_pd(R1, t), R2 = _mm256_mul_pd(R2, t);
                store(0, s.off, R);
                if (deriv)
                    for (int k = 0; k < 3; k++) store(1 + k, s.off, _mm256_mul_pd(x[k], R1));
                if (deriv > 1)
                    for (int i = 0, slot = 4; i < 3; i++)
                        for (int j = i; j < 3; j++, slot++) {
                            const __m256d q = _mm256_mul_pd(_mm256_mul_pd(x[i], x[j]), R2);
                            store(slot, s.off, i == j ? _mm256_add_pd(q, R1) : q);
                        }
                continue;
            }
            if (s.l == 1 && deriv < 2 && s.nf == 3 && s.trans[1] == 0 && s.trans[2] == 0 && s.trans[3] == 0 &&
                s.trans[5] == 0 && s.trans[6] == 0 && s.trans[7] == 0) {
                for (int i = 0; i < 3; i++) {
                    const __m256d t = _mm256_set1_pd(s.trans[4 * i]), y = _mm256_mul_pd(t, x[i]), yR1 = _mm256_mul_pd(y, R1);
                    store(0, s.off + i, _mm256_mul_pd(y, R));
                    if (!deriv) continue;
                    for (int k = 0; k < 3; k++) {
                        const __m256d q = _mm256_mul_pd(x[k], yR1);
                        store(1 + k, s.off + i, i == k ? _mm256_fmadd_pd(t, R, q) : q);
                    }
                }
                continue;
            }
            // powers and their derivatives: w[k][order][n] for x^n, n x^(n-1), n (n-1) x^(n-2)
            __m256d w[3][3][LMAX / 4 + 1];
            for (int k = 0; k < 3; k++) {
                w[k][0][0] = _mm256_set1_pd(1.0);
                for (int i = 1; i <= s.l; i++) w[k][0][i] = _mm256_mul_pd(w[k][0][i - 1], x[k]);
                for (int i = 0; i <= s.l; i++) {
                    w[k][1][i] = i ? _mm256_mul_pd(_mm256_set1_pd(i), w[k][0][i - 1]) : _mm256_setzero_pd();
                    w[k][2][i] = i > 1 ? _mm256_mul_pd(_mm256_set1_pd(i * (i - 1)), w[k][0][i - 2]) : _mm256_setzero_pd();
                }
            }
            const int nc = ncart(s.l);
            __m256d sum[10][2 * (LMAX / 4) + 16];
            for (int c = 0; c < parts; c++)
                for (int f = 0; f < s.nf; f++) sum[c][f] = _mm256_setzero_pd();
            for (int c = 0; c < nc; c++) {
                const int* u = &T.comps[s.l][3 * c];
                auto A = [&](int i, int j, int k) {
                    return _mm256_mul_pd(_mm256_mul_pd(w[0][i][u[0]], w[1][j][u[1]]), w[2][k][u[2]]);
                };
                __m256d v[10];
                const __m256d a = A(0, 0, 0);
                v[0] = _mm256_mul_pd(a, R);
                if (deriv) {
                    const __m256d d[3] = {A(1, 0, 0), A(0, 1, 0), A(0, 0, 1)}, aR1 = _mm256_mul_pd(a, R1);
                    for (int k = 0; k < 3; k++) v[1 + k] = _mm256_fmadd_pd(d[k], R, _mm256_mul_pd(x[k], aR1));
                    if (deriv > 1) {
                        const __m256d h[6] = {A(2, 0, 0), A(1, 1, 0), A(1, 0, 1), A(0, 2, 0), A(0, 1, 1), A(0, 0, 2)};
                        const __m256d aR2 = _mm256_mul_pd(a, R2);
                        int slot = 0;
                        for (int i = 0; i < 3; i++)
                            for (int j = i; j < 3; j++, slot++) {
                                __m256d q = _mm256_fmadd_pd(x[j], d[i], _mm256_mul_pd(x[i], d[j]));
                                if (i == j) q = _mm256_add_pd(q, a);
                                v[4 + slot] = _mm256_fmadd_pd(h[slot], R, _mm256_fmadd_pd(q, R1,
                                                            _mm256_mul_pd(_mm256_mul_pd(x[i], x[j]), aR2)));
                            }
                    }
                }
                for (int f = 0; f < s.nf; f++) {
                    const double t = s.trans[f * nc + c];
                    if (t == 0) continue;
                    for (int q = 0; q < parts; q++) sum[q][f] = _mm256_fmadd_pd(_mm256_set1_pd(t), v[q], sum[q][f]);
                }
            }
            for (int q = 0; q < parts; q++)
                for (int f = 0; f < s.nf; f++) store(q, s.off + f, sum[q][f]);
        }
    }
}


// Becke partition weights: P_C = prod_D s(mu_CD), s = (1 - p(p(p(mu)))) / 2, p(x) = 1.5 x - 0.5 x^3,
// mu_CD = (|r - R_C| - |r - R_D|) / |R_C - R_D|.
class Becke {
    const int N;
    const double* R;
    std::vector<double> inverse, axis;                    // 1 / |R_C - R_D| and the direction
public:
    struct Scratch { std::vector<double> dist, unit, P, mu, s, ds, rest, own, all; };
    Becke(int natom, const double* R) : N(natom), R(R), inverse((size_t)N * N), axis((size_t)N * N * 3) {
        for (int C = 0; C < N; C++)
            for (int D = 0; D < N; D++) {
                if (C == D) continue;
                double r2 = 0;
                for (int k = 0; k < 3; k++) r2 += (R[3 * C + k] - R[3 * D + k]) * (R[3 * C + k] - R[3 * D + k]);
                const double inv = inverse[(size_t)C * N + D] = 1 / std::sqrt(r2);
                for (int k = 0; k < 3; k++) axis[((size_t)C * N + D) * 3 + k] = (R[3 * C + k] - R[3 * D + k]) * inv;
            }
    }
    // Returns W = P_owner / sum_C P_C and, if dW is not null, its derivatives dW[atom][3] by all nuclear
    // positions when the point moves with its owner.
    double weight(const double* point, int owner, double* dW, Scratch& scratch) const {
        auto& [dist, unit, P, mu, s, ds, rest, own, all] = scratch;
        dist.resize(N), unit.resize((size_t)N * 3), P.resize(N), mu.resize(N), s.resize(N), ds.resize(N), rest.resize(N + 1);
        own.resize((size_t)(N + 1) * 3), all.resize((size_t)(N + 1) * 3);              // last: the point moves
        if (N <= 1) {
            if (dW) std::fill(dW, dW + 3, 0.0);
            return 1;
        }
        for (int C = 0; C < N; C++) {
            double v[3], r2 = 0;
            for (int k = 0; k < 3; k++) v[k] = point[k] - R[3 * C + k], r2 += v[k] * v[k];
            dist[C] = std::sqrt(r2);
            const double inv = 1 / std::max(dist[C], 1e-300);
            for (int k = 0; k < 3; k++) unit[3 * (size_t)C + k] = v[k] * inv;
        }
        if (dW) std::fill(own.begin(), own.end(), 0.0), std::fill(all.begin(), all.end(), 0.0);
        double Z = 1e-300;                       // not 0, for the compiler
        for (int C = 0; C < N; C++) {
            P[C] = 1;
            for (int D = 0; D < N; D++) {
                if (D == C) {
                    s[D] = 1, ds[D] = 0;
                    continue;
                }
                const double x = mu[D] = (dist[C] - dist[D]) * inverse[(size_t)C * N + D];
                const double p1 = 1.5 * x - 0.5 * x * x * x, p2 = 1.5 * p1 - 0.5 * p1 * p1 * p1;
                const double p3 = 1.5 * p2 - 0.5 * p2 * p2 * p2;
                s[D] = 0.5 * (1 - p3);
                ds[D] = -0.5 * 3.375 * (1 - p2 * p2) * (1 - p1 * p1) * (1 - x * x);
                P[C] *= s[D];
            }
            Z += P[C];
            if (!dW) continue;
            rest[N] = 1;                                                    // products of s[D..]
            for (int D = N; D > 0; D--) rest[D - 1] = rest[D] * s[D - 1];
            double before = 1;
            for (int D = 0; D < N; before *= s[D], D++) {
                if (D == C) continue;
                const double f = before * rest[D + 1] * ds[D] * inverse[(size_t)C * N + D];
                if (f == 0) continue;
                for (int k = 0; k < 3; k++) {
                    const double e = mu[D] * axis[((size_t)C * N + D) * 3 + k];
                    const double c = -f * (unit[3 * (size_t)C + k] + e), d = f * (unit[3 * (size_t)D + k] + e);
                    const double r = f * (unit[3 * (size_t)C + k] - unit[3 * (size_t)D + k]);
                    all[3 * (size_t)C + k] += c, all[3 * (size_t)D + k] += d, all[3 * (size_t)N + k] += r;
                    if (C == owner) own[3 * (size_t)C + k] += c, own[3 * (size_t)D + k] += d, own[3 * (size_t)N + k] += r;
                }
            }
        }
        const double w = P[owner] / Z;
        if (dW) {
            for (int k = 0; k < 3 * N; k++) dW[k] = (own[k] - w * all[k]) / Z;
            for (int k = 0; k < 3; k++) dW[3 * owner + k] += (own[3 * (size_t)N + k] - w * all[3 * (size_t)N + k]) / Z;
        }
        return w;
    }
};

// ---------------------------------------------------------------- functionals

// A number with its derivatives by K variables.
template <int K>
struct Dual {
    double v, d[K];
    Dual(double x = 0) : v(x) { for (double& y : d) y = 0; }
    static Dual variable(double x, int k) { Dual r(x); r.d[k] = 1; return r; }
    Dual map(double value, double slope) const { Dual r; r.v = value; for (int k = 0; k < K; k++) r.d[k] = slope * d[k]; return r; }
    friend Dual operator+(const Dual& a, const Dual& b) { Dual r; r.v = a.v + b.v; for (int k = 0; k < K; k++) r.d[k] = a.d[k] + b.d[k]; return r; }
    friend Dual operator-(const Dual& a, const Dual& b) { Dual r; r.v = a.v - b.v; for (int k = 0; k < K; k++) r.d[k] = a.d[k] - b.d[k]; return r; }
    friend Dual operator*(const Dual& a, const Dual& b) { Dual r; r.v = a.v * b.v; for (int k = 0; k < K; k++) r.d[k] = a.d[k] * b.v + a.v * b.d[k]; return r; }
    friend Dual operator/(const Dual& a, const Dual& b) {
        Dual r;
        const double inv = 1 / b.v;
        r.v = a.v * inv;
        for (int k = 0; k < K; k++) r.d[k] = (a.d[k] - r.v * b.d[k]) * inv;
        return r;
    }
    friend Dual operator+(const Dual& a, double b) { Dual r = a; r.v += b; return r; }
    friend Dual operator+(double b, const Dual& a) { return a + b; }
    friend Dual operator-(const Dual& a, double b) { return a + -b; }
    friend Dual operator-(double b, const Dual& a) { return a.map(b - a.v, -1); }
    friend Dual operator*(const Dual& a, double b) { return a.map(a.v * b, b); }
    friend Dual operator*(double b, const Dual& a) { return a * b; }
    friend Dual operator/(double b, const Dual& a) { return a.map(b / a.v, -b / (a.v * a.v)); }
};
template <int K> Dual<K> cube_root(const Dual<K>& x) { const double r = std::cbrt(x.v); return x.map(r, r / (3 * x.v)); }
template <int K> Dual<K> power43(const Dual<K>& x) { const double r = std::cbrt(x.v); return x.map(x.v * r, 4.0 / 3.0 * r); }
template <int K> Dual<K> log(const Dual<K>& x) { return x.map(std::log(x.v), 1 / x.v); }
template <int K> Dual<K> exp(const Dual<K>& x) { const double r = std::exp(x.v); return x.map(r, r); }
template <int K> Dual<K> sqrt(const Dual<K>& x) { const double r = std::sqrt(x.v); return x.map(r, 0.5 / r); }
template <int K> Dual<K> arctan(const Dual<K>& x) { return x.map(std::atan(x.v), 1 / (1 + x.v * x.v)); }

enum Term { SLATER = 0, B88 = 1, VWN5 = 2, VWN_RPA = 3, LYP = 4, TERMS = 5 };

template <int K>
Dual<K> b88(const Dual<K>& r, const Dual<K>& s) {             // the gradient part, one spin
    constexpr double beta = 0.0042;
    const Dual<K> r43 = power43(r), q = s / (r43 * r43);        // x^2
    // h = x asinh(x) as a function of x^2, which is smooth at 0
    const double x = std::sqrt(q.v), a = std::asinh(x);
    const Dual<K> h = x < 1e-4 ? q.map(q.v * (1 - q.v / 6), 1 - q.v / 3)
                               : q.map(x * a, 0.5 * (a / x + 1 / std::sqrt(1 + q.v)));
    return (-beta) * r43 * q / (1.0 + 6 * beta * h);
}

template <int K>
Dual<K> vwn(const Dual<K>& ra, const Dual<K>& rb, bool rpa) {
    static const double set[2][3][4] = {
        {{0.0310907, -0.10498, 3.72744, 12.9352}, {0.01554535, -0.32500, 7.06042, 18.0578},
         {-1 / (6 * PI * PI), -0.0047584, 1.13107, 13.0045}},
        {{0.0310907, -0.409286, 13.0720, 42.7198}, {0.01554535, -0.743294, 20.1231, 101.578},
         {-1 / (6 * PI * PI), -0.228344, 1.06835, 11.4813}}};
    static const double two43 = 2 * std::cbrt(2.0), fz20 = 4 / (9 * (std::cbrt(2.0) - 1));
    const Dual<K> rho = ra + rb, x = sqrt(cube_root(3 / (4 * PI) / rho)), x2 = x * x, logx2 = log(x2);
    Dual<K> e[3];
    for (int i = 0; i < 3; i++) {
        const double A = set[rpa][i][0], x0 = set[rpa][i][1], b = set[rpa][i][2], c = set[rpa][i][3];
        const double X0 = x0 * x0 + b * x0 + c, Q = std::sqrt(4 * c - b * b);
        const Dual<K> logX = log(x2 + b * x + c), at = arctan(Q / (2.0 * x + b)), y = x - x0;
        e[i] = A * (logx2 - logX + 2 * b / Q * at - b * x0 / X0 * (log(y * y) - logX + 2 * (b + 2 * x0) / Q * at));
    }
    const Dual<K> zeta = (ra - rb) / rho, z2 = zeta * zeta, z4 = z2 * z2;
    const Dual<K> fz = (power43(1.0 + zeta) + power43(1.0 - zeta) - 2.0) * (1 / (two43 - 2));
    return rho * (e[0] + e[2] * fz * (1 / fz20) * (1.0 - z4) + (e[1] - e[0]) * fz * z4);
}

template <int K>
Dual<K> lyp(const Dual<K>& ra, const Dual<K>& rb, const Dual<K>& saa, const Dual<K>& sab, const Dual<K>& sbb) {
    constexpr double a = 0.04918, b = 0.132, c = 0.2533, d = 0.349;
    static const double cf = 0.3 * std::pow(3 * PI * PI, 2.0 / 3.0) * std::pow(2.0, 11.0 / 3.0);
    const Dual<K> rho = ra + rb, rm13 = 1.0 / cube_root(rho), inv = 1.0 / rho, den = 1.0 / (1.0 + d * rm13);
    const Dual<K> omega = exp((-c) * rm13) * den * (inv * inv * inv) * (rm13 * rm13);
    const Dual<K> delta = c * rm13 + d * rm13 * den, sigma = saa + 2.0 * sab + sbb, rab = ra * rb;
    auto power83 = [](const Dual<K>& x) { const Dual<K> y = power43(x); return y * y; };
    const Dual<K> inner = cf * (power83(ra) + power83(rb)) + (47.0 / 18 - 7.0 / 18 * delta) * sigma
                          - (2.5 - delta * (1.0 / 18)) * (saa + sbb)
                          - (delta - 11.0) * (1.0 / 9) * inv * (ra * saa + rb * sbb);
    const Dual<K> r2 = (2.0 / 3) * (rho * rho);
    return (-4 * a) * den * rab * inv
           - (a * b) * omega * (rab * inner - r2 * sigma + (r2 - ra * ra) * sbb + (r2 - rb * rb) * saa);
}

// Energy density and derivatives d[5] by ra, rb, saa, sab, sbb.
template <bool CLOSED>
double evaluate(const double* weight, const double* x, double* d) {
    constexpr int K = CLOSED ? 3 : 5;
    typedef Dual<K> D;
    const D ra = D::variable(x[0], 0), rb = CLOSED ? D(x[1]) : D::variable(x[1], K - 1);
    const D saa = D::variable(x[2], 1), sab = D::variable(x[3], 2), sbb = CLOSED ? D(x[4]) : D::variable(x[4], K - 2);
    D f;
    if (weight[SLATER] != 0) {
        static const double cx = 1.5 * std::cbrt(3 / (4 * PI));
        f = f + (-cx * weight[SLATER]) * (power43(ra) + power43(rb));
    }
    if (weight[B88] != 0) f = f + weight[B88] * (b88(ra, saa) + b88(rb, sbb));
    if (weight[VWN5] != 0) f = f + weight[VWN5] * vwn(ra, rb, false);
    if (weight[VWN_RPA] != 0) f = f + weight[VWN_RPA] * vwn(ra, rb, true);
    if (weight[LYP] != 0) f = f + weight[LYP] * lyp(ra, rb, saa, sab, sbb);
    d[0] = f.d[0], d[2] = f.d[1], d[3] = f.d[2];
    d[1] = CLOSED ? d[0] : f.d[K - 1], d[4] = CLOSED ? d[2] : f.d[K - 2];
    return f.v;
}

// ---------------------------------------------------------------- densities and potentials

constexpr int64_t CHUNK = 128;
constexpr double RHO_MIN = 1e-14;

// out[rows][step] = a[rows][step_a] * b[count][step]; step is a multiple of 4
void multiply(const double* a, int64_t rows, int64_t step_a, const double* b, int64_t count, int64_t step, double* out) {
    int64_t off[1024];
    std::memset(out, 0, (size_t)(rows * step) * sizeof(double));
    for (int64_t from = 0; from < count; from += 1024) {
        const int64_t c = std::min<int64_t>(1024, count - from);
        for (int64_t i = 0; i < c; i++) off[i] = (from + i) * step * 8;
        for (int64_t r = 0; r < rows; r++)
            combine(combine1, (size_t)c, b, off, a + r * step_a + from, out + r * step, 32, (int)(step / 4));
    }
}

// What one chunk of points needs. Matrices have rows of `step` doubles, n rounded up to a multiple of 4.
struct Chunk {
    Doubles ao, phiD[2], x, t, v;
    double rho[2][CHUNK], grad[2][CHUNK][3];             // alpha and beta
    double w[CHUNK], f[CHUNK], d[CHUNK][5];                // weight, energy density, derivatives
    int64_t m;
};

struct Problem {
    const Input& in;
    int64_t n, step;
    bool closed, gga;
    Doubles D[2];                                         // [n][step]
    const double* weight;                                 // of the terms
    Problem(const Input& in, const double* Da, const double* Db, bool closed, const double* weight)
        : in(in), n(in.n), step((in.n + 3) / 4 * 4), closed(closed), gga(weight[B88] != 0 || weight[LYP] != 0), weight(weight) {
        for (int s = 0; s < (closed ? 1 : 2); s++) {
            D[s].assign((size_t)(n * step), 0.0);
            for (int64_t i = 0; i < n; i++) std::memcpy(&D[s][(size_t)(i * step)], (s ? Db : Da) + i * n, n * sizeof(double));
        }
    }
    // Functions, densities and the functional at the points, of which those without density get weight 0.
    void densities(Chunk& c, int64_t m, const double* points, const double* w, int deriv) const {
        const int parts = deriv == 0 ? 1 : deriv == 1 ? 4 : 10;
        c.m = m;
        c.ao.assign((size_t)(parts * CHUNK * step), 0.0);
        functions(in, m, points, deriv, c.ao.data(), CHUNK, step);
        const double* phi = c.ao.data();
        for (int s = 0; s < (closed ? 1 : 2); s++) {
            c.phiD[s].resize((size_t)(CHUNK * step));
            multiply(phi, m, step, D[s].data(), n, step, c.phiD[s].data());
            for (int64_t g = 0; g < m; g++) {
                const double* q = &c.phiD[s][(size_t)(g * step)];
                c.rho[s][g] = sum_product(q, phi + g * step);
                for (int k = 0; k < 3; k++) c.grad[s][g][k] = gga ? 2 * sum_product(q, phi + ((k + 1) * CHUNK + g) * step) : 0.0;
            }
        }
        if (closed) std::memcpy(c.rho[1], c.rho[0], sizeof c.rho[0]), std::memcpy(c.grad[1], c.grad[0], sizeof c.grad[0]);
        for (int64_t g = 0; g < m; g++) {
            double ra = c.rho[0][g], rb = c.rho[1][g];
            c.w[g] = 0, c.f[g] = 0;
            for (double& y : c.d[g]) y = 0;
            if (!(ra + rb > RHO_MIN)) continue;
            const double *a = c.grad[0][g], *b = c.grad[1][g];
            const bool low_a = ra < RHO_MIN * 0.5, low_b = rb < RHO_MIN * 0.5;
            const double x[5] = {low_a ? 1e-20 : ra, low_b ? 1e-20 : rb, low_a ? 0 : a[0] * a[0] + a[1] * a[1] + a[2] * a[2],
                                 low_a || low_b ? 0 : a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
                                 low_b ? 0 : b[0] * b[0] + b[1] * b[1] + b[2] * b[2]};
            c.w[g] = w[g];
            c.f[g] = closed ? evaluate<true>(weight, x, c.d[g]) : evaluate<false>(weight, x, c.d[g]);
        }
    }
    // w df/d(grad rho_s) at point g
    void slope(const Chunk& c, int s, int64_t g, double* u) const {
        for (int k = 0; k < 3; k++) u[k] = c.w[g] * (2 * c.d[g][s ? 4 : 2] * c.grad[s][g][k] + c.d[g][3] * c.grad[1 - s][g][k]);
    }
    double sum_product(const double* a, const double* b) const {
        __m256d s = _mm256_setzero_pd();
        for (int64_t i = 0; i < step; i += 4) s = _mm256_fmadd_pd(_mm256_load_pd(a + i), _mm256_load_pd(b + i), s);
        alignas(32) double y[4];
        _mm256_store_pd(y, s);
        return y[0] + y[1] + y[2] + y[3];
    }
    // to += f * from, one row
    void add(double* to, double f, const double* from) const {
        const __m256d x = _mm256_set1_pd(f);
        for (int64_t i = 0; i < step; i += 4) _mm256_store_pd(to + i, _mm256_fmadd_pd(x, _mm256_load_pd(from + i), _mm256_load_pd(to + i)));
    }
};

}  // namespace

EXPORT int ab_ao_values(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                        const double* exps, const double* coefs, const double* centers, const int32_t* nf,
                        const double* trans, int64_t m, const double* points, int deriv, double* out, int threads) {
    return guarded([&] {
        Input in;
        if (deriv < 0 || deriv > 2 ||
            !unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, nullptr, nullptr, nf, trans))
            return (int)UNSUPPORTED;
        parallel((m + CHUNK - 1) / CHUNK, threads, [&](int64_t c) {
            const int64_t from = c * CHUNK;
            functions(in, std::min(CHUNK, m - from), points + 3 * from, deriv, out + from * in.n, m, in.n);
        });
        return (int)OK;
    });
}

// W = w0 times the partition weight of the owner at m points and, if dW is not null, its derivatives
// dW[point][atom][3].
EXPORT int ab_becke(int64_t m, const double* points, const int32_t* owner, const double* w0, int natom,
                    const double* R, double* W, double* dW, int threads) {
    return guarded([&] {
        for (int64_t g = 0; g < m; g++)
            if (owner[g] < 0 || owner[g] >= natom) return (int)UNSUPPORTED;
        const Becke becke(natom, R);
        parallel((m + CHUNK - 1) / CHUNK, threads, [&](int64_t c) {
            Becke::Scratch s;
            for (int64_t g = c * CHUNK; g < std::min(m, (c + 1) * CHUNK); g++) {
                double* to = dW ? dW + g * natom * 3 : nullptr;
                W[g] = w0[g] * becke.weight(points + 3 * g, owner[g], to, s);
                if (to)
                    for (int k = 0; k < 3 * natom; k++) to[k] *= w0[g];
            }
        });
        return (int)OK;
    });
}

// Energy density f[m] and derivatives d[m][5] of a functional, sum_i weight[i] * term i (enum Term), for the
// densities and squared gradients x[m][5]; for tests.
EXPORT int ab_functional(int64_t m, const double* x, const double* weight, int closed, double* f, double* d) {
    if (!cpu_ok()) return NO_AVX2;
    for (int64_t g = 0; g < m; g++)
        f[g] = closed ? evaluate<true>(weight, x + 5 * g, d + 5 * g) : evaluate<false>(weight, x + 5 * g, d + 5 * g);
    return OK;
}

// Energy and potential matrices Va, Vb [n][n] over the final functions; Db and Vb are ignored if closed.
EXPORT int ab_xc(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off, const double* exps,
                 const double* coefs, const double* centers, const int32_t* nf, const double* trans, int64_t m,
                 const double* points, const double* w, const double* weight, int closed, const double* Da,
                 const double* Db, double* energy, double* Va, double* Vb, int threads) {
    return guarded([&] {
        Input in;
        if (!unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, nullptr, nullptr, nf, trans))
            return (int)UNSUPPORTED;
        constexpr int64_t PARTS = 64;                     // each has its own matrices
        const Problem p(in, Da, Db, closed != 0, weight);
        const int spins = closed ? 1 : 2;
        const int64_t n = p.n, step = p.step, chunks = (m + CHUNK - 1) / CHUNK;
        Doubles V((size_t)(PARTS * spins * n * step), 0.0), e((size_t)PARTS, 0.0);
        parallel(PARTS, threads, [&](int64_t part) {
            Chunk c;
            Doubles turned((size_t)(n * CHUNK));
            for (int64_t at = chunks * part / PARTS; at < chunks * (part + 1) / PARTS; at++) {
                const int64_t from = at * CHUNK, count = std::min(CHUNK, m - from);
                p.densities(c, count, points + 3 * from, w + from, p.gga ? 1 : 0);
                const double* phi = c.ao.data();
                for (int64_t g = 0; g < count; g++) {
                    e[(size_t)part] += c.w[g] * c.f[g];
                    for (int64_t i = 0; i < n; i++) turned[(size_t)(i * CHUNK + g)] = phi[g * step + i];
                }
                for (int s = 0; s < spins; s++) {
                    c.x.assign((size_t)(CHUNK * step), 0.0);
                    for (int64_t g = 0; g < count; g++) {
                        double* row = &c.x[(size_t)(g * step)];
                        p.add(row, 0.5 * c.w[g] * c.d[g][s], phi + g * step);
                        if (!p.gga) continue;
                        double u[3];
                        p.slope(c, s, g, u);
                        for (int k = 0; k < 3; k++) p.add(row, u[k], phi + ((k + 1) * CHUNK + g) * step);
                    }
                    c.v.resize((size_t)(n * step));
                    multiply(turned.data(), n, CHUNK, c.x.data(), count, step, c.v.data());
                    double* to = &V[(size_t)((part * spins + s) * n * step)];
                    for (int64_t i = 0; i < n * step; i++) to[i] += c.v[(size_t)i];
                }
            }
        });
        *energy = 0;
        for (double x : e) *energy += x;
        for (int s = 0; s < spins; s++) {
            double *sum = &V[(size_t)(s * n * step)], *out = s ? Vb : Va;
            for (int64_t part = 1; part < PARTS; part++)
                for (int64_t i = 0; i < n * step; i++) sum[i] += V[(size_t)((part * spins + s) * n * step + i)];
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) out[i * n + j] = sum[i * step + j] + sum[j * step + i];
        }
        return (int)OK;
    });
}

// Derivative of the energy on the grid by the nuclear positions: the functions and the points move with their
// atoms (`atom` of each function, `owner` of each point) and the partition weights change.
EXPORT int ab_xc_gradient(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off, const double* exps,
                          const double* coefs, const double* centers, const int32_t* nf, const double* trans, int64_t m,
                          const double* points, const double* w, const double* w0, const int32_t* owner,
                          const int32_t* atom, int natom, const double* R, const double* weight, int closed,
                          const double* Da, const double* Db, double* grad, int threads) {
    return guarded([&] {
        Input in;
        if (!unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, nullptr, nullptr, nf, trans))
            return (int)UNSUPPORTED;
        const Problem p(in, Da, Db, closed != 0, weight);
        const Becke becke(natom, R);
        const int64_t n = p.n, step = p.step, chunks = (m + CHUNK - 1) / CHUNK;
        Doubles part((size_t)(chunks * natom * 3), 0.0);
        parallel(chunks, threads, [&](int64_t at) {
            thread_local Chunk c;
            Becke::Scratch scratch;
            std::vector<double> dW((size_t)natom * 3), by_function((size_t)step);
            double* out = &part[(size_t)(at * natom * 3)];
            const int64_t from = at * CHUNK, count = std::min(CHUNK, m - from);
            p.densities(c, count, points + 3 * from, w + from, p.gga ? 2 : 1);
            auto ao = [&](int k, int64_t g) { return c.ao.data() + (k * CHUNK + g) * step; };
            static const int slot[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};         // second derivatives
            for (int s = 0; s < (closed ? 1 : 2); s++) {
                // d(w f)/dR_k = sum_m T_k[point, m], see dft.py
                double u[CHUNK][3];
                c.v.assign((size_t)(CHUNK * step), 0.0);
                if (p.gga) {
                    c.x.assign((size_t)(CHUNK * step), 0.0);
                    for (int64_t g = 0; g < count; g++) {
                        p.slope(c, s, g, u[g]);
                        for (int j = 0; j < 3; j++) p.add(&c.x[(size_t)(g * step)], u[g][j], ao(1 + j, g));
                    }
                    multiply(c.x.data(), count, step, p.D[s].data(), n, step, c.v.data());
                }
                const double scale = closed ? 4 : 2;
                for (int k = 0; k < 3; k++) {
                    std::fill(by_function.begin(), by_function.end(), 0.0);
                    for (int64_t g = 0; g < count; g++) {
                        const double *right = &c.v[(size_t)(g * step)], *q = &c.phiD[s][(size_t)(g * step)], *d = ao(1 + k, g);
                        const double v = c.w[g] * c.d[g][s];
                        double sum = 0;
                        const double *h0 = p.gga ? ao(slot[k][0], g) : d, *h1 = p.gga ? ao(slot[k][1], g) : d,
                                     *h2 = p.gga ? ao(slot[k][2], g) : d;
                        for (int64_t i = 0; i < n; i++) {
                            double t = d[i] * (v * q[i] + right[i]);
                            if (p.gga) t += (u[g][0] * h0[i] + u[g][1] * h1[i] + u[g][2] * h2[i]) * q[i];
                            by_function[(size_t)i] += t, sum += t;
                        }
                        out[3 * owner[from + g] + k] += scale * sum;
                    }
                    for (int64_t i = 0; i < n; i++) out[3 * atom[i] + k] -= scale * by_function[(size_t)i];
                }
            }
            for (int64_t g = 0; g < count; g++) {
                if (c.w[g] == 0) continue;
                becke.weight(points + 3 * (from + g), owner[from + g], dW.data(), scratch);
                for (int k = 0; k < 3 * natom; k++) out[k] += c.f[g] * w0[from + g] * dW[(size_t)k];
            }
        });
        std::fill(grad, grad + natom * 3, 0.0);
        for (int64_t at = 0; at < chunks; at++)
            for (int k = 0; k < natom * 3; k++) grad[k] += part[(size_t)(at * natom * 3 + k)];
        return (int)OK;
    });
}
