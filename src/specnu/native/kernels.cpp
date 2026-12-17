// AVX2/FMA kernels: sum of Voigt profiles on a uniform grid, and min/max decimation.
//
// Method of voigt_sum. All lines share one width, so far from a group of lines their summed
// profile is smooth and a few samples describe it. The grid is halved recursively. On each
// interval a line is "far" when the profile it adds there is known to be a smooth function;
// the sum over those lines is evaluated only at 16 Chebyshev nodes, and the 16 values are
// interpolated to the two halves and finally to the grid points. The lines that are not far
// (a contiguous range, as freq is sorted) are passed on to the halves. At 32 points the few
// lines left are evaluated point by point. The full wings of every line are included; the work
// is about O(lines * log(points) + points) instead of O(lines * points).
//
// With z = (x - f + i lorentz) / s, s = doppler / sqrt(ln 2), the profile is Re w(z) / (s sqrt(pi)).
//   |z| >= 8   asymptotic series of w. Its real part is y u P(u) with u = 1/|z|^2, so a line costs
//              one reciprocal and a short polynomial: degree 10 from |z| = 8, degree 4 from 33.
//   |z| < 8    cubic table in |x| with step 1/32, built for each call. Each interval needs one
//              accurate w(z) (trapezoidal rule with pole correction); the recurrence
//              w' = -2 z w + 2i/sqrt(pi) gives the derivatives.
// A line is far from an interval of half width h when the interval is at least 2h away from the
// pole of the series and wholly outside |z| < 8, or when h <= s (then w itself is smooth enough).
// doppler = 0 is the degree 0 case (exact Lorentzian). lorentz = 0 has no wings beyond |z| = 8,
// where the Gaussian is 1e-28 of its peak.
#include "kernels.h"
#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace {

constexpr double PI = 3.14159265358979323846, SQRT_PI = 1.77245385090551602730,
                 SQRT_LN2 = 0.83255461115769775635;
constexpr int P = 16, LEAF = 32;
constexpr int64_t TILE = 16384;                  // 128 KB of output, well inside L2
constexpr double SEPARATION = 2;                 // pole distance in half widths
constexpr double SMOOTH = 1;                     // half width in units of s
constexpr double Z_SERIES = 8, Z_SHORT = 33;     // see above
constexpr int TABLE = 320, PER_UNIT = 32;        // the table covers |x| < 8 + 2 SMOOTH

// ---------------------------------------------------------------- leaf kernels, C++ twins

template <int DEGREE>
void far_cpp(const double* x, const double* f, const double* w, size_t count, const double* coef,
             double* acc) {
    const __m256d x0 = _mm256_load_pd(x), x1 = _mm256_load_pd(x + 4), x2 = _mm256_load_pd(x + 8),
                  x3 = _mm256_load_pd(x + 12), g2 = _mm256_load_pd(coef), one = _mm256_set1_pd(1);
    __m256d a0 = _mm256_load_pd(acc), a1 = _mm256_load_pd(acc + 4), a2 = _mm256_load_pd(acc + 8),
            a3 = _mm256_load_pd(acc + 12);
    for (size_t j = 0; j < count; j++) {
        const __m256d fj = _mm256_broadcast_sd(f + j);
        __m256d wj = _mm256_broadcast_sd(w + j);
        __m256d d0 = _mm256_sub_pd(fj, x0), d1 = _mm256_sub_pd(fj, x1), d2 = _mm256_sub_pd(fj, x2),
                d3 = _mm256_sub_pd(fj, x3);
        d0 = _mm256_fmadd_pd(d0, d0, g2);
        d1 = _mm256_fmadd_pd(d1, d1, g2);
        d2 = _mm256_fmadd_pd(d2, d2, g2);
        d3 = _mm256_fmadd_pd(d3, d3, g2);
        // four reciprocals from one division
        const __m256d p01 = _mm256_mul_pd(d0, d1), p23 = _mm256_mul_pd(d2, d3);
        const __m256d r = _mm256_div_pd(one, _mm256_mul_pd(p01, p23));
        const __m256d r01 = _mm256_mul_pd(r, p23), r23 = _mm256_mul_pd(r, p01);
        const __m256d u0 = _mm256_mul_pd(r01, d1), u1 = _mm256_mul_pd(r01, d0),
                      u2 = _mm256_mul_pd(r23, d3), u3 = _mm256_mul_pd(r23, d2);
        if constexpr (DEGREE == 0) {
            wj = _mm256_mul_pd(wj, _mm256_load_pd(coef + 4));
            a0 = _mm256_fmadd_pd(u0, wj, a0);
            a1 = _mm256_fmadd_pd(u1, wj, a1);
            a2 = _mm256_fmadd_pd(u2, wj, a2);
            a3 = _mm256_fmadd_pd(u3, wj, a3);
        } else {
            __m256d q0 = _mm256_load_pd(coef + 4 + 4 * DEGREE), q1 = q0, q2 = q0, q3 = q0;
            for (int k = DEGREE - 1; k >= 0; k--) {
                const __m256d c = _mm256_load_pd(coef + 4 + 4 * k);
                q0 = _mm256_fmadd_pd(q0, u0, c);
                q1 = _mm256_fmadd_pd(q1, u1, c);
                q2 = _mm256_fmadd_pd(q2, u2, c);
                q3 = _mm256_fmadd_pd(q3, u3, c);
            }
            a0 = _mm256_fmadd_pd(_mm256_mul_pd(q0, u0), wj, a0);
            a1 = _mm256_fmadd_pd(_mm256_mul_pd(q1, u1), wj, a1);
            a2 = _mm256_fmadd_pd(_mm256_mul_pd(q2, u2), wj, a2);
            a3 = _mm256_fmadd_pd(_mm256_mul_pd(q3, u3), wj, a3);
        }
    }
    _mm256_store_pd(acc, a0);
    _mm256_store_pd(acc + 4, a1);
    _mm256_store_pd(acc + 8, a2);
    _mm256_store_pd(acc + 12, a3);
}

void minmax_cpp(const double* y, size_t n, double* out) {
    __m256d lo0 = _mm256_loadu_pd(y), lo1 = lo0, lo2 = lo0, lo3 = lo0;
    __m256d hi0 = lo0, hi1 = lo0, hi2 = lo0, hi3 = lo0, nan = _mm256_setzero_pd();
    const double* const last = y + n - 16;       // may overlap the block before it
    for (;;) {
        const __m256d a = _mm256_loadu_pd(y), b = _mm256_loadu_pd(y + 4),
                      c = _mm256_loadu_pd(y + 8), d = _mm256_loadu_pd(y + 12);
        lo0 = _mm256_min_pd(lo0, a); hi0 = _mm256_max_pd(hi0, a);
        lo1 = _mm256_min_pd(lo1, b); hi1 = _mm256_max_pd(hi1, b);
        lo2 = _mm256_min_pd(lo2, c); hi2 = _mm256_max_pd(hi2, c);
        lo3 = _mm256_min_pd(lo3, d); hi3 = _mm256_max_pd(hi3, d);
        // min/max drop a NaN held in the accumulator, so it is tracked separately
        nan = _mm256_or_pd(nan, _mm256_or_pd(_mm256_cmp_pd(a, b, _CMP_UNORD_Q),
                                             _mm256_cmp_pd(c, d, _CMP_UNORD_Q)));
        if (y == last) break;
        y = y + 16 < last ? y + 16 : last;
    }
    if (_mm256_movemask_pd(nan)) {
        out[0] = out[1] = NAN;
        return;
    }
    const __m256d lo = _mm256_min_pd(_mm256_min_pd(lo0, lo1), _mm256_min_pd(lo2, lo3));
    const __m256d hi = _mm256_max_pd(_mm256_max_pd(hi0, hi1), _mm256_max_pd(hi2, hi3));
    __m128d l = _mm_min_pd(_mm256_castpd256_pd128(lo), _mm256_extractf128_pd(lo, 1));
    __m128d h = _mm_max_pd(_mm256_castpd256_pd128(hi), _mm256_extractf128_pd(hi, 1));
    out[0] = _mm_cvtsd_f64(_mm_min_sd(l, _mm_unpackhi_pd(l, l)));
    out[1] = _mm_cvtsd_f64(_mm_max_sd(h, _mm_unpackhi_pd(h, h)));
}

// ---------------------------------------------------------------- interpolation

struct Interp {
    alignas(32) double half[2][P][P];            // [child][parent node][child node]
    alignas(32) double leaf[P][LEAF];            // [node][grid point]
    double node[P];
    Interp() {
        for (int j = 0; j < P; j++) node[j] = cos(PI * (j + 0.5) / P);
        for (int j = 0; j < P; j++) {
            for (int k = 0; k < P; k++) {
                half[0][j][k] = basis(j, -0.5 + 0.5 * node[k]);
                half[1][j][k] = basis(j, 0.5 + 0.5 * node[k]);
            }
            for (int k = 0; k < LEAF; k++) leaf[j][k] = basis(j, 2.0 * k / LEAF - 1);
        }
    }
    static double basis(int j, double t) {       // Lagrange polynomial of node j
        double sum = 1;
        for (int m = 1; m < P; m++) sum += 2 * cos(m * PI * (j + 0.5) / P) * cos(m * acos(t));
        return sum / P;
    }
};

const Interp& interp() {
    static const Interp t;
    return t;
}

template <int ROWS>
void apply(const double (&m)[P][ROWS], const double* v, double* out) {     // out += m^T v
    __m256d acc[ROWS / 4];
    for (int r = 0; r < ROWS / 4; r++) acc[r] = _mm256_load_pd(out + 4 * r);
    for (int j = 0; j < P; j++) {
        const __m256d vj = _mm256_broadcast_sd(v + j);
        for (int r = 0; r < ROWS / 4; r++)
            acc[r] = _mm256_fmadd_pd(vj, _mm256_load_pd(m[j] + 4 * r), acc[r]);
    }
    for (int r = 0; r < ROWS / 4; r++) _mm256_store_pd(out + 4 * r, acc[r]);
}

// ---------------------------------------------------------------- Voigt sum

struct Node {                                    // interval of size L that starts at point i0
    alignas(32) double v[P];                     // far field at the Chebyshev nodes
    int64_t i0, a, b;                            // lines [a, b) are still to be added
    bool any;                                    // v is not all zero
};

struct Job {
    alignas(32) double table[TABLE][4];
    alignas(32) double coef0[2][4], coef4[6][4], coef10[12][4];
    double x0, dx;
    int64_t n, m;
    const double *f, *w;
    double s, gamma;                             // s = 0: pure Lorentzian
    double core;                                 // |x - f| below this needs the table; 0 if none
    double shrt;                                 // |x - f| above this can use degree 4
    bool table_used, wings;
    FarFn far0, far4, far10;
    double* out;
    const Interp* ip;
    int64_t root, tile;                          // sizes in points
    Node* nodes;

    void setup(double doppler, double lorentz);
    void build_table(double y);
    void series(const double* x, int64_t a, int64_t b, double* acc, bool may_shorten) const {
        if (a >= b || !wings) return;
        (s == 0 ? far0 : may_shorten ? far4 : far10)(
            x, f + a, w + a, (size_t)(b - a),
            s == 0 ? coef0[0] : may_shorten ? coef4[0] : coef10[0], acc);
    }
    template <bool MIXED>
    void near_lines(const double* x, int points, int64_t a, int64_t b, double* acc) const;
    int64_t first_above(double value, int64_t a, int64_t b, bool strict) const {
        while (a < b) {
            const int64_t mid = a + (b - a) / 2;
            if (strict ? f[mid] > value : f[mid] >= value) b = mid; else a = mid + 1;
        }
        return a;
    }
    void absorb(Node& nd, int64_t size) const;
    void leaf(const Node& nd) const;
    void halves(const Node& nd, int64_t size, int64_t stop) const;
    void descend(Node& nd, int64_t size, int64_t stop) const;
};

void Job::setup(double doppler, double lorentz) {
    memset(table, 0, sizeof table);
    gamma = lorentz;
    s = doppler / SQRT_LN2;
    if (lorentz > 1e6 * s) s = 0;                // the Doppler part changes less than 1e-11
    wings = lorentz > 0;
    const double y = s ? lorentz / s : 0;
    table_used = s && y < Z_SERIES;
    core = table_used ? s * sqrt(Z_SERIES * Z_SERIES - y * y) : 0;
    shrt = s && y < Z_SHORT ? s * sqrt(Z_SHORT * Z_SHORT - y * y) : 0;

    // Re w sqrt(pi) = y u sum_k c_k u^k S_k(y^2 u), c_k = (2k-1)!!/2^k and
    // S_k(sin^2 t) = sin((2k+1) t) / sin t. Here u is in raw units, so powers of s appear.
    double c[12] = {0};
    double S0[7] = {1}, Sm[7] = {-1}, ck = gamma / PI;
    for (int k = 0; k < 6; k++) {
        double g = 1;
        for (int j = 0; j <= k; j++, g *= gamma * gamma) c[k + j] += ck * S0[j] * g;
        if (k == 2)
            for (int i = 0; i < 5; i++) _mm256_store_pd(coef4[i + 1], _mm256_set1_pd(c[i]));
        double S1[7];
        for (int j = 0; j < 7; j++) S1[j] = 2 * S0[j] - (j ? 4 * S0[j - 1] : 0) - Sm[j];
        memcpy(Sm, S0, sizeof S0);
        memcpy(S0, S1, sizeof S0);
        ck *= (2 * k + 1) * 0.5 * s * s;
    }
    for (int i = 0; i < 11; i++) _mm256_store_pd(coef10[i + 1], _mm256_set1_pd(c[i]));
    const __m256d g2 = _mm256_set1_pd(gamma * gamma);
    _mm256_store_pd(coef0[0], g2);
    _mm256_store_pd(coef4[0], g2);
    _mm256_store_pd(coef10[0], g2);
    _mm256_store_pd(coef0[1], _mm256_set1_pd(gamma / PI));
    if (table_used) build_table(y);
}

void Job::build_table(double y) {
    // w(z) = (i h / pi) sum exp(-t^2) / (z - t) + 2 exp(-z^2) / (1 - exp(-2 pi i (z - t0) / h)),
    // t = t0 + n h. With h = 1/2 the error is about exp(-pi^2 / h^2) = 7e-18. Of the two grids
    // t0 = 0 and h/2, the one whose points are farther from x avoids cancellation for small y.
    constexpr double h = 0.5;
    constexpr int T = 28;
    alignas(32) double t[2][T], e[2][T];
    for (int g = 0; g < 2; g++)
        for (int i = 0; i < T; i++) {
            t[g][i] = (i - T / 2 + 0.5 * g) * h;
            e[g][i] = exp(-t[g][i] * t[g][i]);
        }
    const double norm = 1 / (s * SQRT_PI), grow = exp(2 * PI * y / h), ey2 = exp(y * y);
    const __m256d vy2 = _mm256_set1_pd(y * y);
    for (int i = 0; i < TABLE; i++) {
        const double x = (i + 0.5) / PER_UNIT, r = x / h - floor(x / h);
        const int g = r < 0.25 || r > 0.75;
        __m256d sre = _mm256_setzero_pd(), sim = sre;
        if (y > 0)
            for (int k = 0; k < T; k += 4) {
                const __m256d d = _mm256_sub_pd(_mm256_set1_pd(x), _mm256_load_pd(t[g] + k));
                const __m256d q = _mm256_div_pd(_mm256_load_pd(e[g] + k),
                                                _mm256_fmadd_pd(d, d, vy2));
                sre = _mm256_add_pd(sre, q);
                sim = _mm256_fmadd_pd(q, d, sim);
            }
        alignas(32) double br[4], bi[4];
        _mm256_store_pd(br, sre);
        _mm256_store_pd(bi, sim);
        double wr = h / PI * y * (br[0] + br[1] + br[2] + br[3]);
        double wi = h / PI * (bi[0] + bi[1] + bi[2] + bi[3]);
        const double phase = 2 * PI * (x / h - 0.5 * g);
        const double dr = 1 - grow * cos(phase), di = grow * sin(phase);
        const double er = ey2 * exp(-x * x) * cos(2 * x * y), ei = -ey2 * exp(-x * x) * sin(2 * x * y);
        const double q = 2 / (dr * dr + di * di);
        wr += q * (er * dr + ei * di);
        wi += q * (ei * dr - er * di);
        // Taylor series to degree 5 over half an interval, then economized to degree 3.
        double re[6] = {wr}, im[6] = {wi}, scale = 1;
        for (int k = 0; k < 5; k++) {
            const double pr = k ? re[k - 1] : 0, pi = k ? im[k - 1] : 0;
            re[k + 1] = -2 * (x * re[k] - y * im[k] + pr) / (k + 1);
            im[k + 1] = (-2 * (x * im[k] + y * re[k] + pi) + (k ? 0 : 2 / SQRT_PI)) / (k + 1);
        }
        for (int k = 0; k < 6; k++, scale *= 0.5 / PER_UNIT) re[k] *= scale;
        table[i][0] = norm * (re[0] - re[4] / 8);
        table[i][1] = norm * (re[1] - re[5] * 5 / 16) * 2;
        table[i][2] = norm * (re[2] + re[4]) * 4;
        table[i][3] = norm * (re[3] + re[5] * 5 / 4) * 8;
    }
}

// Lines [a, b) at `points` positions. MIXED: some positions may be outside the table.
template <bool MIXED>
void Job::near_lines(const double* x, int points, int64_t a, int64_t b, double* acc) const {
    const __m256d inv = _mm256_set1_pd(PER_UNIT / s), top = _mm256_set1_pd(TABLE - 0.5),
                  half = _mm256_set1_pd(0.5), sign = _mm256_set1_pd(-0.0),
                  limit = _mm256_set1_pd(core), one = _mm256_set1_pd(1),
                  g2 = _mm256_load_pd(coef10[0]);
    for (int64_t j = a; j < b; j++) {
        const __m256d fj = _mm256_broadcast_sd(f + j), wj = _mm256_broadcast_sd(w + j);
        for (int i = 0; i < points; i += 4) {
            const __m256d d = _mm256_andnot_pd(sign, _mm256_sub_pd(_mm256_load_pd(x + i), fj));
            __m256d val = _mm256_setzero_pd(), inside = val;
            int mask = 15;
            if (MIXED) {
                inside = _mm256_cmp_pd(d, limit, _CMP_LT_OQ);
                mask = _mm256_movemask_pd(inside);
            }
            if (mask) {
                // min returns `top` for a NaN, so the index is always in range
                const __m256d p = _mm256_min_pd(_mm256_mul_pd(d, inv), top);
                const __m128i k = _mm_slli_epi32(_mm256_cvttpd_epi32(p), 2);
                const __m256d u = _mm256_sub_pd(_mm256_sub_pd(p, _mm256_floor_pd(p)), half);
                const uint64_t k01 = (uint64_t)_mm_cvtsi128_si64(k),
                               k23 = (uint64_t)_mm_extract_epi64(k, 1);
                const double *r0 = table[0] + (uint32_t)k01, *r1 = table[0] + (k01 >> 32),
                             *r2 = table[0] + (uint32_t)k23, *r3 = table[0] + (k23 >> 32);
                const __m256d l02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(r0)), _mm_load_pd(r2), 1),
                              l13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(r1)), _mm_load_pd(r3), 1),
                              h02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(r0 + 2)), _mm_load_pd(r2 + 2), 1),
                              h13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(r1 + 2)), _mm_load_pd(r3 + 2), 1);
                val = _mm256_fmadd_pd(_mm256_unpackhi_pd(h02, h13), u, _mm256_unpacklo_pd(h02, h13));
                val = _mm256_fmadd_pd(val, u, _mm256_unpackhi_pd(l02, l13));
                val = _mm256_fmadd_pd(val, u, _mm256_unpacklo_pd(l02, l13));
            }
            if (MIXED && mask != 15) {
                __m256d q = _mm256_setzero_pd();
                if (wings) {
                    const __m256d u = _mm256_div_pd(one, _mm256_fmadd_pd(d, d, g2));
                    q = _mm256_load_pd(coef10[11]);
                    for (int c = 10; c >= 1; c--) q = _mm256_fmadd_pd(q, u, _mm256_load_pd(coef10[c]));
                    q = _mm256_mul_pd(q, u);
                }
                val = _mm256_blendv_pd(q, val, inside);
            }
            _mm256_store_pd(acc + i, _mm256_fmadd_pd(val, wj, _mm256_load_pd(acc + i)));
        }
    }
}

// Add to nd.v every remaining line that is far from this interval.
void Job::absorb(Node& nd, int64_t size) const {
    if (nd.a >= nd.b) return;
    const double c = x0 + dx * (double)(nd.i0 + size / 2), hs = dx * (double)(size / 2), h = fabs(hs);
    alignas(32) double x[P];
    _mm256_store_pd(x, _mm256_setzero_pd());
    for (int k = 0; k < P; k++) x[k] = c + hs * ip->node[k];
    const bool smooth = table_used && h <= SMOOTH * s;
    double reach = table_used ? core + h : 0;
    if (!smooth && SEPARATION * h > gamma) {
        const double pole = sqrt(SEPARATION * SEPARATION * h * h - gamma * gamma);
        if (pole > reach) reach = pole;
    }
    const int64_t a = first_above(c - reach, nd.a, nd.b, true);
    const int64_t b = first_above(c + reach, a, nd.b, false);
    if (nd.a < a || b < nd.b) nd.any |= wings;
    if (s == 0) {
        series(x, nd.a, a, nd.v, false);
        series(x, b, nd.b, nd.v, false);
    } else {
        const double far = shrt ? shrt + h : 0;
        const int64_t a4 = first_above(c - far, nd.a, a, true);
        const int64_t b4 = first_above(c + far, b, nd.b, false);
        series(x, nd.a, a4, nd.v, true);
        series(x, a4, a, nd.v, false);
        series(x, b, b4, nd.v, false);
        series(x, b4, nd.b, nd.v, true);
    }
    if (smooth && a < b) {
        near_lines<false>(x, P, a, b, nd.v);
        nd.any = true;
        nd.a = nd.b = a;
    } else {
        nd.a = a;
        nd.b = b;
    }
}

void Job::leaf(const Node& nd) const {
    alignas(32) double x[LEAF], y[LEAF] = {0};
    for (int k = 0; k < LEAF; k++) x[k] = x0 + dx * (double)(nd.i0 + k);
    if (nd.any) apply(ip->leaf, nd.v, y);
    if (nd.a < nd.b) {
        if (table_used) {
            near_lines<true>(x, LEAF, nd.a, nd.b, y);
        } else {
            for (int k = 0; k < LEAF; k += P) series(x + k, nd.a, nd.b, y + k, shrt == 0);
        }
    }
    const int64_t count = n - nd.i0 < LEAF ? n - nd.i0 : LEAF;
    double* o = out + nd.i0;
    if (count == LEAF) {
        for (int k = 0; k < LEAF; k += 4)
            _mm256_storeu_pd(o + k, _mm256_add_pd(_mm256_loadu_pd(o + k), _mm256_load_pd(y + k)));
    } else {
        for (int64_t k = 0; k < count; k++) o[k] += y[k];
    }
}

void Job::halves(const Node& nd, int64_t size, int64_t stop) const {
    for (int side = 0; side < 2; side++) {
        Node child;
        child.i0 = nd.i0 + side * (size / 2);
        if (child.i0 >= n) return;
        child.a = nd.a;
        child.b = nd.b;
        child.any = nd.any;
        memset(child.v, 0, sizeof child.v);
        if (nd.any) apply(ip->half[side], nd.v, child.v);
        descend(child, size / 2, stop);
    }
}

// Absorb, then go down. At size == stop the node is stored for a later task instead.
void Job::descend(Node& nd, int64_t size, int64_t stop) const {
    absorb(nd, size);
    if (size == stop) {
        nodes[nd.i0 / stop] = nd;
    } else if (nd.any || nd.a < nd.b) {
        if (size == LEAF) leaf(nd); else halves(nd, size, stop);
    }
}

constexpr int TOP = 16;                          // intervals that split the top of the tree

void top_task(void* ctx, int64_t i) {
    const Job& job = *(const Job*)ctx;
    const int64_t size = job.root / TOP;
    if (i * size >= job.n) return;
    Node nd;
    memset(&nd, 0, sizeof nd);
    nd.i0 = i * size;
    nd.b = job.m;
    job.descend(nd, size, job.tile);
}

void tile_task(void* ctx, int64_t i) {
    const Job& job = *(const Job*)ctx;
    const Node& nd = job.nodes[i];
    if (!nd.any && nd.a >= nd.b) return;
    if (job.tile == LEAF) job.leaf(nd); else job.halves(nd, job.tile, 0);
}

// OK, NOT_SORTED or NOT_FINITE
int check(const double* f, const double* w, int64_t m) {
    __m256d bad = _mm256_setzero_pd(), fall = bad;
    int64_t j = 0;
    for (; j + 5 <= m; j += 4) {
        const __m256d a = _mm256_loadu_pd(f + j);
        bad = _mm256_or_pd(bad, _mm256_cmp_pd(_mm256_sub_pd(a, a), _mm256_setzero_pd(), _CMP_UNORD_Q));
        const __m256d v = _mm256_loadu_pd(w + j);
        bad = _mm256_or_pd(bad, _mm256_cmp_pd(_mm256_sub_pd(v, v), _mm256_setzero_pd(), _CMP_UNORD_Q));
        fall = _mm256_or_pd(fall, _mm256_cmp_pd(a, _mm256_loadu_pd(f + j + 1), _CMP_GT_OQ));
    }
    bool b = _mm256_movemask_pd(bad) != 0, u = _mm256_movemask_pd(fall) != 0;
    for (; j < m; j++) {
        b |= !isfinite(f[j]) || !isfinite(w[j]);
        u |= j + 1 < m && f[j] > f[j + 1];
    }
    return b ? NOT_FINITE : u ? NOT_SORTED : OK;
}

}  // namespace

int voigt_sum_avx2(double x0, double dx, int64_t n, const double* freq, const double* intensity,
                   int64_t m, double doppler, double lorentz, double* out, int threads, int options) {
    const int status = check(freq, intensity, m);
    if (status) return status;
    if (!n || !m) return OK;
    // Beyond this the product of four squared distances would overflow.
    constexpr double FAR = 1e35;
    if (!(fabs(x0) < FAR) || !(fabs(x0 + dx * (double)n) < FAR)) return BAD_ARGUMENT;
    while (m && freq[m - 1] > FAR) m--;
    while (m && freq[0] < -FAR) freq++, intensity++, m--;
    if (!m) return OK;
    Job job;
    job.x0 = x0; job.dx = dx; job.n = n; job.m = m;
    job.f = freq; job.w = intensity; job.out = out;
    job.ip = &interp();
    const bool cpp = options == SPECNU_CPP;
    job.far0 = cpp ? far_cpp<0> : specnu_far0_asm;
    job.far4 = cpp ? far_cpp<4> : specnu_far4_asm;
    job.far10 = far_cpp<10>;
    job.setup(doppler, lorentz);
    job.nodes = nullptr;
    int levels = 0;
    for (job.root = LEAF; job.root < n; job.root *= 2) levels++;

    // Rough single-thread time in ns, only used to decide how many threads are worth waking.
    if (!threads) {
        const double ns = (double)m * (20 + 12 * levels + (job.table_used ? 40 : 0)) + 1.0 * (double)n;
        threads = p_core_threads();
        if (ns / 25e3 < threads) threads = (int)(ns / 25e3);
    }
    if (threads <= 1 || job.root < TOP * LEAF) {
        Node nd;
        memset(&nd, 0, sizeof nd);
        nd.b = m;
        job.descend(nd, job.root, 0);
        return OK;
    }
    job.tile = job.root / 128;
    job.tile = job.tile < LEAF ? LEAF : job.tile > TILE ? TILE : job.tile;
    const int64_t tiles = (n + job.tile - 1) / job.tile;
    job.nodes = (Node*)_aligned_malloc((size_t)tiles * sizeof(Node), 64);
    if (!job.nodes) return NO_MEMORY;
    memset(job.nodes, 0, (size_t)tiles * sizeof(Node));     // top_task skips empty intervals
    parallel_for(top_task, &job, TOP, threads);
    parallel_for(tile_task, &job, tiles, threads);
    _aligned_free(job.nodes);
    return OK;
}

int voigt_lines_avx2(double x0, double dx, int64_t n, const double* freq, const double* intensity,
                     const double* lorentz, int64_t m, double doppler, double* out, int threads,
                     int options) {
    if (!m) return OK;
    double lo = lorentz[0], hi = lo;
    for (int64_t j = 0; j < m; j++) {
        if (!(lorentz[j] >= 0) || !isfinite(lorentz[j])) return NOT_FINITE;
        lo = lorentz[j] < lo ? lorentz[j] : lo;
        hi = lorentz[j] > hi ? lorentz[j] : hi;
    }
    if (!(lo + doppler > 0)) return BAD_ARGUMENT;
    if (hi - lo <= 1e-12 * (hi + doppler))
        return voigt_sum_avx2(x0, dx, n, freq, intensity, m, doppler, lo, out, threads, options);
    // In u = log(lorentz + shift) the profile is equally smooth everywhere. Every line is shared
    // among the four rungs around it, with the weights of cubic interpolation.
    constexpr double STEP = 0.06;
    const double shift = 0.6 * doppler, first = log(lo + shift), span = log(hi + shift) - first;
    const int64_t rungs = span / STEP > 3 ? (int64_t)ceil(span / STEP) + 1 : 4;
    const double step = span / (double)(rungs - 1);
    double* f = (double*)malloc((size_t)m * 16);
    int64_t* place = (int64_t*)malloc((size_t)m * 16);
    int status = f && place ? OK : NO_MEMORY;
    double *w = f + m, *t = (double*)(place + m);
    for (int64_t j = 0; j < m && status == OK; j++) {
        const double u = (log(lorentz[j] + shift) - first) / step;
        int64_t a = (int64_t)u - 1;
        a = a < 0 ? 0 : a > rungs - 4 ? rungs - 4 : a;
        place[j] = a;
        t[j] = u - (double)a;
    }
    for (int64_t r = 0; r < rungs && status == OK; r++) {
        int64_t count = 0;
        for (int64_t j = 0; j < m; j++) {
            const int64_t k = r - place[j];
            if (k < 0 || k > 3) continue;
            const double x = t[j];
            const double c = k == 0 ? -(x - 1) * (x - 2) * (x - 3) / 6 : k == 1 ? x * (x - 2) * (x - 3) / 2
                           : k == 2 ? -x * (x - 1) * (x - 3) / 2 : x * (x - 1) * (x - 2) / 6;
            f[count] = freq[j];
            w[count++] = c * intensity[j];
        }
        double g = exp(first + step * (double)r) - shift;
        g = r == 0 ? lo : r == rungs - 1 ? hi : g;
        if (count) status = voigt_sum_avx2(x0, dx, n, f, w, count, doppler, g, out, threads, options);
    }
    free(f);
    free(place);
    return status;
}

// ---------------------------------------------------------------- min/max

namespace {

struct MinMaxJob {
    const double* y;
    int64_t n, bins, tasks;
    double *lo, *hi;
    MinMaxFn fn;
};

inline int64_t edge(int64_t n, int64_t b, int64_t bins) {     // floor(n * b / bins), no overflow
    return n / bins * b + n % bins * b / bins;
}

void minmax_task(void* ctx, int64_t t) {
    const MinMaxJob& job = *(const MinMaxJob*)ctx;
    const int64_t last = edge(job.bins, t + 1, job.tasks);
    int64_t b = edge(job.bins, t, job.tasks), start = edge(job.n, b, job.bins);
    for (; b < last; b++) {
        const int64_t stop = edge(job.n, b + 1, job.bins);
        const double* y = job.y + start;
        double out[2] = {y[0], y[0]};            // an empty slice gives y[start], like reduceat
        if (stop - start >= 16) {
            job.fn(y, (size_t)(stop - start), out);
        } else {
            for (int64_t i = 1; i < stop - start && out[0] == out[0]; i++) {   // stop at a NaN
                if (!(y[i] >= out[0])) out[0] = y[i];
                if (!(y[i] <= out[1])) out[1] = y[i];
            }
        }
        job.lo[b] = out[0];
        job.hi[b] = out[1];
        start = stop;
    }
}

}  // namespace

void minmax_avx2(const double* y, int64_t n, int64_t bins, double* lo, double* hi, int threads,
                 int options) {
    MinMaxJob job{y, n, bins, 1, lo, hi, options == SPECNU_ASM ? specnu_minmax_asm : minmax_cpp};
    if (!threads) {
        threads = p_core_threads();
        if ((n + 8 * bins) / 100000 < threads) threads = (int)((n + 8 * bins) / 100000);
    }
    if (threads > 1) job.tasks = bins < 8 * threads ? bins : 8 * threads;
    parallel_for(minmax_task, &job, job.tasks, threads);
}
