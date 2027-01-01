// One-electron integrals over normalised Cartesian functions: overlap, kinetic energy, nuclear
// attraction, dipole moment, and their derivatives with respect to the nuclei.
#include "abinitio.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

enum Kind { OVERLAP = 0, KINETIC = 1, ATTRACTION = 2, DIPOLE = 3 };

// Overlap, kinetic energy or dipole moment of one pair of shells, as products of integrals over x, y and z.
// With `deriv`, d/dA instead: out[3][nca][ncb]. Otherwise out[1 or 3][nca][ncb].
void product_block(const Shell& a, const Shell& b, int kind, const double* origin, bool deriv, double* out) {
    const Tables& T = tables();
    const int la = a.l, lb = b.l, nca = ncart(la), ncb = ncart(lb), parts = deriv || kind == DIPOLE ? 3 : 1;
    const int ma = la + 1, mb = lb + 2, W = ma + mb + 2;            // orders in the tables
    constexpr int TOP = LMAX / 4 + 4;
    std::vector<double> e((size_t)(ma + 1) * (mb + 1) * W);
    std::fill(out, out + (size_t)parts * nca * ncb, 0.0);
    double ab2 = 0;
    for (int k = 0; k < 3; k++) ab2 += (a.center[k] - b.center[k]) * (a.center[k] - b.center[k]);
    for (int i = 0; i < a.n; i++)
        for (int j = 0; j < b.n; j++) {
            const double ea = a.exps[i], eb = b.exps[j], p = ea + eb, root = std::sqrt(PI / p);
            const double K = std::exp(-ea * eb / p * ab2) * a.coefs[i] * b.coefs[j];
            double s[3][TOP][TOP], o[3][TOP][TOP], ds[3][TOP][TOP], dq[3][TOP][TOP];    // overlap; operator
            for (int k = 0; k < 3; k++) {
                const double P = (ea * a.center[k] + eb * b.center[k]) / p;
                hermite_e1(ma, mb, p, P - a.center[k], P - b.center[k], e.data());
                auto E = [&](int x, int y, int t) { return e[((size_t)x * (mb + 1) + y) * W + t]; };
                for (int x = 0; x <= ma; x++)
                    for (int y = 0; y <= lb; y++) {
                        s[k][x][y] = E(x, y, 0) * root;
                        if (kind == KINETIC)
                            o[k][x][y] = (-2 * eb * eb * E(x, y + 2, 0) + eb * (2 * y + 1) * E(x, y, 0) -
                                          (y > 1 ? 0.5 * y * (y - 1) * E(x, y - 2, 0) : 0.0)) * root;
                        if (kind == DIPOLE) o[k][x][y] = (E(x, y, 1) + (P - origin[k]) * E(x, y, 0)) * root;
                    }
                if (deriv)
                    for (int x = 0; x <= la; x++)
                        for (int y = 0; y <= lb; y++) {
                            ds[k][x][y] = 2 * ea * s[k][x + 1][y] - (x ? x * s[k][x - 1][y] : 0.0);
                            if (kind == KINETIC) dq[k][x][y] = 2 * ea * o[k][x + 1][y] - (x ? x * o[k][x - 1][y] : 0.0);
                        }
            }
            for (int ca = 0; ca < nca; ca++)
                for (int cb = 0; cb < ncb; cb++) {
                    const int *u = &T.comps[la][3 * ca], *v = &T.comps[lb][3 * cb];
                    const double c = K * a.trans[ca * nca + ca] * b.trans[cb * ncb + cb];
                    for (int part = 0; part < parts; part++) {
                        double f[3], q[3];
                        for (int k = 0; k < 3; k++) {
                            const bool moved = deriv && k == part;
                            f[k] = moved ? ds[k][u[k]][v[k]] : s[k][u[k]][v[k]];
                            if (kind != OVERLAP) q[k] = moved ? dq[k][u[k]][v[k]] : o[k][u[k]][v[k]];
                        }
                        double x;
                        if (kind == OVERLAP) x = f[0] * f[1] * f[2];
                        else if (kind == KINETIC) x = q[0] * f[1] * f[2] + f[0] * q[1] * f[2] + f[0] * f[1] * q[2];
                        else x = q[part] * f[(part + 1) % 3] * f[(part + 2) % 3];
                        out[((size_t)part * nca + ca) * ncb + cb] += c * x;
                    }
                }
        }
}

// -2 pi / p * Z * R_h(p, P - C) for four primitive pairs
void attraction_r(const PairClass& X, int g, const double* C, double Z, double* r, double* work) {
    const __m256d p = _mm256_load_pd(&X.p4[(size_t)g * 4]);
    const double* P = &X.P4[(size_t)g * 12];
    hermite_r4(X.L, p, _mm256_sub_pd(_mm256_load_pd(P), _mm256_set1_pd(C[0])),
               _mm256_sub_pd(_mm256_load_pd(P + 4), _mm256_set1_pd(C[1])),
               _mm256_sub_pd(_mm256_load_pd(P + 8), _mm256_set1_pd(C[2])),
               _mm256_div_pd(_mm256_set1_pd(-2 * PI * Z), p), r, work);
}

struct Group { int cls, group; };

std::vector<Group> all_groups(const std::vector<PairClass>& classes) {
    std::vector<Group> out;
    for (int c = 0; c < (int)classes.size(); c++)
        for (int g = 0; g < classes[c].groups(); g++) out.push_back({c, g});
    return out;
}

void attraction(const Input& in, int natom, const double* Z, const double* R, double* out, int threads) {
    const std::vector<PairClass> classes = make_classes(in, false, threads);
    const std::vector<Group> groups = all_groups(classes);
    std::vector<size_t> at(groups.size() + 1, 0);
    for (size_t t = 0; t < groups.size(); t++) at[t + 1] = at[t] + (size_t)classes[groups[t].cls].nf * 4;
    Doubles value(at.back(), 0.0);
    parallel((int64_t)groups.size(), threads, [&](int64_t t) {
        const PairClass& X = classes[groups[t].cls];
        const int g = groups[t].group, nh = X.nh;
        Doubles r((size_t)nh * 4), work((size_t)nh * 4), sum((size_t)nh * 4, 0.0);
        for (int c = 0; c < natom; c++) {
            attraction_r(X, g, R + 3 * c, Z[c], r.data(), work.data());
            for (int i = 0; i < 4 * nh; i++) sum[i] += r[i];
        }
        const double* e = &X.coef4[(size_t)g * X.nnz() * 4];
        for (int ab = 0; ab < X.nf; ab++)
            for (int n = X.start[ab]; n < X.start[ab + 1]; n++)
                for (int k = 0; k < 4; k++) value[at[t] + 4 * (size_t)ab + k] += e[4 * (size_t)n + k] * sum[4 * (size_t)X.h[n] + k];
    });
    for (size_t t = 0; t < groups.size(); t++) {
        const PairClass& X = classes[groups[t].cls];
        for (int k = 0; k < 4; k++) {
            const int pair = X.lane(groups[t].group, k);
            if (pair < 0) continue;
            const Shell &a = in.shells[X.pairs[pair].i], &b = in.shells[X.pairs[pair].j];
            for (int p = 0; p < a.nf; p++)
                for (int q = 0; q < b.nf; q++)
                    out[(a.off + p) * in.n + b.off + q] += value[at[t] + 4 * ((size_t)p * b.nf + q) + k];
        }
    }
    for (const Shell& a : in.shells)
        for (int64_t A = a.off; A < a.off + a.nf; A++)
            for (int64_t B = 0; B < a.off; B++) out[B * in.n + A] = out[A * in.n + B];
}

// Gradient of sum_ab P_ab V_ab: the functions move and, by translational invariance, the nuclei take
// the opposite of both derivatives.
void attraction_gradient(const Input& in, const int32_t* atom, int natom, const double* Z, const double* R,
                         const double* P, double* grad, int threads) {
    const std::vector<PairClass> classes = make_classes(in, true, threads);
    const std::vector<Group> groups = all_groups(classes);
    Doubles part(groups.size() * natom * 3, 0.0);
    parallel((int64_t)groups.size(), threads, [&](int64_t t) {
        const PairClass& X = classes[groups[t].cls];
        const int g = groups[t].group, nh = X.nh;
        // the density goes into the expansion first: d[k][h], k = the six directions
        Doubles r((size_t)nh * 4), work((size_t)nh * 4), d((size_t)nh * 24, 0.0);
        const double* e = &X.coef4[(size_t)g * X.nnz() * 4];
        for (int lane = 0; lane < 4; lane++) {
            const int pair = X.lane(g, lane);
            if (pair < 0) continue;
            const Shell &a = in.shells[X.pairs[pair].i], &b = in.shells[X.pairs[pair].j];
            for (int p = 0; p < a.nf; p++)
                for (int q = 0; q < b.nf; q++) {
                    const double w = P[(a.off + p) * in.n + b.off + q] * (X.pairs[pair].i == X.pairs[pair].j ? 1.0 : 2.0);
                    for (int k = 0; k < 6; k++) {
                        const int row = (p * b.nf + q) * 6 + k;
                        for (int n = X.start[row]; n < X.start[row + 1]; n++)
                            d[((size_t)k * nh + X.h[n]) * 4 + lane] += w * e[4 * (size_t)n + lane];
                    }
                }
        }
        double* out = &part[(size_t)t * natom * 3];
        for (int c = 0; c < natom; c++) {
            attraction_r(X, g, R + 3 * c, Z[c], r.data(), work.data());
            alignas(32) double f[6][4];
            for (int k = 0; k < 6; k++) {
                __m256d s = _mm256_setzero_pd();
                for (int h = 0; h < nh; h++)
                    s = _mm256_fmadd_pd(_mm256_load_pd(&d[((size_t)k * nh + h) * 4]), _mm256_load_pd(&r[4 * (size_t)h]), s);
                _mm256_store_pd(f[k], s);
            }
            for (int lane = 0; lane < 4; lane++) {
                const int pair = X.lane(g, lane);
                if (pair < 0) continue;
                for (int i = 0; i < 3; i++) {
                    out[3 * atom[X.pairs[pair].i] + i] += f[i][lane];
                    out[3 * atom[X.pairs[pair].j] + i] += f[3 + i][lane];
                    out[3 * c + i] -= f[i][lane] + f[3 + i][lane];
                }
            }
        }
    });
    std::fill(grad, grad + natom * 3, 0.0);
    for (size_t t = 0; t < groups.size(); t++)
        for (int k = 0; k < natom * 3; k++) grad[k] += part[t * natom * 3 + k];
}

}  // namespace

// kind: 0 overlap, 1 kinetic energy, 2 attraction by natom charges Z at R, 3 dipole moment about `origin`
// (three matrices). With deriv (kinds 0 and 1), three matrices of derivatives by the centre of the row.
EXPORT int ab_one_electron(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                           const double* exps, const double* coefs, const double* centers,
                           const double* scales, const int64_t* cart_off, int kind, int deriv, int natom,
                           const double* Z, const double* R, const double* origin, double* out, int threads) {
    return guarded([&] {
        Input in;
        if (kind < 0 || kind > 3 || deriv && kind > 1 ||
            !unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, scales, cart_off, nullptr, nullptr))
            return (int)UNSUPPORTED;
        const int64_t n = in.n, parts = deriv || kind == DIPOLE ? 3 : 1;
        std::memset(out, 0, (size_t)(parts * n * n) * sizeof(double));
        if (kind == ATTRACTION) {
            attraction(in, natom, Z, R, out, threads);
            return (int)OK;
        }
        parallel(nshell, threads, [&](int64_t i) {
            const Shell& a = in.shells[i];
            std::vector<double> block((size_t)3 * a.nf * ncart(in.lmax));
            for (int64_t j = 0; j < (deriv ? nshell : i + 1); j++) {
                const Shell& b = in.shells[j];
                product_block(a, b, kind, origin, deriv != 0, block.data());
                const double* v = block.data();
                for (int64_t part = 0; part < parts; part++)
                    for (int64_t A = a.off; A < a.off + a.nf; A++)
                        for (int64_t B = b.off; B < b.off + b.nf; B++, v++) {
                            out[(part * n + A) * n + B] = *v;
                            if (!deriv) out[(part * n + B) * n + A] = *v;
                        }
            }
        });
        return (int)OK;
    });
}

EXPORT int ab_attraction_gradient(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                                  const double* exps, const double* coefs, const double* centers,
                                  const double* scales, const int64_t* cart_off, const int32_t* atom, int natom,
                                  const double* Z, const double* R, const double* P, double* grad, int threads) {
    return guarded([&] {
        Input in;
        if (!unpack(in, nshell, l, nprim, prim_off, exps, coefs, centers, scales, cart_off, nullptr, nullptr))
            return (int)UNSUPPORTED;
        attraction_gradient(in, atom, natom, Z, R, P, grad, threads);
        return (int)OK;
    });
}
