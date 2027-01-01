// Electron-repulsion integrals and their gradient by the McMurchie-Davidson scheme.
//
// This is the compiled twin of specnu/abinitio/integrals.py (eri_tensor, eri_gradient) and
// computes the same numbers: see that file for the formulas. Shells arrive as flat arrays;
// the Python side (native/__init__.py) packs them.
//
//   ab_eri_tensor    all (ab|cd) over Cartesian functions, 8-fold symmetry, Schwarz screening
//   ab_eri_gradient  sum_abcd Gamma_abcd d(ab|cd)/dR for an HF/KS two-particle density
//
// Work is split over shell pairs with a shared atomic counter and std::thread.
#define NOMINMAX
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#define EXPORT extern "C" __declspec(dllexport)

namespace {

constexpr int ABI = 1;
constexpr int LMAX = 24;                  // highest total Hermite order in a quartet
constexpr double PI = 3.14159265358979323846;
constexpr double T_SWITCH = 30.0;

// ------------------------------------------------------------------ Boys function

void boys(int nmax, double t, double* f) {
    if (t < T_SWITCH) {
        const double e = std::exp(-t);
        double term = 1.0 / (2 * nmax + 1), total = term;
        for (int k = 1;; k++) {
            term *= 2.0 * t / (2 * nmax + 2 * k + 1);
            total += term;
            if (term <= 1e-17 * total) break;
        }
        double v = total * e;
        f[nmax] = v;
        for (int n = nmax; n > 0; n--) {
            v = (2.0 * t * v + e) / (2 * n - 1);
            f[n - 1] = v;
        }
    } else {
        const double e = std::exp(-t);
        double v = 0.5 * std::sqrt(PI / t) * std::erf(std::sqrt(t));
        f[0] = v;
        for (int n = 0; n < nmax; n++) {
            v = ((2 * n + 1) * v - e) / (2.0 * t);
            f[n + 1] = v;
        }
    }
}

// ------------------------------------------------------------------ index tables

struct Tuv { int t, u, v; };

struct Tables {
    std::vector<Tuv> tuv[LMAX + 1];          // (t,u,v) with t+u+v <= L, Python order
    int pos[LMAX + 1][LMAX + 1][LMAX + 1];   // position in the L = LMAX list (prefix property)
    struct Step { int tgt, a, b, axis; double coef; };
    std::vector<Step> plan[LMAX + 1];         // plan[m]: entries of degree 1..m from level m-1
    std::vector<int> comps[LMAX / 2 + 2];     // Cartesian (lx,ly,lz) triplets per l
    Tables() {
        std::vector<Tuv> all;
        for (int n = 0; n <= LMAX; n++)
            for (int t = n; t >= 0; t--)
                for (int u = n - t; u >= 0; u--) all.push_back({t, u, n - t - u});
        for (size_t i = 0; i < all.size(); i++) pos[all[i].t][all[i].u][all[i].v] = (int)i;
        for (int L = 0; L <= LMAX; L++)
            for (auto& x : all)
                if (x.t + x.u + x.v <= L) tuv[L].push_back(x);
        for (int m = 1; m <= LMAX; m++)
            for (size_t i = 1; i < tuv[m].size(); i++) {
                const Tuv x = tuv[m][i];
                Step s{};
                s.tgt = (int)i;
                if (x.v > 0) {
                    s.a = pos[x.t][x.u][x.v - 1], s.b = x.v > 1 ? pos[x.t][x.u][x.v - 2] : 0;
                    s.axis = 2, s.coef = x.v - 1;
                } else if (x.u > 0) {
                    s.a = pos[x.t][x.u - 1][0], s.b = x.u > 1 ? pos[x.t][x.u - 2][0] : 0;
                    s.axis = 1, s.coef = x.u - 1;
                } else {
                    s.a = pos[x.t - 1][0][0], s.b = x.t > 1 ? pos[x.t - 2][0][0] : 0;
                    s.axis = 0, s.coef = x.t - 1;
                }
                plan[m].push_back(s);
            }
        for (int l = 0; l <= LMAX / 2 + 1; l++)
            for (int lx = l; lx >= 0; lx--)
                for (int lz = 0; lz <= l - lx; lz++) {
                    comps[l].push_back(lx), comps[l].push_back(l - lx - lz), comps[l].push_back(lz);
                }
    }
};

const Tables& tables() {
    static const Tables t;
    return t;
}

inline int ncart(int l) { return (l + 1) * (l + 2) / 2; }
constexpr int nherm(int L) { return (L + 1) * (L + 2) * (L + 3) / 6; }

// R_{tuv}(alpha, X, Y, Z) for t+u+v <= L, times pref, into r (length nherm(L)).
void hermite_r(int L, double alpha, const double* xyz, double pref, double* r) {
    const Tables& T = tables();
    double f[LMAX + 1];
    boys(L, alpha * (xyz[0] * xyz[0] + xyz[1] * xyz[1] + xyz[2] * xyz[2]), f);
    double buf[2][nherm(LMAX)];
    double* cur = buf[0];
    double* nxt = buf[1];
    const double m2a = -2.0 * alpha;
    double pw[LMAX + 1];
    pw[0] = 1.0;
    for (int n = 1; n <= L; n++) pw[n] = pw[n - 1] * m2a;
    cur[0] = pw[L] * f[L];
    for (int n = L - 1; n >= 0; n--) {
        const int m = L - n;
        nxt[0] = pw[n] * f[n];
        for (const auto& s : T.plan[m]) nxt[s.tgt] = s.coef * cur[s.b] + xyz[s.axis] * cur[s.a];
        std::swap(cur, nxt);
    }
    const int nh = nherm(L);
    for (int i = 0; i < nh; i++) r[i] = cur[i] * pref;
}

// ------------------------------------------------------------------ shells and pairs

struct Shell {
    int l, n;
    const double* exps;
    const double* coefs;
    const double* center;
    const double* scale;     // one factor per Cartesian component
};

// Hermite coefficients of one primitive pair: E[ca*ncb+cb][h] over tuv of la+lb, times K c_a c_b.
struct Prim {
    double p, P[3];
    std::vector<double> E;
};

struct Pair {
    int la, lb, nca, ncb, L, nh;
    std::vector<Prim> prims;
};

void hermite_e1(int la, int lb, double p, double xpa, double xpb, double* e) {
    // e[(i*(lb+1)+j)*(la+lb+2) + t]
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

Pair make_pair(const Shell& a, const Shell& b) {
    const Tables& T = tables();
    Pair pr;
    pr.la = a.l, pr.lb = b.l, pr.nca = ncart(a.l), pr.ncb = ncart(b.l);
    pr.L = a.l + b.l, pr.nh = nherm(pr.L);
    const int W = pr.L + 2;
    std::vector<double> ex((a.l + 1) * (b.l + 1) * W), ey(ex.size()), ez(ex.size());
    double ab2 = 0;
    for (int k = 0; k < 3; k++) ab2 += (a.center[k] - b.center[k]) * (a.center[k] - b.center[k]);
    const int* ca = T.comps[a.l].data();
    const int* cb = T.comps[b.l].data();
    for (int i = 0; i < a.n; i++)
        for (int j = 0; j < b.n; j++) {
            Prim q;
            const double ea = a.exps[i], eb = b.exps[j], p = ea + eb;
            q.p = p;
            double pa[3], pb[3];
            for (int k = 0; k < 3; k++) {
                q.P[k] = (ea * a.center[k] + eb * b.center[k]) / p;
                pa[k] = q.P[k] - a.center[k], pb[k] = q.P[k] - b.center[k];
            }
            const double K = std::exp(-ea * eb / p * ab2) * a.coefs[i] * b.coefs[j];
            hermite_e1(a.l, b.l, p, pa[0], pb[0], ex.data());
            hermite_e1(a.l, b.l, p, pa[1], pb[1], ey.data());
            hermite_e1(a.l, b.l, p, pa[2], pb[2], ez.data());
            q.E.assign((size_t)pr.nca * pr.ncb * pr.nh, 0.0);
            for (int x = 0; x < pr.nca; x++)
                for (int y = 0; y < pr.ncb; y++) {
                    const int* u = ca + 3 * x;
                    const int* v = cb + 3 * y;
                    const double s = K * a.scale[x] * b.scale[y];
                    double* dst = q.E.data() + ((size_t)x * pr.ncb + y) * pr.nh;
                    for (int t = 0; t <= u[0] + v[0]; t++) {
                        const double et = ex[(u[0] * (b.l + 1) + v[0]) * W + t] * s;
                        for (int uu = 0; uu <= u[1] + v[1]; uu++) {
                            const double eu = et * ey[(u[1] * (b.l + 1) + v[1]) * W + uu];
                            for (int vv = 0; vv <= u[2] + v[2]; vv++)
                                dst[T.pos[t][uu][vv]] = eu * ez[(u[2] * (b.l + 1) + v[2]) * W + vv];
                        }
                    }
                }
            pr.prims.push_back(std::move(q));
        }
    return pr;
}

// (ab|cd) for two pairs: out[(ca*ncb+cb)*(ncc*ncd) + cc*ncd+cd].
void quartet(const Pair& x, const Pair& y, double* out, std::vector<double>& work) {
    const Tables& T = tables();
    const int L = x.L + y.L;
    const int nh1 = x.nh, nh2 = y.nh, nab = x.nca * x.ncb, ncd = y.nca * y.ncb;
    const int nr = nherm(L);
    work.resize((size_t)nr + (size_t)nh1 * ncd + nh2);
    double* r = work.data();
    double* W = r + nr;
    double* sgn = W + (size_t)nh1 * ncd;
    const auto& list2 = T.tuv[y.L];
    for (int h = 0; h < nh2; h++) sgn[h] = ((list2[h].t + list2[h].u + list2[h].v) & 1) ? -1.0 : 1.0;
    std::fill(out, out + (size_t)nab * ncd, 0.0);
    const auto& list1 = T.tuv[x.L];
    for (const Prim& pa : x.prims) {
        std::fill(W, W + (size_t)nh1 * ncd, 0.0);
        for (const Prim& pc : y.prims) {
            const double p = pa.p, q = pc.p;
            const double alpha = p * q / (p + q);
            const double pref = 2.0 * std::pow(PI, 2.5) / (p * q * std::sqrt(p + q));
            const double d[3] = {pa.P[0] - pc.P[0], pa.P[1] - pc.P[1], pa.P[2] - pc.P[2]};
            hermite_r(L, alpha, d, pref, r);
            for (int h1 = 0; h1 < nh1; h1++) {
                const Tuv a = list1[h1];
                double* w = W + (size_t)h1 * ncd;
                for (int h2 = 0; h2 < nh2; h2++) {
                    const Tuv b = list2[h2];
                    const double rv = sgn[h2] * r[T.pos[a.t + b.t][a.u + b.u][a.v + b.v]];
                    if (rv == 0.0) continue;
                    const double* e = pc.E.data() + h2;
                    for (int k = 0; k < ncd; k++) w[k] += e[(size_t)k * nh2] * rv;
                }
            }
        }
        for (int ab = 0; ab < nab; ab++) {
            const double* e = pa.E.data() + (size_t)ab * nh1;
            double* o = out + (size_t)ab * ncd;
            for (int h1 = 0; h1 < nh1; h1++) {
                const double ev = e[h1];
                if (ev == 0.0) continue;
                const double* w = W + (size_t)h1 * ncd;
                for (int k = 0; k < ncd; k++) o[k] += ev * w[k];
            }
        }
    }
}

template <class F>
void parallel(int64_t tasks, int threads, F fn) {
    std::atomic<int64_t> next{0};
    auto body = [&](int id) {
        for (int64_t i; (i = next.fetch_add(1)) < tasks;) fn(i, id);
    };
    if (threads <= 1 || tasks <= 1) {
        body(0);
        return;
    }
    if (threads > tasks) threads = (int)tasks;
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; t++) pool.emplace_back(body, t);
    body(0);
    for (auto& th : pool) th.join();
}

struct Input {
    std::vector<Shell> shells;
    std::vector<int64_t> off;
};

Input unpack(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
             const double* exps, const double* coefs, const double* centers,
             const double* scales, const int64_t* cart_off) {
    Input in;
    for (int i = 0; i < nshell; i++) {
        in.shells.push_back({l[i], nprim[i], exps + prim_off[i], coefs + prim_off[i],
                             centers + 3 * i, scales + cart_off[i]});
        in.off.push_back(cart_off[i]);
    }
    in.off.push_back(cart_off[nshell]);
    return in;
}

const double ONES[64] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

}  // namespace

EXPORT int ab_abi() { return ABI; }

EXPORT int ab_eri_tensor(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                         const double* exps, const double* coefs, const double* centers,
                         const double* scales, const int64_t* cart_off, double* out,
                         double screen, int threads) {
    for (int i = 0; i < nshell; i++)
        if (4 * l[i] > LMAX || l[i] < 0) return 1;
    const Input in = unpack(nshell, l, nprim, prim_off, exps, coefs, centers, scales, cart_off);
    const int64_t n = in.off[nshell];
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < nshell; i++)
        for (int j = 0; j <= i; j++) pairs.push_back({i, j});
    const int64_t np = (int64_t)pairs.size();
    std::vector<Pair> pd(np);
    std::vector<double> q(np);
    parallel(np, threads, [&](int64_t k, int) {
        pd[k] = make_pair(in.shells[pairs[k].first], in.shells[pairs[k].second]);
        std::vector<double> blk((size_t)pd[k].nca * pd[k].ncb * pd[k].nca * pd[k].ncb), work;
        quartet(pd[k], pd[k], blk.data(), work);
        const int m = pd[k].nca * pd[k].ncb;
        double mx = 0;
        for (int a = 0; a < m; a++) mx = std::max(mx, std::fabs(blk[(size_t)a * m + a]));
        q[k] = std::sqrt(mx);
    });
    auto put = [&](int64_t a, int64_t b, int64_t c, int64_t d, double v) {
        out[((a * n + b) * n + c) * n + d] = v;
    };
    parallel(np, threads, [&](int64_t k, int) {
        std::vector<double> blk, work;
        const int i = pairs[k].first, j = pairs[k].second;
        const Pair& x = pd[k];
        for (int64_t m = 0; m <= k; m++) {
            if (q[k] * q[m] < screen) continue;
            const int c = pairs[m].first, d = pairs[m].second;
            const Pair& y = pd[m];
            blk.resize((size_t)x.nca * x.ncb * y.nca * y.ncb);
            quartet(x, y, blk.data(), work);
            for (int a = 0; a < x.nca; a++)
                for (int b = 0; b < x.ncb; b++)
                    for (int e = 0; e < y.nca; e++)
                        for (int f = 0; f < y.ncb; f++) {
                            const double v = blk[(((size_t)a * x.ncb + b) * y.nca + e) * y.ncb + f];
                            const int64_t A = in.off[i] + a, B = in.off[j] + b;
                            const int64_t C = in.off[c] + e, D = in.off[d] + f;
                            put(A, B, C, D, v), put(B, A, C, D, v), put(A, B, D, C, v), put(B, A, D, C, v);
                            put(C, D, A, B, v), put(D, C, A, B, v), put(C, D, B, A, v), put(D, C, B, A, v);
                        }
        }
    });
    return 0;
}

// Gradient of E2 = 1/2 sum P_ab P_cd (ab|cd) - kx/2 sum_s P^s_ac P^s_bd (ab|cd) over all
// Cartesian functions; grad has natom*3 entries and is overwritten.
EXPORT int ab_eri_gradient(int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
                           const double* exps, const double* coefs, const double* centers,
                           const double* scales, const int64_t* cart_off, const int32_t* atom,
                           int natom, const double* P, const double* Pa, const double* Pb,
                           double kx, double* grad, int threads) {
    for (int i = 0; i < nshell; i++)
        if (4 * l[i] + 1 > LMAX || l[i] < 0) return 1;
    const Input in = unpack(nshell, l, nprim, prim_off, exps, coefs, centers, scales, cart_off);
    const int64_t n = in.off[nshell];
    const Tables& T = tables();
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < nshell; i++)
        for (int j = 0; j <= i; j++) pairs.push_back({i, j});
    std::vector<Pair> pd(pairs.size());
    parallel((int64_t)pairs.size(), threads, [&](int64_t k, int) {
        pd[k] = make_pair(in.shells[pairs[k].first], in.shells[pairs[k].second]);
    });
    if (threads < 1) threads = 1;
    std::vector<double> acc((size_t)threads * natom * 3, 0.0);
    std::vector<std::vector<double>> c2(nshell);    // 2 a c for the raised shells
    for (int i = 0; i < nshell; i++)
        for (int k = 0; k < in.shells[i].n; k++) c2[i].push_back(2.0 * in.shells[i].exps[k] * in.shells[i].coefs[k]);
    const int64_t tasks = (int64_t)nshell * nshell;
    parallel(tasks, threads, [&](int64_t task, int id) {
        const int i = (int)(task / nshell), j = (int)(task % nshell);
        const Shell& a = in.shells[i];
        const Shell up{a.l + 1, a.n, a.exps, c2[i].data(), a.center, ONES};
        const Shell dn{a.l - 1, a.n, a.exps, a.coefs, a.center, ONES};
        const Pair xu = make_pair(up, in.shells[j]);
        Pair xd;
        if (a.l > 0) xd = make_pair(dn, in.shells[j]);
        const int na = ncart(a.l), nb = ncart(in.shells[j].l), nau = ncart(a.l + 1);
        const int nad = a.l > 0 ? ncart(a.l - 1) : 0;
        const int* ca = T.comps[a.l].data();
        // index of the raised / lowered component in direction k
        std::vector<int> iu(3 * na), id_(3 * na);
        auto find = [&](int ll, int x, int y, int z) {
            const int* cc = T.comps[ll].data();
            for (int m = 0; m < ncart(ll); m++)
                if (cc[3 * m] == x && cc[3 * m + 1] == y && cc[3 * m + 2] == z) return m;
            return -1;
        };
        for (int c = 0; c < na; c++)
            for (int k = 0; k < 3; k++) {
                int v[3] = {ca[3 * c], ca[3 * c + 1], ca[3 * c + 2]};
                v[k]++;
                iu[3 * c + k] = find(a.l + 1, v[0], v[1], v[2]);
                v[k] -= 2;
                id_[3 * c + k] = v[k] >= 0 ? find(a.l - 1, v[0], v[1], v[2]) : -1;
            }
        std::vector<double> bu, bd, work;
        double g[3] = {0, 0, 0};
        for (size_t m = 0; m < pairs.size(); m++) {
            const int c = pairs[m].first, d = pairs[m].second;
            const Pair& y = pd[m];
            const int ncc = y.nca, ndd = y.ncb, nq = ncc * ndd;
            bu.resize((size_t)nau * nb * nq);
            quartet(xu, y, bu.data(), work);
            if (nad) {
                bd.resize((size_t)nad * nb * nq);
                quartet(xd, y, bd.data(), work);
            }
            const double w = c == d ? 1.0 : 2.0;
            for (int x = 0; x < na; x++) {
                const int64_t A = in.off[i] + x;
                const double norm = a.scale[x];
                for (int k = 0; k < 3; k++) {
                    const double* pu = bu.data() + (size_t)iu[3 * x + k] * nb * nq;
                    const int low = id_[3 * x + k];
                    const double* pl = low >= 0 ? bd.data() + (size_t)low * nb * nq : nullptr;
                    const double fl = -(double)ca[3 * x + k];
                    double t1 = 0, t2 = 0;
                    for (int b = 0; b < nb; b++) {
                        const int64_t B = in.off[j] + b;
                        const double pab = P[A * n + B];
                        for (int e = 0; e < ncc; e++) {
                            const int64_t C = in.off[c] + e;
                            for (int f = 0; f < ndd; f++) {
                                const int64_t D = in.off[d] + f;
                                const size_t at = ((size_t)b * ncc + e) * ndd + f;
                                double v = pu[at];
                                if (pl) v += fl * pl[at];
                                v *= norm;
                                if (v == 0.0) continue;
                                t1 += w * v * pab * P[C * n + D];
                                double ex = Pa[A * n + C] * Pa[B * n + D] + Pb[A * n + C] * Pb[B * n + D];
                                if (c != d)
                                    ex += Pa[A * n + D] * Pa[B * n + C] + Pb[A * n + D] * Pb[B * n + C];
                                t2 += v * ex;
                            }
                        }
                    }
                    g[k] += 4.0 * (0.5 * t1 - 0.5 * kx * t2);
                }
            }
        }
        double* dst = acc.data() + ((size_t)id * natom + atom[i]) * 3;
        for (int k = 0; k < 3; k++) dst[k] += g[k];
    });
    std::fill(grad, grad + natom * 3, 0.0);
    for (int t = 0; t < threads; t++)
        for (int k = 0; k < natom * 3; k++) grad[k] += acc[(size_t)t * natom * 3 + k];
    return 0;
}
