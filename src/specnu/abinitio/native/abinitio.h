// Shared parts of the ab initio kernels: shells, Hermite expansions of shell pairs, the Boys
// function and the Hermite Coulomb integrals for four primitive pairs at a time.
// The formulas are in specnu/abinitio/integrals.py, whose numbers this code reproduces.
#pragma once
#include <immintrin.h>
#include <malloc.h>
#include <atomic>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>
#include "../../native/leaf.h"
#include "../../native/pool.h"

#define EXPORT extern "C" __declspec(dllexport)

enum Status { OK = 0, UNSUPPORTED = 1, NO_MEMORY = 2, NO_AVX2 = 3 };

constexpr int LMAX = 24;                  // highest total Hermite order
constexpr double PI = 3.14159265358979323846;
inline constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }
inline constexpr int nherm(int L) { return (L + 1) * (L + 2) * (L + 3) / 6; }

// ---------------------------------------------------------------- memory and threads

template <class T>
struct Aligned {                          // allocator for 32-byte aligned vectors
    typedef T value_type;
    Aligned() = default;
    template <class U> Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) {
        void* p = _aligned_malloc(n * sizeof(T), 64);
        if (!p) throw std::bad_alloc();
        return (T*)p;
    }
    void deallocate(T* p, size_t) { _aligned_free(p); }
    template <class U> bool operator==(const Aligned<U>&) const { return true; }
    template <class U> bool operator!=(const Aligned<U>&) const { return false; }
};
typedef std::vector<double, Aligned<double>> Doubles;

// fn(i) for i < tasks on the pool. Throws bad_alloc if a task ran out of memory.
template <class F>
void parallel(int64_t tasks, int threads, const F& fn) {
    struct Context { const F& fn; std::atomic<bool> failed{false}; } c{fn};
    parallel_for([](void* p, int64_t i) {
        Context& c = *(Context*)p;
        if (c.failed.load(std::memory_order_relaxed)) return;
        try {
            c.fn(i);
        } catch (...) {
            c.failed = true;
        }
    }, &c, tasks, threads);
    if (c.failed) throw std::bad_alloc();
}

template <class F>
int guarded(const F& fn) {                // no exception may leave the DLL
    if (!cpu_ok()) return NO_AVX2;
    try {
        return fn();
    } catch (...) {
        return NO_MEMORY;
    }
}

// ---------------------------------------------------------------- tables

struct Tuv { int t, u, v; };

struct Tables {
    std::vector<Tuv> tuv;                 // (t,u,v) by total order; the first nherm(L) have t+u+v <= L
    int pos[LMAX + 1][LMAX + 1][LMAX + 1];
    struct Step { int a, b, axis; double coef; };
    std::vector<Step> step;               // R_i from R_a and R_b of the next auxiliary order
    std::vector<int> comps[LMAX / 2 + 2]; // Cartesian exponents (x, y, z) of each l
    Tables();
};
const Tables& tables();

// R_tuv(alpha, x) * pref for t+u+v <= L and four sets of arguments: r[i*4 + lane]. `work` has
// room for 8 * nherm(L) doubles. All aligned.
void hermite_r4(int L, __m256d alpha, __m256d x, __m256d y, __m256d z, __m256d pref, double* r,
                double* work);
// F_n(t), n <= nmax, for four arguments: f[n*4 + lane]
void boys4(int nmax, __m256d t, double* f);

// ---------------------------------------------------------------- shells and pairs

struct Shell {
    int l, n, nf;                         // angular momentum, primitives, functions
    const double *exps, *coefs, *center;
    const double* trans;                  // [nf][ncart(l)]: functions from the monomials
    int64_t off;                          // first function
};

// What the callers pass: nf and trans are null for normalised Cartesian functions, which then
// take the factors in `scales`.
struct Input {
    std::vector<Shell> shells;
    std::vector<double> store;
    int64_t n = 0;
    int lmax = 0;
};
bool unpack(Input& in, int nshell, const int32_t* l, const int32_t* nprim, const int64_t* prim_off,
            const double* exps, const double* coefs, const double* centers, const double* scales,
            const int64_t* cart_off, const int32_t* nf, const double* trans);

// E[i][j][t] of one coordinate for i <= la, j <= lb, as e[(i*(lb+1)+j)*(la+lb+2) + t].
void hermite_e1(int la, int lb, double p, double xpa, double xpb, double* e);

// All pairs of shells of the same (la, lb). The expansion coefficients of a primitive pair are
// stored without the elements that are 0 for every pair of the class: function `row` has the
// Hermite functions h[start[row] .. start[row+1]). With derivatives, the rows are
// [function][d/dAx, d/dAy, d/dAz, d/dBx, d/dBy, d/dBz].
struct PairClass {
    int la, lb, L, nh, nf, rows;
    std::vector<int> start, h;
    struct Pair { int i, j, first, count; double q; };     // q: Schwarz bound
    std::vector<Pair> pairs;
    std::vector<int> owner;               // pair of each primitive pair
    std::vector<double> p, P;             // exponent and centre [3]
    Doubles coef;                         // [primitive pair][nnz]
    Doubles coef4, p4, P4;                // four side by side: [group][nnz][4], [group][4], [group][3][4]
    int nnz() const { return (int)h.size(); }
    int groups() const { return (int)(p4.size() / 4); }
    // pair of a lane, or -1 for a lane that only fills up the last group
    int lane(int group, int k) const {
        const size_t at = (size_t)group * 4 + k;
        return at < owner.size() ? owner[at] : -1;
    }
};
// The classes of all pairs i >= j, with the derivatives of both centres if `deriv`.
std::vector<PairClass> make_classes(const Input& in, bool deriv, int threads);
