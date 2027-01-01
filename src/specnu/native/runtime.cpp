// Runtime part of the native kernels: large pages and the exported C functions. The CPU check and
// the thread pool are in pool.cpp. Compiled for baseline x64 so that loading the DLL and asking it
// whether it can run is safe on any CPU. There is deliberately no DllMain.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include "kernels.h"

#define EXPORT extern "C" __declspec(dllexport)

namespace {

// ---------------------------------------------------------------- large pages

enum LargePages { LP_ACTIVE, LP_NO_SUPPORT, LP_NOT_HELD, LP_NOT_ENABLED };

// Enables SeLockMemoryPrivilege for this process if the account already holds it.
LargePages large_pages() {
    static const LargePages state = [] {
        if (!GetLargePageMinimum()) return LP_NO_SUPPORT;
        HANDLE token;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_ADJUST_PRIVILEGES, &token))
            return LP_NOT_ENABLED;
        LargePages result = LP_NOT_HELD;
        TOKEN_PRIVILEGES want = {1};
        alignas(8) char buffer[4096];
        DWORD size;
        if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &want.Privileges[0].Luid) &&
            GetTokenInformation(token, TokenPrivileges, buffer, sizeof buffer, &size)) {
            const TOKEN_PRIVILEGES* have = (const TOKEN_PRIVILEGES*)buffer;
            for (DWORD i = 0; i < have->PrivilegeCount; i++)
                if (!memcmp(&have->Privileges[i].Luid, &want.Privileges[0].Luid, sizeof(LUID))) {
                    want.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
                    result = AdjustTokenPrivileges(token, FALSE, &want, 0, nullptr, nullptr) &&
                             GetLastError() == ERROR_SUCCESS ? LP_ACTIVE : LP_NOT_ENABLED;
                }
        }
        CloseHandle(token);
        return result;
    }();
    return state;
}

}  // namespace

// ---------------------------------------------------------------- exports

EXPORT int specnu_abi() { return SPECNU_ABI; }

EXPORT int specnu_cpu_ok() { return cpu_ok(); }

// threads: 0 = automatic, 1 = calling thread only. Adds to out.
EXPORT int specnu_voigt_sum(double x0, double dx, int64_t n, const double* freq,
                            const double* intensity, int64_t m, double doppler, double lorentz,
                            double* out, int threads, int options) {
    if (!cpu_ok()) return NO_AVX2;
    if (n < 0 || m < 0 || !(doppler >= 0) || !(lorentz >= 0) || !(doppler + lorentz > 0)) return BAD_ARGUMENT;
    return voigt_sum_avx2(x0, dx, n, freq, intensity, m, doppler, lorentz, out, threads, options);
}

EXPORT int specnu_voigt_lines(double x0, double dx, int64_t n, const double* freq,
                              const double* intensity, const double* lorentz, int64_t m, double doppler,
                              double* out, int threads, int options) {
    if (!cpu_ok()) return NO_AVX2;
    if (n < 0 || m < 0 || !(doppler >= 0)) return BAD_ARGUMENT;
    return voigt_lines_avx2(x0, dx, n, freq, intensity, lorentz, m, doppler, out, threads, options);
}

EXPORT int specnu_minmax(const double* y, int64_t n, int64_t bins, double* lo, double* hi,
                         int threads, int options) {
    if (!cpu_ok()) return NO_AVX2;
    if (n < 1 || bins < 1) return BAD_ARGUMENT;
    minmax_avx2(y, n, bins, lo, hi, threads, options);
    return OK;
}

EXPORT int specnu_lines(const Vectors* lower, const Vectors* upper, const Pair* pairs, int64_t n_pairs,
                        const Term* terms, double origin, double kt, double cutoff, double noise,
                        int64_t max_lines, int threads, int options, Lines** out, int64_t* count,
                        double* best) {
    *out = nullptr;
    if (!cpu_ok()) return NO_AVX2;
    if (n_pairs < 0 || !(kt > 0) || !(cutoff >= 0)) return BAD_ARGUMENT;
    return lines_avx2(lower, upper, pairs, n_pairs, terms, origin, kt, cutoff, noise, max_lines,
                      threads ? threads : p_core_threads(), options, out, count, best);
}

EXPORT void specnu_lines_copy(const Lines* r, double* freq, double* intensity, int32_t* pair,
                              int32_t* lower, int32_t* upper) {
    lines_copy(r, freq, intensity, pair, lower, upper);
}

EXPORT void specnu_lines_free(Lines* r) { lines_free(r); }

EXPORT int specnu_blocks(const Block* blocks, int64_t count, void* dsyevd, void* zheevd, int threads) {
    if (!cpu_ok()) return NO_AVX2;
    if (count < 0 || !dsyevd || !zheevd) return BAD_ARGUMENT;
    return blocks_avx2(blocks, count, dsyevd, zheevd, threads ? threads : p_core_threads());
}

EXPORT int specnu_sinkhorn(const double* a, int64_t m, const double* b, int64_t n, double r, int k,
                           int iterations, double tol, double* loss, int threads) {
    if (!cpu_ok()) return NO_AVX2;
    if (m < 0 || n < 1 || !(r >= 0 && r < 1) || k < 1 || k > 10 || iterations < 1) return BAD_ARGUMENT;
    return sinkhorn_avx2(a, m, b, n, r, k, iterations, tol, loss, threads ? threads : p_core_threads());
}

EXPORT int specnu_batch(const BatchState* lower, const BatchState* upper, const Pair* pairs, int64_t n_pairs,
                        const Term* terms, const double* term_weight, int64_t n_terms, const double* trials,
                        int64_t m, int64_t stride, double strength, double cutoff, double noise,
                        int64_t max_lines, double x0, double dx, int64_t n, const int64_t* second,
                        void* dsyevd, void* zheevd, double* out, int32_t* status, double* log_q,
                        int threads) {
    if (!cpu_ok()) return NO_AVX2;
    if (m < 0 || n < 0 || n_pairs < 0 || !dsyevd || !zheevd) return BAD_ARGUMENT;
    batch_avx2(lower, upper, pairs, n_pairs, terms, term_weight, n_terms, trials, m, stride, strength, cutoff,
               noise, max_lines, x0, dx, n, second, dsyevd, zheevd, out, status, log_q, threads ? threads : p_core_threads());
    return OK;
}

// Stops the pool; a later call starts it again. Never call this from DllMain.
EXPORT void specnu_shutdown() { stop_pool(); }

// Zeroed memory, on large pages if this process may use them. *large tells which it was.
EXPORT void* specnu_alloc(size_t bytes, int* large) {
    *large = 0;
    if (large_pages() == LP_ACTIVE) {
        const size_t page = GetLargePageMinimum();
        if (bytes > SIZE_MAX - page) return nullptr;
        void* p = VirtualAlloc(nullptr, (bytes + page - 1) / page * page,
                               MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p) {
            *large = 1;
            return p;
        }
    }
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

EXPORT void specnu_free(void* p) { VirtualFree(p, 0, MEM_RELEASE); }

// "key=value" lines.
EXPORT void specnu_info(char* text, size_t size) {
    static const char* const why[] = {
        "active: SeLockMemoryPrivilege is held and enabled", "not supported by this system",
        "this account does not hold SeLockMemoryPrivilege",
        "SeLockMemoryPrivilege could not be enabled"};
    const LargePages lp = large_pages();
    snprintf(text, size,
             "compiler=MSVC %d\nthreads=%d\np_cores=%d\ne_cores=%d\nlogical=%d\npool_running=%d\n"
             "large_pages=%d\nlarge_pages_reason=%s\n",
             _MSC_FULL_VER, p_core_threads(), p_core_threads(), e_core_threads(), logical_threads(), pool_size(),
             lp == LP_ACTIVE, why[lp]);
}
