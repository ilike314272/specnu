// Runtime part of the native kernels: CPU check, core topology, thread pool, large pages and
// the exported C functions. Compiled for baseline x64 so that loading the DLL and asking it
// whether it can run is safe on any CPU. There is deliberately no DllMain.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <atomic>
#include <intrin.h>
#include <stdio.h>
#include <string.h>
#include "kernels.h"

#define EXPORT extern "C" __declspec(dllexport)

// ---------------------------------------------------------------- CPU

bool cpu_ok() {
    static const bool ok = [] {
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        constexpr int need = 1 << 12 | 1 << 27 | 1 << 28;         // FMA, OSXSAVE, AVX
        if ((r[2] & need) != need) return false;
        if ((_xgetbv(0) & 6) != 6) return false;                  // the OS saves xmm and ymm
        __cpuidex(r, 7, 0);
        return (r[1] & 1 << 5) != 0;                              // AVX2
    }();
    return ok;
}

namespace {

// Cores this process may use, split by efficiency class. One processor group only.
struct Topology {
    int p_cores = 0, e_cores = 0, logical = 0;
    DWORD_PTR p_mask = 0, e_mask = 0;
    Topology() {
        DWORD_PTR allowed = 0, system = 0;
        GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system);
        PROCESSOR_NUMBER here;
        GetCurrentProcessorNumberEx(&here);
        alignas(8) static char buffer[65536];
        DWORD size = sizeof buffer;
        typedef SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX Info;
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (Info*)buffer, &size)) {
            int top = 0;
            for (int pass = 0; pass < 2; pass++)
                for (DWORD at = 0; at < size; at += ((Info*)(buffer + at))->Size) {
                    const PROCESSOR_RELATIONSHIP& core = ((Info*)(buffer + at))->Processor;
                    const DWORD_PTR mask = core.GroupMask[0].Mask & allowed;
                    if (core.GroupMask[0].Group != here.Group || !mask) continue;
                    if (pass == 0) {
                        if (core.EfficiencyClass > top) top = core.EfficiencyClass;
                        logical += (int)__popcnt64(mask);
                    } else if (core.EfficiencyClass == top) {
                        p_cores++, p_mask |= mask;
                    } else {
                        e_cores++, e_mask |= mask;
                    }
                }
        }
        if (!p_cores) p_cores = logical = 1, p_mask = allowed;
    }
};

const Topology& topology() {
    static const Topology t;
    return t;
}

// ---------------------------------------------------------------- thread pool
// Jobs live on the caller's stack and are linked into a list. The caller always works on its
// own job, so a job finishes even if no worker could be started, and several callers can run
// jobs at the same time. Each worker holds a reference to the DLL, so FreeLibrary cannot unmap
// code that a worker is running; specnu_shutdown() stops the workers and drops the references.
// At process exit Windows ends the workers; nothing waits for them.

struct Work {
    TaskFn fn;
    void* ctx;
    int64_t total;
    std::atomic<int64_t> next{0};
    int helpers;                  // workers 0 .. helpers-1 may join
    int active = 0;               // workers inside, guarded by `lock`
    Work* link = nullptr;
    CONDITION_VARIABLE done = CONDITION_VARIABLE_INIT;
    void run() {
        for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < total;) fn(ctx, i);
    }
};

constexpr int MAX_WORKERS = 63;
SRWLOCK lock = SRWLOCK_INIT;      // guards jobs, stopping and Work::active
SRWLOCK life = SRWLOCK_INIT;      // guards workers and worker_count; taken before `lock`
CONDITION_VARIABLE wake = CONDITION_VARIABLE_INIT;
Work* jobs = nullptr;
bool stopping = false;
HANDLE workers[MAX_WORKERS];
std::atomic<int> worker_count{0};

DWORD WINAPI worker_main(void* arg) {
    const int index = (int)(intptr_t)arg;
    const Topology& t = topology();
    // The caller is taken to be on a P-core, so the first p_cores-1 workers fill the others,
    // then come the E-cores, then the second hardware threads.
    const bool e_core = index >= t.p_cores - 1 && index < t.p_cores - 1 + t.e_cores;
    SetThreadAffinityMask(GetCurrentThread(), e_core ? t.e_mask : t.p_mask);
    AcquireSRWLockExclusive(&lock);
    while (!stopping) {
        Work* w = jobs;
        while (w && (index >= w->helpers || w->next.load(std::memory_order_relaxed) >= w->total)) w = w->link;
        if (!w) {
            SleepConditionVariableSRW(&wake, &lock, INFINITE, 0);
            continue;
        }
        w->active++;
        ReleaseSRWLockExclusive(&lock);
        w->run();
        AcquireSRWLockExclusive(&lock);
        if (--w->active == 0) WakeAllConditionVariable(&w->done);      // w dies after we unlock
    }
    ReleaseSRWLockExclusive(&lock);
    HMODULE self;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&worker_main, &self);
    FreeLibraryAndExitThread(self, 0);
}

void start_workers(int count) {
    if (worker_count.load(std::memory_order_acquire) >= count) return;
    AcquireSRWLockExclusive(&life);
    while (worker_count < count) {
        HMODULE self;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, (LPCWSTR)&worker_main, &self)) break;
        HANDLE h = CreateThread(nullptr, 2 << 20, worker_main, (void*)(intptr_t)worker_count.load(),
                                STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
        if (!h) {
            FreeLibrary(self);
            break;
        }
        workers[worker_count] = h;
        worker_count++;
    }
    ReleaseSRWLockExclusive(&life);
}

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

int p_core_threads() { return topology().p_cores; }

void parallel_for(TaskFn fn, void* ctx, int64_t tasks, int threads) {
    const int limit = topology().logical < MAX_WORKERS ? topology().logical : MAX_WORKERS;
    if (threads > limit) threads = limit;
    if (threads > tasks) threads = (int)tasks;
    if (threads <= 1) {
        for (int64_t i = 0; i < tasks; i++) fn(ctx, i);
        return;
    }
    start_workers(threads - 1);
    Work work{fn, ctx, tasks};
    work.helpers = threads - 1;
    AcquireSRWLockExclusive(&lock);
    work.link = jobs;
    jobs = &work;
    ReleaseSRWLockExclusive(&lock);
    WakeAllConditionVariable(&wake);
    work.run();
    AcquireSRWLockExclusive(&lock);
    Work** p = &jobs;
    while (*p != &work) p = &(*p)->link;
    *p = work.link;
    while (work.active) SleepConditionVariableSRW(&work.done, &lock, INFINITE, 0);
    ReleaseSRWLockExclusive(&lock);
}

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
EXPORT void specnu_shutdown() {
    AcquireSRWLockExclusive(&life);
    AcquireSRWLockExclusive(&lock);
    stopping = true;
    ReleaseSRWLockExclusive(&lock);
    WakeAllConditionVariable(&wake);
    for (int i = 0; i < worker_count; i++) {
        WaitForSingleObject(workers[i], INFINITE);
        CloseHandle(workers[i]);
    }
    worker_count = 0;
    AcquireSRWLockExclusive(&lock);
    stopping = false;
    ReleaseSRWLockExclusive(&lock);
    ReleaseSRWLockExclusive(&life);
}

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
    const Topology& t = topology();
    const LargePages lp = large_pages();
    snprintf(text, size,
             "compiler=MSVC %d\nthreads=%d\np_cores=%d\ne_cores=%d\nlogical=%d\npool_running=%d\n"
             "large_pages=%d\nlarge_pages_reason=%s\n",
             _MSC_FULL_VER, t.p_cores, t.p_cores, t.e_cores, t.logical, worker_count.load(),
             lp == LP_ACTIVE, why[lp]);
}
