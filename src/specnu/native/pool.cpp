// CPU check, core topology and thread pool, shared by the DLLs of specnu: each one compiles this file
// and so has its own pool, whose threads sleep when there is nothing to do. Compiled for baseline
// x64, so that loading a DLL and asking it whether it can run is safe on any CPU. There is
// deliberately no DllMain.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <atomic>
#include <intrin.h>
#include "pool.h"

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
// code that a worker is running; stop_pool() stops the workers and drops the references.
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

}  // namespace

int p_core_threads() { return topology().p_cores; }
int e_core_threads() { return topology().e_cores; }
int logical_threads() { return topology().logical; }
int pool_size() { return worker_count.load(); }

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

// Never call this from DllMain.
void stop_pool() {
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
