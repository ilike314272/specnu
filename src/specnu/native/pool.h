// CPU check and thread pool, see pool.cpp. Used by all DLLs of specnu.
#pragma once
#include <stdint.h>

bool cpu_ok();                                              // AVX2 + FMA, enabled by the OS
typedef void (*TaskFn)(void* ctx, int64_t index);
// Runs fn(ctx, 0..tasks-1) on the calling thread plus up to threads-1 pool workers: first on the
// P-cores, then the E-cores, then the second hardware threads. fn must not throw.
void parallel_for(TaskFn fn, void* ctx, int64_t tasks, int threads);
void stop_pool();                                           // a later call starts it again
int p_core_threads();                                       // default thread count
int e_core_threads();
int logical_threads();
int pool_size();                                            // workers that exist now
