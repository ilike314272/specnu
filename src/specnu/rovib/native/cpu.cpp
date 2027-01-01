// Compiled for baseline x64 (no /arch flag), so that asking whether the CPU can run the AVX2
// part is safe on any processor.
#include "../../native/pool.h"

extern "C" __declspec(dllexport) int rovib_cpu_ok() { return cpu_ok(); }
