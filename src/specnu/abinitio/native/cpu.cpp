// Compiled for baseline x64 (no /arch flag), so that asking whether the CPU can run the AVX2
// part is safe on any processor.
#include <intrin.h>

extern "C" __declspec(dllexport) int ab_cpu_ok() {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    constexpr int need = 1 << 12 | 1 << 27 | 1 << 28;          // FMA, OSXSAVE, AVX
    if ((r[2] & need) != need) return 0;
    if ((_xgetbv(0) & 6) != 6) return 0;                       // the OS saves xmm and ymm
    __cpuidex(r, 7, 0);
    return (r[1] & 1 << 5) != 0;                               // AVX2
}
