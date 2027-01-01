"""Build the ab initio kernel:  python -m specnu.abinitio.native.build

Needs Windows x64 and the MSVC C++ tools. It finds them the same way as
``python -m specnu.native.build`` (whose helper functions it reuses) and writes only
``specnu_abinitio.dll`` next to this file. Intermediates go to a temporary folder.
"""
from __future__ import annotations

import pathlib
import platform
import sys
import tempfile

from specnu.native.build import BuildError, find_vcvars, install, tool_env, tool_runner

HERE = pathlib.Path(__file__).resolve().parent
DLL = HERE / "specnu_abinitio.dll"
CL = ["cl", "/nologo", "/c", "/O2", "/MT", "/W4", "/WX", "/std:c++17", "/EHsc", "/GR-", "/fp:precise",
      "/Brepro"]


def build(target: pathlib.Path = DLL) -> pathlib.Path:
    """Compile and link the kernels into `target` and return its path."""
    if sys.platform != "win32" or platform.machine().upper() != "AMD64":
        raise BuildError("The ab initio kernel is for Windows on x64 only; "
                         "specnu.abinitio uses numpy instead.")
    bat = find_vcvars()
    print(f"Using {bat}")
    env = tool_env(bat)
    with tempfile.TemporaryDirectory(prefix="specnu-abinitio-") as tmp:
        run = tool_runner(env, tmp)
        shared = HERE.parents[1] / "native"
        for name in ("abinitio", "eri", "one", "matrix", "grid"):
            run(*CL, "/arch:AVX2", f"/Fo{name}.obj", HERE / f"{name}.cpp")
        run(*CL, "/arch:AVX2", "/Foleaf.obj", shared / "leaf.cpp")
        # no AVX2 here: this part checks whether the CPU has it, and holds the thread pool
        run(*CL, "/Focpu.obj", HERE / "cpu.cpp")
        run(*CL, "/Fopool.obj", shared / "pool.cpp")
        out = pathlib.Path(tmp, DLL.name)
        run("link", "/nologo", "/DLL", "/Brepro", "/INCREMENTAL:NO", "/OPT:REF", "/OPT:ICF",
            f"/OUT:{out}", "abinitio.obj", "eri.obj", "one.obj", "matrix.obj", "grid.obj", "leaf.obj",
            "cpu.obj", "pool.obj")
        install(out, target)
    return target


def main() -> int:
    """Build, then check that the new DLL loads; 0 on success."""
    try:
        target = build()
    except BuildError as e:
        print(f"BUILD FAILED: {e}", file=sys.stderr)
        return 1
    print(f"Built {target} ({target.stat().st_size / 1024:.0f} KB)")
    from specnu.abinitio import native
    if not native.available():
        print(f"BUILD FAILED: the new DLL is not usable here: {native.reason()}",
              file=sys.stderr)
        return 1
    print(f"OK: {native.threads()} threads")
    return 0


if __name__ == "__main__":
    sys.exit(main())
