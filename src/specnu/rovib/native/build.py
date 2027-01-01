"""Build the rovibrational kernels:  python -m specnu.rovib.native.build

Needs Windows x64 and the MSVC C++ tools; uses the same Visual Studio search as specnu.native.build.
Only specnu_rovib.dll is written next to this file.
"""
from __future__ import annotations

import pathlib
import platform
import sys
import tempfile

from ...native.build import BuildError, find_vcvars, install, tool_env, tool_runner

HERE = pathlib.Path(__file__).resolve().parent
DLL = HERE / "specnu_rovib.dll"
CL = ["cl", "/nologo", "/c", "/O2", "/MT", "/W4", "/WX", "/std:c++17", "/EHs-c-", "/GR-",
      "/fp:precise", "/fp:contract-", "/Brepro"]


def build(target: pathlib.Path = DLL) -> pathlib.Path:
    """Compile and link the kernels into `target` and return its path."""
    if sys.platform != "win32" or platform.machine().upper() != "AMD64":
        raise BuildError("The rovibrational kernels are for Windows on x64 only; specnu uses numpy instead.")
    bat = find_vcvars()
    print(f"Using {bat}")
    env = tool_env(bat)
    with tempfile.TemporaryDirectory(prefix="specnu-rovib-") as tmp:
        run = tool_runner(env, tmp)
        shared = HERE.parents[1] / "native"
        run(*CL, "/arch:AVX2", "/Forovib.obj", HERE / "rovib.cpp")
        run(*CL, "/arch:AVX2", "/Foleaf.obj", shared / "leaf.cpp")
        # no AVX2 here: this part checks whether the CPU has it, and holds the thread pool
        run(*CL, "/Focpu.obj", HERE / "cpu.cpp")
        run(*CL, "/Fopool.obj", shared / "pool.cpp")
        out = pathlib.Path(tmp, DLL.name)
        run("link", "/nologo", "/DLL", "/Brepro", "/INCREMENTAL:NO", "/OPT:REF", "/OPT:ICF",
            f"/OUT:{out}", "rovib.obj", "leaf.obj", "cpu.obj", "pool.obj")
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
    from specnu.rovib import native
    i = native.info()
    if not i["available"]:
        print(f"BUILD FAILED: the new DLL is not usable here: {i['reason']}", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
