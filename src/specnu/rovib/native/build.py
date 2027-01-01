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
      "/fp:precise", "/fp:contract-", "/Brepro", "/arch:AVX2"]


def build(target: pathlib.Path = DLL) -> pathlib.Path:
    """Compile and link rovib.cpp into `target` and return its path."""
    if sys.platform != "win32" or platform.machine().upper() != "AMD64":
        raise BuildError("The rovibrational kernels are for Windows on x64 only; specnu uses numpy instead.")
    bat = find_vcvars()
    print(f"Using {bat}")
    env = tool_env(bat)
    with tempfile.TemporaryDirectory(prefix="specnu-rovib-") as tmp:
        run = tool_runner(env, tmp)
        run(*CL, "/Forovib.obj", HERE / "rovib.cpp")
        out = pathlib.Path(tmp, DLL.name)
        run("link", "/nologo", "/DLL", "/Brepro", "/INCREMENTAL:NO", "/OPT:REF", "/OPT:ICF",
            f"/OUT:{out}", "rovib.obj")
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
