"""Build the native kernels:  python -m specnu.native.build

Needs Windows x64 and the MSVC C++ tools (cl, ml64, link). Intermediates go to a temporary
folder; only specnu_native.dll is written next to this file.
"""
from __future__ import annotations

import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable

HERE = pathlib.Path(__file__).resolve().parent
DLL = HERE / "specnu_native.dll"
VCVARS = pathlib.Path("VC", "Auxiliary", "Build", "vcvars64.bat")
FALLBACK = [r"C:\Program Files\Microsoft Visual Studio\18\Insiders",
            r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"]
CL = ["cl", "/nologo", "/c", "/O2", "/MT", "/W4", "/WX", "/std:c++17", "/EHs-c-", "/GR-",
      "/fp:precise", "/Brepro"]


class BuildError(Exception):
    """The DLL could not be built; the message says why."""


def find_vcvars() -> pathlib.Path:
    """vcvars64.bat of the newest Visual Studio that has the C++ tools."""
    roots = []
    base = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = pathlib.Path(base, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if vswhere.is_file():
        r = subprocess.run([vswhere, "-products", "*", "-prerelease", "-sort", "-utf8",
                            "-property", "installationPath"], capture_output=True, encoding="utf-8")
        roots = r.stdout.splitlines()
    for root in roots + FALLBACK:
        if (bat := pathlib.Path(root) / VCVARS).is_file():
            return bat
    raise BuildError("No Visual Studio with the C++ x64 tools was found. Install the "
                     "\"Desktop development with C++\" workload or the Build Tools.")


def tool_env(bat: pathlib.Path) -> dict[str, str]:
    """The environment that vcvars64.bat sets up."""
    r = subprocess.run(f'cmd /d /s /c ""{bat}" >nul && set"', capture_output=True,
                       encoding="mbcs", errors="replace")
    env = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line[1:])
    if r.returncode or not any(k.upper() == "VCTOOLSINSTALLDIR" for k in env):
        raise BuildError(f"{bat} failed:\n{r.stdout[-2000:]}{r.stderr}")
    return env


def tool_runner(env: dict[str, str], cwd) -> Callable[..., None]:
    """A function run(tool, *arguments) that runs a Visual Studio tool (cl, ml64, link) in `cwd`
    with the environment `env` from :func:`tool_env`, and raises BuildError if it fails."""
    path = next(v for k, v in env.items() if k.upper() == "PATH")

    def run(*cmd):
        exe = shutil.which(cmd[0], path=path)
        if exe is None:
            raise BuildError(f"{cmd[0]} was not found in the Visual Studio environment.")
        r = subprocess.run([exe, *map(str, cmd[1:])], cwd=cwd, env=env, capture_output=True,
                           encoding="mbcs", errors="replace")
        if r.returncode:
            raise BuildError(f"{cmd[0]} failed ({r.returncode}):\n{r.stdout}{r.stderr}")
    return run


def install(built: pathlib.Path, target: pathlib.Path) -> None:
    """Copy the freshly linked DLL `built` to `target`. A DLL that a running process has loaded
    cannot be overwritten but can be renamed, so the old one is moved aside to
    ``<name>.<time>.old`` (removed by a later build once nothing uses it)."""
    part = target.with_suffix(".tmp")
    try:
        part.write_bytes(built.read_bytes())
        for old in target.parent.glob(target.stem + ".*.old"):
            try:
                old.unlink()
            except PermissionError:     # still in use
                pass
        if target.exists():
            target.rename(target.with_name(f"{target.stem}.{time.time_ns()}.old"))
        os.replace(part, target)
    except PermissionError as e:
        part.unlink(missing_ok=True)
        raise BuildError(f"Compiled, but {target} cannot be replaced ({e.strerror}). It is "
                         "probably in use. Close other specnu and Python processes and build "
                         "again.") from e


def build(target: pathlib.Path = DLL) -> pathlib.Path:
    """Compile and link the kernels into `target` and return its path."""
    if sys.platform != "win32" or platform.machine().upper() != "AMD64":
        raise BuildError("The native kernels are for Windows on x64 only. "
                         "specnu uses numpy instead.")
    bat = find_vcvars()
    print(f"Using {bat}")
    env = tool_env(bat)
    with tempfile.TemporaryDirectory(prefix="specnu-native-") as tmp:
        run = tool_runner(env, tmp)
        run("ml64", "/nologo", "/c", "/Fokernels_asm.obj", HERE / "kernels.asm")
        run(*CL, "/arch:AVX2", "/Fokernels.obj", HERE / "kernels.cpp")
        for name in ("lines", "blocks", "transport", "batch"):
            run(*CL, "/arch:AVX2", f"/Fo{name}.obj", HERE / f"{name}.cpp")
        for name in ("runtime", "pool"):
            run(*CL, f"/Fo{name}.obj", HERE / f"{name}.cpp")
        out = pathlib.Path(tmp, DLL.name)
        run("link", "/nologo", "/DLL", "/Brepro", "/INCREMENTAL:NO", "/OPT:REF", "/OPT:ICF",
            f"/OUT:{out}", "kernels.obj", "lines.obj", "blocks.obj", "transport.obj", "batch.obj",
            "runtime.obj", "pool.obj", "kernels_asm.obj", "advapi32.lib")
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
    from specnu import native
    i = native.info()
    if not i["available"]:
        print(f"BUILD FAILED: the new DLL is not usable here: {i['reason']}", file=sys.stderr)
        return 1
    print(f"OK: {i['compiler']}, {i['threads']} threads, large pages: {i['large_pages_reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
