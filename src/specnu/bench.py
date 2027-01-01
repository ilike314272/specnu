"""Benchmarks: ``python -m specnu.bench [--quick] [--only TEXT] [--markdown] [--json FILE]``.

Every case runs up to three ways: the numpy version, the native code on one thread and the native
code on all P-cores. Each is repeated for a while and the fastest run counts, because everything
that disturbs a run makes it slower; the median is in the JSON file. The cache on disk is not
used. The numpy version of the levels also runs on several threads. Nothing here runs on the graphics
card, whose name is recorded only to describe the machine.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import Session, __version__, native
from .abinitio import native as ab_native
from .core.batch import Batch
from .core.parallel import cores
from .core.profile import decimate, synthesize
from .core.simulate import line_list
from .core.transport import sinkhorn
from .models import get_model

WAYS = ("numpy", "native, 1 thread", "native, P-cores")


# ---- the machine ------------------------------------------------------------------------------

def machine() -> dict:
    """What the results depend on. No user or computer names."""
    out = {"cpu": platform.processor(), "cores": os.cpu_count(), "memory": None, "gpu": None,
           "os": f"{platform.system()} {platform.release()}", "power": None,
           "specnu": __version__, "python": platform.python_version(), "numpy": np.__version__}
    if sys.platform == "win32":
        script = (
            "$c = Get-CimInstance Win32_Processor | Select-Object -First 1;"
            "$m = @(Get-CimInstance Win32_PhysicalMemory);"
            "@{cpu = $c.Name; cores = \"$($c.NumberOfCores) cores, "
            "$($c.NumberOfLogicalProcessors) threads\";"
            "gb = ($m | Measure-Object Capacity -Sum).Sum / 1GB; sticks = $m.Count;"
            "speed = $m[0].ConfiguredClockSpeed; type = $m[0].SMBIOSMemoryType;"
            "os = (Get-CimInstance Win32_OperatingSystem).Caption;"
            "power = ((powercfg /getactivescheme) -replace '^.*\\((.*)\\).*$', '$1');"
            "gpu = @(Get-CimInstance Win32_VideoController | ForEach-Object Name)"
            "} | ConvertTo-Json")
        try:
            r = json.loads(subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True, text=True, timeout=60, check=True).stdout)
            kind = {24: "DDR3 ", 26: "DDR4 ", 34: "DDR5 "}.get(r["type"], "")
            out.update(cpu=r["cpu"].strip(), cores=r["cores"], os=r["os"], power=r["power"],
                       gpu=", ".join(r["gpu"]) or None,
                       memory=f"{r['gb']:.0f} GB {kind}{r['speed']} MT/s, {r['sticks']} modules")
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as e:
            out["problem"] = f"Some details could not be read: {type(e).__name__}"
    info = native.info()
    out["native"] = (f"{info['compiler']}, {info['threads']} threads" if info["available"]
                     else f"not available: {info['reason']}")
    return out


# ---- the cases --------------------------------------------------------------------------------

_threads = [0]                  # for the functions that are told the number of threads


@contextmanager
def _way(name):
    """Make the package use numpy, or the native code with a given number of threads."""
    fns = ("voigt_sum", "minmax", "line_list", "eigh_blocks")
    old = {k: getattr(native, k) for k in (*fns, "available")}
    kernels, variable = ab_native._state, os.environ.get("SPECNU_ABINITIO_THREADS")
    try:
        if name:
            os.environ["SPECNU_ABINITIO_THREADS"] = "1" if name == WAYS[1] else str(cores())
        if name == WAYS[0]:
            native.available = lambda: False
            ab_native._state = (None, "numpy is measured")
        elif name == WAYS[1]:
            for k in fns:
                setattr(native, k, functools.partial(old[k], _threads=1))
            _threads[0] = 1
        yield
    finally:
        _threads[0] = 0
        for k, f in old.items():
            setattr(native, k, f)
        ab_native._state = kernels
        os.environ.pop("SPECNU_ABINITIO_THREADS", None)
        if variable is not None:
            os.environ["SPECNU_ABINITIO_THREADS"] = variable


# Invented molecules: a light frame with typical distortion and spin-rotation constants (cm^-1).
_ROTOR = {"A": 1.9, "B": .34, "C": .3, "DJ": 1e-7, "DJK": 1e-6, "DK": 1e-5}
_SPIN = {"eaa": -.06, "ebb": -.008, "ecc": .001}
MOLECULES = {
    "asymmetric-top": ({}, {}),
    "spin-rotation": (_SPIN | {"eab": .004}, {"eaa": .02, "eab": 0.0}),
    "spin-rotation-c1": (_SPIN | {"eab": .004, "ebc": .001, "eac": .002}, {"eaa": .02}),
    "coupled-states": (_SPIN, {"states": 2, "dE": 5.0, "aa": -40.0, "Ga": .5}),
    "linear-singlet": ({"B": .4, "D": 1e-7}, {"Lambda": 1, "B": .38, "q": 1e-4}),
    "linear-doublet": ({"B": .4, "D": 1e-7, "gamma": .01}, {"Lambda": 1, "B": .38, "Aso": 60.0}),
    "asymmetric-multiplet": (_SPIN | {"mult": 3}, {"mult": 3, "Dss": .3, "Ess": .02}),
    "linear-multiplet": ({"mult": 3, "B": .4, "D": 1e-7, "gamma": -.01, "lambda": 2.0},
                         {"mult": 3, "Lambda": 1, "B": .38, "Aso": 60.0}),
    "symmetric-top-e": ({"E": 0, "A": 1.9, "B": .32},
                        {"E": 1, "A": 1.92, "B": .31, "Aso": -60.0, "Azt": .6}),
    "symmetric-top": ({}, {"Azeta": .6}),
    "symmetric-top-inversion": ({"inv0": .8, "C": .3}, {"inv0": .9, "C": .3}),
    "internal-rotor": ({"F": 7.0, "V3": 300.0}, {"F": 7.0, "V3": 250.0}),
    "asymmetric-top-s": ({"d1": -2e-8, "d2": -1e-9}, {}),
    "asymmetric-top-quadrupole": ({"chi_aa": -.004, "chi_bb-cc": .001},
                                  {"chi_aa": -.004, "chi_bb-cc": .001}),
    "spherical-top": ({"Dt": 1e-6}, {"Dt": 1e-6}),
    "spherical-top-f2": ({"Dt": 1e-6}, {"Bzeta": .1, "Dt": 1e-6}),
    "spherical-top-oh": ({"Dt": 1e-6}, {"Dt": 1e-6}),
    "spherical-top-oh-f1u": ({"Dt": 1e-6}, {"Bzeta": .1, "Dt": 1e-6}),
    "spherical-top-polyad": ({"B1": .34, "Dt1": 1e-6}, {"B1": .34, "B2": .345, "Bzeta1": .15, "G2": 20.0,
                                                        "X12": .5}),
    "spherical-top-oh-polyad": ({"B1": .34, "Dt1": 1e-6}, {"B1": .34, "B2": .345, "Bzeta1": .15,
                                                           "G2": 20.0, "X12": .5}),
    "asymmetric-top-hyperfine": ({"2I_1": 2, "chi_aa_1": -.004}, {"2I_1": 2, "chi_aa_1": -.004}),
    "linear-hyperfine": ({"2I_1": 2, "eQq_1": -.004}, {"2I_1": 2, "eQq_1": -.004}),
    "asymmetric-top-field": ({"muE_a": .01}, {"muE_a": .01}),
    "linear-field": ({"muE": .01}, {"muE": .01}),
    "linear-doublet-field": ({"muE": .01}, {"muE": .01}),
    "linear-raman": ({}, {}),
    "symmetric-top-raman": ({}, {}),
    "asymmetric-top-raman": ({}, {}),
    "linear-polyad": ({}, {}),
    "symmetric-top-polyad": ({}, {}),
    "asymmetric-top-polyad": ({"A1": 1.9, "B1": .34, "C1": .3},
                              {"states": 2, "A1": 1.92, "B1": .338, "C1": .299, "A2": 1.88, "B2": .339,
                               "C2": .298, "G2": 5.0, "Gc12": .2, "W12": 1.0}),
    "asymmetric-top-radical-hyperfine": (_SPIN | {"mult": 2, "2I": 1, "aF": -.002, "Taa": .001},
                                         {"mult": 2, "2I": 1, "aF": .003, "Taa": .001}),
    "linear-coupled": ({"B1": .4, "gamma1": .01},
                       {"states": 2, "Lambda1": 1, "Lambda2": 0, "B1": .38, "B2": .39, "Aso1": 60.0, "T2": 80.0,
                        "SO12": 20.0, "LU12": .5}),
    "linear-hyperfine-open": ({"mult": 2, "B": .4, "D": 1e-7, "gamma": .01, "bF": .002, "c": .001},
                              {"mult": 2, "Lambda": 1, "B": .38, "Aso": 60.0, "a": .003, "d": .002}),
    "linear-multiplet-m1": ({"mult": 3, "minus": 1, "B": 1.44, "lambda": 2.0, "gamma": -.01},
                            {"mult": 3, "minus": 1, "B": 1.40, "lambda": 2.0, "gamma": -.01}),
    "atom": ({"mult1": 2}, {"L1": 1, "mult1": 2, "odd1": 1, "A1": 11.5}),
    "atom-field": ({"mult1": 2, "gB_L": .47, "gB_S": .93},
                   {"L1": 1, "mult1": 2, "odd1": 1, "A1": 11.5, "gB_L": .47, "gB_S": .93}),
    "diatomic-morse": ({}, {}),
    "diatomic-dunham": ({}, {}),
    "diatomic-spf": ({}, {}),
    "diatomic-emo": ({}, {}),
    "diatomic-lj": ({}, {}),
    "triatomic-pes": ({}, {}),
}


_OWN_DEFAULTS = ("diatomic-", "triatomic-")


def _constants(name):
    m = get_model(name)
    out = []
    for excited, special in zip((False, True), MOLECULES[name]):
        own = name.startswith(_OWN_DEFAULTS)     # models from a potential keep their defaults
        values = {} if own or name.startswith("linear") else dict(_ROTOR)
        if excited and values:
            values["A"] *= 1.02
        values.update(special)
        c = [k.excited if excited and k.excited is not None else k.default for k in m.constants]
        for i, k in enumerate(m.constants):
            c[i] = values.get(k.name, c[i] if own or k.kind != "energy" else 0.0)
        out.append(np.array(c, float))
    return m, *out


def _levels_case(name, jmax):
    m, g, _ = _constants(name)
    size = len(m.levels(g, jmax))
    return f"Levels: {m.title}, J max {jmax}", f"{size:,} levels", lambda: m.levels(g, jmax)


def _lines_case(name, jmax, temperature, cutoff=1e-4):
    m, g, x = _constants(name)
    lower, upper = m.levels(g, jmax), m.levels(x, jmax)
    mu = (1.0, .7, .4)
    if hasattr(m, "dipole"):
        mu = m.dipole(mu, g, x)

    def run():
        return line_list(m, lower, upper, origin=15000.0, temperature=temperature,
                         units="cm-1", dipole=mu, cutoff=cutoff)
    return (f"Line list: {m.title}, J max {jmax}",
            f"{len(run().freq):,} lines at {temperature} K", run)


def _profile_case(points, lines):
    rng = np.random.default_rng(0)
    f, s = np.sort(rng.uniform(0, 100, lines)), rng.exponential(size=lines)
    return ("Voigt profile", f"{points:,} points, {lines:,} lines",
            lambda: synthesize(0.0, 100 / points, points, f, s, .005, .005))


def _decimate_case(points):
    y = np.random.default_rng(0).normal(size=points)
    return "Minimum and maximum for the plot", f"{points:,} points to 1,500", lambda: decimate(y, 1500)


def _step_case(name, jmax, temperature):
    """What happens when a constant is changed on the page: levels of one state, lines, plot."""
    m, g, x = _constants(name)
    s = Session(name)
    s.update({"units": "cm-1", "te": 15000.0,
              "params": {"jmax": jmax, "temperature": temperature, "mu_a": 1.0, "mu_b": .7,
                         "mu_c": .4, "doppler": .005, "lorentz": .005},
              "constants": {state: {k.name: float(v) for k, v in zip(m.constants, c)}
                            for state, c in (("ground", g), ("excited", x))}})
    s.simulate()
    start, n = float(x[[c.name for c in m.constants].index("A")]), [0]

    def run():
        n[0] += 1
        s.update({"constants": {"excited": {"A": start * (1 + 1e-7 * n[0])}}})
        s.simulate()
        return s.trace(14990.0, 15010.0, 1500)
    return f"Whole step: {m.title}, J max {jmax}", "change A, simulate, plot", run


def _batch_case(name, jmax, trials):
    """Spectra of many sets of constants at once, as in the search of a profile fit."""
    m, g, x = _constants(name)
    rng, n = np.random.default_rng(0), 2048
    rows = np.repeat(np.concatenate([g, x, [15000.0, 30.0, .02, .01, 1.0, .7, .4]])[None], trials, 0)
    at = len(g) + [c.name for c in m.constants].index("B")
    rows[:, at] *= 1 + .02 * rng.uniform(-1, 1, trials)
    made = {}

    def run():
        way = native.available()
        if way not in made:
            made[way] = Batch(m, g, x, rotational=False, jmax=jmax, units="cm-1", cutoff=1e-4,
                              x0=14985.0, dx=30 / n, n=n)
        return made[way].spectra(rows, _threads=_threads[0])
    return f"Batch of spectra: {m.title}, J max {jmax}", f"{trials} spectra of {n:,} points", run


def _sinkhorn_case(spectra, points):
    rng = np.random.default_rng(0)
    a = rng.exponential(size=(spectra, points)) ** 4
    b = rng.exponential(size=points) ** 4
    return ("Sinkhorn divergence", f"{spectra} spectra of {points:,} points",
            lambda: sinkhorn(a, b, .01, blur=.3, _threads=_threads[0]))


def _fit_case(kind, jmax):
    """A whole fit to a simulated spectrum with noise, from constants that are 1 % off."""
    m, g, x = _constants("asymmetric-top")
    s, names = Session("asymmetric-top"), [c.name for c in m.constants]
    s.update({"units": "cm-1", "te": 15000.0,
              "params": {"jmax": jmax, "temperature": 12.0, "doppler": .01, "lorentz": .005},
              "constants": {state: dict(zip(names, c.tolist()))
                            for state, c in (("ground", g), ("excited", x))}})
    at, y = s.profile(14988.0, 15012.0, 12_001)
    y = y / y.max() + np.random.default_rng(0).normal(0, .01, len(y))
    s.load_data((at, y))
    off = .01 if kind == "Profile fit" else 3e-4
    s.update({"vary": {"excited": ["A", "B", "C"], "te": True},
              "constants": {"excited": {k: float(x[names.index(k)]) * (1 + off * f)
                                        for k, f in (("A", 1), ("B", -1), ("C", .5))}}})
    run = s.fit_profile if kind == "Profile fit" else s.auto_assign
    return f"{kind}: 4 parameters", f"{len(s.simulate().lines):,} lines, 12,001 points", lambda: run()


_GEOMETRIES = {         # angstrom
    "water": ([8, 1, 1], [[0, 0, .1173], [0, .7572, -.4692], [0, -.7572, -.4692]]),
    "ethanol": ([6, 6, 8, 1, 1, 1, 1, 1, 1],
                [[-1.27, -.26, 0], [0, .56, 0], [1.13, -.32, 0], [-2.15, .39, 0], [-1.31, -.89, .89],
                 [-1.31, -.89, -.89], [.05, 1.2, .89], [.05, 1.2, -.89], [1.93, .22, 0]])}


def _abinitio_case(what, name, method, basis):
    """One part of an ab initio calculation. The linear algebra of numpy uses its own threads in all columns."""
    from .abinitio import Molecule
    from .abinitio.basis import build
    from .abinitio.engine import eri_final
    from .abinitio.gradients import scf_gradient
    from .abinitio.scf import run_scf
    m = Molecule(*_GEOMETRIES[name], units="angstrom")
    functions, done = build(m, basis), {}

    def energy():
        return run_scf(m, basis, "rhf") if method == "HF" else run_scf(m, basis, "rks", functional=method)

    def gradient():
        way = ab_native.available()
        if way not in done:
            done[way] = energy()
        return scf_gradient(done[way])
    integrals = what == "Two-electron integrals"
    return (f"{what}: {name}", f"{functions.nbf} functions, {'' if integrals else method + '/'}{basis}",
            (lambda: eri_final(functions)) if integrals else energy if what == "Energy" else gradient)


def _grid_case(shape, k):
    """The product of a triatomic grid Hamiltonian with several vectors."""
    from .rovib import native as rv_native, triatomic
    rng, n = np.random.default_rng(0), int(np.prod(shape))
    t = [a + a.T for a in (rng.normal(size=(i, i)) for i in shape)]
    d, x = rng.normal(size=n), rng.normal(size=(n, k))

    def run():
        if native.available() and rv_native.available():
            return rv_native.dvr3_apply(*t, d, x, _threads=_threads[0])
        return triatomic.product_apply(*t, d, x)
    return "Product with a grid Hamiltonian", f"{' x '.join(map(str, shape))} points, {k} vectors", run


def _sparse_case(n, storage):
    """Lowest 10 of a random sparse symmetric matrix, with the matrix kept in different places."""
    import scipy.sparse as sp

    from .sparse import DiskCSR, PackedCSR, eigsh_jd, save_csr
    from .sparse.storage import MemCSR
    rng = np.random.default_rng(0)
    a = sp.random(n, n, 5 / n, "csr", random_state=rng, data_rvs=rng.standard_normal) * .3
    a = (a + a.T + sp.diags(np.sort(rng.uniform(0, 1000, n)))).tocsr()
    size = f"{n:,} rows, {a.nnz:,} elements"
    if storage == "memory":
        A = a
    elif storage == "compressed memory":
        A = PackedCSR(MemCSR(a))
    else:
        folder = tempfile.TemporaryDirectory(prefix="specnu-bench-")
        path = Path(folder.name, "h.csr")
        save_csr(path, a)
        A = DiskCSR(path, memory_budget=max(a.data.nbytes // 4, 8 << 20))

    def run():
        return eigsh_jd(A, 10)

    def close():
        if storage == "disk":
            A.close()
            folder.cleanup()
    run.close = close
    return f"Jacobi-Davidson, matrix {'on' if storage == 'disk' else 'in'} {storage}", size, run


def cases(quick=False):
    """(function, arguments, ways) of each benchmark."""
    big = not quick
    both = [("spin-rotation", 75 if big else 20, 100), ("spin-rotation-c1", 75 if big else 20, 100),
            ("coupled-states", 60 if big else 15, 60)]
    out = [(_profile_case, (200_000, 2000) if big else (20_000, 200), WAYS),
           (_decimate_case, (20_000_000,) if big else (1_000_000,), WAYS)]
    top = ("asymmetric-top", 100 if big else 20, 300)
    out += [(_levels_case, a[:2], WAYS) for a in (top, *both)]
    out += [(_lines_case, a, WAYS) for a in (top, *both)]
    if big:
        out.append((_lines_case, ("spin-rotation", 150, 300), WAYS))
    out += [(_step_case, (n, j if quick else 30, t), WAYS)
            for n, j, t in [("asymmetric-top", 20, 60), *both]]
    out += [(_batch_case, a, WAYS) for a in [
        ("asymmetric-top", 12 if big else 5, 64 if big else 4),
        ("spin-rotation", 12 if big else 5, 64 if big else 4),
        ("coupled-states", 12 if big else 4, 32 if big else 2),
        ("linear-multiplet", 25 if big else 5, 64 if big else 4),
        ("symmetric-top-e", 12 if big else 4, 32 if big else 2)]]
    out.append((_sinkhorn_case, (256, 2048) if big else (8, 256), WAYS))
    out += [(_abinitio_case, a, WAYS) for a in (
        ("Two-electron integrals", "ethanol", "HF", "cc-pVDZ") if big else ("Two-electron integrals", "water", "HF", "STO-3G"),
        *((w, m, f, b) for m, b in ((("water", "cc-pVDZ"), ("ethanol", "6-31G*")) if big else (("water", "STO-3G"),))
          for w, f in (("Energy", "HF"), ("Gradient", "HF"), ("Energy", "B3LYP"), ("Gradient", "B3LYP"))))]
    out.append((_grid_case, ((40, 40, 40), 10) if big else ((8, 8, 8), 2), WAYS))
    if big:
        out += [(_fit_case, ("Automatic assignment", 14), WAYS[2:]),
                (_fit_case, ("Profile fit", 14), WAYS[2:])]
    out += [(_sparse_case, (300_000 if big else 3000, s), ("",))
            for s in ("memory", "compressed memory", "disk")]
    return out


# ---- running them -----------------------------------------------------------------------------

def measure(fn, seconds=1.0, least=3) -> tuple[float, float, int]:
    """(fastest, median, number) of repeated runs in seconds, after one run to warm up."""
    start = time.perf_counter()
    fn()
    first = time.perf_counter() - start
    times = [first] if first > 5 * seconds else []
    until = time.perf_counter() + seconds
    while not times or (first <= 5 * seconds
                        and (len(times) < least or time.perf_counter() < until)):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times), float(np.median(times)), len(times)


def run(quick=False, only="", report=lambda row: None) -> dict:
    old = os.environ.get("SPECNU_CACHE")
    os.environ["SPECNU_CACHE"] = "0"
    rows = []
    try:
        for make, args, ways in cases(quick):
            name, size, fn = make(*args)
            try:
                if only.lower() not in name.lower():
                    continue
                row = {"name": name, "size": size, "seconds": {}, "median": {}, "runs": {}}
                for way in ways:
                    if way.startswith("native") and not native.available():
                        continue
                    with _way(way):
                        best = measure(fn, .02 if quick else 1.0)
                    key = way or "numpy"
                    row["seconds"][key], row["median"][key], row["runs"][key] = best
                rows.append(row)
                report(row)
            finally:
                getattr(fn, "close", lambda: None)()
    finally:
        if old is None:
            del os.environ["SPECNU_CACHE"]
        else:
            os.environ["SPECNU_CACHE"] = old
    return {"machine": machine(), "quick": quick, "results": rows}


def _time(s):
    if s is None:
        return "-"
    return f"{s * 1e3:.3g} ms" if s < .9995 else f"{s:.3g} s"


def _cells(row):
    t = [row["seconds"].get(w) for w in WAYS]
    gain = "-"
    if t[0] and t[2]:
        gain = f"{t[0] / t[2]:,.{0 if t[0] > 10 * t[2] else 1}f}x"
    return [row["name"], row["size"], *map(_time, t), gain]


_HEAD = ["Case", "Size", "numpy", "native, 1 thread", "native, P-cores", "Gain"]
_WIDTH = [58, 34, 10, 17, 16, 8]


def _line(cells):
    return "".join(c.ljust(w) if i < 2 else c.rjust(w)
                   for i, (c, w) in enumerate(zip(cells, _WIDTH))).rstrip()


def markdown(result) -> str:
    lines = [f"- {k}: {v}" for k, v in result["machine"].items() if v] + [""]
    lines += ["| " + " | ".join(_HEAD) + " |", "|---|---|--:|--:|--:|--:|"]
    lines += ["| " + " | ".join(_cells(r)) + " |" for r in result["results"]]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m specnu.bench", description="Measure how fast "
                                 "specnu is on this computer. Takes about 8 minutes.")
    ap.add_argument("--quick", action="store_true", help="small cases only, to see that all works")
    ap.add_argument("--only", default="", metavar="TEXT", help="only cases with TEXT in the name")
    ap.add_argument("--markdown", action="store_true", help="print a Markdown table at the end")
    ap.add_argument("--json", type=Path, metavar="FILE", help="save all numbers in FILE")
    args = ap.parse_args(argv)

    print(_line(_HEAD))
    result = run(args.quick, args.only, lambda r: print(_line(_cells(r)), flush=True))
    print()
    print(markdown(result) if args.markdown else
          "\n".join(f"{k:8} {v}" for k, v in result["machine"].items() if v))
    if args.json:
        try:
            args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
        except OSError as e:
            print(f"The results were not saved: {e.strerror}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
