"""Compute the Lebedev angular rules in ``data/lebedev.json`` (not needed at run time).

    python -m specnu.abinitio.data.make_lebedev [points ...]

A Lebedev rule places points in orbits of the octahedral group and integrates every spherical
harmonic up to degree L exactly (V. I. Lebedev, Zh. Vychisl. Mat. Mat. Fiz. 15 (1975) 48;
V. I. Lebedev and D. N. Laikov, Dokl. Math. 59 (1999) 477). The orbits are

    a1: (1,0,0)            6 points    b(l): (l,l,m), m^2 = 1-2l^2        24 points
    a2: (0,1,1)/sqrt2     12 points    c(p): (p,q,0), q^2 = 1-p^2         24 points
    a3: (1,1,1)/sqrt3      8 points    d(r,s): (r,s,w), w^2 = 1-r^2-s^2   48 points

with all sign changes and permutations. For a published orbit structure (how many orbits of
each type a rule of degree L has) this script finds weights and parameters by solving the
moment equations

    sum_points w x^(2i) y^(2j) z^(2k) = (2i-1)!! (2j-1)!! (2k-1)!! / (2n+1)!!,  n = i+j+k,

for all 2n <= L, by least squares from random starts, and keeps the first solution with
positive weights, parameters inside their ranges, and residual below 1e-14. Only symmetric
monomials are needed because the orbits are invariant under the octahedral group. The test
suite checks each rule again against all spherical harmonics up to degree L.
"""
from __future__ import annotations

import itertools
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
#: points -> (degree, orbit structure)
STRUCTURES = {
    6: (3, "a1"), 14: (5, "a1 a3"), 26: (7, "a1 a2 a3"), 38: (9, "a1 a3 c"),
    50: (11, "a1 a2 a3 b"), 86: (15, "a1 a3 b b c"),
    110: (17, "a1 a3 b b b c"), 146: (19, "a1 a2 a3 b b b d"),
    170: (21, "a1 a2 a3 b b b c d"), 194: (23, "a1 a2 a3 b b b b c d"),
    302: (29, "a1 a3 b b b b b b c c d d"), 434: (35, "a1 a2 a3 b b b b b b b c c d d d d"),
    590: (41, "a1 a3 b b b b b b b b b c c c d d d d d d"),
}
MULT = {"a1": 6, "a2": 12, "a3": 8, "b": 24, "c": 24, "d": 48}
NPAR = {"a1": 0, "a2": 0, "a3": 0, "b": 1, "c": 1, "d": 2}


def dfact(n: int) -> int:
    r = 1
    while n > 1:
        r *= n
        n -= 2
    return r


def monomials(L: int):
    out = []
    for n in range(L // 2 + 1):
        for i in range(n, -1, -1):
            for j in range(min(i, n - i), -1, -1):
                k = n - i - j
                if 0 <= k <= j:
                    out.append((i, j, k))
    return out


def base_point(kind, par):
    if kind == "a1":
        return (1.0, 0.0, 0.0)
    if kind == "a2":
        return (0.0, math.sqrt(0.5), math.sqrt(0.5))
    if kind == "a3":
        return (1 / math.sqrt(3),) * 3
    if kind == "b":
        return (par[0], par[0], math.sqrt(max(1 - 2 * par[0] ** 2, 0.0)))
    if kind == "c":
        return (par[0], math.sqrt(max(1 - par[0] ** 2, 0.0)), 0.0)
    return (par[0], par[1], math.sqrt(max(1 - par[0] ** 2 - par[1] ** 2, 0.0)))


def orbit_sums(kind, par, expo):
    """Sum over the orbit of x^(2i) y^(2j) z^(2k), smooth in the parameters."""
    B = np.array(list(itertools.permutations(base_point(kind, par))))
    distinct = {"a1": 3, "a2": 3, "a3": 1, "b": 3, "c": 6, "d": 6}[kind]
    signs = MULT[kind] // distinct
    return np.prod(B[:, None, :] ** expo[None], axis=2).sum(0) * distinct / 6 * signs


def valid(kind, par):
    if kind == "b":
        return 1e-6 < par[0] < math.sqrt(0.5) - 1e-6 and abs(par[0] - 1 / math.sqrt(3)) > 1e-6
    if kind == "c":
        return 1e-6 < par[0] < 1 - 1e-6 and abs(par[0] - math.sqrt(0.5)) > 1e-6
    if kind == "d":
        r, s = par
        w2 = 1 - r * r - s * s
        vals = sorted((r, s, math.sqrt(max(w2, 0))))
        return r > 1e-6 and s > 1e-6 and w2 > 1e-6 and min(np.diff(vals)) > 1e-6
    return True


def solve(points: int, tries: int = 100000, seed: int = 1):
    from scipy.optimize import least_squares
    degree, text = STRUCTURES[points]
    kinds = text.split()
    mono = monomials(degree)
    expo = 2.0 * np.array(mono)
    target = np.array([dfact(2 * i - 1) * dfact(2 * j - 1) * dfact(2 * k - 1) / dfact(2 * (i + j + k) + 1)
                       for i, j, k in mono])
    nw = len(kinds)

    def unpack(x):
        w, rest, par = x[:nw], list(x[nw:]), []
        for k in kinds:
            par.append(tuple(rest[:NPAR[k]]))
            rest = rest[NPAR[k]:]
        return w, par

    def residual(x):
        w, par = unpack(x)
        return sum(wi * orbit_sums(k, p, expo) for wi, k, p in zip(w, kinds, par)) - target

    rng = np.random.default_rng(seed)
    npar = sum(NPAR[k] for k in kinds)
    for t in range(tries):
        x0 = np.concatenate([rng.uniform(0.5, 1.5, nw) / points, rng.uniform(0.05, 0.7, npar)])
        try:
            r = least_squares(residual, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
        except ValueError:
            continue
        if np.abs(r.fun).max() < 1e-14:
            w, par = unpack(r.x)
            if (w > 0).all() and all(valid(k, p) for k, p in zip(kinds, par)):
                return {"degree": degree, "orbits": [[k, float(wi), [float(v) for v in p]]
                                                     for k, wi, p in zip(kinds, w, par)]}
    raise RuntimeError(f"No solution found for {points} points.")


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    path = HERE / "lebedev.json"
    data = json.loads(path.read_text()) if path.is_file() else {"rules": {}}
    data["note"] = ("Lebedev angular rules computed by specnu.abinitio.data.make_lebedev: "
                    "weights sum to one; each orbit is [type, weight per point, parameters].")
    for n in (int(a) for a in argv) if argv else STRUCTURES:
        if str(n) in data["rules"] and not argv:
            continue
        data["rules"][str(n)] = solve(n)
        print(f"{n} points: solved")
        path.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
