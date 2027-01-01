"""Contracted Gaussian basis sets.

A *shell* is a set of functions on one atom that share the radial part
$R(r) = \\sum_k c_k N_k e^{-\\alpha_k r^2}$ and differ in the angular factor. Cartesian shells use
$x^{l_x} y^{l_y} z^{l_z}$ with $l_x + l_y + l_z = l$ (6 functions for d, 10 for f); pure (spherical)
shells use the $2l+1$ real solid harmonics. p shells are always x, y, z.

The integral code works with Cartesian functions, each normalised to one. A pure basis is
obtained afterwards with the matrix ``BasisSet.c2p`` (Cartesian -> final), block diagonal over
shells: every matrix $X$ over Cartesian functions becomes $C^T X C$.

Basis sets come from ``data/basis/*.json`` (see ``data/make_basis.py``), or from a dict
``{"O": [("S", [[exponent, coefficient], ...]), ("P", ...)], ...}`` for your own sets.
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .elements import SYMBOLS, InputError

DATA = pathlib.Path(__file__).resolve().parent / "data" / "basis"
LETTERS = "SPDFGHI"
ALIASES = {"6-31g(d)": "6-31g*", "6-31g(d,p)": "6-31g**", "sto3g": "sto-3g", "321g": "3-21g",
           "631g": "6-31g", "631g*": "6-31g*", "631g**": "6-31g**", "ccpvdz": "cc-pvdz",
           "ccpvtz": "cc-pvtz", "augccpvdz": "aug-cc-pvdz"}


def dfact(n: int) -> float:
    """Double factorial n!! with (-1)!! = 0!! = 1."""
    r = 1.0
    while n > 1:
        r *= n
        n -= 2
    return r


def cart_components(l: int) -> list[tuple[int, int, int]]:
    """Cartesian exponents of a shell in the usual order: xx, xy, xz, yy, yz, zz for d."""
    return [(lx, l - lx - lz, lz) for lx in range(l, -1, -1) for lz in range(0, l - lx + 1)]


def _monomial_overlap(l: int) -> np.ndarray:
    """<x^a y^b z^c R | x^d y^e z^f R> / <x^l R | x^l R> for one radial function R."""
    comps = cart_components(l)
    n = len(comps)
    m = np.zeros((n, n))
    for i, a in enumerate(comps):
        for j, b in enumerate(comps):
            s = [a[k] + b[k] for k in range(3)]
            if all(v % 2 == 0 for v in s):
                m[i, j] = dfact(s[0] - 1) * dfact(s[1] - 1) * dfact(s[2] - 1) / dfact(2 * l - 1)
    return m


@lru_cache(maxsize=None)
def cart_norms(l: int) -> np.ndarray:
    """Factors that make every Cartesian component of a shell normalised, given a radial
    part normalised for x^l."""
    return np.array([math.sqrt(dfact(2 * l - 1) / (dfact(2 * a - 1) * dfact(2 * b - 1) *
                                                    dfact(2 * c - 1)))
                     for a, b, c in cart_components(l)])


@lru_cache(maxsize=None)
def solid_harmonics(l: int) -> np.ndarray:
    """Matrix (2l+1, ncart): real solid harmonics m = -l..l in terms of the *normalised*
    Cartesian functions of the shell, each harmonic normalised to one.

    The polynomial coefficients follow Helgaker, Jørgensen and Olsen, Molecular
    Electronic-Structure Theory, eqs. 6.4.47-6.4.50:
    $S_{lm} \\propto \\sum_{t,u,v} (-1)^{t+v-v_m} 4^{-t} \\binom{l}{t}\\binom{l-t}{|m|+t}
    \\binom{t}{u}\\binom{|m|}{2v} x^{2t+|m|-2(u+v)} y^{2(u+v)} z^{l-2t-|m|}$, with $v_m = 0$ for
    $m \\ge 0$ and $1/2$ for $m < 0$. The normalisation is then done numerically.
    """
    comps = cart_components(l)
    index = {c: i for i, c in enumerate(comps)}
    rows = []
    for m in range(-l, l + 1):
        am = abs(m)
        vm = 0.0 if m >= 0 else 0.5
        row = np.zeros(len(comps))
        for t in range((l - am) // 2 + 1):
            for u in range(t + 1):
                v = vm
                while v <= math.floor(am / 2 - vm) + vm + 1e-9:
                    c = ((-1) ** int(round(t + v - vm)) * 0.25 ** t * math.comb(l, t) *
                         math.comb(l - t, am + t) * math.comb(t, u) *
                         math.comb(am, int(round(2 * v))))
                    px = int(round(2 * t + am - 2 * (u + v)))
                    py = int(round(2 * (u + v)))
                    pz = l - 2 * t - am
                    row[index[(px, py, pz)]] += c
                    v += 1.0
        rows.append(row)
    t = np.array(rows)
    m = _monomial_overlap(l)
    t /= np.sqrt(np.einsum("ij,jk,ik->i", t, m, t))[:, None]
    return t / cart_norms(l)[None, :]


@dataclass
class Shell:
    """One contracted shell. `coefs` include the primitive normalisation for x^l and the
    contraction normalisation, so that the x^l component is normalised."""
    l: int
    exps: np.ndarray
    coefs: np.ndarray
    center: np.ndarray
    atom: int
    pure: bool = False

    @property
    def ncart(self) -> int:
        return (self.l + 1) * (self.l + 2) // 2

    @property
    def nfunc(self) -> int:
        return 2 * self.l + 1 if self.pure and self.l >= 2 else self.ncart


def normalized_coefs(l: int, exps, coefs) -> np.ndarray:
    """Contraction coefficients times primitive norms, scaled so that the x^l function of the
    contracted shell has norm one."""
    a = np.asarray(exps, float)
    c = np.asarray(coefs, float)
    prim = (2 * a / math.pi) ** 0.75 * (4 * a) ** (l / 2) / math.sqrt(dfact(2 * l - 1))
    c = c * prim
    s = a[:, None] + a[None]
    norm = (c[:, None] * c[None] * dfact(2 * l - 1) / (2 * s) ** l * (math.pi / s) ** 1.5).sum()
    return c / math.sqrt(norm)


@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    key = name.strip().lower().replace(" ", "")
    key = ALIASES.get(key, ALIASES.get(key.replace("-", ""), key))
    path = DATA / (key.replace("*", "s") + ".json")
    if not path.is_file():
        known = ", ".join(sorted(p.stem.replace("s", "*") if p.stem.startswith("6-31g")
                                 else p.stem for p in DATA.glob("*.json")))
        raise InputError(f"Unknown basis set '{name}'. Available: {known}.")
    return json.loads(path.read_text(encoding="utf-8"))


def available_basis_sets() -> list[str]:
    return sorted(_load(p.stem.replace("gss", "g**").replace("gs", "g*"))["name"]
                  for p in DATA.glob("*.json"))


@dataclass
class BasisSet:
    """All shells of a molecule and the map to the final (Cartesian or pure) functions."""
    shells: list
    name: str = "custom"
    cartesian: bool = True
    nbf: int = 0
    ncart: int = 0
    c2p: np.ndarray = field(default=None, repr=False)
    shell_offsets: np.ndarray = field(default=None, repr=False)   # into Cartesian functions
    func_offsets: np.ndarray = field(default=None, repr=False)    # into final functions
    ao_atom: np.ndarray = field(default=None, repr=False)          # atom of each final function
    labels: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self.ncart = sum(s.ncart for s in self.shells)
        self.nbf = sum(s.nfunc for s in self.shells)
        self.shell_offsets = np.cumsum([0] + [s.ncart for s in self.shells])
        self.func_offsets = np.cumsum([0] + [s.nfunc for s in self.shells])
        self.c2p = np.zeros((self.ncart, self.nbf))
        atoms, self.labels = [], []
        for s, o, f in zip(self.shells, self.shell_offsets, self.func_offsets):
            if s.nfunc == s.ncart:
                self.c2p[o:o + s.ncart, f:f + s.nfunc] = np.eye(s.ncart)
                names = ["".join("x" * a + "y" * b + "z" * c) or "s"
                         for a, b, c in cart_components(s.l)]
            else:
                self.c2p[o:o + s.ncart, f:f + s.nfunc] = solid_harmonics(s.l).T
                names = [f"{m:+d}" for m in range(-s.l, s.l + 1)]
            atoms += [s.atom] * s.nfunc
            self.labels += [f"{s.atom + 1}{LETTERS[s.l].lower()}{n if s.l else ''}"
                            for n in names]
        self.ao_atom = np.array(atoms, dtype=int)
        self.is_identity = all(s.nfunc == s.ncart for s in self.shells)

    def to_final(self, m: np.ndarray) -> np.ndarray:
        """C^T M C over the last two indices."""
        if self.is_identity:
            return m
        return np.einsum("...ij,ia,jb->...ab", m, self.c2p, self.c2p, optimize=True)

    def moved(self, coords) -> "BasisSet":
        """The same basis on atoms at new positions (bohr)."""
        shells = [Shell(s.l, s.exps, s.coefs, np.array(coords[s.atom], float), s.atom, s.pure)
                  for s in self.shells]
        return BasisSet(shells, self.name, self.cartesian)


def build(molecule, basis="sto-3g", cartesian: bool | None = None) -> BasisSet:
    """The basis set `basis` (a name or a dict per element) on the atoms of `molecule`."""
    if isinstance(basis, BasisSet):
        return basis.moved(molecule.coords)
    if isinstance(basis, dict):
        data = {"name": "custom", "cartesian": True if cartesian is None else cartesian,
                "elements": {k.capitalize() if len(k) <= 2 else k: v for k, v in basis.items()}}
    else:
        data = _load(basis)
    cart = data["cartesian"] if cartesian is None else bool(cartesian)
    shells = []
    for i, (z, r) in enumerate(zip(molecule.numbers, molecule.coords)):
        sym = SYMBOLS[z]
        if sym not in data["elements"]:
            raise InputError(f"The basis set {data['name']} has no functions for {sym}. "
                             "Choose another basis set.")
        for letter, prims in data["elements"][sym]:
            l = LETTERS.index(letter.upper())
            prims = np.asarray(prims, float)
            shells.append(Shell(l, prims[:, 0].copy(), normalized_coefs(l, prims[:, 0],
                                                                        prims[:, 1]),
                                np.array(r, float), i, pure=not cart))
    return BasisSet(shells, data["name"], cart)
