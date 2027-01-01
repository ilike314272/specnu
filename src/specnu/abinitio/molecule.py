"""Molecules: atoms, positions, charge, spin multiplicity and isotopic masses.

Positions are stored in bohr. A molecule can be read from xyz text:

    3
    water (the count and this comment line are optional)
    O   0.000000   0.000000   0.117300
    H   0.000000   0.757200  -0.469200
    H   0.000000  -0.757200  -0.469200

Each line is a symbol (or atomic number) and three coordinates, in ångström unless
``units="bohr"``. An isotope is written after the symbol: ``O18``, ``C13``; ``D`` and ``T`` are
hydrogen-2 and hydrogen-3. ``H2`` therefore means deuterium, not a hydrogen molecule.
"""
from __future__ import annotations

import pathlib
import re

import numpy as np

from .constants import ANGSTROM, BOHR_ANGSTROM
from .elements import SYMBOLS, InputError, atomic_number, isotope_mass

_LINE = re.compile(r"^\s*([A-Za-z]{1,2}|\d+)[-_]?(\d*)\s*[,\s]\s*(\S+)[,\s]+(\S+)[,\s]+(\S+)\s*$")


class Molecule:
    """Atoms at fixed positions.

    Parameters: atoms (symbols or atomic numbers), coords (N x 3), units ("angstrom" or
    "bohr"), charge, multiplicity (2S+1; default: 1 for an even and 2 for an odd number of
    electrons), masses (u, default: the most abundant isotopes).
    """

    def __init__(self, atoms, coords, *, units: str = "angstrom", charge: int = 0,
                 multiplicity: int | None = None, masses=None, name: str = ""):
        self.numbers = np.array([atomic_number(a) for a in atoms], dtype=int)
        xyz = np.array(coords, dtype=float).reshape(-1, 3)
        if len(xyz) != len(self.numbers) or len(xyz) == 0:
            raise InputError("Give one position (x, y, z) for each atom.")
        if not np.isfinite(xyz).all():
            raise InputError("The coordinates must be finite numbers.")
        u = units.lower()
        if u in ("angstrom", "ang", "a", "å"):
            xyz = xyz * ANGSTROM
        elif u not in ("bohr", "au", "a.u."):
            raise InputError("Units must be 'angstrom' or 'bohr'.")
        self.coords = xyz
        self.charge = int(charge)
        self.name = name
        nel = int(self.numbers.sum()) - self.charge
        if nel < 1:
            raise InputError(f"The charge {charge} leaves no electrons.")
        if multiplicity is None:
            multiplicity = 1 + nel % 2
        self.multiplicity = int(multiplicity)
        if self.multiplicity < 1 or (nel - self.multiplicity + 1) % 2 or \
                self.multiplicity - 1 > nel:
            raise InputError(f"Multiplicity {multiplicity} is impossible with {nel} electrons. "
                             f"Use an {'even' if nel % 2 else 'odd'} multiplicity.")
        if masses is None:
            masses = [isotope_mass(z) for z in self.numbers]
        self.masses = np.array(masses, dtype=float)
        if self.masses.shape != (len(self.numbers),) or not (self.masses > 0).all():
            raise InputError("Give one positive mass (in u) for each atom.")
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1) + np.eye(len(xyz))
        if (d < 0.1).any():
            i, j = np.argwhere(d < 0.1)[0]
            raise InputError(f"Atoms {i + 1} and {j + 1} are at the same place. "
                             "Check the coordinates and their units.")

    # ---- construction -----------------------------------------------------------------

    @classmethod
    def from_xyz(cls, text: str, *, units: str = "angstrom", charge: int = 0,
                 multiplicity: int | None = None, name: str = "") -> "Molecule":
        """Read xyz text, or a file if `text` is a path to one."""
        if "\n" not in text and pathlib.Path(text).suffix.lower() in (".xyz", ".txt") \
                and pathlib.Path(text).is_file():
            name = name or pathlib.Path(text).stem
            text = pathlib.Path(text).read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines()]
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and re.fullmatch(r"\s*\d+\s*", lines[0]):
            count = int(lines[0])
            lines = lines[2:2 + count]
            if len(lines) < count:
                raise InputError(f"The xyz text announces {count} atoms but has fewer lines.")
        atoms, coords, masses = [], [], []
        for n, line in enumerate(lines, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            m = _LINE.match(line)
            if not m:
                raise InputError(f"Cannot read atom line {n}: '{line.strip()}'. Write a symbol "
                                 "and three numbers, for example 'O 0.0 0.0 0.1173'.")
            sym, iso, *xyz = m.groups()
            try:
                coords.append([float(v) for v in xyz])
            except ValueError:
                raise InputError(f"Line {n} has a coordinate that is not a number: "
                                 f"'{line.strip()}'.") from None
            z = atomic_number(sym)
            if sym.upper() == "D":
                iso = iso or "2"
            elif sym.upper() == "T":
                iso = iso or "3"
            atoms.append(z)
            masses.append(isotope_mass(z, int(iso) if iso else None))
        if not atoms:
            raise InputError("No atoms found in the xyz text.")
        return cls(atoms, coords, units=units, charge=charge, multiplicity=multiplicity,
                   masses=masses, name=name)

    def copy(self, coords=None, masses=None) -> "Molecule":
        """The same molecule with other positions (bohr) or masses (u)."""
        new = object.__new__(Molecule)
        new.__dict__ = dict(self.__dict__)
        new.coords = np.array(self.coords if coords is None else coords, float).reshape(-1, 3)
        new.masses = np.array(self.masses if masses is None else masses, float)
        return new

    def isotopologue(self, isotopes) -> "Molecule":
        """Other isotopes: a dict {atom index (0-based): mass number or mass in u}, or a list
        with one entry per atom (None keeps the default)."""
        if isinstance(isotopes, dict):
            items = isotopes.items()
        else:
            items = enumerate(isotopes)
        masses = self.masses.copy()
        for i, a in items:
            if a is None:
                continue
            if not 0 <= int(i) < self.natom:
                raise InputError(f"There is no atom {i} (atoms are numbered from 0).")
            z = int(self.numbers[int(i)])
            masses[int(i)] = isotope_mass(z, int(a)) if float(a).is_integer() and a < 300 \
                else float(a)
        return self.copy(masses=masses)

    # ---- properties --------------------------------------------------------------------

    @property
    def natom(self) -> int:
        return len(self.numbers)

    @property
    def symbols(self) -> list[str]:
        return [SYMBOLS[z] for z in self.numbers]

    @property
    def nelectron(self) -> int:
        return int(self.numbers.sum()) - self.charge

    @property
    def nalpha(self) -> int:
        return (self.nelectron + self.multiplicity - 1) // 2

    @property
    def nbeta(self) -> int:
        return (self.nelectron - self.multiplicity + 1) // 2

    def nuclear_repulsion(self) -> float:
        z, r = self.numbers.astype(float), self.coords
        d = np.linalg.norm(r[:, None] - r[None], axis=-1)
        i, j = np.triu_indices(self.natom, 1)
        return float((z[i] * z[j] / d[i, j]).sum())

    def nuclear_repulsion_gradient(self) -> np.ndarray:
        z, r = self.numbers.astype(float), self.coords
        diff = r[:, None] - r[None]
        d = np.linalg.norm(diff, axis=-1) + np.eye(self.natom)
        f = (z[:, None] * z[None] / d ** 3)
        np.fill_diagonal(f, 0.0)
        return -(f[..., None] * diff).sum(axis=1)

    def center_of_mass(self) -> np.ndarray:
        return self.masses @ self.coords / self.masses.sum()

    def inertia_tensor(self) -> np.ndarray:
        """Inertia tensor about the centre of mass in u * bohr^2."""
        r = self.coords - self.center_of_mass()
        m = self.masses
        return np.eye(3) * (m * (r * r).sum(1)).sum() - (m[:, None] * r).T @ r

    def distance(self, i: int, j: int) -> float:
        """Distance between atoms i and j (0-based) in ångström."""
        return float(np.linalg.norm(self.coords[i] - self.coords[j]) * BOHR_ANGSTROM)

    def angle(self, i: int, j: int, k: int) -> float:
        """Angle i-j-k in degrees."""
        a, b = self.coords[i] - self.coords[j], self.coords[k] - self.coords[j]
        c = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

    def to_xyz(self, comment: str = "") -> str:
        lines = [str(self.natom), comment or self.name]
        for s, (x, y, z) in zip(self.symbols, self.coords * BOHR_ANGSTROM):
            lines.append(f"{s:<2s} {x:16.10f} {y:16.10f} {z:16.10f}")
        return "\n".join(lines) + "\n"

    def __repr__(self) -> str:
        formula = "".join(f"{s}{self.symbols.count(s) if self.symbols.count(s) > 1 else ''}"
                          for s in dict.fromkeys(self.symbols))
        return (f"Molecule({formula}, charge={self.charge}, "
                f"multiplicity={self.multiplicity})")
