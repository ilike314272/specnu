"""Spectra for many sets of constants at once.

A search or a sampler needs tens of thousands of spectra that differ only in their constants. All
Hamiltonians here are linear in the constants, so the matrices of one model and J max are worked out
once and native/batch.cpp does the rest on the P-cores. Without the native code, or where a model
does not fit this scheme, the same spectra are calculated one after the other.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .. import native
from . import units as U
from .blas import one_thread
from .profile import synthesize
from .simulate import _NOISE, MAX_LINES, SimulationError, line_list

_TOL = 1e-13


@lru_cache(8)
def _matrices(model, fixed, jmax):
    """H = sum_k c_k O_k of every block, from the eigenvalues and eigenvectors that `model.levels`
    gives for one constant at a time: H = V E V^H whatever the basis.

    `fixed` holds the constants that are not energies. Returns (reference levels, blocks) with one
    (n, at, coefficients [elements, constants], degeneracy) per block."""
    energies = [k for k, c in enumerate(model.constants) if c.kind == "energy"]
    base = np.zeros(len(model.constants))
    for k, v in fixed:
        base[k] = v
    parts, levels = [], None
    for k in energies:
        c = base.copy()
        c[k] = 1.0
        new = model.levels(c, jmax)
        if levels is not None and not np.array_equal(new.offset, levels.offset):
            raise ValueError("The blocks of this model depend on its constants.")
        levels = new
        row = []
        for b, v in enumerate(new.vectors):
            if v.shape[0] != v.shape[1]:
                raise ValueError("The eigenvectors of this model are not complete.")
            e = new.energy[new.offset[b]:new.offset[b + 1]]
            H = (v * e) @ v.conj().T
            row.append(np.where(np.abs(H) > _TOL * max(1e-300, np.abs(e).max(initial=0)), H, 0))
        parts.append(row)
    blocks = []
    for b in range(len(levels.offset) - 1):
        H = np.array([p[b] for p in parts])
        n = H.shape[1]
        H = np.tril(H).reshape(len(H), n * n)
        at = np.flatnonzero((H != 0).any(0))
        full = np.zeros((len(at), len(base)), H.dtype)
        full[:, energies] = H[:, at].T
        if full.dtype.kind == "c" and not full.imag.any():
            full = full.real
        degeneracy = 2 * levels.J[levels.offset[b]] + 1 if n else 1.0
        blocks.append((n, at.astype(np.int64), full, float(degeneracy)))
    return levels, blocks


def _spin(model, levels, vectors_of, weights):
    """Elements of G = sum_class g P_class for every block, where the class is a true symmetry."""
    out = []
    for lv in vectors_of:
        g = weights[model.spin_class(lv)]
        out.append([(v * g[lv.offset[b]:lv.offset[b + 1]]) @ v.conj().T
                    for b, v in enumerate(lv.vectors)])
    for a, b in zip(*out):
        if a.size and np.abs(a - b).max() > 1e-9 * max(weights):
            raise ValueError("The nuclear-spin classes of this model are not exact.")
    return out[0]


class Batch:
    """Spectra of one model on the grid x0 + i dx, i < n.

    A trial is a row: ground constants, excited constants (electronic spectra only), then origin,
    temperature, Doppler and Lorentz width, mu_a, mu_b, mu_c. Trials may change constants of the kind
    "energy" and the last seven; the other constants are those given here.
    """

    def __init__(self, model, ground, excited, *, rotational, jmax, units, cutoff, x0, dx, n, spin=None):
        self.model, self.rotational, self.jmax, self.units = model, rotational, int(jmax), units
        self.ground, self.excited = np.array(ground, float), np.array(excited, float)
        self.cutoff, self.spin = float(cutoff), spin
        self.x0, self.dx, self.n = float(x0), float(dx), int(n)
        self.size = len(self.ground) * (1 if rotational else 2)
        self.native = None
        if native.available() and hasattr(model, "operators"):
            try:
                self.native = self._prepare()
            except ValueError:      # this model needs the general way
                pass

    def on(self, x0, dx, n):
        """The same spectra on another grid."""
        other = object.__new__(Batch)
        other.__dict__ |= self.__dict__ | {"x0": float(x0), "dx": float(dx), "n": int(n)}
        return other

    def _fixed(self, c):
        return tuple((k, float(c[k])) for k, q in enumerate(self.model.constants) if q.kind != "energy")

    def _prepare(self):
        m, sides = self.model, [self.ground] + ([] if self.rotational else [self.excited])
        found = [_matrices(m, self._fixed(c), self.jmax) for c in sides]
        lower, upper = found[0][0], found[-1][0]
        spin = None
        if self.spin is not None:
            near = self.ground * (1 + 0.03 * np.sin(1.0 + np.arange(len(self.ground))))
            for k, v in self._fixed(self.ground):
                near[k] = v
            spin = _spin(m, lower, [m.levels(c, self.jmax) for c in (self.ground, near)], self.spin)

        def operators(mu):
            if hasattr(m, "dipole"):
                mu = m.dipole(mu, self.ground, sides[-1])
            pairs, terms = [], []
            for a, b in m.block_pairs(lower, upper):
                new = m.operators(lower, a, upper, b, mu)
                if new:
                    pairs.append((a, b, len(terms), len(new)))
                    terms += new
            return pairs, terms
        pairs, terms = operators((1.0, 1.0, 1.0))
        weight = np.empty((len(terms), 4))
        one = np.array([t[0] for t in terms], float)
        for i in range(3):
            _, more = operators(tuple(1.0 + (i == k) for k in range(3)))
            if len(more) != len(terms):
                raise ValueError("The dipole operators do not depend linearly on the dipole.")
            weight[:, i + 1] = np.array([t[0] for t in more], float) - one
        weight[:, 0] = one - weight[:, 1:].sum(1)
        return native.BatchModel([b for _, b in found], spin, np.array(pairs, np.int64), terms, weight)

    @one_thread()
    def spectra(self, trials, *, _threads=0):
        """(spectra [trials, n], whether each could be calculated)."""
        trials = np.ascontiguousarray(np.atleast_2d(trials), float)
        if trials.shape[1] != self.size + 7:
            raise ValueError(f"A trial needs {self.size + 7} numbers.")
        width = trials[:, -5:-3].max(1, initial=0) if len(trials) else np.ones(0)
        if self.native is not None and ((width >= 1e-6) & (width <= 1e6)).all():
            rows = trials.copy()
            kt = U.kt(1.0, self.units)
            rows[:, -6] *= kt
            y, status = self.native.run(
                rows, strength=U.LINE_STRENGTH / U.PER_WAVENUMBER[self.units], cutoff=self.cutoff,
                noise=_NOISE, max_lines=MAX_LINES, x0=self.x0, dx=self.dx, n=self.n, _threads=_threads)
            return y, status == 0
        y, ok = np.zeros((len(trials), self.n)), np.zeros(len(trials), bool)
        ng, last = len(self.ground), None
        for i, t in enumerate(trials):
            if not np.isfinite(t).all():
                continue
            g, e, (te, temp, doppler, lorentz, *mu) = t[:ng], t[ng:self.size], t[self.size:]
            if last is None or not np.array_equal(last[0], g):
                last = g, self.model.levels(g, self.jmax)
            lower = last[1]
            upper = lower if self.rotational else self.model.levels(e, self.jmax)
            if hasattr(self.model, "dipole"):
                mu = self.model.dipole(tuple(mu), g, g if self.rotational else e)
            spin = None if self.spin is None else self.spin[self.model.spin_class(lower)]
            try:
                lines = line_list(self.model, lower, upper, origin=te, temperature=temp, dipole=mu,
                                  units=self.units, cutoff=self.cutoff, spin=spin)
                y[i] = synthesize(self.x0, self.dx, self.n, lines.freq, lines.intensity, doppler, lorentz)
                ok[i] = True
            except (SimulationError, ValueError):
                pass
        return y, ok


__all__ = ["Batch"]
