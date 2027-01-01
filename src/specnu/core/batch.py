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
from .simulate import _NOISE, MAX_LINES, SimulationError, line_list, line_shapes, log_partition

_TOL = 1e-13
#: What follows the constants in a trial. Trials may end after mu_c: the rest is then as in `Batch`.
TAIL = ("te", "temperature", "doppler", "lorentz", "mu_a", "mu_b", "mu_c", "lorentz_j", "lorentz_jj",
        "saturation", "spin_1", "spin_2", "spin_3", "spin_4")


@lru_cache(8)
def _matrices(model, fixed, jmax):
    """H = sum_k c_k O_k of every block, from the eigenvalues and eigenvectors that `model.levels`
    gives for one constant at a time: H = V E V^H whatever the basis.

    `fixed` holds the whole numbers among the constants. Returns (reference levels, blocks) with one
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
            H = np.tril((v * e) @ v.conj().T)
            at = np.flatnonzero(np.abs(H) > _TOL * max(1e-300, np.abs(e).max(initial=0)))
            row.append((at, H.flat[at]))
        parts.append(row)
    blocks = []
    for b in range(len(levels.offset) - 1):
        n = levels.vectors[b].shape[0]
        at = np.unique(np.concatenate([p[b][0] for p in parts]))
        full = np.zeros((len(at), len(base)), np.result_type(*(p[b][1] for p in parts)))
        for k, p in zip(energies, parts):
            full[np.searchsorted(at, p[b][0]), k] = p[b][1]
        if full.dtype.kind == "c" and not full.imag.any():
            full = full.real
        degeneracy = 2 * levels.J[levels.offset[b]] + 1 if n else 1.0
        blocks.append((n, at.astype(np.int64), full, float(degeneracy)))
    return levels, blocks


def _spin(model, vectors_of):
    """The projectors [classes, n, n] on the nuclear-spin classes for every block, where the classes
    are true symmetries."""
    out = []
    for lv in vectors_of:
        g = np.equal.outer(np.arange(len(model.spin_classes)), model.spin_class(lv))
        out.append([np.array([(v * row) @ v.conj().T for row in g[:, lv.offset[b]:lv.offset[b + 1]]])
                    for b, v in enumerate(lv.vectors)])
    for a, b in zip(*out):
        if a.size and np.abs(a - b).max() > 1e-9:
            raise ValueError("The nuclear-spin classes of this model are not exact.")
    return out[0]


class Batch:
    """Spectra of one model on the grid x0 + i dx, i < n.

    A trial is a row: ground constants, excited constants (electronic spectra only), then the numbers of
    `TAIL`. Trials may change all but the constants that are whole numbers, which are those given here.
    `spin` are the nuclear-spin weights of trials that end before them; they all count alike if it is
    None and `spin_free` is False.
    """

    def __init__(self, model, ground, excited, *, rotational, jmax, units, cutoff, x0, dx, n, spin=None,
                 spin_free=False):
        self.model, self.rotational, self.jmax, self.units = model, rotational, int(jmax), units
        self.ground, self.excited = np.array(ground, float), np.array(excited, float)
        self.cutoff = float(cutoff)
        self.spin = np.ones(len(model.spin_classes)) if spin is None and spin_free else spin
        self.x0, self.dx, self.n = float(x0), float(dx), int(n)
        self.size = len(self.ground) * (1 if rotational else 2)
        self.native = None
        # M-resolved levels keep their rotational J apart, which the compiled kernel does not read
        if native.available() and hasattr(model, "operators") and not getattr(model, "m_resolved", False):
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
        return tuple((k, float(c[k])) for k, q in enumerate(self.model.constants) if q.kind == "count")

    def _prepare(self):
        m, sides = self.model, [self.ground] + ([] if self.rotational else [self.excited])
        found = [_matrices(m, self._fixed(c), self.jmax) for c in sides]
        lower, upper = found[0][0], found[-1][0]
        spin = None
        if self.spin is not None:
            near = self.ground * (1 + 0.03 * np.sin(1.0 + np.arange(len(self.ground))))
            for k, v in self._fixed(self.ground):
                near[k] = v
            spin = _spin(m, [m.levels(c, self.jmax) for c in (self.ground, near)])
        # dipole components among the constants, as columns of a trial
        ng = len(self.ground)
        more = [s * ng + k for s in range(len(sides)) for k, c in enumerate(m.constants) if c.kind == "dipole"]

        def operators(mu, change=None):
            if hasattr(m, "dipole"):
                both = np.concatenate(sides)
                both[more] = 1.0
                if change is not None:
                    both[change] = 2.0
                mu = m.dipole(mu, both[:ng], both[-ng:])
            pairs, terms = [], []
            for a, b in m.block_pairs(lower, upper):
                new = m.operators(lower, a, upper, b, mu)
                if new:
                    pairs.append((a, b, len(terms), len(new)))
                    terms += new
            return pairs, terms
        pairs, terms = operators((1.0, 1.0, 1.0))
        one = np.array([t[0] for t in terms], float)

        def part(mu, change=None):
            _, new = operators(mu, change)
            if len(new) != len(terms):
                raise ValueError("The dipole operators do not depend linearly on the dipole.")
            return np.array([t[0] for t in new], float) - one
        weight, second = np.zeros((len(terms), 7)), []
        for i in range(3):
            weight[:, i + 1] = part(tuple(1.0 + (i == k) for k in range(3)))
        for column in more:
            w = part((1.0, 1.0, 1.0), column)
            if w.any():
                if len(second) == 3:
                    raise ValueError("This model has too many dipole components.")
                weight[:, 4 + len(second)] = w
                second.append(column)
        weight[:, 0] = one - weight[:, 1:].sum(1)
        return native.BatchModel([b for _, b in found], spin, np.array(pairs, np.int64), terms, weight,
                                 second + [-1] * (3 - len(second)))

    def _rows(self, trials):
        trials = np.ascontiguousarray(np.atleast_2d(trials), float)
        short = self.size + len(TAIL) - trials.shape[1]
        if short not in (0, len(TAIL) - 7):
            raise ValueError(f"A trial needs {self.size + len(TAIL)} numbers.")
        if not short:
            return trials
        rest = np.ones(len(TAIL) - 7)
        rest[:3] = 0.0
        if self.spin is not None:
            rest[3:3 + len(self.spin)] = self.spin
        return np.hstack([trials, np.tile(rest, (len(trials), 1))])

    @one_thread()
    def spectra(self, trials, *, _threads=0):
        """(spectra [trials, n], whether each could be calculated)."""
        return self.partitioned(trials, _threads=_threads)[:2]

    @one_thread()
    def partitioned(self, trials, *, _threads=0):
        """As :meth:`spectra`, and the logarithm of each partition function (`log_partition`)."""
        trials = self._rows(trials)
        tail = trials[:, self.size:]
        width = tail[:, 2:4].max(1, initial=0) if len(trials) else np.ones(0)
        if self.native is not None and ((width >= 1e-6) & (width <= 1e6)).all():
            rows = trials.copy()
            rows[:, self.size + 1] *= U.kt(1.0, self.units)
            y, status, log_q = self.native.run(
                rows, strength=U.LINE_STRENGTH / U.PER_WAVENUMBER[self.units], cutoff=self.cutoff,
                noise=_NOISE, max_lines=MAX_LINES, x0=self.x0, dx=self.dx, n=self.n, _threads=_threads)
            return y, status == 0, log_q
        y, ok, log_q = np.zeros((len(trials), self.n)), np.zeros(len(trials), bool), np.zeros(len(trials))
        ng, last = len(self.ground), None
        for i, t in enumerate(trials):
            if not np.isfinite(t).all():
                continue
            g, e, (te, temp, doppler, lorentz, *mu) = t[:ng], t[ng:self.size], t[self.size:self.size + 7]
            slope, curve, saturation, *weights = t[self.size + 7:]
            if last is None or not np.array_equal(last[0], g):
                last = g, self.model.levels(g, self.jmax)
            lower = last[1]
            upper = lower if self.rotational else self.model.levels(e, self.jmax)
            if hasattr(self.model, "dipole"):
                mu = self.model.dipole(tuple(mu), g, g if self.rotational else e)
            spin = None if self.spin is None else np.array(weights)[self.model.spin_class(lower)]
            try:
                lines = line_list(self.model, lower, upper, origin=te, temperature=temp, dipole=mu,
                                  units=self.units, cutoff=self.cutoff, spin=spin)
                s, w = line_shapes(lines, lower, upper, temperature=temp, units=self.units, lorentz=lorentz,
                                   lorentz_j=slope, lorentz_jj=curve, saturation=saturation, spin=spin)
                y[i] = synthesize(self.x0, self.dx, self.n, lines.freq, s, doppler, w)
                log_q[i] = log_partition(lower, temp, self.units, spin)
                ok[i] = True
            except (SimulationError, ValueError):
                pass
        return y, ok, log_q


__all__ = ["TAIL", "Batch"]
