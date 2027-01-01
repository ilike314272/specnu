"""Molecules in a static electric (Stark) or magnetic (Zeeman) field, resolved by M.

A field along the space-fixed Z axis keeps M, the projection of the total angular momentum on Z, but
mixes different J. Each model therefore solves one block per M, containing every J from |M| to
J max, with the field terms written out between all of them:

    Stark:   H_S = -E mu_Z = -sum_g (mu_g E) phi_Zg
    Zeeman:  H_Z = -mu_N B sum_g g_gg (phi_Zg J_g + J_g phi_Zg) / 2        (rotational g tensor)
                  + g_L mu_B B L_Z + g_S mu_B B S_Z - g_r mu_N B N_Z       (linear molecules)

phi_Zg are the direction cosines between Z and the molecular axis g. Their matrix elements in the
basis |J K M> with wavefunctions D^J*_MK are

    <J' K' M|phi_Zg|J K M> = <J' K'||phi_g||J K> <J M; 1 0|J' M> / sqrt(2J'+1)

with the reduced matrix elements of :func:`.asymmetric_top._dipole`.

The field strength enters only through the products mu_g E and g mu B, which are the constants of
these models, in energy units. This keeps H linear in the constants, so the fit and the fast batch
path work unchanged. :func:`stark_energy` and :func:`zeeman_energy` convert a dipole moment and a
field, or a g factor and a field, to those constants.

Every level is a single M state, so ``Levels.J`` is 0 (degeneracy 1) and the partition function
counts each M state once, exactly as the field-free model counts 2J + 1 states per level. The
quantum number J in the labels is the J of the largest component.

Transitions: the radiation is polarised parallel (pi, Delta M = 0) or perpendicular (sigma,
Delta M = +-1) to the static field, or both ("all"). The strengths are scaled by 3 (pi) and 3/2
(sigma) so that the M components of one line add up to the field-free strength in every case.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core import units as U
from ..core.blas import one_thread
from ..core.blocks import real_csr, solve_blocks, strengths
from ..core.types import Levels
from .angular import cg2
from .asymmetric_top import QUARTIC, SEXTIC, _dipole
from .base import Constant
from .hyperfine import _AsymmetricRotor

#: Debye in C m, and the magnetons in J/T (CODATA 2018).
DEBYE = 1e-21 / 299792458.0
BOHR_MAGNETON = 9.2740100783e-24
NUCLEAR_MAGNETON = 5.0507837461e-27

_POLARISATION = Constant("polarisation", 0, "Radiation polarised 0: parallel to the field "
                         "(Delta M = 0), 1: perpendicular (Delta M = +-1), 2: both",
                         kind="count", lo=0, hi=2)
#: (Delta M values, factor on the strength) for each polarisation.
_PATTERN = {0: ((0,), 3.0), 1: ((-1, 1), 1.5), 2: ((-1, 0, 1), 1.0)}


def stark_energy(mu_debye: float, field_v_per_cm: float, units: str = "MHz") -> float:
    """mu E in `units` for a dipole moment in debye and a field in V/cm (1 D x 1 V/cm =
    0.503412 MHz)."""
    joule = mu_debye * DEBYE * field_v_per_cm * 100.0
    return joule / (U.H * U.C_CM) * U.PER_WAVENUMBER[units]


def zeeman_energy(g: float, field_tesla: float, units: str = "MHz", magneton: str = "nuclear") -> float:
    """g mu B in `units` for a field in tesla; `magneton` is "nuclear" (rotational g factors) or
    "bohr" (electron spin and orbital g factors)."""
    mu = {"nuclear": NUCLEAR_MAGNETON, "bohr": BOHR_MAGNETON}[magneton]
    return g * mu * field_tesla / (U.H * U.C_CM) * U.PER_WAVENUMBER[units]


def _cgm(J, M2, p, J2):
    """<J M; 1 p|J2 M+p> / sqrt(2 J2 + 1), with 2M = M2 (J and J2 doubled as well)."""
    return cg2(J, M2, 2, 2 * p, J2, M2 + 2 * p) / sqrt(J2 + 1.0)


def _assign(reference, vectors, labels):
    """The label of the reference state that overlaps most with each vector, one each."""
    rows, cols = linear_sum_assignment(-np.abs(reference.conj().T @ vectors) ** 2)
    out = np.empty((vectors.shape[1], labels.shape[1]), int)
    out[cols] = labels[rows]
    return out


class _FieldModel:
    """Shared machinery. A subclass provides `_layout(jmax)` -> [(key, basis)], `_terms(jmax, b)`
    -> {constant index: matrix} for block b, `_reference(c, jmax, b)` -> (vectors, labels) and
    `_dipole_block(jl, bl, ju, bu, p)` -> matrices (parallel, perpendicular-or-b, c) between
    blocks for Delta M = p."""
    exact_labels = False
    m_resolved = True       # Levels.J is 0: every level is one M state

    def _count(self, c, name):
        return int(round(float(c[self._names.index(name)])))

    @one_thread()
    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        jmax = int(jmax)
        key = self._key(c)
        layout = self._layout(jmax, key)
        jobs = []
        for b in range(len(layout)):
            t = self._terms(jmax, key, b)
            n = len(layout[b][1])
            H = np.zeros((n, n))
            for k, m in t.items():
                if c[k]:
                    H += c[k] * m
            jobs.append((n, np.arange(n * n), H.ravel(), np.empty(0, np.int64), np.empty((0, 0))))
        energy, vectors, qn = [], [], []
        for b, (w, v, _) in enumerate(solve_blocks(jobs)):
            order = np.argsort(w, kind="stable")
            w, v = w[order], v[:, order]
            ref, labels = self._reference(c, jmax, key, b)
            energy.append(w)
            vectors.append(v)
            qn.append(_assign(ref, v, labels))
        offset = np.concatenate([[0], np.cumsum([len(e) for e in energy])]).astype(np.int64)
        qn = np.concatenate(qn).astype(np.int32)
        # J (or N) is the first label in every field model
        return Levels(np.zeros(len(qn), np.int32), qn, np.concatenate(energy), offset, tuple(vectors),
                      rotation=qn[:, 0].astype(float))

    def _key(self, c):
        return ()

    def _m2(self, levels):
        """2M of every block."""
        return levels.qn[levels.offset[:-1], -1] * (1 if self._doubled else 2)

    def block_pairs(self, lower, upper):
        ml, mu = self._m2(lower), self._m2(upper)
        return [(a, b) for a in range(len(ml)) for b in np.flatnonzero(np.abs(mu - ml[a]) <= 2).tolist()]

    def dipole(self, dipole, lower, upper):
        """Adds the polarisation, taken from the lower state."""
        return tuple(dipole[:3]) + (float(self._count(lower, "polarisation")),)

    def operators(self, lower, b_lo, upper, b_up, dipole):
        pol = int(dipole[3]) if len(dipole) > 3 else 2
        kl, ku = self._key_of(lower), self._key_of(upper)
        p = int(self._m2(upper)[b_up] - self._m2(lower)[b_lo]) // 2
        allowed, factor = _PATTERN[pol]
        if p not in allowed:
            return []
        mats = self._dipole_block(int(lower.qn[:, 0].max()), kl, b_lo, int(upper.qn[:, 0].max()), ku,
                                  b_up, p)
        w = sqrt(factor)
        return [(w * mu, m, 0, 0, g) for mu, m, g in zip(dipole[:3], mats, (0, 0, 1)) if mu and m.nnz]

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])

    def derivatives(self, levels, index):
        index = np.asarray(index)
        jmax = int(levels.qn[:, 0].max())
        key = self._key_of(levels)
        out = np.zeros((len(index), len(self.constants)))
        block = np.searchsorted(levels.offset, index, "right") - 1
        for b in np.unique(block).tolist():
            at = np.flatnonzero(block == b)
            v = levels.vectors[b][:, index[at] - levels.offset[b]]
            for k, m in self._terms(jmax, key, b).items():
                out[at, k] = (v * (m @ v)).sum(0)
        return out

    def _key_of(self, levels):
        return ()


# ---- asymmetric top --------------------------------------------------------------------------------

def _molecule_j(J):
    """J_a, J_b, J_c (molecule-fixed, anomalous commutation) in the basis K = -J..J. J_c is
    returned divided by i. phi_Zc is -i times the real matrix R_c of :func:`.asymmetric_top._dipole`,
    so phi_Zc J_c = (-i R_c)(i Y) = R_c Y is real."""
    K = np.arange(-J, J + 1)
    x = J * (J + 1.0)
    lower = np.diag(np.sqrt(x - K[1:] * (K[1:] - 1.0)), 1)     # <K-1|Jx + iJy|K>
    raise_ = lower.T                                             # <K+1|Jx - iJy|K>
    return np.diag(K.astype(float)), (lower + raise_) / 2, -(lower - raise_) / 2


@lru_cache(64)
def _asym_layout(jmax):
    """[(2M, [(J, K)...])] for M = -jmax..jmax."""
    return [(2 * M, [(J, K) for J in range(abs(M), jmax + 1) for K in range(-J, J + 1)])
            for M in range(-jmax, jmax + 1)]


@lru_cache(64)
def _asym_terms(jmax, b):
    """{name: matrix} of the block: 15 rotational constants, the Stark matrices phi_a, phi_b and
    the Zeeman matrices of g_aa, g_bb, g_cc (without the minus signs)."""
    M2, basis = _asym_layout(jmax)[b]
    rot = _AsymmetricRotor()
    Js = sorted({J for J, _ in basis})
    start = {J: sum(2 * j + 1 for j in Js if j < J) for J in Js}
    n = len(basis)
    out = {k: np.zeros((n, n)) for k in list(range(15)) + ["phi_a", "phi_b", "g_aa", "g_bb", "g_cc"]}
    for J in Js:
        Uj = rot.info(J)[0]
        s = slice(start[J], start[J] + 2 * J + 1)
        for k in range(15):
            out[k][s, s] = Uj @ rot.ops(J)[k] @ Uj.T
    phi = [np.zeros((n, n)) for _ in range(3)]
    for J in Js:
        for J2 in Js:
            if abs(J2 - J) > 1:
                continue
            f = _cgm(2 * J, M2, 0, 2 * J2)
            if not f:
                continue
            for g, m in enumerate(_dipole(J, J2)):           # rows K of J (ket), columns K' of J2
                phi[g][start[J2]:start[J2] + 2 * J2 + 1, start[J]:start[J] + 2 * J + 1] = f * m.toarray().T
    out["phi_a"], out["phi_b"] = phi[0], phi[1]
    mol = [np.zeros((n, n)) for _ in range(3)]
    for J in Js:
        s = slice(start[J], start[J] + 2 * J + 1)
        for g, m in enumerate(_molecule_j(J)):
            mol[g][s, s] = m
    for g, name in enumerate(("g_aa", "g_bb", "g_cc")):
        prod = phi[g] @ mol[g]                                # for c: (-i R_c)(i Y) = R_c Y
        out[name] = 0.5 * (prod + prod.T)
    return out


@lru_cache(8192)
def _asym_dipole(jl, bl, ju, bu, p):
    """(a, b, c) transition matrices between M blocks, rows lower, c without its factor i."""
    M2l, lo = _asym_layout(jl)[bl]
    M2u, up = _asym_layout(ju)[bu]
    Jl = sorted({J for J, _ in lo})
    Ju = sorted({J for J, _ in up})
    sl = {J: sum(2 * j + 1 for j in Jl if j < J) for J in Jl}
    su = {J: sum(2 * j + 1 for j in Ju if j < J) for J in Ju}
    out = [np.zeros((len(lo), len(up))) for _ in range(3)]
    for J in Jl:
        for J2 in Ju:
            if abs(J2 - J) > 1 or J + J2 == 0:
                continue
            f = _cgm(2 * J, M2l, p, 2 * J2)
            if f:
                for g, m in enumerate(_dipole(J, J2)):
                    out[g][sl[J]:sl[J] + 2 * J + 1, su[J2]:su[J2] + 2 * J2 + 1] = f * m.toarray()
    return tuple(real_csr(d) for d in out)


class StarkZeemanTop(_FieldModel):
    """Asymmetric top in an electric or magnetic field (M resolved)
    (model "asymmetric-top-field")."""
    name = "asymmetric-top-field"
    title = "Asymmetric top in an electric or magnetic field (M resolved)"
    qn_names = ("J", "Ka", "Kc", "M")
    _doubled = False
    constants = QUARTIC + SEXTIC + (
        Constant("muE_a", 0.05, "Stark energy mu_a E: dipole component along a times the field"),
        Constant("muE_b", 0.0, "Stark energy mu_b E: dipole component along b times the field"),
        Constant("gB_aa", 0.0, "Zeeman energy g_aa mu_N B of the rotational g tensor"),
        Constant("gB_bb", 0.0, "Zeeman energy g_bb mu_N B of the rotational g tensor"),
        Constant("gB_cc", 0.0, "Zeeman energy g_cc mu_N B of the rotational g tensor"),
        _POLARISATION,
    )
    _names = [c.name for c in constants]
    _index = {k: k for k in range(15)} | {"phi_a": 15, "phi_b": 16, "g_aa": 17, "g_bb": 18, "g_cc": 19}

    def _layout(self, jmax, key):
        return _asym_layout(jmax)

    def _terms(self, jmax, key, b):
        out = {}
        for name, m in _asym_terms(jmax, b).items():
            sign = -1.0 if isinstance(name, str) else 1.0
            out[self._index[name]] = sign * m
        return out

    def _reference(self, c, jmax, key, b):
        rot = _AsymmetricRotor()
        M2, basis = _asym_layout(jmax)[b]
        Js = sorted({J for J, _ in basis})
        n = len(basis)
        R, labels, at = np.zeros((n, n)), [], 0
        for J in Js:
            V, lab = rot.reference(J, c)
            R[at:at + 2 * J + 1, at:at + 2 * J + 1] = rot.info(J)[0] @ V
            labels += [(J, ka, kc, M2 // 2) for ka, kc in lab.tolist()]
            at += 2 * J + 1
        return R, np.array(labels)

    def _dipole_block(self, jl, kl, bl, ju, ku, bu, p):
        return _asym_dipole(jl, bl, ju, bu, p)

    def spin_class(self, levels):
        return 2 * (levels.qn[:, 1] % 2) + levels.qn[:, 2] % 2

    spin_classes = ("Ka even, Kc even", "Ka even, Kc odd", "Ka odd, Kc even", "Ka odd, Kc odd")

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 0].max())

    def format_qn(self, qn):
        return f"{qn[0]}({qn[1]},{qn[2]}) M={qn[3]}"


# ---- linear molecule, singlet ---------------------------------------------------------------------

@lru_cache(64)
def _lin_layout(jmax, lam):
    omegas = (0,) if lam == 0 else (lam, -lam)
    return [(2 * M, [(J, w) for J in range(max(abs(M), lam), jmax + 1) for w in omegas])
            for M in range(-jmax, jmax + 1)]


@lru_cache(256)
def _lin_terms(jmax, lam, b):
    M2, basis = _lin_layout(jmax, lam)[b]
    n = len(basis)
    names = ("B", "D", "H", "q", "qD", "phi", "M", "L")
    out = {k: np.zeros((n, n)) for k in names}
    for i, (J, w) in enumerate(basis):
        x = J * (J + 1.0)
        out["B"][i, i], out["D"][i, i], out["H"][i, i] = x, -x * x, x ** 3
        out["M"][i, i] = M2 / 2
        for j, (J2, w2) in enumerate(basis):
            if J2 == J and w2 == -w and w:
                out["q"][i, j], out["qD"][i, j] = x / 2, x * x / 2
            if w2 == w and abs(J2 - J) <= 1:
                f = sqrt(2 * J + 1.0) * cg2(2 * J, 2 * w, 2, 0, 2 * J2, 2 * w) * _cgm(2 * J, M2, 0, 2 * J2)
                out["phi"][j, i] = f
                out["L"][j, i] = w * f
    return out


@lru_cache(8192)
def _lin_dipole(jl, laml, bl, ju, lamu, bu, p):
    M2l, lo = _lin_layout(jl, laml)[bl]
    M2u, up = _lin_layout(ju, lamu)[bu]
    out = [np.zeros((len(lo), len(up))) for _ in range(3)]
    for i, (J, w) in enumerate(lo):
        for j, (J2, w2) in enumerate(up):
            q = w2 - w
            if abs(q) > 1 or abs(J2 - J) > 1 or J + J2 == 0:
                continue
            out[min(abs(q), 1)][i, j] = sqrt(2 * J + 1.0) * cg2(2 * J, 2 * w, 2, 2 * q, 2 * J2, 2 * w2) \
                * _cgm(2 * J, M2l, p, 2 * J2)
    return tuple(real_csr(d) for d in out)


class StarkZeemanLinear(_FieldModel):
    """Linear molecule (singlet) in an electric or magnetic field (M resolved)
    (model "linear-field")."""
    name = "linear-field"
    title = "Linear molecule (singlet) in an electric or magnetic field (M resolved)"
    qn_names = ("J", "e/f", "M")
    _doubled = False
    constants = (
        Constant("Lambda", 0, "0 for a Sigma+ state, 1 for Pi, 2 for Delta", kind="count", lo=0, hi=2),
        Constant("B", 0.43, "Rotational constant"),
        Constant("D", 0.0, "Centrifugal distortion"),
        Constant("H", 0.0, "Centrifugal distortion, sixth order"),
        Constant("q", 0.0, "Lambda doubling: e and f levels split by q J(J+1)"),
        Constant("qD", 0.0, "Lambda doubling, times J^2 (J+1)^2"),
        Constant("muE", 0.02, "Stark energy mu E: dipole moment times the field"),
        Constant("gB_r", 0.0, "Rotational Zeeman energy g_r mu_N B; levels move by -g_r mu_N B M"),
        Constant("gB_L", 0.0, "Orbital Zeeman energy g_L mu_B B, for Lambda > 0"),
        _POLARISATION,
    )
    _names = [c.name for c in constants]
    spin_classes = ("Parity +", "Parity -")

    def _key(self, c):
        return (self._count(c, "Lambda"),)

    def _key_of(self, levels):
        return (self._lambda(levels),)

    @staticmethod
    def _lambda(levels):
        """Lambda = the lowest J present."""
        return int(levels.qn[:, 0].min())

    def _layout(self, jmax, key):
        return _lin_layout(jmax, key[0])

    def _terms(self, jmax, key, b):
        t = _lin_terms(jmax, key[0], b)
        return {1: t["B"], 2: t["D"], 3: t["H"], 4: t["q"], 5: t["qD"], 6: -t["phi"], 7: -t["M"],
                8: t["L"]}

    def _reference(self, c, jmax, key, b):
        lam = key[0]
        M2, basis = _lin_layout(jmax, lam)[b]
        n = len(basis)
        R, labels = np.zeros((n, n)), []
        if lam == 0:
            return np.eye(n), np.array([(J, 1, M2 // 2) for J, _ in basis])
        for i in range(0, n, 2):
            R[i:i + 2, i:i + 2] = np.array([[1, 1], [1, -1]]) / sqrt(2)
            labels += [(basis[i][0], 1, M2 // 2), (basis[i][0], -1, M2 // 2)]
        return R, np.array(labels)

    def _dipole_block(self, jl, kl, bl, ju, ku, bu, p):
        return _lin_dipole(jl, kl[0], bl, ju, ku[0], bu, p)

    def spin_class(self, levels):
        return (levels.qn[:, 0] % 2) ^ (levels.qn[:, 1] < 0)

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 0].max())

    def format_qn(self, qn):
        return f"J={qn[0]}{'e' if qn[1] > 0 else 'f'} M={qn[2]}"


# ---- 2-Sigma molecule -------------------------------------------------------------------------------

@lru_cache(64)
def _doublet_layout(nmax):
    """[(2M, [(N, 2M_N, 2M_S)...])] for 2M = -(2 nmax + 1) .. 2 nmax + 1."""
    out = []
    for M2 in range(-2 * nmax - 1, 2 * nmax + 2, 2):
        basis = [(N, M2 - s, s) for N in range(nmax + 1) for s in (1, -1) if abs(M2 - s) <= 2 * N]
        out.append((M2, basis))
    return out


@lru_cache(256)
def _doublet_terms(nmax, b):
    M2, basis = _doublet_layout(nmax)[b]
    n = len(basis)
    out = {k: np.zeros((n, n)) for k in ("B", "D", "gamma", "phi", "S", "N")}
    where = {x: i for i, x in enumerate(basis)}
    for i, (N, mn, ms) in enumerate(basis):
        x = N * (N + 1.0)
        out["B"][i, i], out["D"][i, i] = x, -x * x
        out["gamma"][i, i] += mn * ms / 4
        out["S"][i, i], out["N"][i, i] = ms / 2, mn / 2
        if ms == 1:                              # 1/2 (N+ S- + N- S+): |mn, +1/2> <-> |mn+1, -1/2>
            j = where.get((N, mn + 2, -1))
            if j is not None:
                v = 0.5 * sqrt(x - (mn / 2) * (mn / 2 + 1))
                out["gamma"][i, j] = out["gamma"][j, i] = v
        for N2 in (N - 1, N + 1):
            j = where.get((N2, mn, ms))
            if j is not None:
                out["phi"][j, i] = sqrt(2 * N + 1.0) * cg2(2 * N, 0, 2, 0, 2 * N2, 0) * _cgm(2 * N, mn, 0, 2 * N2)
    return out


@lru_cache(8192)
def _doublet_dipole(nl, bl, nu, bu, p):
    M2l, lo = _doublet_layout(nl)[bl]
    M2u, up = _doublet_layout(nu)[bu]
    where = {x: j for j, x in enumerate(up)}
    out = np.zeros((len(lo), len(up)))
    for i, (N, mn, ms) in enumerate(lo):
        for N2 in (N - 1, N + 1):
            j = where.get((N2, mn + 2 * p, ms))
            if j is not None:
                out[i, j] = sqrt(2 * N + 1.0) * cg2(2 * N, 0, 2, 0, 2 * N2, 0) * _cgm(2 * N, mn, p, 2 * N2)
    z = real_csr(np.zeros((len(lo), len(up))))
    return real_csr(out), z, z


class StarkZeemanDoublet(_FieldModel):
    """2-Sigma linear molecule in a magnetic or electric field (M resolved)
    (model "linear-doublet-field")."""
    name = "linear-doublet-field"
    title = "2-Sigma linear molecule in a magnetic or electric field (M resolved)"
    qn_names = ("N", "2J", "2M")
    _doubled = True
    constants = (
        Constant("B", 1.9, "Rotational constant"),
        Constant("D", 0.0, "Centrifugal distortion"),
        Constant("gamma", 0.01, "Spin-rotation coupling gamma N.S"),
        Constant("muE", 0.0, "Stark energy mu E: dipole moment times the field"),
        Constant("gB_S", 0.05, "Electron-spin Zeeman energy g_S mu_B B (g_S = 2.0023)"),
        Constant("gB_N", 0.0, "Rotational Zeeman energy g_r mu_N B; levels move by -g_r mu_N B M_N"),
        _POLARISATION,
    )
    _names = [c.name for c in constants]
    spin_classes = ("Parity +", "Parity -")

    def _layout(self, jmax, key):
        return _doublet_layout(jmax)

    def _terms(self, jmax, key, b):
        t = _doublet_terms(jmax, b)
        return {0: t["B"], 1: t["D"], 2: t["gamma"], 3: -t["phi"], 4: t["S"], 5: -t["N"]}

    def _reference(self, c, jmax, key, b):
        M2, basis = _doublet_layout(jmax)[b]
        cols, labels = [], []
        for N in range(jmax + 1):
            for J2 in (2 * N + 1, 2 * N - 1):
                if J2 < 0 or abs(M2) > J2:
                    continue
                v = np.array([cg2(2 * N, mn, 1, ms, J2, M2) if n_ == N else 0.0 for n_, mn, ms in basis])
                cols.append(v)
                labels.append((N, J2, M2))
        return np.column_stack(cols), np.array(labels)

    def _dipole_block(self, jl, kl, bl, ju, ku, bu, p):
        return _doublet_dipole(jl, bl, ju, bu, p)

    def spin_class(self, levels):
        return levels.qn[:, 0] % 2

    def jmax_for(self, qn):
        return int(np.asarray(qn)[:, 0].max())

    def format_qn(self, qn):
        return f"N={qn[0]} J={qn[1]}/2 M={qn[2]}/2"
