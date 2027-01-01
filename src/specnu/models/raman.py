"""Raman and two-photon transitions of linear molecules, symmetric tops and asymmetric tops.

The transition operator is the polarisability tensor, split into a rank-0 (isotropic) and a rank-2
(anisotropic) part. In the molecule-fixed frame, with x = b, y = c, z = a,

    alpha^(0)   = -sqrt(3) alpha_bar                      alpha_bar = (alpha_aa + alpha_bb + alpha_cc)/3
    alpha^(2)_0 = sqrt(2/3) gamma                         gamma = alpha_aa - (alpha_bb + alpha_cc)/2
    alpha^(2)_+-2 = delta / 2                             delta = alpha_bb - alpha_cc

(for a vibrational Raman band these are the derivatives with respect to the normal coordinate times
the vibrational matrix element). The rank-0 part gives only Delta J = 0 (Q branch); the rank-2 part
gives Delta J = 0, +-1, +-2 (O, P, Q, R, S branches). With S_k = sum over M, M', p of
|<f|alpha^(k)_p|i>|^2, a transition scatters

    I = P_0 S_0 + P_2 S_2

where the polarisation factors P_k = |[e_1 x e_2]^k|^2 / (2k + 1) depend on the polarisations e_1, e_2
of the two photons (Long, *The Raman Effect*, ch. 5; Bray and Hochstrasser 1976):

    geometry                                              P_0     P_2
    0  parallel polarisations (also: two-photon, same linear polarisation)   1/3     2/15
    1  perpendicular polarisations                        0       1/10
    2  90 degree scattering, polarised laser, no analyser 1/3     7/30
    3  90 degree scattering, unpolarised laser            1/6     13/60
    4  S_0 + S_2 (the two invariants, unweighted)         1       1

For a vibrational band summed over the rotational structure this gives the classical
(45 alpha_bar^2 + 4 gamma^2)/45 and 3 gamma^2/45 for geometries 0 and 1, and the depolarisation ratio
rho = 3 gamma^2/(45 alpha_bar^2 + 4 gamma^2).

The dipole inputs of a band are reused: mu_a is alpha_bar, mu_b is gamma and mu_c is delta. The
simulation in the app weights lines like absorption lines (frequency times population difference);
:func:`raman_lines` gives the Raman intensities proper, with the (nu_laser - nu)^4 factor and both
Stokes and anti-Stokes lines.
"""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np

from ..core import units as U
from ..core.blocks import real_csr, strengths
from ..core.simulate import SimulationError
from ..core.types import Levels, LineList
from .angular import rotor_tensor
from .asymmetric_top import QUARTIC, SEXTIC, AsymmetricTop
from .base import Constant
from .symmetric_top import SymmetricTop, _block

#: (P_0, P_2) of each geometry.
GEOMETRIES = {0: (1 / 3, 2 / 15), 1: (0.0, 1 / 10), 2: (1 / 3, 7 / 30), 3: (1 / 6, 13 / 60), 4: (1.0, 1.0)}
_GEOMETRY = Constant("geometry", 0, "Polarisation geometry: 0 parallel, 1 perpendicular, 2 90 degree "
                     "scattering of polarised light, 3 of unpolarised light, 4 sum of both invariants",
                     kind="count", lo=0, hi=4)


def depolarisation_ratio(alpha_bar: float, gamma: float, unpolarised: bool = False) -> float:
    """rho = I_perp / I_par of a vibrational Raman band: 3 gamma^2/(45 a^2 + 4 gamma^2) for a
    polarised laser, 6 gamma^2/(45 a^2 + 7 gamma^2) for unpolarised light."""
    a2, g2 = 45 * alpha_bar ** 2, gamma ** 2
    return 6 * g2 / (a2 + 7 * g2) if unpolarised else 3 * g2 / (a2 + 4 * g2)


def placzek_teller(J, K, J2):
    """Placzek-Teller coefficient b(J K -> J2 K) = <J K; 2 0|J2 K>^2 of a symmetric top (K = 0 for
    a linear molecule); the rank-2 strength of the line is (2J+1) b |alpha^(2)_0|^2."""
    from .angular import cg2
    return cg2(2 * J, 2 * K, 4, 0, 2 * J2, 2 * K) ** 2


class _Raman:
    """Shared parts; a subclass defines `_rank(lower, b_lo, upper, b_up)` -> (R0, R2_0, R2_2) in
    the block bases (rows lower, columns upper), or None where the blocks are not connected."""
    exact_labels = True

    def dipole(self, dipole, lower, upper):
        """(alpha_bar, gamma, delta) from mu_a, mu_b, mu_c, and the geometry of the lower state."""
        return tuple(dipole[:3]) + (float(round(float(lower[self._geometry_index]))),)

    def operators(self, lower, b_lo, upper, b_up, dipole):
        geometry = int(dipole[3]) if len(dipole) > 3 else 0
        p0, p2 = GEOMETRIES[geometry]
        mats = self._rank(lower, b_lo, upper, b_up)
        if mats is None:
            return []
        r0, r20, r22 = mats
        out = []
        if p0 and dipole[0] and r0.nnz:
            out.append((sqrt(3 * p0) * dipole[0], r0, 0, 0, 0))
        if p2 and dipole[1] and r20.nnz:
            out.append((sqrt(p2 * 2 / 3) * dipole[1], r20, 0, 0, 1))
        if p2 and len(dipole) > 2 and dipole[2] and r22.nnz:
            out.append((sqrt(p2) / 2 * dipole[2], r22, 0, 0, 1))
        return out

    def strengths(self, lower, b_lo, upper, b_up, dipole):
        return strengths(self.operators(lower, b_lo, upper, b_up, dipole),
                         lower.vectors[b_lo], upper.vectors[b_up])


@lru_cache(4096)
def _k_tensors(J, J2):
    """Rank 0 and rank 2 (q = 0 and q = +-2 summed) in the signed K bases, rows J (lower)."""
    r0 = rotor_tensor(J, J2, 0, {0: 1.0}).T if J == J2 else np.zeros((2 * J + 1, 2 * J2 + 1))
    r20 = rotor_tensor(J, J2, 2, {0: 1.0}).T
    r22 = rotor_tensor(J, J2, 2, {2: 1.0, -2: 1.0}).T
    return r0, r20, r22


class RamanAsymmetricTop(_Raman, AsymmetricTop):
    """Asymmetric top, Raman or two-photon (model "asymmetric-top-raman")."""
    name = "asymmetric-top-raman"
    title = "Asymmetric top, Raman or two-photon"
    constants = QUARTIC + SEXTIC + (_GEOMETRY,)
    _geometry_index = 15

    def levels(self, constants, jmax):
        return _ASYMMETRIC.levels(np.asarray(constants, float)[:15], jmax)

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in range(j - 2, j + 3) if 0 <= k < n]

    def _rank(self, lower, b_lo, upper, b_up):
        return tuple(real_csr(m) for m in _k_tensors(b_lo, b_up))

    def derivatives(self, levels, index):
        out = np.zeros((len(index), len(self.constants)))
        out[:, :15] = _ASYMMETRIC.derivatives(levels, index)
        return out


_ASYMMETRIC, _SYMMETRIC = AsymmetricTop(), SymmetricTop()


class RamanSymmetricTop(_Raman, SymmetricTop):
    """A non-degenerate (A) vibronic state; the levels are those of :class:`.SymmetricTop`."""
    name = "symmetric-top-raman"
    title = "Symmetric top, Raman or two-photon"
    constants = SymmetricTop.constants[:9] + (_GEOMETRY,)
    _geometry_index = 9

    def levels(self, constants, jmax):
        c = np.zeros(len(SymmetricTop.constants))
        c[:9] = np.asarray(constants, float)[:9]
        return _SYMMETRIC.levels(c, jmax)

    def block_pairs(self, lower, upper):
        (Jl, _), (Ju, _) = self._blocks(lower), self._blocks(upper)
        return [(a, b) for a in range(len(Jl)) for b in np.flatnonzero(np.abs(Ju - Jl[a]) <= 2).tolist()]

    def _rank(self, lower, b_lo, upper, b_up):
        (Jl, pl), (Ju, pu) = self._blocks(lower), self._blocks(upper)
        return _symmetric_rank(int(Jl[b_lo]), int(pl[b_lo]), int(Ju[b_up]), int(pu[b_up]))

    def derivatives(self, levels, index):
        out = np.zeros((len(index), len(self.constants)))
        out[:, :9] = _SYMMETRIC.derivatives(levels, index)[:, :9]
        return out


@lru_cache(4096)
def _symmetric_rank(J, p, J2, p2):
    _, left = _block(J, False, p)
    _, right = _block(J2, False, p2)
    return tuple(real_csr(left.T @ m @ right) for m in _k_tensors(J, J2))


class RamanLinear(_Raman):
    """Linear molecule, Raman or two-photon (model "linear-raman")."""
    name = "linear-raman"
    title = "Linear molecule, Raman or two-photon"
    qn_names = ("J",)
    spin_classes = ("J even", "J odd")
    constants = (Constant("B", 1.99, "Rotational constant"),
                 Constant("D", 0.0, "Centrifugal distortion"),
                 Constant("H", 0.0, "Centrifugal distortion, sixth order"),
                 _GEOMETRY)
    _geometry_index = 3

    def levels(self, constants, jmax):
        c = np.asarray(constants, float)
        J = np.arange(int(jmax) + 1)
        x = J * (J + 1.0)
        return Levels(J.astype(np.int32), J[:, None].astype(np.int32), c[0] * x - c[1] * x * x + c[2] * x ** 3,
                      np.arange(int(jmax) + 2, dtype=np.int64), tuple(np.ones((1, 1)) for _ in J))

    def spin_class(self, levels):
        return levels.qn[:, 0] % 2

    def block_pairs(self, lower, upper):
        n = len(upper.vectors)
        return [(j, k) for j in range(len(lower.vectors)) for k in range(j - 2, j + 3) if 0 <= k < n]

    def _rank(self, lower, b_lo, upper, b_up):
        return _linear_rank(b_lo, b_up)

    def derivatives(self, levels, index):
        J = levels.J[np.asarray(index)].astype(float)
        x = J * (J + 1)
        return np.column_stack([x, -x * x, x ** 3, 0 * x])

    def format_qn(self, qn):
        return f"J={qn[0]}"


@lru_cache(4096)
def _linear_rank(J, J2):
    r0, r20, _ = _k_tensors(J, J2)
    return real_csr(r0[J:J + 1, J2:J2 + 1]), real_csr(r20[J:J + 1, J2:J2 + 1]), real_csr(np.zeros((1, 1)))


def raman_lines(model, lower: Levels, upper: Levels, *, laser: float, temperature: float, units: str,
                polarisability, origin: float = 0.0, cutoff: float = 1e-4, spin=None,
                anti_stokes: bool = True, fourth_power: bool = True) -> LineList:
    """Raman lines with their scattering intensities.

    `laser` is the wavenumber (or frequency, in `units`) of the exciting light, `polarisability` is
    (alpha_bar, gamma, delta) and the geometry is the one in the constants, as handed to
    ``model.dipole``. `freq` of the result is the Raman shift: positive for Stokes lines, negative for
    anti-Stokes lines. The intensity is

        I = (nu_laser - shift)^4 * g exp(-E_initial/kT) / Q * (P_0 S_0 + P_2 S_2)

    without the fourth power if `fourth_power` is False (photon counting against a constant
    response is then left to the caller). For a pure rotational spectrum pass the same levels as
    `lower` and `upper`; for a vibrational band `origin` is the band origin and the anti-Stokes lines
    start from the thermally populated upper levels. The partition function Q counts the lower
    levels only, which is right when the upper vibrational state holds a negligible share of the
    molecules. `spin` holds the nuclear-spin weight of every lower level; a Raman transition keeps
    the nuclear-spin state, so the anti-Stokes line of a band has the weight of its lower level.
    """
    if not temperature > 0:
        raise SimulationError("Temperature must be greater than 0 K.")
    kt = U.kt(temperature, units)
    same = lower is upper
    e_lo, e_up = lower.energy, upper.energy + (0.0 if same else origin)
    e0 = e_lo.min()
    weight = np.ones(len(lower)) if spin is None else np.asarray(spin, float)
    g_lo = weight * np.exp(-(e_lo - e0) / kt)
    Q = float(((2 * lower.J + 1) * g_lo).sum())
    parts = []
    for bl, bu in model.block_pairs(lower, upper):
        S = model.strengths(lower, bl, upper, bu, polarisability)
        if not S.max(initial=0):
            continue
        l0, u0 = lower.offset[bl], upper.offset[bu]
        i, j = np.nonzero(S > 1e-20 * S.max())
        s, d = S[i, j], e_up[u0 + j] - e_lo[l0 + i]
        lo, up = (l0 + i).astype(np.int32), (u0 + j).astype(np.int32)
        if same:        # every ordered pair: d > 0 is a Stokes line, d < 0 an anti-Stokes line
            keep = (d != 0) & (anti_stokes | (d > 0))
            parts.append((d[keep], s[keep] * g_lo[lo[keep]], lo[keep], up[keep]))
            continue
        parts.append((d, s * g_lo[lo], lo, up))
        if anti_stokes:  # from the upper level back down
            parts.append((-d, s * weight[lo] * np.exp(-(e_up[up] - e0) / kt), lo, up))
    if not parts:
        z = np.empty(0)
        return LineList(z, z, z.astype(np.int32), z.astype(np.int32))
    f, s, lo, up = (np.concatenate(x) for x in zip(*parts))
    if fourth_power:
        s = s * (laser - f) ** 4
    s = s / Q
    keep = np.flatnonzero(s > cutoff * s.max(initial=0))
    keep = keep[np.argsort(f[keep], kind="stable")]
    return LineList(f[keep], s[keep], lo[keep], up[keep])
