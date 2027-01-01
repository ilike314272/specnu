"""Stark and Zeeman models resolved by M (models/fields.py)."""
import unittest

import numpy as np

from specnu.core import simulate
from specnu.models.asymmetric_top import AsymmetricTop
from specnu.models.fields import (StarkZeemanDoublet, StarkZeemanLinear, StarkZeemanTop, stark_energy,
                                  zeeman_energy)
from specnu.models.linear import LinearDoublet, LinearSinglet


def values(model, **kw):
    c = np.array([k.default for k in model.constants], float)
    names = [k.name for k in model.constants]
    for k, v in kw.items():
        c[names.index(k)] = v
    return c


def shifts(model, c, c0, jmax, key_columns):
    """Energy with the field minus the energy of the level with the same label without it."""
    L, L0 = model.levels(c, jmax), model.levels(c0, jmax)
    ref = {tuple(q[key_columns]): e for q, e in zip(L0.qn, L0.energy)}
    return L, L.energy - np.array([ref[tuple(q[key_columns])] for q in L.qn])


def merged(lines, digits=7):
    """Intensity summed over lines at the same frequency."""
    f = np.round(lines.freq, digits)
    keys, inv = np.unique(f, return_inverse=True)
    return keys, np.bincount(inv, lines.intensity)


class ZeroField(unittest.TestCase):
    kw = dict(origin=0.0, temperature=8.0, units="cm-1", cutoff=0.0)

    def test_asymmetric_top(self):
        m, r = StarkZeemanTop(), AsymmetricTop()
        for pol in (0, 1, 2):
            c = values(m, muE_a=0.0, polarisation=pol)
            L, R = m.levels(c, 5), r.levels(c[:15], 5)
            np.testing.assert_allclose(np.sort(L.energy), np.sort(np.repeat(R.energy, 2 * R.J + 1)), atol=1e-12)
            # cutoff: near-degenerate K doublets share an M block and mix at the level of rounding
            kw = self.kw | {'cutoff': 1e-12}
            a = simulate.line_list(m, L, L, dipole=m.dipole((1.0, 0.6, 0.3), c, c), **kw)
            b = simulate.line_list(r, R, R, dipole=(1.0, 0.6, 0.3), **kw)
            fa, ia = merged(a)
            fb, ib = merged(b)
            np.testing.assert_allclose(fa, fb)
            np.testing.assert_allclose(ia, ib, rtol=1e-8, atol=1e-9 * ib.max())

    def test_linear(self):
        m, r = StarkZeemanLinear(), LinearSinglet()
        for lam in (0, 1):
            c = values(m, Lambda=lam, muE=0.0, q=0.01, B=0.5)
            cr = values(r, Lambda=lam, q=0.01, B=0.5)
            L, R = m.levels(c, 6), r.levels(cr, 6)
            np.testing.assert_allclose(np.sort(L.energy), np.sort(np.repeat(R.energy, 2 * R.J + 1)), atol=1e-12)
            a = simulate.line_list(m, L, L, dipole=m.dipole((1.0, 0, 0), c, c), **self.kw)
            b = simulate.line_list(r, R, R, dipole=r.dipole((1.0, 0, 0), cr, cr), **self.kw)
            fa, ia = merged(a)
            fb, ib = merged(b)
            np.testing.assert_allclose(fa, fb)
            np.testing.assert_allclose(ia, ib, rtol=1e-8)

    def test_doublet(self):
        m, r = StarkZeemanDoublet(), LinearDoublet()
        c = values(m, gB_S=0.0, gamma=0.02, B=1.5)
        cr = values(r, gamma=0.02, B=1.5, D=0.0)
        L, R = m.levels(c, 6), r.levels(cr, 6)
        e = R.energy[R.qn[:, 0] <= 6]
        g = (2 * R.J + 1)[R.qn[:, 0] <= 6]
        np.testing.assert_allclose(np.sort(L.energy), np.sort(np.repeat(e, g.astype(int))), atol=1e-12)
        a = simulate.line_list(m, L, L, dipole=m.dipole((1.0, 0, 0), c, c), **self.kw)
        b = simulate.line_list(r, R, R, dipole=r.dipole((1.0, 0, 0), cr, cr), **self.kw)
        fa, ia = merged(a)
        keep = np.isin(np.round(b.freq, 7), fa)      # J max counts N here and J in the other model
        fb, ib = merged(simulate.LineList(b.freq[keep], b.intensity[keep], b.lower[keep], b.upper[keep]))
        np.testing.assert_allclose(fa[fa < 15], fb[fb < 15])
        ratio = ia[fa < 15] / ib[fb < 15]      # the partition functions differ by the N = 7 levels
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-8)


class Stark(unittest.TestCase):
    def test_linear_second_order(self):
        """Delta E = (mu E)^2/(2B) [J(J+1) - 3M^2]/[J(J+1)(2J-1)(2J+3)], -(mu E)^2/(6B) for J = 0."""
        m = StarkZeemanLinear()
        L = m.levels(values(m, B=1.0, muE=1e-3), 10)
        J, M = L.qn[:, 0], L.qn[:, 2]
        x = J * (J + 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            exp = np.where(J > 0, 1e-6 / 2 * (x - 3 * M ** 2) / (x * (2 * J - 1) * (2 * J + 3)), -1e-6 / 6)
        low = J < 7
        np.testing.assert_allclose((L.energy - x)[low], exp[low], atol=1e-13)

    def test_symmetric_top_first_order(self):
        """A prolate symmetric top: the K doublets split by -+ mu E K M/[J(J+1)]."""
        m = StarkZeemanTop()
        c0 = values(m, B=1.2, C=1.2, muE_a=0.0)
        c = c0.copy()
        c[15] = 1e-6
        L, d = shifts(m, c, c0, 4, [0, 1, 2, 3])
        got = np.sort(d / 1e-6)
        exp = []
        for J in range(5):
            for M in range(-J, J + 1):
                for K in range(J + 1):
                    f = K * M / (J * (J + 1.0)) if J else 0.0
                    exp += [f] if K == 0 else [f, -f]
        np.testing.assert_allclose(got, np.sort(exp), atol=1e-5)

    def test_units(self):
        self.assertAlmostEqual(stark_energy(1.0, 1.0, "MHz"), 0.503412, 6)
        self.assertAlmostEqual(zeeman_energy(1.0, 1.0, "MHz", "bohr"), 13996.2449, 3)
        self.assertAlmostEqual(zeeman_energy(1.0, 1.0, "MHz"), 7.6225932, 6)

    def test_m_sum_of_strengths(self):
        """In a field, the strengths of all M components of a transition between two J manifolds
        still add up to the field-free total (the operator only rotates within the manifolds)."""
        m = StarkZeemanTop()
        c = values(m, muE_a=0.3, muE_b=0.2, polarisation=2)
        L = m.levels(c, 4)
        mu = m.dipole((1.0, 0.5, 0.2), c, c)
        total = 0.0
        for a, b in m.block_pairs(L, L):
            total += m.strengths(L, a, L, b, mu).sum()
        r = AsymmetricTop()
        R = r.levels(c[:15], 4)
        ref = sum(r.strengths(R, a, R, b, (1.0, 0.5, 0.2)).sum() for a, b in r.block_pairs(R, R))
        # the field mixes J, so only the total over the whole basis is conserved, minus what leaks
        # to J max + 1; with J max 4 and a weak field that is small
        self.assertAlmostEqual(total / ref, 1.0, 2)


class Zeeman(unittest.TestCase):
    def test_isotropic_g(self):
        """g_aa = g_bb = g_cc = g: H = -g mu_N B J_Z exactly, for any asymmetric top."""
        m = StarkZeemanTop()
        c0 = values(m, muE_a=0.0)
        c = c0.copy()
        c[17:20] = 0.013
        L, d = shifts(m, c, c0, 5, [0, 1, 2, 3])
        np.testing.assert_allclose(d, -0.013 * L.qn[:, 3], atol=1e-12)

    def test_anisotropic_first_order(self):
        """Weak field: Delta E = -mu_N B M sum_g g_gg <J_g^2>/[J(J+1)]."""
        m, r = StarkZeemanTop(), AsymmetricTop()
        c0 = values(m, muE_a=0.0)
        c = c0.copy()
        g = np.array([0.03, -0.01, 0.02]) * 1e-6
        c[17:20] = g
        L, d = shifts(m, c, c0, 4, [0, 1, 2, 3])
        R = r.levels(c0[:15], 4)
        dr = r.derivatives(R, np.arange(len(R)))[:, :3]         # <J_a^2>, <J_b^2>, <J_c^2>
        ref = {tuple(q): x for q, x in zip(R.qn.tolist(), dr)}
        J, M = L.qn[:, 0], L.qn[:, 3]
        exp = np.array([-(ref[tuple(q[:3])] @ g) for q in L.qn.tolist()])
        with np.errstate(invalid="ignore", divide="ignore"):
            exp = np.where(J > 0, exp * M / (J * (J + 1.0)), 0.0)
        np.testing.assert_allclose(d, exp, atol=1e-13)

    def test_doublet_g_j(self):
        """2-Sigma case (b): g_J = g_S [J(J+1) - N(N+1) + 3/4] / [2 J(J+1)] in a weak field."""
        m = StarkZeemanDoublet()
        c0 = values(m, gB_S=0.0, gamma=0.02)
        c = c0.copy()
        c[4] = 1e-8
        L, d = shifts(m, c, c0, 5, [0, 1, 2])
        N, J2, M2 = L.qn.T
        J = J2 / 2
        gJ = (J * (J + 1) - N * (N + 1) + .75) / (2 * J * (J + 1))
        np.testing.assert_allclose(d / 1e-8, gJ * M2 / 2, atol=1e-5)

    def test_doublet_paschen_back(self):
        """Strong field: the levels go to B N(N+1) + g_S mu_B B M_S + gamma M_N M_S."""
        m = StarkZeemanDoublet()
        c = values(m, gB_S=50.0, gamma=0.02, B=1.5)
        L = m.levels(c, 4)
        N = L.qn[:, 0]
        e = L.energy - 1.5 * N * (N + 1)
        self.assertTrue(np.all(np.abs(np.abs(e) - 25.0) < 0.2))

    def test_derivatives(self):
        for m, kw in ((StarkZeemanTop(), dict(muE_a=.2, muE_b=.1, gB_aa=.01, gB_bb=.02, gB_cc=-.01)),
                      (StarkZeemanLinear(), dict(Lambda=1, q=.01, muE=.05, gB_L=.02, gB_r=.001)),
                      (StarkZeemanDoublet(), dict(muE=.05, gB_S=.02, gB_N=.001))):
            c = values(m, **kw)
            L = m.levels(c, 4)
            d = m.derivatives(L, np.arange(len(L)))
            energy = [k for k, x in enumerate(m.constants) if x.kind == "energy"]
            np.testing.assert_allclose(d[:, energy] @ c[energy], L.energy, atol=1e-10, err_msg=m.name)


if __name__ == "__main__":
    unittest.main()

