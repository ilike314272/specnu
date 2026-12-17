import unittest

import numpy as np

from specnu.core import units as U
from specnu.core.profile import decimate, synthesize
from specnu.core.simulate import SimulationError, line_list
from specnu.models import get_model
from specnu.models.asymmetric_top import _cg

m = get_model("asymmetric-top")
RIGID = np.array([5.65586966, 1.45190753, 1.15664490] + [0] * 12)
FULL = np.array([5.1, 1.4, 1.1, 1e-5, -3e-5, 2e-4, 2e-6, 4e-5, 3e-9, -2e-8, 5e-8, 4e-7, 1e-9, 2e-8, 3e-7])


def dense(J, c):
    """Independent construction from angular momentum matrices."""
    K = np.arange(-J, J + 1.0)
    Jz = np.diag(K)
    Jp = np.diag(np.sqrt((J - K[:-1]) * (J + K[:-1] + 1)), -1)
    Jx, Jy = (Jp + Jp.T) / 2, (Jp - Jp.T) / 2j
    I, x = np.eye(2 * J + 1), J * (J + 1)
    P = Jp @ Jp + Jp.T @ Jp.T
    Z2 = Jz @ Jz
    D = (c[6] - c[12] * x) * x * I + (c[7] - c[13] * x) * Z2 - c[14] * Z2 @ Z2
    return (c[0] * Z2 + c[1] * Jx @ Jx + c[2] * Jy @ Jy - c[3] * x * x * I - c[4] * x * Z2
            - c[5] * Z2 @ Z2 + c[8] * x ** 3 * I + c[9] * x * x * Z2 + c[10] * x * Z2 @ Z2
            + c[11] * Z2 @ Z2 @ Z2 - 0.5 * (D @ P + P @ D)).real


class Core(unittest.TestCase):
    def test_j1_closed_form(self):
        A, B, C = RIGID[:3]
        lv = m.levels(RIGID, 1)
        assert lv.qn[1:].tolist() == [[1, 0, 1], [1, 1, 1], [1, 1, 0]]
        np.testing.assert_allclose(lv.energy, [0, B + C, A + C, A + B], rtol=1e-12)

    def test_matches_dense_and_is_eigenvector(self):
        for J in [1, 2, 3, 4, 7, 12, 25]:
            with self.subTest(J=J):
                self._matches_dense_and_is_eigenvector(J)

    def _matches_dense_and_is_eigenvector(self, J):
        lv = m.levels(FULL, J)
        e, v = lv.energy[J * J:], lv.vectors[J]
        H = dense(J, FULL)
        np.testing.assert_allclose(np.sort(e), np.linalg.eigvalsh(H), rtol=1e-11)
        np.testing.assert_allclose(H @ v, v * e, atol=1e-9 * abs(e).max())
        np.testing.assert_allclose(v.T @ v, np.eye(2 * J + 1), atol=1e-12)

    def test_labels_follow_energy_order(self):
        lv = m.levels(RIGID, 6)         # above this, K doublets are closer than rounding
        for J in range(7):
            assert (np.diff(lv.energy[J * J:(J + 1) ** 2]) > 0).all()

    def test_symmetric_top_limits(self):
        lv = m.levels([5, 1.2, 1.2] + [0] * 12, 10)
        J, Ka = lv.qn[:, 0], lv.qn[:, 1]
        np.testing.assert_allclose(lv.energy, 1.2 * J * (J + 1) + 3.8 * Ka ** 2, atol=1e-11)

    def test_derivatives(self):
        lv = m.levels(FULL, 9)
        idx = np.arange(len(lv))
        d = m.derivatives(lv, idx)
        np.testing.assert_allclose(d @ FULL, lv.energy, rtol=1e-10, atol=1e-10)   # H is linear in C
        for k in range(15):
            h = np.zeros(15)
            h[k] = 1e-5 if k < 3 else 1e-9 if k < 8 else 1e-11
            num = (m.levels(FULL + h, 9).energy - m.levels(FULL - h, 9).energy) / (2 * h[k])
            np.testing.assert_allclose(d[:, k], num, rtol=1e-4, atol=1e-3 * abs(num).max())

    def test_clebsch_gordan_orthogonality(self):
        for J in (1, 2, 5):
            for M in range(-J - 1, J + 2):
                rows = [[_cg(J, np.array([M - q]), q, J2)[0] if abs(M - q) <= J else 0
                         for q in (-1, 0, 1)] for J2 in (J - 1, J, J + 1) if abs(M) <= J2]
                np.testing.assert_allclose(np.array(rows) @ np.array(rows).T, np.eye(len(rows)),
                                           atol=1e-13)

    def test_strength_sum_rule_and_selection(self):
        for dipole in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, -2, 1.5)]:
            with self.subTest(dipole=dipole):
                self._strength_sum_rule_and_selection(dipole)

    def _strength_sum_rule_and_selection(self, dipole):
        lv, up = m.levels(FULL, 9), m.levels(RIGID, 9)
        for J in range(1, 8):
            tot = sum(m.strengths(lv, J, up, J2, dipole).sum(1) for J2 in (J - 1, J, J + 1))
            np.testing.assert_allclose(tot, (2 * J + 1) * np.dot(dipole, dipole), rtol=1e-11)
        # parity of (dKa, dKc) for each pure dipole component
        want = {(1, 0, 0): (0, 1), (0, 1, 0): (1, 1), (0, 0, 1): (1, 0)}.get(dipole)
        if want:
            for J, J2 in ((3, 4), (4, 4), (5, 4)):
                S = m.strengths(lv, J, up, J2, dipole)
                i, j = np.nonzero(S > 1e-12 * S.max())
                d = np.abs(up.qn[J2 ** 2 + j] - lv.qn[J ** 2 + i]) % 2
                assert (d[:, 1:] == want).all()

    def test_strength_is_symmetric(self):
        lv, up = m.levels(FULL, 6), m.levels(RIGID, 6)
        np.testing.assert_allclose(m.strengths(lv, 5, up, 6, (1, 2, 3)),
                                   m.strengths(up, 6, lv, 5, (1, 2, 3)).T, atol=1e-11)

    def test_co_like_intensity(self):
        """HITRAN: CO J=1-0, 3.845033 cm-1, S(296 K) = 3.30e-24 cm/molecule (12C16O, 98.65%)."""
        lv = m.levels([2e3, 1.92253, 1.92253, 6.1e-6] + [0] * 11, 60)
        L = line_list(m, lv, lv, origin=0, temperature=296, dipole=(0.1098, 0, 0), units="cm-1",
                      cutoff=0)
        i = np.flatnonzero((lv.qn[L.lower] == [0, 0, 0]).all(1))[0]
        self.assertAlmostEqual(L.freq[i], 3.845, delta=1e-3)
        np.testing.assert_allclose(L.intensity[i] * 0.98654, 3.30e-24, rtol=0.03)

    def test_units_agree(self):
        f = U.PER_WAVENUMBER["MHz"]
        lv, lm = m.levels(RIGID, 5), m.levels(RIGID * f, 5)
        kw = dict(temperature=10, dipole=(1, 1, 0))
        a = line_list(m, lv, lv, origin=0, units="cm-1", **kw)
        b = line_list(m, lm, lm, origin=0, units="MHz", **kw)
        np.testing.assert_allclose(a.freq * f, b.freq, rtol=1e-11)
        np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-9)

    def test_empty_and_invalid(self):
        lv = m.levels(RIGID, 3)
        L = line_list(m, lv, lv, origin=100, temperature=5, dipole=(0, 0, 0), units="cm-1")
        assert len(L) == 0
        assert synthesize(0, 1, 5, L.freq, L.intensity, .1, .1).tolist() == [0] * 5
        with self.assertRaises(SimulationError):
            line_list(m, lv, lv, origin=0, temperature=0, dipole=(1, 0, 0), units="cm-1")
        with self.assertRaises(ValueError):
            synthesize(0, 1, 5, [1.], [1.], 0, 0)

    def test_profile_area_and_width(self):
        for dop, lor in [(1, 0), (0, 1), (1, 1), (1, .05), (.05, 1)]:
            with self.subTest(dop=dop, lor=lor):
                self._profile_area_and_width(dop, lor)

    def _profile_area_and_width(self, dop, lor):
        y = synthesize(-4000, .02, 400_001, [0.], [3.], dop, lor)
        np.testing.assert_allclose(y.sum() * .02, 3, rtol=5e-4)
        if not (dop and lor):
            np.testing.assert_allclose(y[200_000 + 50] / y[200_000], .5, rtol=1e-6)

    def test_decimate_keeps_peaks(self):
        y = np.zeros(10_007)
        y[5003] = 7
        lo, hi = decimate(y, 100)
        assert len(hi) == 100 and hi.max() == 7 and (hi > 0).sum() == 1 and lo.max() == 0


class BlasTests(unittest.TestCase):
    def test_numpy_imported_first_does_not_crash(self):
        """OpenBLAS with its own threads, called from several, used to kill the process."""
        import subprocess
        import sys
        from pathlib import Path
        code = ("import numpy as np, sys; sys.path.insert(0, sys.argv[1])\n"
                "from specnu.core import blas; from specnu.models import get_model\n"
                "n = [get() for get, _ in blas._libraries()]; m = get_model('spin-rotation')\n"
                "c = np.array([5.6, 1.9, 1.1] + [1e-5] * 5 + [-.2, -1.4, .1, .3] + [0] * 7)\n"
                "for i in range(60): m.levels(c, 12)\n"
                "assert n == [get() for get, _ in blas._libraries()]")
        src = str(Path(__file__).parents[1] / "src")
        r = subprocess.run([sys.executable, "-c", code, src], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
