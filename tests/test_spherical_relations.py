"""Relations between the constants of spherical tops and those of Watson's reductions and of symmetric
tops, as the page on spherical tops states them."""
import unittest

import numpy as np

from specnu.models import get_model, tensorial as tn
from specnu.models.spherical_top import s_reduced_constants, trigonal_constants


def constants(model, values):
    return np.array([values.get(k.name, 0.0) for k in model.constants])


def spherical(J, **values):
    """Energies of one J with their degeneracies."""
    m = get_model("spherical-top")
    lv = m.levels(constants(m, values), J)
    at = lv.J == J
    return np.sort(np.repeat(lv.energy[at], np.array(tn.DIM)[lv.qn[at, 1]]))


class Relations(unittest.TestCase):
    def test_s_reduction_with_d2(self):
        v = dict(B=5.2, D=1e-3, Dt=3e-3, H=1e-6, H4t=2e-5)
        s = get_model("asymmetric-top-s")
        for turned in (1, -1):              # x and y along C4 or along C2': d2 and h2 change sign
            c = s_reduced_constants(**v)
            c["d2"] *= turned
            c["h2"] *= turned
            lv = s.levels(constants(s, c), 12)
            for J in range(13):
                np.testing.assert_allclose(np.sort(lv.energy[lv.J == J]), spherical(J, **v), atol=1e-10)

    def test_trigonal_axis(self):
        """T4 with z along C3: the diagonal part is that of a symmetric top, the rest has Delta k = 3."""
        top = get_model("symmetric-top")
        n = np.array([[1, 1, -2], [-1, 1, 0], [1, 1, 1]]) / np.sqrt([[6], [2], [3]])
        self.assertAlmostEqual(np.linalg.det(n), 1)
        for J in (2, 5, 8):
            own, X, k = tn.jmat(J), J * (J + 1.0), np.arange(-J, J + 1)
            cube = [sum(n[i, a] * own[i] for i in range(3)) for a in range(3)]
            T4 = sum(np.linalg.matrix_power(j, 4) for j in cube) - X * (3 * X - 1) / 5 * np.eye(2 * J + 1)
            np.testing.assert_allclose(np.linalg.eigvalsh(T4), spherical(J, Dt=1.0), atol=1e-8)
            lv = top.levels(constants(top, trigonal_constants(1.0)), J)
            want = {int(K): e for K, e in zip(lv.qn[lv.J == J, 1], lv.energy[lv.J == J])}
            np.testing.assert_allclose(np.diag(T4).real, [want[abs(int(q))] for q in k], atol=1e-8)
            up = np.linalg.matrix_power(own[0] + 1j * own[1], 3)
            up = up + up.conj().T
            rest = own[2] @ up + up @ own[2]
            np.testing.assert_allclose(np.abs(T4 - np.diag(np.diag(T4))), np.sqrt(2) / 6 * np.abs(rest), atol=1e-8)

    def test_it_is_not_the_a_reduction(self):
        """Without d2 the K = 2 pair of J = 2 stays together, unlike E and F2 of a cubic top."""
        c = s_reduced_constants(5.2, Dt=1e-3)
        c.pop("d2")
        s = get_model("asymmetric-top-s")
        lv = s.levels(constants(s, c), 2)
        self.assertGreater(np.abs(np.sort(lv.energy[lv.J == 2]) - spherical(2, B=5.2, Dt=1e-3)).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
