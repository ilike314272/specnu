"""The compiled product of the grid Hamiltonian, and its threads."""
import unittest

import numpy as np

from .guarded import guarded, guarded_results
from specnu.core.parallel import limit
from specnu.rovib import native, triatomic


@unittest.skipUnless(native.available(), "rovibrational kernels not built")
class Product(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def problem(self, shape, k):
        t = [self.rng.normal(size=(n, n)) for n in shape]
        size = int(np.prod(shape))
        return [a + a.T for a in t], self.rng.normal(size=size), self.rng.normal(size=(size, k))

    def test_against_numpy(self):
        """Also inputs and results that end at a page without access."""
        for shape in ((1, 1, 1), (1, 2, 3), (4, 1, 5), (3, 4, 1), (5, 6, 7), (2, 3, 29), (11, 4, 8)):
            for k in (1, 2, 3, 4, 5, 9, 400):
                t, d, x = self.problem(shape, k)
                with guarded_results():
                    y = native.dvr3_apply(*map(guarded, t), guarded(d), guarded(x), _threads=1)
                np.testing.assert_allclose(y, triatomic.product_apply(*t, d, x), atol=1e-11)

    def test_result_does_not_depend_on_threads(self):
        t, d, x = self.problem((20, 21, 22), 5)
        want = native.dvr3_apply(*t, d, x, _threads=1)
        for n in (0, 2, 3, 8, 20):
            np.testing.assert_array_equal(native.dvr3_apply(*t, d, x, _threads=n), want)
        with limit(2):
            np.testing.assert_array_equal(native.dvr3_apply(*t, d, x), want)

    def test_arguments(self):
        t, d, x = self.problem((3, 4, 5), 2)
        self.assertEqual(native.dvr3_apply(*t, d, x[:, :0]).shape, (60, 0))
        for bad in (x, np.zeros((60, 3)), np.zeros((60, 2), np.float32)):
            with self.assertRaises(ValueError):
                native.dvr3_apply(*t, d, x, bad)
        with self.assertRaises(ValueError):
            native.dvr3_apply(t[0], t[1], t[2], d[:-1], x)
        x[7, 0] = np.nan
        y = native.dvr3_apply(*t, d, x)
        self.assertTrue(np.isnan(y[7, 0]) and np.isfinite(y[:, 1]).all())


if __name__ == "__main__":
    unittest.main()
