"""The native level and line-list code against the numpy versions."""
import unittest
from unittest import mock

import numpy as np

from specnu import native
from specnu.core import blocks, simulate
from specnu.models import get_model, list_models


def random_constants(model, rng):
    c = np.array([k.default for k in model.constants], float)
    for i, k in enumerate(model.constants):
        if k.kind == "energy" and k.default == 0:
            c[i] = rng.normal() * (1e-4 if k.name[0] == "d" or k.name in ("DJ", "DJK", "DK", "D", "H")
                                   else .05)
        elif k.kind == "energy":
            c[i] *= 1 + .05 * rng.normal()
    return c


@unittest.skipUnless(native.available(), "the native kernels are not built")
class LineList(unittest.TestCase):
    def lines(self, m, L, U, dipole, cutoff, use_native, **kw):
        with mock.patch.object(native, "available", lambda: use_native):
            return simulate.line_list(m, L, U, origin=kw.get("origin", 500.0), dipole=dipole,
                                      temperature=kw.get("temperature", 15.0), units="cm-1", cutoff=cutoff)

    def test_same_as_numpy(self):
        rng = np.random.default_rng(1)
        for name in list_models():
            m = get_model(name)
            for jmax in (0, 1, 6, 13):
                g, x = random_constants(m, rng), random_constants(m, rng)
                if name == "linear-doublet":
                    x[0] = 1
                mu = tuple(rng.normal(size=3))
                if hasattr(m, "dipole"):
                    mu = m.dipole(mu, g, x)
                L, U = m.levels(g, jmax), m.levels(x, jmax)
                if not len(U):
                    continue
                for cutoff in (0.0, 1e-12, 1e-4, .3):
                    a = self.lines(m, L, U, mu, cutoff, False)
                    b = self.lines(m, L, U, mu, cutoff, True)
                    with self.subTest(name, jmax=jmax, cutoff=cutoff):
                        if cutoff < 1e-4:       # rounding decides about the very weakest
                            top = a.intensity.max(initial=0)
                            a, b = (tuple(x[l.intensity > 1e-10 * top] for x in
                                          (l.freq, l.intensity, l.lower, l.upper)) for l in (a, b))
                        else:
                            a, b = ((l.freq, l.intensity, l.lower, l.upper) for l in (a, b))
                        np.testing.assert_array_equal(a[0], b[0])
                        np.testing.assert_array_equal(a[2], b[2])
                        np.testing.assert_array_equal(a[3], b[3])
                        np.testing.assert_allclose(a[1], b[1], rtol=1e-9,
                                                   atol=1e-14 * a[1].max(initial=0))

    def test_threads_and_kernels_give_the_same_bits(self):
        m = get_model("coupled-states")
        rng = np.random.default_rng(2)
        L = m.levels(random_constants(m, rng), 12)
        pairs, terms = [], []
        for i, j in m.block_pairs(L, L):
            new = m.operators(L, i, L, j, (1., .5, -.3, 0, 0, 0))
            pairs.append((i, j, len(terms), len(new)))
            terms += new
        w = np.exp(-(L.energy - L.energy.min()) / 10)
        out = []
        for kw in ({}, {"_threads": 1}, {"_threads": 20}, {"_options": 1}, {"_options": 2}):
            f, s, p, a, b, best = native.line_list(L, L, pairs, terms, weight=w, origin=100., kt=10.,
                                                   cutoff=1e-3, noise=1e-20, max_lines=10 ** 6, **kw)
            keep = s > 1e-3 * best
            out.append([x[keep] for x in (f, s, p, a, b)])
        for o in out[1:]:
            for x, y in zip(out[0], o):
                np.testing.assert_array_equal(x, y)

    def test_limits_and_bad_input(self):
        m = get_model("asymmetric-top")
        L = m.levels(random_constants(m, np.random.default_rng(3)), 5)
        ops = m.operators(L, 2, L, 3, (1., 1., 1.))
        kw = dict(weight=np.ones(len(L)), origin=100., kt=1., cutoff=0., noise=1e-20, max_lines=10)
        with self.assertRaises(native.TooManyLines):
            native.line_list(L, L, [(2, 3, 0, 3)], ops, **kw)
        for pairs, terms in (([(2, 9, 0, 3)], ops), ([(2, 3, 1, 3)], ops), ([(1, 3, 0, 3)], ops),
                             ([(2, 3, 0, 1)], [(1.0, ops[0][1].astype(np.float32), 0, 0, 0)])):
            with self.assertRaises(ValueError):
                native.line_list(L, L, pairs, terms, **kw)
        self.assertEqual(len(native.line_list(L, L, np.empty((0, 4), int), [], **kw)[0]), 0)

    def test_infrared_and_microwave(self):
        m = get_model("spin-rotation")
        L = m.levels(random_constants(m, np.random.default_rng(4)), 10)
        for kw in ({"origin": 0.0}, {"origin": -30.0}, {"origin": 2e4, "temperature": .5}):
            a, b = (self.lines(m, L, L, (1., .4, .2), 1e-4, n, **kw) for n in (False, True))
            np.testing.assert_array_equal(a.lower, b.lower)
            np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-10)


class Blocks(unittest.TestCase):
    def jobs(self, n, cplx, rng):
        H = rng.normal(size=(n, n)) + (1j * rng.normal(size=(n, n)) if cplx else 0)
        H = H + H.conj().T
        half = n // 3                       # two parts that do not mix
        H[half:, :half] = H[:half, half:] = 0
        E = rng.normal(size=(2, n, n)) + (1j * rng.normal(size=(2, n, n)) if cplx else 0)
        E = E + E.conj().transpose(0, 2, 1)
        at = np.concatenate([np.arange(n * n)] * 2)         # every element in two pieces
        return H, E, (n, at, np.concatenate([H.ravel() * .25, H.ravel() * .75]), np.arange(n * n),
                      E.reshape(2, -1))

    def test_both_versions(self):
        rng = np.random.default_rng(0)
        cases = [self.jobs(n, c, rng) for n in (1, 2, 3, 7, 30, 101) for c in (False, True)]
        for on in {False, native.available()}:
            with mock.patch.object(native, "available", lambda on=on: on):
                results = blocks.solve_blocks([c[2] for c in cases])
            for (H, E, _), (w, v, e) in zip(cases, results):
                n = len(H)
                np.testing.assert_allclose(v.conj().T @ v, np.eye(n), atol=1e-12)
                np.testing.assert_allclose(H @ v, v * w, atol=1e-11 * max(1, n))
                np.testing.assert_allclose(e, [((v.conj().T @ x) * v.T).sum(1).real for x in E],
                                           atol=1e-11 * max(1, n))
                self.assertTrue((np.diff(w[n // 3:]) >= 0).all())

    @unittest.skipUnless(native.available(), "the native kernels are not built")
    def test_bad_input(self):
        one = np.ones(1)
        with self.assertRaises(ValueError):
            native.eigh_blocks([(2, np.array([4]), one, np.array([0]), one[None])])
        with self.assertRaises((ValueError, np.linalg.LinAlgError)):
            native.eigh_blocks([(2, np.array([0, 2, 3]), np.array([1, np.nan, 1.]), np.array([0]),
                                 one[None])])[0][0].sum().item().as_integer_ratio()


if __name__ == "__main__":
    unittest.main()
