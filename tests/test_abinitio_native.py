"""The compiled ab initio kernels against the numpy versions, for every number of threads."""
import os
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

from .guarded import guarded, guarded_results
from specnu.abinitio import dft, engine, functionals, gradients, integrals as I, native as N
from specnu.abinitio.basis import build
from specnu.abinitio.molecule import Molecule
from specnu.abinitio.scf import run_scf
from specnu.core.parallel import limit, map_tasks

THREADS = (1, 2, 3, 8, 20)


def molecule(numbers, coords):
    return Molecule(numbers, coords, units="angstrom", multiplicity=1 + sum(numbers) % 2)


WATER = ([8, 1, 1], [[0, .02, .12], [.03, .76, -.47], [-.05, -.75, -.46]])
CASES = [(WATER, "sto-3g", None), (WATER, "6-31g*", None), (WATER, "cc-pvdz", None),
         (([6, 8, 1], [[0, 0, 0], [.3, .5, .8], [-.9, .1, .3]]), "6-31g*", None),
         (([7, 1], [[0, 0, 0], [.3, .5, .8]]), "cc-pvtz", None),                  # f functions
         (([1], [[.1, .2, .3]]), "sto-3g", None)]                                 # one function


def cases():
    for atoms, name, cart in CASES:
        m = molecule(*atoms)
        yield m, build(m, name, cart), name


def symmetric(rng, n):
    a = rng.normal(size=(n, n))
    return a + a.T


@unittest.skipUnless(N.available(), "ab initio kernels not built")
class Kernels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def near(self, a, b, tol):
        self.assertEqual(np.shape(a), np.shape(b))
        self.assertLess(np.abs(np.asarray(a) - b).max(initial=0), tol)          # fails for NaN

    def test_inner_loops(self):
        """Every number of columns, short and long sums, data that is not aligned to 32 bytes."""
        dll = N._load()
        for which in (0, 1):
            for cols in range(1, 38):
                for count in (0, 1, 3, 17):
                    data = self.rng.normal(size=400 + 4 * cols)
                    off = self.rng.integers(0, 401, count)
                    e = self.rng.normal(size=(count, 4) if which else count)
                    step = 4 + cols % 3                      # a gap between the rows must stay as it is
                    start = self.rng.normal(size=(cols - 1) * step + 4)
                    want = start.copy()
                    for c in range(cols):
                        for j in range(count):
                            want[c * step:c * step + 4] += data[off[j] + 4 * c:off[j] + 4 * c + 4] * e[j]
                    base, out, e, at = guarded(data), guarded(start), guarded(e), guarded(off * 8)
                    self.assertEqual(dll.ab_leaf(which, count, base.ctypes.data, at.ctypes.data, e.ctypes.data,
                                                 out.ctypes.data, step * 8, cols, None), 0)
                    self.near(out, want, 1e-13)
        for n in (*range(0, 40), 1001):
            m, v = guarded(self.rng.normal(size=n)), [guarded(self.rng.normal(size=n)) for _ in range(3)]
            at, out = np.array([x.ctypes.data for x in v], np.int64), guarded([1.0, 2.0, 3.0])
            dll.ab_leaf(2, n, m.ctypes.data, None, None, out.ctypes.data, 0, 0, at.ctypes.data)
            self.near(out, [1 + m @ v[0], 2 + m @ v[1], 3 + m @ v[2]], 1e-12)
        self.assertNotEqual(dll.ab_leaf(0, -1, None, None, None, None, 0, 1, None), 0)

    def test_boys_function(self):
        t = np.concatenate([[0, 1e-300, 1e-9], np.linspace(0, 60, 3001), [55.999999, 56, 1e5, 1e300]])
        for n in range(14):
            got, want = N.boys(n, t), I.boys(n, t)
            self.assertLess(np.abs(got / want.clip(1e-300) - 1)[:, :-1].max(), 1e-11)
        self.assertTrue(np.isnan(N.boys(3, [np.nan, 1.0]))[:, 0].any())
        self.assertEqual(N.boys(3, []).shape, (4, 0))

    def test_integrals(self):
        for m, b, name in cases():
            with self.subTest(basis=name, atoms=len(m.numbers)):
                e = I.eri_tensor(b)
                self.near(N.eri_tensor(b), e, 1e-13)
                self.near(N.eri_final(b), engine.transform4(e, b.c2p), 1e-13)
                for kind in "STVD":
                    self.near(N.one_electron(b, kind, m, [.1, .2, .3]), I.one_electron(b, kind, m, [.1, .2, .3]), 2e-13)
                for kind in "ST":
                    self.near(N.one_electron_derivatives(b, m, kind), I.one_electron_derivatives(b, m, kind), 1e-13)
                P = symmetric(self.rng, b.ncart)
                self.near(N.nuclear_derivative_gradient(b, m, P), I.nuclear_derivative_gradient(b, m, P), 1e-12)

    def test_repulsion_gradient(self):
        for m, b, name in cases():
            if b.ncart > 35:
                continue                                      # the numpy version takes too long
            A, B = symmetric(self.rng, b.ncart), symmetric(self.rng, b.ncart)
            # the numpy version is slow: open shells with exchange, closed shells only for the small cases
            for densities, kx in (((A + B, A, B), 1.0), ((2 * A, A, A), .2), ((A + B, A, B), 0.0))[:3 if b.ncart < 10 else 1]:
                self.near(N.eri_gradient(b, m, *densities, kx), I.eri_gradient(b, m, *densities, kx), 5e-12)

    def test_coulomb_and_exchange(self):
        for n in (1, 2, 3, 4, 5, 7, 16, 19):
            eri = self.rng.normal(size=(n,) * 4)
            eri = eri + eri.transpose(1, 0, 2, 3)
            eri = eri + eri.transpose(0, 1, 3, 2)
            eri = eri + eri.transpose(2, 3, 0, 1)
            d = self.rng.normal(size=(2, n, n))               # not symmetric
            J, K = N.jk(eri, d)
            self.near(J, np.einsum("ijkl,dkl->dij", eri, d), 1e-10)
            self.near(K, np.einsum("ikjl,dkl->dij", eri, d), 1e-10)
            self.near(N.jk(eri, d, False)[0], J, 1e-12)
        with self.assertRaises(ValueError):
            N.jk(eri, np.zeros((1, 3, 3)))

    def test_functions_on_points(self):
        for m, b, name in cases():
            for count in (0, 1, 2, 3, 4, 5, 127, 1003):
                points = guarded(self.rng.normal(size=(count, 3)) * 3)
                for deriv in (0, 1, 2):
                    self.near(N.ao_values(b, points, deriv), dft.ao_values(b, points, deriv), 1e-13)

    def test_functionals(self):
        r = 10 ** self.rng.uniform(-8, 2, (2, 500))
        g = r ** (4 / 3) * 10 ** self.rng.uniform(-3, 1, (2, 500))
        cos = self.rng.uniform(-1, 1, 500)
        for name, (terms, _) in functionals.FUNCTIONALS.items():
            weights = N.term_weights(terms)
            if not terms:
                continue
            for closed in (True, False):
                x = np.array([r[0], r[0], g[0] ** 2, g[0] ** 2, g[0] ** 2] if closed else
                             [r[0], r[1], g[0] ** 2, cos * g[0] * g[1], g[1] ** 2])
                f, d = N.functional(weights, x.T, closed)
                f0, d0 = functionals.evaluate(terms, *x, closed, True)
                with self.subTest(name=name, closed=closed):
                    self.assertLess(np.abs(f / f0 - 1).max(), 1e-11)
                    self.near(d[:, 0], d0[0], 1e-11 * np.abs(d0[0]).max())
                # independent of both: dE/d(rho_alpha) by a central difference
                h = 1e-4 * x[0]
                up, down = x.copy(), x.copy()
                up[0] += h
                down[0] -= h
                if not closed:
                    slope = (N.functional(weights, up.T, False)[0] - N.functional(weights, down.T, False)[0]) / (2 * h)
                    self.assertLess(np.median(np.abs(slope / d[:, 0] - 1)), 1e-6)

    def xc_input(self, name="b3lyp", basis="6-31g*"):
        m = molecule(*WATER)
        b = build(m, basis)
        r = run_scf(m, basis)
        D = np.asarray(r.density[0])
        return m, b, D, .9 * D @ r.ints.S @ D

    def test_exchange_and_correlation(self):
        m, b, D, D2 = self.xc_input()
        grid = dft.Grid(m, 1)
        reference = dft.Grid(m, 1, native=False)
        self.near(grid.weights, reference.weights, 1e-12 * grid.weights.max())
        for name in ("lda", "blyp", "b3lyp"):
            a, c = dft.XC(name, m, b, grid, native=False), dft.XC(name, m, b, grid)
            for pair in ((D, D), (D, D2)):
                x, y = a.compute(*pair), c.compute(*pair)
                self.assertAlmostEqual(x[0], y[0], 12)
                self.near(x[1], y[1], 1e-12)
                self.near(x[2], y[2], 1e-12)
                self.near(a.gradient(*pair), c.gradient(*pair), 1e-12)

    def everything(self):
        """The results of all kernels, for a comparison bit by bit."""
        m, b, D, D2 = self.inputs
        P, Q = (x @ x.T for x in (b.c2p @ D, b.c2p @ D2))
        eri, grid = N.eri_final(b), dft.Grid(m, (20, 50))
        xc = dft.XC("b3lyp", m, b, grid)
        out = [N.eri_tensor(b), eri, N.eri_gradient(b, m, P + Q, P, Q, .2), *N.jk(eri, np.array([D, D2])),
               *(N.one_electron(b, k, m, [0, 0, 1.]) for k in "STVD"), N.one_electron_derivatives(b, m, "T"),
               N.nuclear_derivative_gradient(b, m, P), N.ao_values(b, grid.points, 2), grid.weights,
               *xc.compute(D, D), *xc.compute(D, D2), xc.gradient(D, D), xc.gradient(D, D2)]
        return [np.asarray(x).tobytes() for x in out]

    def test_result_does_not_depend_on_threads(self):
        self.inputs = self.xc_input(basis="cc-pvdz")
        want = None
        for n in THREADS:
            with mock.patch.dict(os.environ, SPECNU_ABINITIO_THREADS=str(n)):
                got = self.everything()
            want = want or got
            self.assertEqual([i for i, (x, y) in enumerate(zip(got, want)) if x != y], [], f"{n} threads")
        # and from several Python threads at once
        for got in map_tasks(lambda _: self.everything(), range(4), 4):
            self.assertTrue(got == want)

    def test_no_access_outside_the_arrays(self):
        """Inputs and results end at a page without access; np.empty is full of NaN."""
        self.inputs = self.xc_input(basis="cc-pvdz")
        with mock.patch.dict(os.environ, SPECNU_ABINITIO_THREADS="1"):
            want = self.everything()
            m, b, D, D2 = self.inputs
            self.inputs = m, b, guarded(D), guarded(D2)
            with guarded_results():
                got = self.everything()
        self.assertTrue(got == want)

    def test_input_that_is_not_a_number(self):
        m, b, D, _ = self.xc_input()
        bad = np.full_like(D, np.nan)
        eri = N.eri_final(b)
        self.assertTrue(np.isnan(N.jk(eri, bad[None])[0]).all())
        self.assertTrue(np.isnan(N.ao_values(b, [[np.nan, 0, 0]], 0)).any())
        grid = dft.Grid(m, (20, 50))
        dft.XC("b3lyp", m, b, grid).compute(bad, bad)         # must return

    def test_limit_of_threads(self):
        with mock.patch.dict(os.environ, SPECNU_ABINITIO_THREADS="16"):
            self.assertEqual(N.threads(), 16)
            with limit(2):
                self.assertEqual(N.threads(), 2)


class WithoutKernels(unittest.TestCase):
    def test_same_energy_and_gradient(self):
        m = molecule(*WATER)
        for method, functional in (("rhf", None), ("rks", "b3lyp")):
            out = []
            for native in (None, False):
                with mock.patch.object(engine, "compiled", (lambda n=None: None) if native is False else engine.compiled):
                    r = run_scf(m, "sto-3g", method, functional=functional, native=native)
                    out.append((r.energy, gradients.scf_gradient(r)))
            self.assertAlmostEqual(out[0][0], out[1][0], 10)
            np.testing.assert_allclose(out[0][1], out[1][1], atol=1e-8)

    def test_switched_off_by_the_environment(self):
        code = ("from specnu.abinitio import native; from specnu.abinitio.molecule import Molecule;"
                "from specnu.abinitio.scf import run_scf;"
                "m = Molecule([1, 1], [[0, 0, 0], [0, 0, 1.4]], units='bohr');"
                "print(native.available(), round(run_scf(m, 'sto-3g', 'rhf').energy, 4))")
        src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(N.__file__))))
        for var in ("SPECNU_NATIVE", "SPECNU_ABINITIO_NATIVE"):
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                               env={**os.environ, "PYTHONPATH": os.path.dirname(src), var: "0"})
            self.assertEqual(r.stdout.split(), ["False", "-1.1167"], r.stderr)        # Szabo and Ostlund


if __name__ == "__main__":
    unittest.main()
