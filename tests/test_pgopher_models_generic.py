"""The general checks that tests/test_bands.py, test_native_physics.py and test_tracking.py run on
every registered model, applied to the models of hyperfine.py, fields.py, raman.py and
rovib_bands.py, and a run of each in a Session."""
import unittest
from unittest import mock

import numpy as np

from specnu import native
from specnu.core import simulate
from specnu.core.batch import Batch
from specnu.core.tracking import follow
from specnu.models import _registry
from specnu.models.fields import StarkZeemanDoublet, StarkZeemanLinear, StarkZeemanTop
from specnu.models.hyperfine import HyperfineLinear, HyperfineTop
from specnu.models.raman import RamanAsymmetricTop, RamanLinear, RamanSymmetricTop
from specnu.models.rovib_bands import LinearPolyad, SymmetricTopPolyad

MODELS = [HyperfineTop(), HyperfineTop(cross_j=False), HyperfineLinear(), StarkZeemanTop(),
          StarkZeemanLinear(), StarkZeemanDoublet(), RamanLinear(), RamanSymmetricTop(),
          RamanAsymmetricTop(), LinearPolyad(), SymmetricTopPolyad()]


def defaults(m):
    g = np.array([c.default for c in m.constants], float)
    x = np.array([c.default if c.excited is None else c.excited for c in m.constants], float)
    return g, x


class Contract(unittest.TestCase):
    def test_batch(self):
        """As test_bands.test_batch_for_every_model."""
        for m in MODELS:
            g, x = defaults(m)
            for k, c in enumerate(m.constants):
                if c.kind == "dipole":
                    x[k] = .4
            b = Batch(m, g, x, rotational=False, jmax=6, units="cm-1", cutoff=1e-4, x0=14900., dx=.05, n=4000,
                      spin_free=bool(getattr(m, "spin_classes", ())))
            row = np.concatenate([g, x, [15000., 20., .05, .02, .6, .9, 0 if m.name[0] == "l" else .3,
                                         .004, .0005, 2., 1., 2., .5, 3.]])[None]
            fast, ok, q = b.partitioned(row)
            b.native = None
            slow, ok2, q2 = b.partitioned(row)
            self.assertTrue(ok.all() and ok2.all() and fast.any(), m.name)
            np.testing.assert_allclose(fast, slow, atol=1e-9 * slow.max(), err_msg=m.name)
            np.testing.assert_allclose(q, q2, atol=1e-10)

    @unittest.skipUnless(native.available(), "the native kernels are not built")
    def test_native_line_list(self):
        """As test_native_physics.LineList.test_same_as_numpy."""
        rng = np.random.default_rng(1)
        for m in MODELS:
            if not hasattr(m, "operators"):
                continue
            for jmax in (0, 1, 6):
                g, x = defaults(m)
                for c in (g, x):
                    for i, k in enumerate(m.constants):
                        if k.kind == "energy" and k.default == 0:
                            c[i] = rng.normal() * (1e-4 if k.name[0] in "dDH" else .02)
                        elif k.kind == "energy":
                            c[i] *= 1 + .05 * rng.normal()
                mu = m.dipole(tuple(rng.normal(size=3)), g, x) if hasattr(m, "dipole") else tuple(rng.normal(size=3))
                L, U = m.levels(g, jmax), m.levels(x, jmax)
                for cutoff in (1e-4, .3):
                    out = []
                    for use in (False, True):
                        with mock.patch.object(native, "available", lambda: use):
                            out.append(simulate.line_list(m, L, U, origin=500.0, dipole=mu, temperature=15.0,
                                                          units="cm-1", cutoff=cutoff))
                    a, b = out
                    with self.subTest(m.name, jmax=jmax, cutoff=cutoff):
                        np.testing.assert_array_equal(a.freq, b.freq)
                        np.testing.assert_array_equal(a.lower, b.lower)
                        np.testing.assert_allclose(a.intensity, b.intensity, rtol=1e-9,
                                                   atol=1e-14 * a.intensity.max(initial=0))

    def test_tracking(self):
        """As test_tracking.test_same_levels."""
        for m in MODELS:
            c = np.array([x.default for x in m.constants])
            a, b = m.levels(c, 5), m.levels(c * (1 + 1e-9 * (np.arange(len(c)) > 2)), 5)
            i, share = follow(a, b, np.arange(len(a)))
            np.testing.assert_array_equal(i, np.arange(len(a)), m.name)
            self.assertGreater(share.min(), 1 - 1e-6)

    def test_session(self):
        from specnu.session import Session
        for m in MODELS:
            _registry[m.name] = m
            try:
                for mode in ("rotational", "electronic"):
                    s = Session(m.name)
                    s.update({"units": "cm-1", "mode": mode})
                    s.update({"params": {"jmax": 5, "temperature": 10.0, "mu_a": 1.0, "mu_b": 0.5}})
                    r = s.simulate()
                    self.assertGreater(len(r.lines), 0, (m.name, mode))
                    s.spectrum()
            finally:
                _registry.pop(m.name, None)


class Page(unittest.TestCase):
    def test_molecule_types_page(self):
        """The page renders without math errors and its Python examples run."""
        import contextlib
        import io
        import re

        from specnu import docs
        body, _ = docs._render("molecule-types")
        self.assertNotIn("<merror>", body)
        text = (docs.HERE / "molecule-types.md").read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", text, re.S)
        self.assertGreaterEqual(len(blocks), 5)
        for code in blocks:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code, "molecule-types.md", "exec"), {})


if __name__ == "__main__":
    unittest.main()
