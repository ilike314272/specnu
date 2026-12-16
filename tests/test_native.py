import ctypes
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from scipy.special import voigt_profile

from specnu import native
from specnu.core import profile

S = 1 / math.sqrt(2 * math.log(2))
CPP, ASM = native._CPP, native._ASM
SRC = str(pathlib.Path(native.__file__).parents[2])


def reference(x0, dx, n, f, w, dop, lor):
    """Like the numpy fallback."""
    x, out = x0 + dx * np.arange(n), np.zeros(n)
    for i in range(0, len(f), 200):
        out += w[i:i + 200] @ voigt_profile(x - f[i:i + 200, None], dop * S, lor)
    return out


def python(code, **env):
    code = f"import pathlib, specnu.native as n; n._DLL = pathlib.Path({str(native._DLL)!r})\n{code}"
    return subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": SRC, **env},
                          capture_output=True, text=True, timeout=60)


class Loading(unittest.TestCase):
    """These run with or without the DLL."""

    def test_disabled_by_environment(self):
        r = python("from specnu import native as n; from specnu.core.profile import synthesize as s;"
                   "print(n.available(), n.info()['reason'], s(0, 1, 3, [1.], [1.], 1, 0).argmax())",
                   SPECNU_NATIVE="0")
        self.assertEqual(r.stdout.strip(), "False disabled by SPECNU_NATIVE=0 1", r.stderr)

    def test_missing_or_wrong_dll(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp, "bad.dll")
            self.assertIsNone(native._open(bad)[0])
            bad.write_bytes(b"not a DLL")
            dll, reason = native._open(bad)
            self.assertIsNone(dll)
            self.assertTrue(reason)

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_dll_without_our_functions(self):
        other = pathlib.Path(os.environ["SystemRoot"], "System32", "version.dll")
        self.assertIsNone(native._open(other)[0])

    def test_not_windows(self):
        with mock.patch.object(sys, "platform", "linux"):
            self.assertIsNone(native._open(native._DLL)[0])

    def test_unavailable_is_an_error_only_when_called(self):
        with mock.patch.object(native, "_state", (None, "why")):
            self.assertFalse(native.available())
            self.assertEqual(native.info()["reason"], "why")
            with self.assertRaisesRegex(RuntimeError, "why"):
                native.minmax([1.], 1)


@unittest.skipUnless(native.available(), "native kernels not built")
class VoigtSum(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def lines(self, lo, hi, m):
        return np.sort(self.rng.uniform(lo, hi, m)), self.rng.uniform(.01, 1, m)

    def test_accuracy(self):
        """1e-6 of the peak everywhere, 1e-6 relative wherever the Lorentzian wings dominate."""
        for dop, lor in [(1, 0), (0, 1), (1, 1), (1, 1e-4), (1, 1e-2), (1, .3), (1, 3), (1, 6.5),
                         (1, 9.7), (1, 20), (1, 45), (1e-2, 1), (1e-4, 1), (1e-9, 1)]:
            for step in (1e-3, .02, .15, 1, 7, 500):
                for n, m in ((1500, 1), (3001, 120)):
                    f, w = self.lines(-.2 * n * step, 1.2 * n * step, m)
                    want = reference(0, step, n, f, w, dop, lor)
                    peak = max(want.max(), w.max() * voigt_profile(0., dop * S, lor))
                    for threads, opt in ((1, 0), (8, CPP)):
                        with self.subTest(dop=dop, lor=lor, step=step, m=m, threads=threads):
                            got = native.voigt_sum(0, step, n, f, w, dop, lor, _threads=threads,
                                                   _options=opt)
                            self.assertLess(abs(got - want).max(), 2e-8 * peak)
                            if lor:
                                self.assertLess((abs(got - want) / want).max(), 1e-6)

    def test_far_wings(self):
        x0, want = 1e3, reference(1e3, 10, 5000, np.array([0.]), np.array([2.]), 1e-2, 1e-2)
        got = native.voigt_sum(x0, 10, 5000, [0.], [2.], 1e-2, 1e-2)
        np.testing.assert_allclose(got, want, rtol=1e-7)

    def test_gaussian_stops(self):
        for t in (1, 8):                    # most intervals have nothing to add
            y = native.voigt_sum(0, 1, 100_000, [500.], [1.], 2, 0, _threads=t)
            self.assertEqual(np.count_nonzero(y[2000:]), 0)
            self.assertAlmostEqual(y.sum(), 1, 6)

    def test_realistic_offset_and_threads(self):
        f, w = self.lines(22490, 22510, 3000)
        want = reference(22495, 1e-3, 10_000, f, w, .01, .005)
        for t in (0, 1, 2, 8, 12, 64):
            got = native.voigt_sum(22495, 1e-3, 10_000, f, w, .01, .005, _threads=t)
            np.testing.assert_allclose(got, want, atol=1e-7 * want.max(), rtol=0)

    def test_grid_sizes(self):
        f, w = self.lines(-5, 40, 30)
        for n in [*range(0, 70), 511, 512, 513, 1023, 1025]:
            for t in (1, 4):
                got = native.voigt_sum(0, .1, n, f, w, .2, .1, _threads=t)
                self.assertEqual(got.shape, (n,))
                np.testing.assert_allclose(got, reference(0, .1, n, f, w, .2, .1), rtol=1e-6)

    def test_unusual_grids_and_widths(self):
        f, w = np.array([-1., 2., 2.]), np.array([1., -.5, .25])
        for dx in (-.1, 0.):
            np.testing.assert_allclose(native.voigt_sum(1, dx, 99, f, w, .2, .1),
                                       reference(1, dx, 99, f, w, .2, .1), rtol=1e-6, atol=1e-8)
        for k in (1e-40, 1e-9, 1e9, 1e40):
            np.testing.assert_allclose(native.voigt_sum(k, .1 * k, 99, f * k, w, .2 * k, .1 * k) * k,
                                       native.voigt_sum(1, .1, 99, f, w, .2, .1), rtol=1e-7, atol=1e-8)

    def test_no_lines_and_unsorted(self):
        self.assertEqual(native.voigt_sum(0, 1, 5, [], [], 1, 1).tolist(), [0] * 5)
        a = native.voigt_sum(0, 1, 50, [30., 10., 20.], [3., 1., 2.], 1, 1)
        np.testing.assert_array_equal(a, native.voigt_sum(0, 1, 50, [10., 20., 30.], [1., 2., 3.], 1, 1))

    def test_input_layout(self):
        f, w = self.lines(0, 100, 101)
        want = native.voigt_sum(0, .1, 1000, f, w, .2, .1)
        raw = np.zeros(101 * 8 + 1, np.uint8)
        odd = raw[1:].view(np.float64)
        odd[:] = f
        for g in (np.repeat(f, 2)[::2], f.astype(">f8"), odd, f.tolist()):
            np.testing.assert_array_equal(native.voigt_sum(0, .1, 1000, g, w, .2, .1), want)

    def test_asm_matches_cpp(self):
        for dop, lor in ((0, 1), (.5, .5), (.01, 1)):
            for m in (1, 2, 7, 1000):
                f, w = self.lines(0, 5000, m)
                a, b = (native.voigt_sum(0, 1, 5001, f, w, dop, lor, _threads=1, _options=o)
                        for o in (ASM, CPP))
                np.testing.assert_allclose(a, b, rtol=1e-13)

    def test_bad_input(self):
        ok = dict(x0=0, dx=1, n=5, freq=[1., 2.], intensity=[1., 1.], doppler=1, lorentz=1)
        for bad in (dict(doppler=0, lorentz=0), dict(doppler=-1), dict(lorentz=math.nan),
                    dict(doppler=math.inf), dict(n=-1), dict(freq=[1.]), dict(x0=math.nan),
                    dict(dx=math.inf), dict(dx=1e300, n=10 ** 9), dict(freq=[1., math.nan]),
                    dict(intensity=[math.inf, 1.]), dict(freq=[[1., 2.]]), dict(freq=[1j, 2]),
                    dict(freq=["a", "b"]), dict(x0=1e60)):
            with self.subTest(**bad), self.assertRaises(ValueError):
                native.voigt_sum(**{**ok, **bad})

    def test_used_by_synthesize(self):
        f, w = self.lines(0, 10, 50)
        fast = profile.synthesize(0, .01, 1000, f, w, .1, .05)
        with mock.patch.object(native, "available", lambda: False):
            slow = profile.synthesize(0, .01, 1000, f, w, .1, .05)
        np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-7 * slow.max())


@unittest.skipUnless(native.available(), "native kernels not built")
class MinMax(unittest.TestCase):
    def check(self, y, bins):
        edges = [len(y) * b // bins for b in range(bins)]
        for threads, opt in ((0, 0), (1, ASM), (1, CPP), (4, 0)):
            lo, hi = native.minmax(y, bins, _threads=threads, _options=opt)
            np.testing.assert_array_equal(lo, np.minimum.reduceat(y, edges))
            np.testing.assert_array_equal(hi, np.maximum.reduceat(y, edges))

    def test_matches_numpy(self):
        base = np.random.default_rng(3).normal(size=5000)
        for n in [*range(1, 70), 1023, 4999]:
            for start in (0, 1, 3):                     # not aligned to 32 bytes
                for bins in {1, 2, 3, max(1, n // 17), max(1, n - 1), n, n + 1, 3 * n}:
                    self.check(base[start:start + n], bins)

    def test_every_position_counts(self):
        for n in (16, 17, 31, 32, 33, 50):
            for i in range(n):
                y = np.zeros(n)
                y[i] = 1
                self.check(y, 1)
                self.check(-y, 1)
                y[i] = np.nan
                self.check(y, 1)

    def test_infinities_and_nan(self):
        y = np.random.default_rng(3).normal(size=1000)
        y[[3, 500]] = np.inf, -np.inf
        y[[4, 5, 250, 999]] = np.nan
        for bins in (1, 7, 100, 999, 2500):
            self.check(y, bins)

    def test_bad_input(self):
        self.assertEqual([a.size for a in native.minmax([1., 2.], 0)], [0, 0])
        for y, bins in (([], 3), ([1.], -1), ([[1.]], 1), ([1j], 1)):
            with self.subTest(y=y, bins=bins), self.assertRaises(ValueError):
                native.minmax(y, bins)


@unittest.skipUnless(native.available(), "native kernels not built")
class Runtime(unittest.TestCase):
    def test_info(self):
        i = native.info()
        self.assertTrue(i["available"] and i["compiler"] and i["large_pages_reason"])
        self.assertIsInstance(i["large_pages"], bool)
        self.assertGreaterEqual(i["threads"], 1)

    def test_no_access_outside_the_buffers(self):
        """Inputs and outputs that end exactly at an inaccessible page."""
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.VirtualAlloc.restype = ctypes.c_void_p
        k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
        k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        page, pages = 4096, []

        def guarded(n, fill=0.):
            base = k.VirtualAlloc(None, 3 * page, 0x2000, 1)             # reserve, no access
            self.assertTrue(k.VirtualAlloc(base + page, page, 0x1000, 4))   # only the middle
            pages.append(base)
            a = np.frombuffer((ctypes.c_double * n).from_address(base + 2 * page - 8 * n))
            a[:] = fill
            return a
        dll = native._need()
        for n in (1, 5, 16, 17, 33, 100, 512):
            f, w, y, lo, hi = guarded(n, np.arange(n)), guarded(n, 1), guarded(n), guarded(1), guarded(1)
            self.assertEqual(dll.specnu_voigt_sum(0, 1, n, *map(native._ptr, (f, w)), n, 1, 1,
                                                  native._ptr(y), 4, 0), 0)
            for opt in (ASM, CPP):
                self.assertEqual(dll.specnu_minmax(*(native._ptr(y), n, 1), *map(native._ptr, (lo, hi)),
                                                   1, opt), 0)
                self.assertEqual((lo[0], hi[0]), (y.min(), y.max()))
        for p in pages:
            k.VirtualFree(p, 0, 0x8000)

    def test_concurrent_callers_and_shutdown(self):
        rng = np.random.default_rng(1)
        f, w, y = np.sort(rng.uniform(0, 1e3, 2000)), rng.random(2000), rng.random(300_000)
        want = native.voigt_sum(0, .02, 50_000, f, w, .01, .02, _threads=4)
        lo = native.minmax(y, 777)[0]
        errors = []

        def work(i):
            try:
                for _ in range(40):
                    np.testing.assert_array_equal(
                        native.voigt_sum(0, .02, 50_000, f, w, .01, .02, _threads=2 + i), want)
                    np.testing.assert_array_equal(native.minmax(y, 777, _threads=4)[0], lo)
                    if i == 0:
                        native._need().specnu_shutdown()        # a running pool may stop any time
            except BaseException as e:
                errors.append(e)
        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])

    def test_exit_with_running_pool(self):
        r = python("import threading, numpy as np; from specnu import native as n\n"
                   "f = np.linspace(0, 1, 100_000)\n"
                   "def go():\n"
                   "    while True: n.voigt_sum(0, 1e-5, 100_000, f, f, 1e-5, 1e-5, _threads=8)\n"
                   "for _ in range(3): threading.Thread(target=go, daemon=True).start()\n"
                   "n.voigt_sum(0, 1e-5, 100_000, f, f, 1e-5, 1e-5, _threads=8); print('bye')")
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "bye"), r.stderr)

    def test_free_library(self):
        """A running pool keeps the DLL mapped. After a shutdown it really unloads."""
        for stop, still_mapped in (("", True), ("d.specnu_shutdown()", False)):
            r = python("import ctypes, numpy as np; from specnu import native as n\n"
                       "k = ctypes.WinDLL('kernel32'); k.GetModuleHandleW.restype = ctypes.c_void_p\n"
                       "k.FreeLibrary.argtypes = [ctypes.c_void_p]\n"
                       "f = np.linspace(0, 1, 1000); d = n._need()\n"
                       "n.voigt_sum(0, 1e-3, 10_000, f, f, 1e-3, 1e-3, _threads=8)\n"
                       "assert n.info()['pool_running'] == min(8, n.info()['logical']) - 1\n"
                       f"{stop}\nk.FreeLibrary(d._handle)\n"
                       "print(bool(k.GetModuleHandleW(n._DLL.name)))")
            self.assertEqual((r.returncode, r.stdout.strip()), (0, str(still_mapped)), r.stderr)

    def test_large_page_buffer_falls_back(self):
        dll, large = native._need(), ctypes.c_int(-1)
        p = dll.specnu_alloc(1 << 20, ctypes.byref(large))
        self.assertTrue(p)
        self.assertEqual(bool(large.value), native.info()["large_pages"])
        dll.specnu_free(p)
        n = native._LARGE_MIN // 8
        with mock.patch.object(native, "info", lambda: {"large_pages": True}):
            a = native._zeros(dll, n)
        self.assertEqual((a.shape, a.any(), a.flags.writeable), ((n,), False, True))
        view = a[5:]
        del a
        view[-1] = 1                                    # still mapped: the view keeps the buffer


if __name__ == "__main__":
    unittest.main()
