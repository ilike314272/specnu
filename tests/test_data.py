import json
import pathlib
import tempfile
import time
import unittest

import numpy as np

from specnu.core import units as U
from specnu.data import Dataset, guess_x_unit, load, make, read, snap_to_peak
from specnu.session import InputError

X, Y = [100.5, 101.25, 102.0], [0.5, -2.0, 1e-3]


def parse(text, **kw):
    return load(text.encode("utf-8"), **kw)


class Parsing(unittest.TestCase):
    def same(self, d, x=X, y=Y, skipped=0):
        self.assertEqual((d.x.tolist(), d.y.tolist(), d.skipped), (list(x), list(y), skipped))

    def test_separators(self):
        for sep in (" ", "    ", "\t", " \t ", ",", ", ", " , ", ";", "; ", ";\t"):
            for eol in ("\n", "\r\n", "\r"):
                with self.subTest(sep=sep, eol=eol):
                    self.same(parse(eol.join(f"{x}{sep}{y}" for x, y in zip(X, Y))))
        self.same(parse("\n\n  100.5 .5\n\n 101.25 -2.\n+102 +1E-3  \n\n"))

    def test_decimal_comma(self):
        for sep in ("\t", ";", " ; "):
            with self.subTest(sep=sep):
                self.same(parse(f"100,5{sep}0,5\n101,25{sep}-2,0\n102{sep}1,0E-3\n"))

    def test_ambiguous_is_refused(self):
        for text in ("100,5 0,5\n101,5 0,6\n",              # comma or space separates?
                     "22500,12,0,5\n22501,13,0,6\n",        # two decimals or four columns?
                     "1,234\t5,678\n2,345\t6,789\n",        # thousands?
                     '"1,5","2,5"\n"1,6","2,6"\n'):
            with self.subTest(text=text), self.assertRaisesRegex(InputError, "ambiguous"):
                parse(text)
        # One leading zero or a fourth digit settles it.
        self.same(parse("1,234;0,678\n2,345;6,789\n"), [1.234, 2.345], [.678, 6.789])
        self.same(parse("1,5\n2,6\n"), [1, 2], [5, 6])

    def test_exponents(self):
        d = parse("1.0D+02 1.5d-03\n2E+002 1.5E-103\n3.0e2 1.234-101\n4.D2 -.5+002\n")
        self.same(d, [100, 200, 300, 400], [1.5e-3, 1.5e-103, 1.234e-101, -50])

    def test_headers_comments_and_bad_lines(self):
        self.same(parse("Spectrum of X\nFreq (cm-1)\tIntensity\n# comment 1 2\n100.5\t0.5\n"
                        "101.25\t-2\n! note\n102\t1e-3\n103\t\n104\tnan\n105\t1e999\nend\n"
                        "106\t1\n107\t2\n"), X + [106, 107], Y + [1, 2], skipped=8)
        self.same(parse('"x","y"\n"100.5","0.5"\n"101.25","-2"\n"102","0.001"\n'), skipped=1)

    def test_extra_columns(self):
        self.same(parse("100.5,0.5,7,8\n101.25,-2,x\n102,1e-3,,\n"))
        # An empty second column must not be replaced by the third.
        self.same(parse("1\t\t9\n" + "".join(f"{x}\t{y}\t9\n" for x, y in zip(X, Y))), skipped=1)

    def test_fused_columns_are_not_guessed(self):
        self.same(parse("100.5 0.5\n101.25 -2\n102 1e-3\n22500.123-0.0012 5\n"), skipped=1)

    def test_encodings(self):
        text = "Wellenlänge µ\n100.5 0.5\n101.25 -2\n102 0.001\n"
        for enc in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252"):
            with self.subTest(enc=enc):
                self.same(load(text.encode(enc)), skipped=1)
        self.same(parse("100.5 0.5\n101.25 −2\n102 0.001\n"))

    def test_long_lines(self):
        """The old reader hung on lines over 80 characters."""
        self.same(parse("".join(f"{x} {y} {'9 ' * 50_000}\n" for x, y in zip(X, Y))))
        self.same(parse("z" * 1_000_000 + "\n100.5 0.5\n101.25 -2\n102 1e-3"), skipped=1)

    def test_hostile_lines_do_not_hang(self):
        start = time.perf_counter()
        for s in ("1" * 10 ** 6 + "x 1", " " * 10 ** 6 + "x", "\t" * 10 ** 6, '"' * 10 ** 6,
                  "1," * 10 ** 6 + "x", "1d" * 10 ** 6, "1.5-" * 10 ** 6, "-" * 10 ** 6):
            self.same(parse(f"100.5 0.5\n101.25 -2\n102 1e-3\n{s}\n"),
                      skipped=int(bool(s.strip())))
        self.assertLess(time.perf_counter() - start, 10)

    def test_unusable(self):
        prose = "It was 10 20\n" * 5
        for raw, why in ((b"", "empty"), (b" \r\n\t\n", "empty"), (prose.encode(), "two"),
                         (b"1.5\n2.5\n3.5\n", "one column"), (b"PK\x03\x04\0\0\0\x08", "binary"),
                         (b"1 2\n2 3\na\nb\nc\n", "Only 2 of 5"), (b"1 2\n", "Only 1 of 1"),
                         (b"##XYDATA=(X++(Y..Y))\n400 1 2 3\n401 1 2 3\n", "JCAMP"),
                         (bytes(range(1, 256)) * 50, "")):
            with self.subTest(raw=raw[:20]), self.assertRaisesRegex(InputError, why):
                load(raw)

    def test_bad_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            for s in (tmp, pathlib.Path(tmp) / "none.txt", "a\0b", None, 5, (1, 2, 3),
                      ([1], [1, 2]),
                      ([[1]], [[1]]), ([], []), ([np.nan], [1]), (["a"], [1]), ([1j], [1])):
                with self.subTest(s=s), self.assertRaises(InputError):
                    load(s)
        for kw in ({"x_unit": "um"}, {"units": "eV"}):
            with self.assertRaises(InputError):
                load((X, Y), **kw)

    def test_path_name_and_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "scan 1.txt"
            p.write_text("100.5 0.5\n101.25 -2\n102 0.001\n")
            for s in (p, str(p)):
                self.same(load(s))
                self.assertEqual(load(s).name, "scan 1.txt")
            self.assertEqual(load(p, name="b").name, "b")
        x = np.array([3., 1., 2.])
        d = load((x, [30, 10, np.inf]))
        self.same(d, [1, 3], [10, 30], 1)
        self.assertEqual(x.tolist(), [3, 1, 2])
        self.assertRegex(d.id, "^[0-9a-f]{8}$")

    def test_sort_and_merge(self):
        self.same(parse("3 1\n1 5\n2 4\n1 7\n3 2\n3 3\n"), [1, 2, 3], [6, 4, 2])
        self.assertEqual(load(([1, 1], [1e308, 1e308])).y.tolist(), [1e308])

    def test_nm(self):
        for units, f in U.PER_WAVENUMBER.items():
            d = load(([500., 400.], [1, 2]), x_unit="nm", units=units)
            np.testing.assert_allclose(d.x, [20000 * f, 25000 * f], rtol=1e-15)
            self.assertEqual((d.y.tolist(), d.x_unit), ([1, 2], "nm"))
        for bad in (0, -1, 1e-310):
            with self.assertRaises(InputError):
                load(([500., bad], [1, 2]), x_unit="nm")

    def test_other_frequency_units(self):
        d = load(([30000.0, 60000.0], [1, 2]), x_unit="MHz", units="cm-1")
        np.testing.assert_allclose(d.x, [30000 / 29979.2458, 60000 / 29979.2458], rtol=1e-15)
        self.assertEqual(d.x_unit, "native")                    # as project files expect
        self.assertEqual(load(([1.0, 2.0], [1, 2]), x_unit="GHz", units="GHz").x.tolist(), [1, 2])

    def test_read_then_make(self):
        raw = read(b"3 1\n1 2\n2 3\n", name="f.txt")
        self.assertEqual((raw[0].tolist(), raw[2], raw[3]), ([3, 1, 2], 0, "f.txt"))
        d = make(raw, x_unit="native", units="cm-1")
        self.assertEqual((d.x.tolist(), d.y.tolist(), d.name), ([1, 2, 3], [2, 3, 1], "f.txt"))
        with self.assertRaises(InputError):
            make(raw, x_unit="eV")

    def test_guess_x_unit(self):
        near = (22480.0, 22530.0)
        self.assertEqual(guess_x_unit(22490, 22510, "cm-1", near=near), "cm-1")
        self.assertEqual(guess_x_unit(444, 445, "cm-1", near=near), "nm")
        self.assertEqual(guess_x_unit(674200000, 674300000, "cm-1", near=near), "MHz")
        self.assertEqual(guess_x_unit(300, 900, "cm-1"), "nm")
        self.assertEqual(guess_x_unit(300, 900, "cm-1", electronic=False), "cm-1")
        self.assertEqual(guess_x_unit(10000, 20000, "GHz", electronic=False), "MHz")
        self.assertEqual(guess_x_unit(1000, 3000, "cm-1"), "cm-1")

    def test_large(self):
        n = 1_000_000
        x, y = 22400 + np.arange(n) * 1e-4, np.sin(np.arange(n))
        text = "\n".join(map("%.4f\t%.6e".__mod__, zip(x.tolist(), y.tolist())))
        start = time.perf_counter()
        d = parse("x\ty\n" + text)
        self.assertLess(time.perf_counter() - start, 10)        # about 0.3 s
        self.assertEqual((len(d.x), d.skipped), (n, 1))
        np.testing.assert_allclose(d.y, y, atol=1e-6)
        lines = text.split("\n")
        lines[::1000] = ["oops"] * len(lines[::1000])           # defeats the fast path
        d = parse("\n".join(lines))
        self.assertEqual((len(d.x), d.skipped), (n - 1000, 1000))


class Storage(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(1)
        d = load((np.sort(rng.normal(size=999)) * 1e-300, rng.normal(size=999) * 1e300), name="é")
        e = Dataset.from_dict(json.loads(json.dumps(d.to_dict(), allow_nan=False)))
        self.assertTrue((d.x == e.x).all() and (d.y == e.y).all())
        self.assertEqual((d.id, d.name, d.skipped, d.x_unit), (e.id, e.name, e.skipped, e.x_unit))
        e.x[0] -= 1                                             # writable, like any other

    def test_untrusted(self):
        good = load((X, Y)).to_dict()
        Dataset.from_dict(good)
        pack = lambda v: load((X, Y)).to_dict() | {"x": _pack(v)}
        bad = [None, [], {}, pack([1, 2, np.nan]), pack([1, 2, 2]), pack([3, 2, 1]), pack([1, 2])]
        bad += [good | {k: v} for k, v in [
            ("id", "../../etc"), ("id", 5), ("name", None), ("name", "x" * 201), ("skipped", -1),
            ("skipped", True), ("x_unit", "um"), ("x_unit", []), ("encoding", "raw"), ("n", 0),
            ("n", 4), ("n", 10 ** 12), ("n", 3.0), ("x", "@@"), ("x", "é"), ("x", [1, 2, 3]),
            ("y", good["y"][:8]), ("y", _pack(np.zeros(10_000_000)))]]      # last: a zip bomb
        for d in bad:
            with self.subTest(d=str(d)[:80]), self.assertRaises(ValueError):
                Dataset.from_dict(d)


class Snap(unittest.TestCase):
    x = np.cumsum(np.random.default_rng(2).uniform(.005, .015, 1000))       # 0 to 10, uneven

    def peaks(self, *at):
        return load((self.x, sum(h * np.exp(-((self.x - c) / .1) ** 2) for c, h in at)))

    def test_peak(self):
        d = self.peaks((5.0, 1))
        for start in (4.9, 5.0, 5.08):
            self.assertAlmostEqual(snap_to_peak([d], start, .2), 5.0, delta=2e-4)

    def test_exact_parabola_on_uneven_x(self):
        x = np.array([0., 1., 1.7, 4.])
        self.assertAlmostEqual(snap_to_peak([load((x, 5 - (x - 1.9) ** 2))], 1.5, 1), 1.9, 12)

    def test_highest_over_all_datasets(self):
        a, b = self.peaks((5, 1), (5.4, .5)), self.peaks((5.4, 2))
        self.assertAlmostEqual(snap_to_peak([a], 5.2, .3), 5.0, delta=1e-3)
        self.assertAlmostEqual(snap_to_peak([a, b], 5.2, .3), 5.4, delta=1e-3)

    def test_flank_is_not_a_peak(self):
        d = self.peaks((5, 10), (5.5, .2))
        self.assertEqual(snap_to_peak([d], 5.15, .1), 5.15)                 # flank only
        self.assertAlmostEqual(snap_to_peak([d], 5.45, .3), 5.5, delta=2e-3)  # real peak inside

    def test_nothing_in_range(self):
        for data in ([], [self.peaks((5, 1))], [load(([50.], [1.]))], [load((X, [1, 1, 1]))]):
            self.assertEqual(snap_to_peak(data, 50., .3), 50.)
        self.assertEqual(snap_to_peak([load((X, [3, 2, 1]))], 100.5, 5), 100.5)

    def test_flat_top_and_ties(self):
        d = load(([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [0, 1, 5, 5, 5, 0, 5, 0, 1, 0]))
        self.assertEqual(snap_to_peak([d], 3.4, 2), 3)
        self.assertEqual(snap_to_peak([d], 5.5, 4), 6)

    def test_stays_in_window_and_between_neighbours(self):
        rng = np.random.default_rng(3)
        for _ in range(500):
            x = np.sort(rng.uniform(0, 1, 30))
            d = load((x, rng.normal(size=30) * 10. ** rng.integers(-300, 300)))
            f, w = rng.uniform(0, 1), 10 ** rng.uniform(-3, 0)
            at = snap_to_peak([d], f, w)
            self.assertLessEqual(abs(at - f), w * (1 + 1e-12))
            if at != f:
                i = np.searchsorted(d.x, at)
                self.assertTrue(0 < i < 30)


def _pack(v):
    from specnu.data import _pack
    return _pack(np.asarray(v, float))


if __name__ == "__main__":
    unittest.main()
