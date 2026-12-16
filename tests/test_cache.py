import dataclasses
import importlib
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.sparse as sp

from specnu import cache as K
from specnu import session as S
from specnu.core.simulate import line_list
from specnu.core.types import Levels, LineList
from specnu.models import get_model

SRC = str(Path(K.__file__).parents[1])


def simulate(jmax, rotational=False, shift=0.98):
    m = get_model("asymmetric-top")
    c = np.array([k.default for k in m.constants])
    lower = m.levels(c, jmax)
    upper = lower if rotational else m.levels(c * shift, jmax)
    lines = line_list(m, lower, upper, origin=0.0 if rotational else 22500.0, temperature=50.0,
                      units="cm-1", dipole=(0.3, 1.0, 0.2))
    return S.Result(lower, upper, lines, ["J max is too low: 0.5 \u2026"])


def arrays_of(r):
    out = [r.lines.freq, r.lines.intensity, r.lines.lower, r.lines.upper]
    for s in r.lower, r.upper:
        out += [s.J, s.qn, s.energy, s.offset, *s.vectors]
    return out


class Case(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="specnu-cache-test-"))
        self.file = self.folder / K.FILE
        self.addCleanup(shutil.rmtree, self.folder, True)
        # Nothing here may touch the real cache, whatever the environment says
        env = mock.patch.dict(os.environ, {"SPECNU_CACHE_DIR": str(self.folder)})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SPECNU_CACHE", None)

    def open(self, folder=None, **kw):
        c = K.Cache(folder or self.folder, **kw)
        self.addCleanup(c.close)
        return c

    def fill(self, n=3, size=1000, **kw):
        """A closed file with n entries k0, k1, ... of random numbers."""
        data = [np.random.default_rng(i).random(size) for i in range(n)]
        with K.Cache(self.folder, **kw) as c:
            for i, a in enumerate(data):
                self.assertTrue(c.put(f"k{i}", {"a": a}, {"i": i}, kind="t"))
            self.assertTrue(c.flush())
            self.assertEqual(c.stats()["written"], n, c.stats())
        return data

    def same(self, a, b):
        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(a.flags.f_contiguous, b.flags.f_contiguous)

    def script(self, text, *args, name="script.py", **env):
        path = self.folder / name
        path.write_text(textwrap.dedent(text))
        os.utime(path, (1e9, 1e9))
        return subprocess.Popen(
            [sys.executable, str(path), *map(str, args)], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, cwd=self.folder,
            env={**os.environ, "PYTHONPATH": SRC, **env})

    def finish(self, process):
        out = process.communicate(timeout=60)[0]
        self.assertEqual(process.returncode, 0, out)
        return out.strip()


class KeyTests(Case):
    def test_equal_inputs_have_equal_keys(self):
        d = K.digest
        a = np.arange(6.0).reshape(2, 3)
        self.assertEqual(d({"a": 1, "b": [2.5]}), d({"b": (2.5,), "a": 1.0}))
        self.assertEqual(d(a), d(np.asfortranarray(a)))
        self.assertEqual(d(a), d(np.repeat(a, 2, axis=1)[:, ::2]))
        self.assertEqual(d([np.float64(0.1), np.int32(3), np.bool_(True)]), d([0.1, 3, True]))
        self.assertEqual(d({3, 1, "x"}), d({"x", 1, 3}))
        self.assertEqual(d(sp.csr_array(np.eye(3))), d(sp.csr_array(np.eye(3))))
        self.assertEqual(d(math.nan), d(math.nan))

    def test_different_inputs_have_different_keys(self):
        a = np.arange(6.0)
        values = [
            0.1, math.nextafter(0.1, 1), 0.0, -0.0, 1, True, False, None, "1", b"1", "", [], {},
            [[]], [1, [2]], [[1], 2], [1, 2], ["ab", "c"], ["a", "bc"], {"a": 1}, [["a", 1]],
            {"a": 1, "b": 2}, {"a": 2, "b": 1}, 2 ** 60, 2 ** 60 + 1, 10 ** 400, -10 ** 400, 1j,
            math.inf, math.nan, {1}, a, a.tolist(), a.astype("f4"), a.astype("i8"),
            a.reshape(2, 3), a.reshape(3, 2), np.zeros(0), np.zeros((0, 3)), np.array(["a"]),
            sp.csr_array(np.eye(3)), sp.csr_matrix(np.eye(3)), sp.csr_array(2 * np.eye(3)),
            get_model("asymmetric-top").constants[0], get_model("asymmetric-top").constants[1]]
        keys = [K.digest(v) for v in values]
        self.assertEqual(len(set(keys)), len(values))

    def test_unknown_objects_are_refused(self):
        loop = []
        loop.append(loop)
        for x in object(), np.array([object()]), lambda: 0, np.zeros(1, "M8[s]"), np.longdouble(1):
            with self.subTest(x=x), self.assertRaises(K.Uncacheable):
                K.digest([x])
        c = self.open()
        self.assertIsNone(c.key("t", loop))             # RecursionError
        self.assertEqual(c.call("t", object(), lambda: 5), 5)
        self.assertIn("object", c.stats()["uncached"]["t"])


class FingerprintTests(Case):
    """Models in files outside the package, as a user would write them."""

    def setUp(self):
        super().setUp()
        self.lib = self.folder / "lib"
        self.lib.mkdir()
        sys.path.insert(0, str(self.lib))
        self.before = set(sys.modules)
        self.clock = 1e9

        def restore():
            sys.path.remove(str(self.lib))
            for name in set(sys.modules) - self.before:
                if name.startswith("usermodel"):
                    del sys.modules[name]
        self.addCleanup(restore)

    def write(self, name, text, age=True):
        path = self.lib / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(textwrap.dedent(text))
        if age:                                         # older than this process, but changed
            self.clock += 10
            os.utime(path, (self.clock, self.clock))
        importlib.invalidate_caches()

    def load(self, name="usermodel"):
        for m in [m for m in sys.modules if m.startswith("usermodel")]:
            del sys.modules[m]
        return importlib.import_module(name)

    MODEL = """
        from specnu.models.asymmetric_top import AsymmetricTop
        from usermodel_tables import FACTOR
        class Mine(AsymmetricTop):
            name = "mine"
            def __init__(self, scale=1.0):
                self.scale = scale
            def levels(self, c, jmax):
                return super().levels(c * self.scale * FACTOR, jmax)
        """

    def test_a_changed_model_or_import_changes_the_key(self):
        self.write("usermodel.py", self.MODEL)
        self.write("usermodel_tables.py", "FACTOR = 2.0")
        first = K.fingerprint(self.load().Mine())
        self.assertEqual(first, K.fingerprint(self.load().Mine()))
        self.assertNotEqual(first, K.fingerprint(sys.modules["usermodel"].Mine(2.0)))
        # a constant imported by value from another file
        self.write("usermodel_tables.py", "FACTOR = 3.0")
        second = K.fingerprint(self.load().Mine())
        self.assertNotEqual(first, second)
        self.write("usermodel.py", self.MODEL + "\n        X = 1")
        third = K.fingerprint(self.load().Mine())
        self.assertNotIn(third, (first, second))
        # importlib.reload keeps the module object
        self.write("usermodel.py", self.MODEL + "\n        X = 2")
        importlib.reload(sys.modules["usermodel"])
        self.assertNotEqual(third, K.fingerprint(sys.modules["usermodel"].Mine()))
        # back to the first version: its results are valid again
        self.write("usermodel.py", self.MODEL)
        self.write("usermodel_tables.py", "FACTOR = 2.0")
        self.assertEqual(first, K.fingerprint(self.load().Mine()))

    def test_lazy_relative_and_package_imports_count(self):
        self.write("usermodel/__init__.py", "from .core import Mine")
        self.write("usermodel/core.py", """
            class Mine:
                def levels(self):
                    from . import late
                    return late.X
            """)
        self.write("usermodel/late.py", "X = 1")
        one = K.fingerprint(self.load().Mine())         # late is not loaded yet
        self.write("usermodel/late.py", "X = 2")
        two = K.fingerprint(self.load().Mine())
        self.assertNotEqual(one, two)
        (self.lib / "usermodel" / "kernel.dll").write_bytes(b"x")
        os.utime(self.lib / "usermodel" / "kernel.dll", (1e9, 1e9))
        self.write("usermodel/core.py", "from . import late\nimport usermodel\nclass Mine: pass")
        three = K.fingerprint(self.load().Mine())
        (self.lib / "usermodel" / "kernel.dll").write_bytes(b"y")
        os.utime(self.lib / "usermodel" / "kernel.dll", (1e9, 1e9))
        self.assertNotEqual(three, K.fingerprint(self.load().Mine()))

    def test_a_file_changed_while_running_is_not_trusted(self):
        self.write("usermodel.py", "class Mine: pass")
        mine = self.load().Mine()
        self.write("usermodel.py", "class Mine: x = 1", age=False)
        os.utime(self.lib / "usermodel.py", (time.time() + 5,) * 2)
        with self.assertRaisesRegex(K.Uncacheable, "changed after"):
            K.fingerprint(mine)

    def test_versions_count(self):
        m = get_model("asymmetric-top")
        one = K.fingerprint(m)
        with mock.patch.dict(K._code_memo, clear=True), mock.patch.object(np, "__version__", "9"):
            self.assertNotEqual(one, K.fingerprint(m))
        self.assertEqual(one, K.fingerprint(m))
        self.assertNotEqual(one, K.fingerprint(get_model("asymmetric-top"), K))

    def test_code_without_a_source_is_not_cached(self):
        space = {"__name__": "usermodel_console"}
        exec("class Typed:\n def levels(self): return 1\ndef f(): return 7", space)
        for c in space["Typed"](), space["f"], space["Typed"]:
            with self.subTest(c=c), self.assertRaises(K.Uncacheable):
                K.fingerprint(c)
        c = self.open(slow=0)
        self.assertEqual([c.call("t", 1, space["f"]) for _ in range(2)], [7, 7])
        self.assertIn("no source", c.stats()["uncached"]["t"])
        self.assertEqual(c.stats()["misses"], 0)

        # a method replaced from the console, in a class that does have a source
        self.write("usermodel.py", "class Mine:\n def levels(self): return 2")
        Mine = self.load().Mine
        K.fingerprint(Mine())
        Mine.levels = space["f"]
        with self.assertRaises(K.Uncacheable):
            K.fingerprint(Mine())

    def test_attributes_of_a_model(self):
        self.write("usermodel.py", """
            class Slots:
                __slots__ = ("a", "__b")
                def __init__(self, a, b): self.a, self.__b = a, b
            class Plain: pass
            """)
        m = self.load()
        keys = {K.fingerprint(m.Slots(*v)) for v in ((1, 2), (2, 2), (1, 3))}
        self.assertEqual(len(keys), 3)
        p = m.Plain()
        p.lock = threading.Lock()
        with self.assertRaises(K.Uncacheable):
            K.fingerprint(p)


class EntryTests(Case):
    def test_arrays_come_back_bit_for_bit(self):
        rng = np.random.default_rng(1)
        f = rng.random((7, 5))
        arrays = {"c": f, "f": np.asfortranarray(f), "strided": f[::2, ::-1], "t": f.T.copy(),
                  "empty": np.zeros((0, 4)), "scalar": np.array(3.5), "bool": f > 0.5,
                  "i4": np.arange(5, dtype="i4"), "z": f + 1j, "f4": f.astype("f4"),
                  "odd": np.array([np.nan, -0.0, np.inf, 5e-324]), "u1": np.arange(3, dtype="u1")}
        meta = {"x": 0.1, "n": None, "text": "\u0394J", "list": [1, 2.5, True], "np": np.float64(2)}
        with self.open() as c:
            c.put("k", arrays, meta)
            near = c.get("k")
        far = self.open().get("k")
        for got, m in near, far:
            self.assertEqual(list(got), list(arrays))
            self.assertEqual(m, meta)
            for k in arrays:
                with self.subTest(k=k):
                    if k == "strided":
                        np.testing.assert_array_equal(got[k], arrays[k])
                    else:
                        self.same(got[k], arrays[k])
                    self.assertTrue(got[k].flags.aligned)

    def test_entries_cannot_be_corrupted_by_a_caller(self):
        a = np.arange(4.0)
        c = self.open()
        c.put("k", {"a": a}, {"l": [1]})
        a[0] = 99
        got, meta = c.get("k")
        meta["l"].append(2)
        with self.assertRaises(ValueError):
            got["a"][0] = 1
        with self.assertRaises(ValueError):
            got["a"].flags.writeable = True
        got, meta = c.get("k")
        self.assertEqual((got["a"].tolist(), meta), ([0, 1, 2, 3], {"l": [1]}))

    def test_what_cannot_be_stored(self):
        c = self.open()
        for a, meta in [({"a": np.array([object()])}, None), ({"a": [1, 2]}, None),
                        ({"a": np.array(["x"])}, None), ({"a": np.zeros(2, ">f8")}, None),
                        ({"a": np.ma.array([1.0], mask=[True])}, None), ({}, {"x": object()})]:
            with self.subTest(a=a, meta=meta):
                self.assertFalse(c.put("k", a, meta, kind="t"))
                self.assertIsNone(c.get("k"))
        self.assertIn("t", c.stats()["uncached"])

    def test_headers_are_not_trusted(self):
        good = K._Entry.pack({"a": np.arange(8.0)}, None)
        good.unpack()
        row = '["a","%s",%s,"%s"]'
        for text in [
                "", "[", "[]", "3", "[[],null]", "[3,null]", "[[[]],null]", "[" * 100_000,
                f'[[{row % ("|O", "[8]", "C")}],0]', f'[[{row % ("<f8", "[9]", "C")}],0]',
                f'[[{row % ("<f8", "[7]", "C")}],0]'.replace("7", "-1"),
                f'[[{row % ("<f8", "[1e1]", "C")}],0]', f'[[{row % ("<f8", "[true]", "C")}],0]',
                f'[[{row % ("<f8", "8", "C")}],0]', f'[[{row % ("<f8", "[8]", "X")}],0]',
                f'[[{row % ("<f8", "[4294967296,4294967296]", "C")}],0]',
                f'[[{row % ("?", "[64]", "C")}],0]', "\xff"]:
            with self.subTest(text=text[:60]), self.assertRaises(ValueError):
                K._Entry(text.encode("latin-1"), good.data).unpack()


class ResultTests(Case):
    def test_simulation_is_identical_from_memory_and_from_the_file(self):
        for rotational in False, True:
            with self.subTest(rotational=rotational):
                plain = simulate(12, rotational)
                runs = []

                def compute():
                    runs.append(1)
                    return simulate(12, rotational)

                def ask(c):
                    return c.call("simulate", [12, rotational], compute, K.encode_simulation,
                                  K.decode_simulation, code=[get_model("asymmetric-top")])
                with self.open(slow=0) as c:
                    results = [ask(c), ask(c)]
                    self.assertEqual(c.stats()["memory_hits"], 1)
                c = self.open(slow=0)
                results.append(ask(c))
                self.assertEqual(c.stats()["disk_hits"], 1)
                self.assertEqual(len(runs), 1)
                for r in results:
                    self.assertIs(type(r), S.Result)
                    self.assertEqual(r.upper is r.lower, rotational)
                    self.assertEqual(r.warnings, plain.warnings)
                    for a, b in zip(arrays_of(r), arrays_of(plain), strict=True):
                        self.same(a, b)
                        self.assertFalse(a.flags.writeable)
                results[0].warnings.append("changed")
                self.assertEqual(ask(c).warnings, plain.warnings)

    def test_rotational_mode_stores_the_levels_once(self):
        one, two = (K._Entry.pack(*K.encode_simulation(simulate(15, r))).size
                    for r in (True, False))
        self.assertLess(one, 0.6 * two)

    def test_no_lines(self):
        r = simulate(3)
        z = np.empty(0)
        r = S.Result(r.lower, r.upper, LineList(z, z, z.astype("i4"), z.astype("i4")), [])
        back = K.decode_simulation(*K._Entry.pack(*K.encode_simulation(r)).unpack())
        self.assertEqual(len(back.lines), 0)

    def test_results_of_another_shape_are_returned_but_not_stored(self):
        @dataclasses.dataclass(frozen=True)
        class More(Levels):
            extra: int = 0
        r = simulate(3)
        f = {k.name: getattr(r.lower, k.name) for k in dataclasses.fields(Levels)}
        odd = [S.Result(More(**f, extra=5), r.upper, r.lines, []),
               S.Result(Levels(**f | {"offset": r.lower.offset[:-1]}), r.upper, r.lines, []),
               S.Result(r.lower, r.upper, LineList(
                   r.lines.freq, r.lines.intensity, r.lines.lower + 1000, r.lines.upper), [])]
        c = self.open(slow=0)
        for i, o in enumerate(odd):
            with self.subTest(i=i):
                got = c.call("simulate", i, lambda: o, K.encode_simulation, K.decode_simulation)
                self.assertIs(got, o)
        self.assertEqual(c.stats()["memory_entries"], 0)
        self.assertIn("simulate", c.stats()["uncached"])

    def test_eigenpairs(self):
        from specnu.sparse import eigh_auto
        A = sp.diags_array([np.arange(60.0), np.ones(59), np.ones(59)], offsets=[0, 1, -1]).tocsr()

        def ask(c, A):
            return c.call("eig", {"A": A, "k": 4}, lambda: eigh_auto(A, 4), K.encode_eigenpairs,
                          K.decode_eigenpairs)
        with self.open(slow=0) as c:
            first = ask(c, A)
        c = self.open()
        self.same(ask(c, A.copy()).vectors, first.vectors)
        self.assertEqual(c.stats()["disk_hits"], 1)
        self.assertEqual(type(first).__name__, "EigResult")
        np.testing.assert_allclose(first.values, np.linalg.eigvalsh(A.toarray())[:4])
        back = K.decode_eigenpairs(*K._Entry.pack(*K.encode_eigenpairs(first)).unpack())
        for f in dataclasses.fields(first):
            a, b = getattr(first, f.name), getattr(back, f.name)
            if isinstance(a, np.ndarray):
                self.same(a, b)
            else:
                self.assertEqual(a, b)
        with self.assertRaises(K.Uncacheable):
            K.encode_eigenpairs(dataclasses.replace(first, cancelled=True))


class CallTests(Case):
    def test_default_encoding_and_counts(self):
        c = self.open(slow=0)
        for _ in range(3):
            arrays, meta = c.call("t", 1, lambda: ({"a": np.arange(3)}, [1]))
            self.assertEqual((arrays["a"].tolist(), meta), ([0, 1, 2], [1]))
        c.flush()
        s = c.stats()
        self.assertEqual((s["hits"], s["misses"], s["entries"], s["problem"]), (2, 1, 1, None))
        k = s["by_kind"]["t"]
        self.assertEqual((k["hits"], k["misses"], k["entries"], k["bytes"]), (2, 1, 1, s["bytes"]))

    def test_fast_results_stay_in_memory(self):
        c = self.open()
        c.put("fast", {}, 1, seconds=c.slow / 2)
        c.put("slow", {}, 2, seconds=c.slow)
        c.put("unknown", {}, 3)
        c.flush()
        self.assertEqual(c.stats()["entries"], 2)
        self.assertEqual(c.get("fast"), ({}, 1))

    def test_a_dragged_slider_writes_the_last_value_only(self):
        c = self.open()
        for i in range(50):
            c.put(f"k{i}", {}, i, seconds=0.1, group="slider")
        c.put("other", {}, 0, seconds=0.1, group="another")
        self.assertEqual(c.stats()["pending"], 2)
        end = time.monotonic() + 10
        while c.stats()["pending"] and time.monotonic() < end:
            time.sleep(0.05)                            # written without a flush
        self.assertEqual(c.stats()["written"], 2)
        self.assertEqual(c.get("k3"), ({}, 3))          # still in memory
        c.close()
        c = self.open()
        self.assertIsNone(c.get("k3"))
        self.assertEqual(c.get("k49"), ({}, 49))

    def test_threads_asking_for_the_same_compute_once(self):
        c, runs = self.open(slow=0), []

        def compute():
            runs.append(1)
            time.sleep(0.1)
            return {"a": np.arange(5)}, None
        out = run_threads(16, lambda i: c.call("t", 1, compute)[0]["a"].tolist())
        self.assertEqual(out, [[0, 1, 2, 3, 4]] * 16)
        self.assertEqual(len(runs), 1)

    def test_an_exception_releases_the_waiting_threads(self):
        c, runs = self.open(), []

        def compute():
            runs.append(1)
            time.sleep(0.02)
            if len(runs) < 4:
                raise ZeroDivisionError("no")
            return {}, 7

        def ask(i):
            try:
                return c.call("t", 1, compute)[1]
            except ZeroDivisionError:
                return "error"
        out = run_threads(8, ask)
        self.assertEqual(sorted(map(str, out)), ["7"] * 5 + ["error"] * 3)
        self.assertEqual(c._flights, {})

    def test_nested_and_crossed_calls_do_not_deadlock(self):
        c, gate = self.open(), threading.Barrier(2, timeout=10)

        def inner(i):
            return {}, c.call("t", 1 - i, lambda: ({}, "leaf"))[1]

        def outer(i):
            def compute():
                gate.wait()
                return inner(i)
            return c.call("t", i, compute)[1]
        self.assertEqual(run_threads(2, outer), ["leaf", "leaf"])
        self.assertEqual(c.call("u", 1, lambda: c.call("u", 1, lambda: ({}, 1))), ({}, 1))

    def test_turned_off(self):
        os.environ["SPECNU_CACHE"] = "0"
        with K.Cache(self.folder / "new") as c:
            self.assertEqual([c.call("t", 1, lambda: n) for n in (1, 2)], [1, 2])
            self.assertFalse(c.put(c.key("t", 1), {}, 1))
            self.assertIsNone(c.get("k"))
            self.assertEqual((c.clear(), c.prune(), c.flush()), (0, 0, True))
            self.assertFalse(c.stats()["enabled"])
        self.assertFalse((self.folder / "new").exists())

    def test_closed_cache_still_computes(self):
        c = self.open(slow=0)
        c.call("t", 1, lambda: ({}, 1))
        c.close()
        c.close()
        self.assertEqual(c.call("t", 1, lambda: 2), 2)
        self.assertEqual((c.get("k"), c.put("k", {}), c.clear()), (None, False, 0))
        self.assertEqual(c.stats()["entries"], 0)

    def test_default_follows_the_environment(self):
        with mock.patch.object(K, "_default", None):
            c = K.default()
            self.addCleanup(c.close)
            self.assertIs(c, K.default())
            self.assertEqual(c.path, self.file)
            c.close()
            self.assertIsNot(c, K.default())
            K.default().close()
        with mock.patch.dict(os.environ, {"SPECNU_CACHE_DIR": "", "LOCALAPPDATA": "C:\\x",
                                          "XDG_CACHE_HOME": "relative"}):
            folder = K.default_folder()
            self.assertEqual(folder.name.lower(), "specnu")
            self.assertTrue(folder.is_absolute() or sys.platform != "win32")


def run_threads(n, work):
    out = [None] * n

    def run(i):
        out[i] = work(i)
    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
        if t.is_alive():
            raise AssertionError("deadlock")
    return out


class LimitTests(Case):
    def test_memory_is_bounded(self):
        c = self.open(memory=20_000)
        for i in range(10):
            c.put(f"k{i}", {"a": np.zeros(1000)}, seconds=0)
            c.get("k0")
        s = c.stats()
        self.assertLessEqual(s["memory_bytes"], 20_000)
        self.assertEqual(s["memory_entries"], 2)
        self.assertIsNotNone(c.get("k0"))               # used most recently
        self.assertIsNone(c.get("k1"))
        self.assertTrue(c.put("big", {"a": np.zeros(10_000)}, seconds=0))
        self.assertIsNone(c.get("big"))
        self.assertIsNotNone(c.get("k0"))

    def test_the_least_recently_used_are_evicted(self):
        limit = 4_000_000
        with self.open(limit=limit, memory=0) as c:
            for i in range(60):
                c.put(f"k{i}", {"a": np.random.default_rng(i).random(25_000)})
                c.flush()
                self.assertIsNotNone(c.get("k0"), i)
                time.sleep(0.001)
            s = c.stats()
            self.assertIsNone(s["problem"])
            self.assertTrue(10 <= s["entries"] <= 20, s["entries"])
            self.assertIsNotNone(c.get("k59"))
            self.assertIsNone(c.get("k1"))
        self.assertLessEqual(self.file.stat().st_size, limit)
        # a lower limit is applied to an existing file, and the disk space given back
        with self.open(limit=limit // 2) as c:
            c.put("new", {}, 1)
            c.flush()
            self.assertIsNotNone(c.get("k0"))
            self.assertIsNotNone(c.get("new"))
        self.assertLessEqual(self.file.stat().st_size, limit // 2)

    def test_an_entry_too_large_for_the_limit(self):
        c = self.open(limit=1_000_000)
        self.assertTrue(c.put("k", {"a": np.zeros(100_000)}, kind="t"))
        c.flush()
        self.assertIsNotNone(c.get("k"))                # from memory
        self.assertEqual((c.stats()["entries"], c.stats()["dropped"]), (0, 1))
        self.assertIn("too large", c.stats()["uncached"]["t"])

    def test_the_queue_is_bounded(self):
        c = self.open()
        with c._store.write_lock:                       # a disk that does not answer
            start = time.perf_counter()
            for i in range(200):
                c.put(f"k{i}", {"a": np.zeros(10)})
            self.assertLess(time.perf_counter() - start, 1)
            self.assertLessEqual(c.stats()["pending"], K.QUEUE_MAX)
            self.assertFalse(c.flush(0.05))
        self.assertTrue(c.flush())
        s = c.stats()
        self.assertEqual(s["written"] + s["dropped"], 200)
        self.assertGreaterEqual(s["written"], K.QUEUE_MAX)

    def test_prune_and_clear_give_space_back(self):
        self.fill(20, 20_000)
        before = self.file.stat().st_size
        c = self.open()
        c.get("k0")
        self.assertGreater(c.prune(before // 2), 5)
        self.assertLess(self.file.stat().st_size, before // 2)
        self.assertIsNotNone(c.get("k0"))
        self.assertEqual(c.prune(older_than=3600), 0)
        left = c.stats()["entries"]
        self.assertEqual(c.clear(), left)
        s = c.stats()
        self.assertEqual((s["entries"], s["bytes"], s["memory_entries"]), (0, 0, 0))
        self.assertLess(s["file_bytes"], 200_000)
        self.assertIsNone(c.get("k0"))
        c.put("k0", {}, 1)
        c.flush()
        self.assertEqual(c.prune(older_than=-10), 1)


class TroubleTests(Case):
    """None of this may raise, give a wrong result or take long."""

    def works(self, c, again=True):
        """The cache computes and, if `again`, stores new results in the file."""
        self.assertEqual(c.call("w", 1, lambda: ({"a": np.arange(3)}, 5))[1], 5)
        c.put("w2", {}, 6)
        c.flush()
        if again:
            self.assertGreaterEqual(c.stats()["entries"] or 0, 1, c.stats())
            c.close()
            with self.open() as c:
                self.assertEqual(c.get("w2"), ({}, 6))

    def test_a_damaged_entry_is_removed_and_computed_again(self):
        def compute():
            return {"a": np.arange(9.0)}, None
        for column, table in ("data", "data"), ("header", "entry"):
            with self.subTest(column=column):
                with self.open(slow=0) as c:
                    c.clear()
                    good = c.call("t", 1, compute)
                    c.flush()
                db = sqlite3.connect(self.file)
                blob = bytearray(db.execute(f"SELECT {column} FROM {table}").fetchone()[0])
                blob[len(blob) // 2] ^= 1
                db.execute(f"UPDATE {table} SET {column}=?", (bytes(blob),))
                db.commit()
                db.close()
                with self.open(slow=0) as c:
                    again = c.call("t", 1, compute)
                    self.same(again[0]["a"], good[0]["a"])
                    c.flush()
                    self.assertEqual(c.stats()["entries"], 1)

    def test_a_wrong_checksum_is_a_miss(self):
        self.fill(2)
        db = sqlite3.connect(self.file)
        db.execute("UPDATE entry SET crc=crc+1 WHERE key='k0'")
        db.execute("UPDATE entry SET crc='x' WHERE key='k1'")
        db.commit()
        db.close()
        c = self.open()
        self.assertIsNone(c.get("k0"))
        self.assertIsNone(c.get("k1"))
        self.assertIn("checksum", c.stats()["problem"])
        c.flush()
        self.assertEqual(c.stats()["entries"], 0)
        c.put("k0", {}, 4)
        self.assertEqual(c.get("k0"), ({}, 4))

    def test_entries_swapped_between_keys_are_noticed(self):
        self.fill(2)
        db = sqlite3.connect(self.file)
        db.execute("UPDATE data SET id=3-id+10")
        db.execute("UPDATE data SET id=id-10")
        db.commit()
        db.close()
        c = self.open()
        self.assertEqual((c.get("k0"), c.get("k1")), (None, None))

    def test_a_file_that_is_no_database_is_replaced(self):
        for content in b"garbage" * 5000, b"SQLite format 3\0" + bytes(5000):
            with self.subTest(content=content[:20]):
                self.file.write_bytes(content)
                c = self.open()
                start = time.perf_counter()
                self.assertIsNone(c.get("k"))
                self.assertLess(time.perf_counter() - start, 0.5)
                self.assertIn("damaged", c.stats()["problem"])
                self.works(c)

    def test_a_truncated_file_is_replaced(self):
        data = self.fill(5, 20_000)
        raw = self.file.read_bytes()
        for part in 0.9, 0.5, 0.02, 0.001, 0:
            with self.subTest(part=part):
                self.file.write_bytes(raw[:int(len(raw) * part)])
                c = self.open()
                for i, a in enumerate(data):
                    got = c.get(f"k{i}")
                    if got:
                        self.same(got[0]["a"], a)
                self.works(c)

    def test_random_damage_never_gives_a_wrong_result(self):
        data = self.fill(5, 3000)
        raw, rng = self.file.read_bytes(), random.Random(3)
        for trial in range(40):
            bad = bytearray(raw)
            for _ in range(rng.choice([1, 20])):
                at = rng.randrange(rng.choice([200, 40_000, len(raw)]))
                n = rng.choice([1, 64, 4096])
                bad[at:at + n] = rng.randbytes(len(bad[at:at + n]))
            self.file.write_bytes(bad)
            with self.subTest(trial=trial), K.Cache(self.folder) as c:
                for i, a in enumerate(data):
                    got = c.get(f"k{i}")
                    if got:
                        self.same(got[0]["a"], a)
                        self.assertEqual(got[1], {"i": i})
                c.put("new", {}, 1)
                self.assertEqual(c.call("t", trial, lambda: ({}, 2)), ({}, 2))
                c.stats()
                c.prune()
            for p in self.folder.iterdir():
                p.unlink()

    def test_damaged_and_held_open_by_another(self):
        """Windows cannot delete the file then. The other one lets go when it notices."""
        self.fill(1)
        other = self.open(memory=0)
        self.assertIsNotNone(other.get("k0"))
        self.file.write_bytes(self.file.read_bytes()[:933])
        c = self.open()
        start = time.perf_counter()
        self.works(c, again=False)
        cpu = time.process_time()
        time.sleep(0.5)
        self.assertLess(time.process_time() - cpu, 0.3)     # the writer thread does not spin
        c.close()
        self.assertLess(time.perf_counter() - start, 8)
        other.get("k0")
        other.close()
        self.works(self.open())

    def test_a_missing_table_is_repaired(self):
        self.fill(1)
        db = sqlite3.connect(self.file)
        db.execute("DROP TABLE data")
        db.close()
        c = self.open()
        self.assertIsNone(c.get("k0"))
        self.works(c)

    def test_older_and_newer_files(self):
        for version in K.SCHEMA - 1, K.SCHEMA + 1:
            with self.subTest(version=version):
                self.file.unlink(missing_ok=True)
                self.fill(1)
                db = sqlite3.connect(self.file)
                db.execute(f"PRAGMA user_version={version}")
                db.close()
                c = self.open()
                self.assertIsNone(c.get("k0"))
                self.works(c, again=version < K.SCHEMA)
                c.close()
                db = sqlite3.connect(self.file)
                found = (db.execute("PRAGMA user_version").fetchone()[0],
                         db.execute("SELECT count(*) FROM entry").fetchone()[0])
                db.close()
                if version > K.SCHEMA:                  # not touched
                    self.assertIn("newer", c.stats()["problem"])
                    self.assertEqual(found, (version, 1))
                else:
                    self.assertEqual(found[0], K.SCHEMA)

    def test_a_foreign_database_is_left_alone(self):
        db = sqlite3.connect(self.file)
        db.execute("CREATE TABLE precious (x)")
        db.commit()
        db.close()
        before = self.file.read_bytes()
        c = self.open()
        self.works(c, again=False)
        c.clear()
        c.close()
        self.assertIn("not a specnu cache", c.stats()["problem"])
        self.assertEqual(self.file.read_bytes(), before)

    def test_damaged_while_open(self):
        data = self.fill(3, 20_000)
        c = self.open(memory=0)
        self.same(c.get("k0")[0]["a"], data[0])
        with open(self.file, "r+b") as f:
            f.seek(16384)
            f.write(os.urandom(self.file.stat().st_size - 16384))
        for i in range(3):
            got = c.get(f"k{i}")
            self.assertTrue(got is None or got[0]["a"].tobytes() == data[i].tobytes())
        c.put("x", {}, 1)
        c.flush()
        c.put("y", {}, 1)
        c.flush()
        self.assertEqual(c.get("y"), ({}, 1))

    def test_no_usable_folder(self):
        (self.folder / "file").write_text("x")
        c = self.open(self.folder / "file" / "below")
        start = time.perf_counter()
        self.works(c, again=False)
        self.assertLess(time.perf_counter() - start, 1)
        self.assertIn("cannot be used", c.stats()["problem"])
        self.assertEqual(c.get("w2"), ({}, 6))          # memory goes on
        self.assertTrue(self.open(self.folder / "a" / "b").put("k", {}))

    def test_read_only_folder_and_file(self):
        folder = self.folder / "locked"
        folder.mkdir()
        if sys.platform == "win32":
            def rights(*a):
                subprocess.run(["icacls", str(folder), *a], check=True, capture_output=True)
            rights("/deny", "*S-1-1-0:(WD,AD)")         # everyone: no new files or folders
            self.addCleanup(rights, "/remove:d", "*S-1-1-0")
        else:
            if os.geteuid() == 0:
                self.skipTest("root may write everywhere")
            folder.chmod(0o500)
            self.addCleanup(folder.chmod, 0o700)
        c = self.open(folder)
        self.works(c, again=False)
        self.assertIn("cannot be used", c.stats()["problem"])
        self.assertEqual(list(folder.iterdir()), [])

        self.fill(1)
        self.file.chmod(0o400)
        self.addCleanup(lambda: self.file.exists() and self.file.chmod(0o600))
        c = self.open()
        c.get("k0")
        c.put("w", {}, 1)
        c.flush()
        self.assertIsNotNone(c.stats()["problem"])
        c.close()

    def test_a_locked_file_does_not_delay(self):
        self.fill(1)
        db = sqlite3.connect(self.file, isolation_level=None)
        self.addCleanup(db.close)
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("BEGIN EXCLUSIVE")
        db.execute("UPDATE entry SET used=1")
        c = self.open()
        start = time.perf_counter()
        for _ in range(20):
            self.assertIsNone(c.get("k0"))
            c.put("x", {}, 1)
        self.assertLess(time.perf_counter() - start, 0.6)
        self.assertIn("locked", c.stats()["problem"])
        with mock.patch.object(K, "WRITE_WAIT", 0.2):
            c.flush()
        db.execute("COMMIT")
        db.close()
        c._store.retry_now()
        self.assertEqual(c.get("k0")[1], {"i": 0})
        c.put("y", {}, 1)
        c.flush()
        self.assertEqual(c.stats()["entries"], 2)

    def test_a_full_disk(self):
        self.fill(1)
        c = self.open()
        c.put("a", {}, 1)
        c.flush()
        size = c._store._writer.execute("PRAGMA page_count").fetchone()[0]
        c._store._writer.execute(f"PRAGMA max_page_count={size + 2}")
        c.put("b", {"a": np.zeros(100_000)})
        c.flush()
        self.assertIn("full", c.stats()["problem"])
        self.assertIsNotNone(c.get("b"))                # in memory
        self.assertIsNotNone(c.get("k0"))               # reading goes on
        self.assertEqual(c.stats()["entries"], 2)
        usage = namedtuple("usage", "total used free")(10, 10, 1000)
        with mock.patch.object(K.shutil, "disk_usage", return_value=usage):
            c = self.open()
            c.put("c", {}, 1)
            c.flush()
            self.assertIn("full", c.stats()["problem"])

    def test_decode_errors_lead_to_a_new_calculation(self):
        c, calls = self.open(slow=0), []

        def decode(arrays, meta):
            calls.append(1)
            if len(calls) == 2:
                raise KeyError("x")
            return meta
        out = [c.call("t", 1, lambda: 5, lambda r: ({}, r), decode) for _ in range(3)]
        self.assertEqual(out, [5, 5, 5])


class ProcessTests(Case):
    WRITER = """
        import sys, numpy as np
        from specnu.cache import Cache
        me, folder = int(sys.argv[1]), sys.argv[2]
        with Cache(folder, memory=0) as c:
            for i in range(60):
                c.put(f"{me}-{i}", {"a": np.full(5000, me * 1000.0 + i)}, i)
                c.put(f"both-{i}", {"a": np.full(5000, float(i))}, i)
                c.flush()
                other = c.get(f"{1 - me}-{i}")
                assert other is None or (other[0]["a"] == (1 - me) * 1000.0 + i).all()
            s = c.stats()
            print(s["written"], s["dropped"], s["problem"])
        """

    def test_two_processes_write_at_the_same_time(self):
        both = [self.script(self.WRITER, i, self.folder / "c", name=f"w{i}.py") for i in (0, 1)]
        for p in both:
            self.assertEqual(self.finish(p), "120 0 None")
        c = self.open(self.folder / "c", memory=0)
        self.assertEqual(c.stats()["entries"], 180)
        for i in range(60):
            for key, value in (f"0-{i}", i), (f"1-{i}", 1000 + i), (f"both-{i}", i):
                got = c.get(key)
                self.assertTrue((got[0]["a"] == value).all())
        self.assertIsNone(c.stats()["problem"])

    SHARED = """
        import sys, time, numpy as np
        from specnu.cache import default
        def compute():
            time.sleep(0.05)
            return {"a": np.arange(1000.0)}, "done"
        out = default().call("t", [1, 2.5], compute)
        assert out[1] == "done" and out[0]["a"][999] == 999
        s = default().stats()
        print(s["misses"], s["disk_hits"], s["uncached"])
        """

    def test_a_result_survives_the_process_without_close(self):
        """The pending write is finished at exit, and a script is code with a source."""
        env = {"SPECNU_CACHE_DIR": str(self.folder / "x" / "y")}
        self.assertEqual(self.finish(self.script(self.SHARED, **env)), "1 0 {}")
        self.assertEqual(self.finish(self.script(self.SHARED, **env)), "0 1 {}")
        changed = self.SHARED.replace("arange(1000.0)", "arange(1000.0) * 1")
        self.assertEqual(self.finish(self.script(changed, **env)), "1 0 {}")
        self.assertEqual(self.finish(self.script(self.SHARED, SPECNU_CACHE="0", **env)), "0 0 {}")

    def test_exit_by_an_exception_with_a_large_pending_write(self):
        p = self.script("""
            import sys, numpy as np
            from specnu.cache import Cache
            Cache(sys.argv[1]).put("k", {"a": np.zeros(4_000_000)}, 1, group="g")
            raise SystemExit(0)
            """, self.folder / "c")
        self.finish(p)
        self.assertEqual(self.open(self.folder / "c").get("k")[0]["a"].shape, (4_000_000,))

    def test_a_killed_writer_leaves_a_usable_file(self):
        p = self.script("""
            import sys, numpy as np
            from specnu.cache import Cache
            c = Cache(sys.argv[1], limit=50_000_000)
            i = 0
            while True:
                c.put(f"k{i % 40}", {"a": np.full(100_000, float(i % 40))}, i % 40)
                c.flush()
                i += 1
                if i == 3:
                    print("go", flush=True)
            """, self.folder / "c")
        self.assertEqual(p.stdout.readline().strip(), "go")
        time.sleep(0.3)
        p.kill()
        p.communicate()
        c = self.open(self.folder / "c")
        n = 0
        for i in range(40):
            got = c.get(f"k{i}")
            if got:
                n += 1
                self.assertTrue((got[0]["a"] == i).all())
        self.assertGreater(n, 1)
        c.put("new", {}, 1)
        c.flush()
        self.assertIsNone(c.stats()["problem"])

    @unittest.skipUnless(hasattr(os, "fork"), "needs fork")
    def test_fork(self):
        c = self.open(memory=0)
        c.put("k", {}, 1)
        c.flush()
        c.get("k")
        pid = os.fork()
        if pid == 0:
            ok = c.get("k") == ({}, 1)
            c.put("child", {}, 2)
            ok = ok and c.flush()
            os._exit(0 if ok else 1)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), 0)
        self.assertEqual(c.get("child"), ({}, 2))


if __name__ == "__main__":
    unittest.main()
