"""Sparse Hermitian eigensolvers and disk-backed matrices, against dense references."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, aslinearoperator

from specnu.sparse import (CSRBuilder, DiskCSR, FormatError, PackedCSR, choose, eigh_auto,
                           eigsh_jd, free_ram, save_csr, solve)
from specnu.sparse import packed, policy
from specnu.sparse.storage import MemCSR

SRC = str(Path(__file__).parents[1] / "src")


def random_matrix(n, seed=0, cplx=False):
    r = np.random.default_rng(seed)
    m = 4 * n
    v = r.standard_normal(m) + (1j * r.standard_normal(m) if cplx else 0)
    A = sp.coo_array((v, (r.integers(0, n, m), r.integers(0, n, m))), shape=(n, n)).tocsr()
    return (A + A.conj().T + sp.diags_array(5 * r.standard_normal(n))).tocsr()


def rotor(jmax, A=5.66, B=1.45, C=1.16):
    """Asymmetric rotor, all J: uncoupled banded blocks, lowest level exactly 0."""
    blocks = []
    for J in range(jmax + 1):
        K, x = np.arange(-J, J + 1.0), J * (J + 1)
        H = np.diag((B + C) / 2 * x + (A - (B + C) / 2) * K * K)
        if J:
            k = K[:-2]
            e = (B - C) / 4 * np.sqrt((J - k) * (J + k + 1) * (J - k - 1) * (J + k + 2))
            H += np.diag(e, 2) + np.diag(e, -2)
        blocks.append(sp.csr_array(H))
    return sp.block_diag(blocks, format="csr")


def hyperfine(nrot, nspin=8, seed=0):
    """Tight clusters: levels spread over 1000, split by complex couplings of 1e-3."""
    r = np.random.default_rng(seed)
    n = nrot * nspin
    A = sp.kron(sp.diags_array(np.sort(r.uniform(0, 1000, nrot))), sp.eye_array(nspin))
    i = r.integers(0, n, 4 * n)
    j = np.clip(i + r.integers(-20, 21, 4 * n), 0, n - 1)
    v = 1e-3 * (r.standard_normal(4 * n) + 1j * r.standard_normal(4 * n))
    C = sp.coo_array((v, (i, j)), shape=(n, n)).tocsr()
    return (A + C + C.conj().T).tocsr()


def degenerate(n, copies, seed=0):
    return sp.kron(random_matrix(n, seed), sp.eye_array(copies)).tocsr()


def wanted(w, k, which):
    key = {"SA": w, "LA": -w}[which] if isinstance(which, str) else np.abs(w - which)
    return np.sort(w[np.argsort(key, kind="stable")[:k]])


class SolverCase(unittest.TestCase):
    def check(self, A, r, k, which, w=None):
        """Everything the result claims is checked against a dense solve."""
        D = A.toarray()
        w = np.linalg.eigvalsh(D) if w is None else w
        norm = np.abs(w).max()
        self.assertTrue(r.all_converged, r.message)
        self.assertEqual(r.vectors.shape, (len(w), k))
        np.testing.assert_allclose(r.values, wanted(w, k, which), rtol=0, atol=1e-9 * norm)
        true = np.linalg.norm(D @ r.vectors - r.vectors * r.values, axis=0)
        self.assertLessEqual(true.max(), 1.01e-10 * norm)
        np.testing.assert_allclose(r.residuals, true, rtol=0, atol=1e-12 * norm)
        np.testing.assert_allclose(r.vectors.conj().T @ r.vectors, np.eye(k), atol=1e-10)


class TestJacobiDavidson(SolverCase):
    def test_ends_of_spectrum(self):
        for name, A in (("random", random_matrix(800)), ("complex", random_matrix(700, 1, True)),
                        ("rotor", rotor(25)), ("clusters", hyperfine(100)),
                        ("fivefold", degenerate(150, 5))):
            w = np.linalg.eigvalsh(A.toarray())
            for which in ("SA", "LA"):
                for k in (1, 7):
                    with self.subTest(name, which=which, k=k):
                        r = eigsh_jd(A, k, which=which)
                        self.assertEqual(r.method, "jd")
                        self.assertTrue(r.verified)
                        self.check(A, r, k, which, w)

    def test_interior(self):
        for name, A, target in (("rotor", rotor(22), 300.0), ("clusters", hyperfine(80), 500.0),
                                ("random", random_matrix(500), 6.0)):
            with self.subTest(name):
                self.check(A, eigsh_jd(A, 5, which=target), 5, target)

    def test_block_one_finds_every_copy(self):
        A = degenerate(130, 6, 3)
        self.check(A, eigsh_jd(A, 8, block=1), 8, "SA")

    def test_start_vector_in_one_symmetry_block_does_not_trap(self):
        A = sp.block_diag([random_matrix(400, 1) + 3 * sp.eye_array(400), random_matrix(400, 2)],
                          format="csr")
        v0 = np.zeros((800, 2))
        v0[:400] = np.random.default_rng(0).standard_normal((400, 2))
        self.check(A, eigsh_jd(A, 4, v0=v0, block=2), 4, "SA")

    def test_exact_start_is_cheap(self):
        A = rotor(25)
        r = eigsh_jd(A, 4, which="LA")
        again = eigsh_jd(A, 4, which="LA", v0=r.vectors)
        self.check(A, again, 4, "LA")
        self.assertLess(again.matvecs, r.matvecs)

    def test_old_bug_random_vector_is_not_an_eigenvector(self):
        # the replaced code "converged" at iteration 0 with a residual of order ||A||
        A = random_matrix(600)
        r = eigsh_jd(A, 1, max_iter=0)
        self.assertFalse(r.converged.any())
        x = r.vectors[:, 0]
        self.assertAlmostEqual(np.linalg.norm(A @ x - r.values[0] * x), r.residuals[0], 10)
        self.assertGreater(r.residuals[0], 1e-6 * r.norm)

    def test_preconditioners(self):
        A = random_matrix(600)
        w = np.linalg.eigvalsh(A.toarray())
        rng = np.random.default_rng(0)
        junk = rng.standard_normal((600, 600))
        for name, M in (("exact", np.linalg.inv(A.toarray() - (w[0] - 0.1) * np.eye(600))),
                        ("not symmetric", junk), ("zero", lambda R: 0 * R),
                        ("nan", lambda R: np.full_like(R, np.nan)),
                        ("wrong sign", LinearOperator((600, 600), matvec=lambda x: -x,
                                                      matmat=lambda x: -x, dtype=float))):
            with self.subTest(name):
                r = eigsh_jd(A, 3, M=M)
                self.check(A, r, 3, "SA", w)
                if name == "nan":
                    self.assertIn("preconditioner", r.message)
        with self.assertRaises(ValueError):
            eigsh_jd(A, 1, M=lambda R: R[:5])

    def test_non_convergence_is_reported(self):
        A = random_matrix(900)
        w = np.linalg.eigvalsh(A.toarray())
        r = eigsh_jd(A, 6, which=float(w[450]) + 1e-3, max_iter=3)
        self.assertFalse(r.all_converged)
        self.assertFalse(r.verified)
        self.assertIn("limit", r.message)
        true = np.linalg.norm(A @ r.vectors - r.vectors * r.values, axis=0)
        np.testing.assert_allclose(true, r.residuals, atol=1e-12 * r.norm)
        np.testing.assert_array_equal(r.converged, true <= r.tol * r.norm)

    def test_cancel_and_progress(self):
        A, seen, stop = random_matrix(900), [], threading.Event()

        def progress(p):
            seen.append(p)
            if len(seen) == 3:
                stop.set()
        r = eigsh_jd(A, 4, which=0.1, progress=progress, cancel=stop)
        self.assertTrue(r.cancelled)
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0]["wanted"], 4)
        r = eigsh_jd(A, 4, cancel=lambda: True)
        self.assertTrue(r.cancelled)
        self.assertFalse(r.all_converged and len(r.values))

    def test_special_matrices(self):
        for name, A, value in (("identity", sp.eye_array(700, format="csr"), 1.0),
                               ("zero", sp.csr_array((700, 700)), 0.0)):
            with self.subTest(name):
                r = eigsh_jd(A, 3)
                self.assertTrue(r.all_converged)
                np.testing.assert_allclose(r.values, value, atol=1e-12)

    def test_small_matrices_are_dense(self):
        for n in (1, 2, 5, 60):
            A = random_matrix(n, cplx=True)
            for which in ("SA", "LA", 0.0):
                for k in {1, n}:
                    r = eigsh_jd(A, k, which=which)
                    self.assertEqual(r.method, "dense")
                    self.check(A, r, k, which)

    def test_bad_input(self):
        A = random_matrix(600)
        bad = A.copy()
        bad.data[0] = np.nan
        skew = (A + sp.csr_array(([1.0], ([3], [500])), shape=(600, 600))).tocsr()
        for args, kw in (((A, 0), {}), ((A, 601), {}), ((A, 1), {"which": "XX"}),
                         ((A, 1), {"which": np.nan}), ((bad, 1), {}), ((skew, 1), {}),
                         ((skew[:100, :100] + sp.csr_array(np.triu(np.ones((100, 100)))), 1), {}),
                         ((A[:5], 1), {}), ((A, 1), {"v0": np.ones(3)}), ((A, 1), {"tol": -1})):
            for solve in (eigsh_jd, eigh_auto):
                with self.assertRaises(ValueError):
                    solve(*args, **kw)
        with self.assertRaises(TypeError):
            eigsh_jd("nonsense", 1)

    def test_operators(self):
        A = hyperfine(80)
        w = np.linalg.eigvalsh(A.toarray())

        class Plain:                            # no dtype, no matmat
            shape = A.shape

            def matvec(self, x):
                return A @ x
        for op in (aslinearoperator(A), Plain()):
            r = eigsh_jd(op, 2, which="LA")
            self.check(A, r, 2, "LA", w)


class TestAuto(SolverCase):
    def test_every_method(self):
        A = degenerate(150, 5)
        w = np.linalg.eigvalsh(A.toarray())
        on_level = float(w[250])
        for method, which in (("dense", "SA"), ("dense", on_level), ("arpack", "SA"),
                              ("arpack", "LA"), ("shift-invert", 1.0),
                              ("shift-invert", on_level), ("shift-invert", "SA"),
                              ("shift-invert", "LA"), ("jd", "LA")):
            with self.subTest(method, which=which):
                r = eigh_auto(A, 7, which=which, method=method)
                self.assertEqual(r.method, method)
                self.assertTrue(r.verified)
                self.check(A, r, 7, which, w)

    def test_arpack_finds_the_zero_level(self):
        # plain scipy eigsh returns 2.6 here: it never finds the uncoupled J = 0 level at 0
        A = rotor(25)
        self.check(A, eigh_auto(A, 3, method="arpack"), 3, "SA")

    def test_choice(self):
        self.assertEqual(choose(random_matrix(100), 3), "dense")
        self.assertEqual(choose(hyperfine(300), 3), "shift-invert")
        self.assertEqual(choose(hyperfine(300), 3, 500.0), "shift-invert")
        A = random_matrix(6000)                 # no cheap factorisation
        self.assertEqual(choose(A, 3), "arpack")
        wide = sp.diags_array(np.linspace(0, 1e4, 6000))
        self.assertEqual(choose(A + wide, 3), "jd")
        self.assertEqual(choose(aslinearoperator(A), 3), "arpack")
        self.assertEqual(choose(np.eye(900), 3), "dense")

    def test_cancel(self):
        for method, which in (("arpack", "SA"), ("shift-invert", 1.0), ("jd", "SA")):
            r = eigh_auto(random_matrix(900), 3, which=which, method=method, cancel=lambda: True)
            self.assertTrue(r.cancelled)
            self.assertFalse(r.converged.any())


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="specnu-"))
        self.path = self.dir / "m.csr"
        self.addCleanup(shutil.rmtree, self.dir)    # fails on Windows if a map is left open

    def test_round_trip_and_products(self):
        rng = np.random.default_rng(0)
        empty_rows = sp.csr_array(([1.0, 2.0], ([3, 3], [0, 499])), shape=(500, 500))
        for name, A in (("real", random_matrix(3000)), ("complex", random_matrix(2000, 1, True)),
                        ("empty rows", empty_rows), ("all zero", sp.csr_array((40, 40)))):
            with self.subTest(name):
                save_csr(self.path, A, chunk_rows=700, overwrite=True)
                with DiskCSR(self.path) as D:
                    self.assertEqual((D.shape, D.nnz, D.dtype), (A.shape, A.nnz, A.dtype))
                    self.assertEqual(abs(D.tocsr() - A).sum(), 0)
                    self.assertEqual(abs(D.rows(7, 31) - A[7:31]).sum(), 0)
                    np.testing.assert_array_equal(D.diagonal(), A.diagonal())
                    n = A.shape[0]
                    x = rng.standard_normal(n)
                    X = rng.standard_normal((n, 5), )
                    np.testing.assert_array_equal(D @ x, A @ x)
                    np.testing.assert_array_equal(D @ X, A @ X)
                    np.testing.assert_array_equal(MemCSR(A) @ np.asfortranarray(X), A @ X)
                    Z = X + 1j * X[::-1]
                    np.testing.assert_allclose(D @ Z, A @ Z, rtol=1e-13, atol=1e-13)

    def test_unmapped_blocks_and_huge_row(self):
        """A matrix over the budget: blocks are mapped one by one, a long row in pieces."""
        n = 400_000
        r = np.random.default_rng(1)
        with CSRBuilder(self.path, (n, n)) as b:
            rows = sp.csr_array((r.standard_normal(3 * n // 2),
                                 (np.repeat(np.arange(n // 2), 3), r.integers(0, n, 3 * n // 2))),
                                shape=(n // 2, n))
            first = np.ones((1, n))
            b.append(first)
            b.append(rows[1:])
            b.append(rows)
        with DiskCSR(self.path, memory_budget=8 << 20) as D:
            self.assertIsNone(D._whole)
            self.assertGreater(len(D._blocks), 3)
            A, x = D.tocsr(), r.standard_normal(n)
            np.testing.assert_array_equal(D @ x, A @ x)
            np.testing.assert_array_equal(D.diagonal(), A.diagonal())

    def test_solver_on_disk(self):
        A = hyperfine(150)
        save_csr(self.path, A)
        w = np.linalg.eigvalsh(A.toarray())
        with DiskCSR(self.path) as D:
            for which in ("SA", 500.0):
                r = eigsh_jd(D, 5, which=which)
                self.assertTrue(r.all_converged)
                np.testing.assert_allclose(r.values, wanted(w, 5, which), atol=1e-7)
            self.assertEqual(choose(D, 5), "jd")

    def test_builder_is_atomic(self):
        A = random_matrix(300)
        b = CSRBuilder(self.path, A.shape)
        b.append(A[:100])
        self.assertFalse(self.path.exists())        # as a crash would leave it
        partial = [p for p in self.dir.iterdir()]
        self.assertEqual(len(partial), 1)
        with self.assertRaises(FormatError):
            DiskCSR(partial[0])
        with self.assertRaises(ValueError):
            b.finish()                              # rows are missing
        b.abort()
        self.assertEqual(list(self.dir.iterdir()), [])
        with self.assertRaises(RuntimeError), CSRBuilder(self.path, A.shape) as b:
            b.append(A[:10])
            raise RuntimeError
        self.assertEqual(list(self.dir.iterdir()), [])
        with CSRBuilder(self.path, A.shape) as b:
            for bad in (A[:, :5], sp.vstack([A, A]), A[:3] * 1j, A[:3] * np.nan):
                with self.assertRaises(ValueError):
                    b.append(bad)
            b.append(A)
        with self.assertRaises(FileExistsError):
            save_csr(self.path, A)
        save_csr(self.path, 2 * A, overwrite=True)
        with DiskCSR(self.path) as D:
            self.assertEqual(abs(D.tocsr() - 2 * A).sum(), 0)
        (self.path / "keep.txt").write_text("not ours")
        with self.assertRaises(FileExistsError):
            save_csr(self.path, A, overwrite=True)

    def test_corrupt_files(self):
        A = random_matrix(300)

        def patch(name, offset, value):
            def apply(p):
                with open(p / name, "r+b") as f:
                    f.seek(offset)
                    f.write(value)
            return apply

        def truncate(name, n):
            return lambda p: os.truncate(p / name, (p / name).stat().st_size - n)

        def header(**change):
            def apply(p):
                h = json.loads((p / "header.json").read_text())
                h.update(change)
                (p / "header.json").write_text(json.dumps(h))
            return apply
        i8, i4 = (lambda v: np.array(v, "<i8").tobytes()), (lambda v: np.array(v, "<i4").tobytes())
        cases = {
            "column too large": patch("indices.bin", 40, i4(300)),
            "column negative": patch("indices.bin", 40, i4(-1)),
            "indptr not monotonic": patch("indptr.bin", 80, i8(10 ** 6)),
            "indptr negative": patch("indptr.bin", 80, i8(-5)),
            "indptr overflow": patch("indptr.bin", 80, i8([2 ** 62, -2 ** 63])),
            "indptr start": patch("indptr.bin", 0, i8(1)),
            "indptr end": patch("indptr.bin", 8 * 300, i8(A.nnz - 1)),
            "data truncated": truncate("data.bin", 8),
            "indices truncated": truncate("indices.bin", 1),
            "indptr truncated": truncate("indptr.bin", 8),
            "data missing": lambda p: (p / "data.bin").unlink(),
            "header missing": lambda p: (p / "header.json").unlink(),
            "header garbage": patch("header.json", 0, b"\xff\x00{"),
            "header empty":
            lambda p: os.truncate(p / "header.json", 0),
            "header not an object": lambda p: (p / "header.json").write_text("[1]"),
            "header huge": lambda p: (p / "header.json").write_text(" " * 100_000),
            "header nested": lambda p: (p / "header.json").write_text("[" * 60_000),
            "version": header(version=2),
            "format": header(format="other"),
            "shape": header(shape=[300]),
            "shape negative": header(shape=[-300, 300]),
            "shape bool": header(shape=[True, 300]),
            "shape huge": header(shape=[2 ** 60, 300]),
            "shape smaller": header(shape=[300, 200]),
            "nnz": header(nnz=A.nnz + 1),
            "nnz float": header(nnz=1e3),
            "dtype": header(dtype="O"),
            "complex": header(dtype="<c16"),
        }
        for name, damage in cases.items():
            with self.subTest(name):
                path = self.dir / name.replace(" ", "-")
                save_csr(path, A)
                damage(path)
                with self.assertRaises(FormatError):
                    DiskCSR(path)
                shutil.rmtree(path)                 # nothing is left open after the failure

    def test_close(self):
        save_csr(self.path, random_matrix(300))
        D = DiskCSR(self.path)
        D @ np.ones(300)
        D.close()
        D.close()
        self.assertTrue(D.closed)
        with self.assertRaises(ValueError):
            D @ np.ones(300)
        shutil.rmtree(self.path)
        self.assertFalse(self.path.exists())
        with self.assertRaises(ValueError):
            DiskCSR(self.path, memory_budget=100)

    @unittest.skipUnless(sys.platform in ("win32", "linux"), "needs a peak memory counter")
    def test_memory_budget(self):
        """Peak resident memory of a product with a 120 MB matrix and a 16 MB budget."""
        n, per_row = 100_000, 100
        rng = np.random.default_rng(0)
        with CSRBuilder(self.path, (n, n)) as b:
            for a in range(0, n, 20_000):
                cols = (np.arange(a, a + 20_000)[:, None] + np.arange(per_row)) % n
                b.append(sp.csr_array((rng.standard_normal(cols.size), cols.ravel(),
                                       np.arange(0, cols.size + 1, per_row)),
                                      shape=(20_000, n)))
        child = subprocess.run([sys.executable, "-c", PEAK, SRC, str(self.path)],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(child.returncode, 0, child.stderr)
        grown = int(child.stdout)
        # budget, plus the two vectors and a few MB for threads and their stacks
        self.assertLess(grown, (16 << 20) + 2 * 8 * n + (8 << 20))


def coupled_product(cplx=False):
    """20 000 rows with 300 elements each and known eigenvalues b_i + c_j.

    The real form has few distinct values per block; the complex one has the same spectrum
    but a random phase per row and column, so that all values differ.
    """
    r = np.random.default_rng(0)
    B, C = r.standard_normal((200, 200)), r.standard_normal((100, 100))
    B = B + B.T + np.diag(np.linspace(0, 2000, 200))    # a ladder, so that it converges fast
    C = C + C.T + np.diag(np.linspace(0, 300, 100))
    A = (sp.kron(B, sp.eye_array(100)) + sp.kron(sp.eye_array(200), C)).tocsr()
    if cplx:
        phase = sp.diags_array(np.exp(2j * np.pi * r.random(20_000)))
        A = (phase @ A @ phase.conj()).tocsr()
    return A, np.sort(np.add.outer(np.linalg.eigvalsh(B), np.linalg.eigvalsh(C)).ravel())


class TestPacked(unittest.TestCase):
    def check(self, A):
        rng = np.random.default_rng(0)
        P, n = PackedCSR(MemCSR(A)), A.shape[0]
        np.testing.assert_array_equal(P.toarray(), A.toarray())
        np.testing.assert_array_equal(P.diagonal(), A.diagonal())
        for b in (1, 3):
            X = rng.standard_normal((n, b))
            self.assertEqual((P @ X).tobytes(), (A @ X).tobytes())
        Z = X + 1j
        self.assertEqual((P @ Z).tobytes(), (MemCSR(A) @ Z).tobytes())
        return P

    def test_products_are_identical(self):
        few = sp.csr_array(([1.0, 2.0], ([3, 3], [0, 499])), shape=(500, 500))
        for name, A in (("random", random_matrix(3000)), ("rotor", rotor(40)),
                        ("complex", hyperfine(300)), ("imaginary", random_matrix(900) * 1j),
                        ("empty rows", few), ("all zero", sp.csr_array((40, 40)))):
            with self.subTest(name):
                self.check(A)

    def test_values_are_bit_exact(self):
        d = np.array([-0.0, 0.0, 5e-324, -1.5, 1.5, np.nextafter(1.5, 2)] * 50)
        for data in (d, d + 1j * d[::-1], np.random.default_rng(0).standard_normal(300)):
            t = packed._pack_data(data)
            back = [c if u is None else u[c] for u, c in t]
            if len(back) == 2:
                z = np.empty(len(data), complex)
                z.real, z.imag = back
                back = [z]
            self.assertEqual(back[0].tobytes(), data.tobytes())

    def test_wide_blocks_and_long_rows(self):
        n, r = 90_000, np.random.default_rng(0)
        far = sp.diags_array([np.arange(1.0, n - 70_000 + 1), np.arange(1.0, n + 1),
                              np.arange(1.0, n - 70_000 + 1)], offsets=[-70_000, 0, 70_000]).tocsr()
        row = sp.csr_array((r.standard_normal(n), (np.zeros(n, int), np.arange(n))), shape=(n, n))
        scattered = sp.csr_array((r.standard_normal(n), (np.arange(n), r.integers(0, n, n))),
                                 shape=(n, n))
        for name, A, coded in (("offsets", far, True), ("long row", far + row, None),
                               ("scattered", scattered, False)):
            with self.subTest(name):
                P, x = PackedCSR(MemCSR(A)), r.standard_normal(n)
                self.assertEqual((P @ x).tobytes(), (A.tocsr() @ x).tobytes())
                if coded is not None:
                    self.assertEqual(any(b.offsets is not None for t in P._blocks for b in t),
                                     coded)

    def test_limit_and_cancel(self):
        source = MemCSR(random_matrix(3000))
        with self.assertRaises(packed.DoesNotFit):
            PackedCSR(source, limit=10_000)
        self.assertTrue(PackedCSR(source, cancelled=lambda: True).incomplete)


class TestSolve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="specnu-"))
        cls.addClassCleanup(shutil.rmtree, cls.dir)
        cls.exact = {}
        for name in ("repeated", "distinct"):
            A, cls.exact[name] = coupled_product(name == "distinct")
            save_csr(cls.dir / name, A)

    def setUp(self):
        # no branch may depend on what else runs on the PC; every solve here is small
        self.pretend_free(64 * policy.GB)

    def pretend_free(self, free):
        patch = mock.patch.object(policy, "free_ram", lambda: (free, 64 * policy.GB))
        patch.start()
        self.addCleanup(patch.stop)

    def run_branch(self, name, megabytes, storage, **kw):
        r = solve(self.dir / name, 4, memory=megabytes << 20, **kw)
        self.assertEqual(r.storage, storage, r.reason)
        self.assertTrue(r.all_converged and r.verified, r.message)
        np.testing.assert_allclose(r.values, self.exact[name][:4], rtol=0, atol=1e-8)
        return r

    # 69 MB as plain CSR, 28 MB packed
    def test_ram(self):
        self.assertIn("fit in RAM", self.run_branch("repeated", 200, "ram").reason)

    def test_compressed(self):
        r = self.run_branch("repeated", 80, "compressed")
        self.assertEqual(r.method, "jd")
        self.assertIn("packed 2.", r.reason)

    def test_disk(self):
        self.assertIn("nor does it packed", self.run_branch("repeated", 40, "disk").reason)

    def test_incompressible_goes_to_disk(self):
        with DiskCSR(self.dir / "distinct") as D:   # 114 MB, 103 MB packed
            self.assertLess(D.nnz * 20 / packed.estimate(D), 1.2)
        self.assertIn("1.1:1", self.run_branch("distinct", 120, "disk").reason)

    def test_too_little_for_the_vectors(self):
        with self.assertRaises(MemoryError):
            solve(self.dir / "repeated", 4, memory=10 << 20)
        with self.assertRaises(MemoryError):
            solve(rotor(80), 4, memory=10_000)
        with self.assertRaises(ValueError):
            solve(self.dir / "repeated", 4, memory=0)

    def test_wrong_estimate_falls_back_to_disk(self):
        with mock.patch.object(policy, "estimate", lambda D: 5 << 20):
            # the limit for packing is the guess plus what is left, not enough for 28 MB
            self.run_branch("repeated", 50, "disk")

    def test_cancel(self):
        for megabytes in (200, 80, 40):
            for after in (0, 2, 30):
                calls = []

                def cancel():
                    calls.append(1)
                    return len(calls) > after
                r = solve(self.dir / "repeated", 4, memory=megabytes << 20, cancel=cancel)
                self.assertTrue(r.cancelled)
                self.assertFalse(r.converged.any())

    def test_inputs(self):
        A = hyperfine(80)
        w = np.linalg.eigvalsh(A.toarray())
        path = self.dir / "small"
        builder = CSRBuilder(path, A.shape, complex)
        with self.assertRaises(ValueError):
            solve(builder, 2)
        builder.append(A)
        builder.finish()
        with DiskCSR(path) as D:
            for source, storage in ((builder, "ram"), (str(path), "ram"), (D, "ram"),
                                    (A, "caller"), (aslinearoperator(A), "caller")):
                r = solve(source, 3, which="SA")
                self.assertEqual(r.storage, storage)
                np.testing.assert_allclose(r.values, w[:3], atol=1e-7)
            self.assertFalse(D.closed)
            r = solve(D, 3, which=500.0)
            self.assertEqual(r.method, "shift-invert")
            np.testing.assert_allclose(r.values, wanted(w, 3, 500.0), atol=1e-7)
        with self.assertRaises(ValueError):
            solve(D, 3)
        self.assertEqual(solve(D.path, 640).method, "dense")
        shutil.rmtree(path)

    def test_usable_ram(self):
        GB, MB = policy.GB, policy.MB
        self.assertEqual(policy.usable_ram(), int(64 * GB - 6.4 * GB) + 1)
        self.assertEqual(policy.usable_ram(1000), 1000)
        self.pretend_free(6 * GB)                   # less than the margin
        self.assertEqual(policy.usable_ram(), 256 * MB)
        self.assertEqual(policy.usable_ram(10 ** 15), 256 * MB)
        self.assertEqual(solve(hyperfine(200), 2).storage, "caller")
        self.pretend_free(0)
        for source in (self.dir / "repeated", rotor(80)):
            with self.assertRaisesRegex(MemoryError, "only 0 MB is usable") as e:
                solve(source, 4)
            self.assertNotIn("-", str(e.exception))

    def test_free_ram(self):
        mock.patch.stopall()
        free, total = free_ram()
        if sys.platform in ("win32", "linux"):
            self.assertTrue(0 < free <= total)

    @unittest.skipUnless(sys.platform in ("win32", "linux"), "needs a peak memory counter")
    def test_memory_stays_within_the_limit(self):
        for megabytes, storage in ((200, "ram"), (80, "compressed"), (40, "disk")):
            with self.subTest(storage):
                child = subprocess.run(
                    [sys.executable, "-c", PEAK, SRC, str(self.dir / "repeated"),
                     str(megabytes)], capture_output=True, text=True, timeout=120)
                self.assertEqual(child.returncode, 0, child.stderr)
                grown, used = child.stdout.split()
                self.assertEqual(used, storage)
                self.assertLess(int(grown), megabytes << 20)


PEAK = """
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from specnu.sparse import DiskCSR, policy, solve
policy.free_ram = lambda: (2**36, 2**36)        # the result must not depend on the PC's load

def peak():
    if sys.platform == "linux":
        with open("/proc/self/status") as f:
            return next(int(s.split()[1]) * 1024 for s in f if s.startswith("VmHWM"))
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak", "now", "a", "b", "c", "d", "e", "f")]
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    c = Counters()
    assert k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), ctypes.sizeof(c))
    return c.peak

before = peak()
if len(sys.argv) > 3:
    r = solve(sys.argv[2], 4, memory=int(sys.argv[3]) << 20, max_iter=15)
    print(peak() - before, r.storage)
else:
    with DiskCSR(sys.argv[2], memory_budget=16 << 20) as D:
        for _ in range(3):
            D @ np.ones(D.shape[0])
    print(peak() - before)
"""


if __name__ == "__main__":
    unittest.main()
