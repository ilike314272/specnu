"""Independent tasks on several threads: order, exceptions, cancelling and the limit on threads."""
import os
import threading
import time
import unittest
from unittest import mock

import numpy as np

from specnu.core import blas, parallel
from specnu.core.parallel import Cancelled, budget, cores, limit, map_tasks


class TestMapTasks(unittest.TestCase):
    def test_results_keep_the_order(self):
        def f(k):
            time.sleep(.002 * (k % 3))
            return k * k
        for workers in (None, 1, 2, 7, 100):
            self.assertEqual(map_tasks(f, range(23), workers), [k * k for k in range(23)])
        self.assertEqual(map_tasks(f, []), [])
        self.assertEqual(map_tasks(f, (k for k in (5,)), 4), [25])

    def test_runs_side_by_side(self):
        together = threading.Barrier(3, timeout=20)         # passes only if three calls overlap
        self.assertEqual(map_tasks(lambda k: together.wait() >= 0, range(3), 3), [True] * 3)

    def test_first_failing_item_wins_and_no_more_begin(self):
        begun = []

        def f(k):
            begun.append(k)
            time.sleep(.05 if k == 1 else .01)
            if k in (1, 2):
                raise ValueError(f"item {k}")
            return k
        for workers in (1, 3):
            begun.clear()
            with self.assertRaisesRegex(ValueError, "item 1"):
                map_tasks(f, range(100), workers)
            self.assertLess(len(begun), 20)

    def test_cancel(self):
        event, done = threading.Event(), []

        def f(k):
            done.append(k)
            if len(done) == 4:
                event.set()
            time.sleep(.002)
        for workers in (1, 3):
            event.clear()
            done.clear()
            with self.assertRaises(Cancelled):
                map_tasks(f, range(200), workers, cancel=event)
            self.assertLess(len(done), 10)
        with self.assertRaises(Cancelled):
            map_tasks(f, range(3), 2, cancel=lambda: True)

    def test_total_number_of_threads_is_bounded(self):
        active, peak, lock = [0], [0], threading.Lock()

        def inner(_):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(.005)
            with lock:
                active[0] -= 1

        def outer(_):
            map_tasks(inner, range(6), 6)
            return budget()
        with mock.patch.dict(os.environ, {"SPECNU_THREADS": "4"}):
            self.assertEqual(cores(), 4)
            self.assertEqual(map_tasks(outer, range(4), 2), [2] * 4)
            self.assertLessEqual(peak[0], 4)
            self.assertEqual(map_tasks(lambda _: budget(), range(9), 50), [1] * 9)
            self.assertEqual(budget(), 4)

    def test_limits_nest_and_end(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("SPECNU_THREADS", None)
            self.assertEqual(budget(), 0)
            with limit(3):
                with limit(8):
                    self.assertEqual(budget(), 3)
                with limit(1):
                    self.assertEqual(map_tasks(lambda _: threading.get_ident(), range(3)),
                                     [threading.get_ident()] * 3)
            self.assertEqual(budget(), 0)

    def test_blas_setting_comes_back(self):
        before = [get() for get, _ in blas._libraries()]
        inside = map_tasks(lambda _: [get() for get, _ in blas._libraries()], range(4), 2)
        self.assertTrue(all(n == 1 for row in inside for n in row))
        with self.assertRaises(ZeroDivisionError):
            map_tasks(lambda k: 1 / k, range(4), 2)
        self.assertEqual([get() for get, _ in blas._libraries()], before)

    def test_matrices_from_many_threads(self):
        a = np.random.default_rng(1).normal(size=(40, 30, 30))
        got = map_tasks(lambda m: np.linalg.eigvalsh(m + m.T), a, 6)
        np.testing.assert_allclose(got, np.linalg.eigvalsh(a + a.transpose(0, 2, 1)), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
