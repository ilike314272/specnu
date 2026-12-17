import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from specnu import bench, native


class Bench(unittest.TestCase):
    def test_quick_run(self):
        before = os.environ.get("SPECNU_CACHE"), native.available, native.voigt_sum
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(folder, "r.json")
            for only in ("levels: asym", "on disk", "minimum"):
                self.assertEqual(bench.main(["--quick", "--markdown", "--only", only,
                                             "--json", str(path)]), 0)
            result = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(before, (os.environ.get("SPECNU_CACHE"), native.available, native.voigt_sum))
        self.assertIn("| Case | Size |", out.getvalue())
        self.assertIn("Jacobi-Davidson, matrix on disk", out.getvalue())
        row, = result["results"]
        self.assertEqual(set(row["seconds"]), set(bench.WAYS if native.available() else bench.WAYS[:1]))
        self.assertTrue(all(0 < row["seconds"][w] <= row["median"][w] for w in row["seconds"]))
        self.assertTrue(result["machine"]["cpu"])

    def test_every_model_has_a_molecule(self):
        from specnu.models import list_models
        self.assertEqual(set(list_models()), set(bench.MOLECULES))
        for name in bench.MOLECULES:
            m, g, x = bench._constants(name)
            self.assertGreater(len(m.levels(x, 4)), 0)


if __name__ == "__main__":
    unittest.main()
