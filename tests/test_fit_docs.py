"""The page Fitting and statistics: its formulas render and its Python examples run."""
import contextlib
import io
import re
import unittest
from pathlib import Path

from specnu.docs import markdown

PAGE = Path(__file__).parents[1] / "src" / "specnu" / "docs" / "fitting.md"


def examples():
    return re.findall(r"```python\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S)


class FittingPage(unittest.TestCase):
    def test_formulas_render(self):
        html = markdown.Renderer().render(PAGE.read_text(encoding="utf-8"))
        self.assertNotIn("<merror>", html)
        self.assertIn("<math", html)

    def test_examples_run_and_print_what_the_page_says(self):
        scope = {}
        for code in examples():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(code, str(PAGE), "exec"), scope)
            # The printed lines shown as comments after the code must match what it prints,
            # up to "..." where a long number is cut short.
            shown = [line[2:] for line in code.splitlines() if line.startswith("# ")]
            printed = [line for line in out.getvalue().splitlines() if line.strip()]
            if not shown:
                continue
            shown = [s for s in shown if s.strip()]
            self.assertEqual(len(shown), len(printed), code)
            for s, p in zip(shown, printed):
                s = s.split("    (")[0].rstrip()             # a trailing remark in parentheses
                if "..." in s:
                    head, tail = s.split("...", 1)
                    self.assertTrue(p.startswith(head) and p.endswith(tail), (s, p))
                else:
                    self.assertEqual(s, p)


if __name__ == "__main__":
    unittest.main()
