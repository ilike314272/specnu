"""The documentation website: every page renders, formulas convert, links and pictures resolve,
and every Python example runs."""
import contextlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np

from specnu import docs
from specnu.docs import markdown, tex
from specnu.docs.server import Server

ROOT = Path(__file__).parents[1]
#: A Python block of a page whose first line is this is not run by the tests.
SKIP = "# not run in tests"
#: Longest time one example may take, in seconds. Mark slower ones with SKIP.
LIMIT = 60.0


def python_blocks(stem):
    return re.findall(r"```python\n(.*?)```", (docs.HERE / f"{stem}.md").read_text(encoding="utf-8"), re.S)


class Tex(unittest.TestCase):
    def test_common_forms(self):
        cases = {
            r"\frac{a}{b}": "<mfrac>",
            r"\sqrt{x}": "<msqrt>",
            r"x_i^2": "<msubsup>",
            r"\sum_{i}^{n} x_i": "<munderover>",
            r"\left( a \right)": 'stretchy="true"',
            r"\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}": "<mtable>",
            r"\text{for } e": "<mtext>for </mtext>",
            r"E''": "\u2032\u2032",
            r"\alpha \Delta \hbar": "\u03b1",
        }
        for source, expected in cases.items():
            out = tex.to_mathml(source)
            self.assertIn(expected, out, source)
            self.assertNotIn("<merror>", out, source)

    def test_errors_are_visible(self):
        self.assertIn("<merror>", tex.to_mathml(r"\nosuchcommand"))
        half = "<mfrac><mn>1</mn><mn>2</mn></mfrac>"
        for source in (r"\frac12\sum x", r"\left(v+\frac12\right)", r"\frac 12"):
            self.assertIn(half, tex.to_mathml(source), source)
        self.assertIn("<merror>", tex.to_mathml(r"\frac{a}{b"))

    def test_text_is_escaped(self):
        self.assertNotIn("<script>", tex.to_mathml(r"\text{<script>}"))


class Markdown(unittest.TestCase):
    def test_blocks(self):
        html = markdown.Renderer().render(
            "# T\n\nA *b* **c** `d` $x$.\n\n- one\n  - two\n- three\n\n1. a\n2. b\n\n"
            "| x | y |\n|---|---|\n| 1 | `a|b` |\n\n    code\n\n> quote\n\n$$\nE = mc^2\n$$\n")
        for part in ("<h1 id=\"t\">", "<em>b</em>", "<strong>c</strong>", "<code>d</code>", "<math",
                     "<ul><li>one", "<ol><li>a", "<td><code>a|b</code></td>", "<pre class=\"formula\">",
                     "<blockquote>", 'display="block"'):
            self.assertIn(part, html)

    def test_raw_html_is_not_passed_through(self):
        html = markdown.Renderer().render("<script>alert(1)</script> and <b>x</b>")
        self.assertNotIn("<script>", html)
        self.assertNotIn("<b>", html)

    def test_anchors_match_github(self):
        self.assertEqual(markdown.slug("Doublet, no symmetry"), "doublet-no-symmetry")
        self.assertEqual(markdown.slug("Tutorial: from data to constants"), "tutorial-from-data-to-constants")
        self.assertEqual(markdown.slug("How to…"), "how-to")


class Pages(unittest.TestCase):
    def test_every_page_renders_without_errors(self):
        for stem in docs.PAGES:
            html = docs.page(stem)
            self.assertNotIn("<merror>", html, stem)

    def test_the_alder_lake_note_is_in_the_footer_not_the_opening(self):
        for stem in docs.PAGES:
            footer = re.search(r"<footer>(.*?)</footer>", docs.page(stem), re.S).group(1)
            self.assertIn("Alder Lake", footer, stem)
        for stem in ("benchmarks", "index"):
            self.assertIn("Alder Lake", (docs.HERE / f"{stem}.md").read_text(encoding="utf-8"), stem)
        # The home page opens with what specnu is, not with hardware: the note is in Performance.
        home = (docs.HERE / "index.md").read_text(encoding="utf-8")
        self.assertNotIn("Alder Lake", home.split("\n## ")[0])
        self.assertIn("Alder Lake", home.split("\n## Performance")[1])

    def test_the_menu_has_every_page_once_under_a_heading(self):
        listed = [s for pages in docs.SECTIONS.values() for s, _ in pages]
        self.assertEqual(len(listed), len(set(listed)))
        self.assertEqual(set(listed), {p.stem for p in docs.HERE.glob("*.md")})
        html = docs.page("guide")
        for heading in docs.SECTIONS:
            self.assertIn(f'<span class="group-title">{heading}</span>', html.replace("&amp;", "&"))
        self.assertIn('href="guide.html" aria-current="page"', html)

    def test_links_and_pictures_resolve(self):
        anchors = {stem: {a for _, a, _ in docs._render(stem)[1]} for stem in docs.PAGES}
        for stem in docs.PAGES:
            body, _ = docs._render(stem)
            for target in re.findall(r'href="([^"]+)"', body):
                if target.startswith(("http://", "https://")):
                    continue
                page, _, anchor = target.partition("#")
                page = page[:-5] if page else stem
                self.assertIn(page, docs.PAGES, f"{stem}: {target}")
                if anchor:
                    self.assertIn(anchor, anchors[page], f"{stem}: {target}")
            for src in re.findall(r'<img src="([^"]*)"', body):
                self.assertTrue(src and (docs.HERE / src).is_file(), f"{stem}: {src}")

    def test_markdown_links_work_on_github_too(self):
        for path in [*docs.HERE.glob("*.md"), ROOT / "README.md"]:
            text = path.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)\s]+)\)", text):
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                file = (path.parent / target.partition("#")[0]).resolve()
                self.assertTrue(file.exists(), f"{path.name}: {target}")

    def test_the_number_of_models_is_right(self):
        from specnu import list_models
        for path in (docs.HERE / "models.md", ROOT / "README.md"):
            self.assertIn(f"{len(list_models())} models", path.read_text(encoding="utf-8"), path.name)

    def test_every_model_is_documented(self):
        from specnu.models import list_models
        text = (docs.HERE / "models.md").read_text(encoding="utf-8")
        for name in list_models():
            self.assertIn(f"`{name}`", text, name)

    def test_search_index(self):
        index = docs.search_index()
        self.assertTrue(any(s["heading"] == "Asymmetric top, quadrupole hyperfine" for s in index))
        self.assertTrue(all(set(s) == {"page", "title", "anchor", "heading", "text"} for s in index))

    def test_only_known_paths_are_served(self):
        self.assertIsNotNone(docs.respond("/"))
        self.assertIsNotNone(docs.respond("/models.html"))
        self.assertIsNotNone(docs.respond("/pictures/1-open.png"))
        for bad in ("/../pyproject.toml", "/__init__.py", "/pictures/../tex.py", "/nothing.html",
                    "/pictures/x.png", "/models.md"):
            self.assertIsNone(docs.respond(bad), bad)


class Examples(unittest.TestCase):
    def test_every_python_example_runs(self):
        """The blocks of each page run in order, sharing one namespace, in a temporary folder with
        a copy of examples/."""
        from specnu.models import _registry
        models = dict(_registry)
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(ROOT / "examples", Path(tmp) / "examples")
            os.chdir(tmp)
            try:
                for stem in docs.PAGES:
                    scope = {"__name__": f"docs_{stem.replace('-', '_')}"}
                    for i, code in enumerate(python_blocks(stem)):
                        if code.startswith(SKIP):
                            continue
                        with self.subTest(page=stem, block=i):
                            start = time.perf_counter()
                            with contextlib.redirect_stdout(io.StringIO()):
                                exec(compile(code, f"{stem}.md, block {i + 1}", "exec"), scope)
                            took = time.perf_counter() - start
                            self.assertLess(took, LIMIT, f"{stem}.md, block {i + 1} took {took:.0f} s; "
                                            f"mark it '{SKIP}'")
            finally:
                os.chdir(here)
                _registry.clear()
                _registry.update(models)

    def test_skipped_examples_say_why(self):
        for stem in docs.PAGES:
            for code in python_blocks(stem):
                if code.startswith(SKIP):
                    self.assertRegex(code.splitlines()[0], rf"^{SKIP}: \S", stem)


class Example(unittest.TestCase):
    def test_the_model_in_the_developer_guide_works(self):
        text = (docs.HERE / "developer.md").read_text(encoding="utf-8")
        code = re.search(r"```python\n(import numpy.*?)```", text, re.S).group(1)
        space = {}
        exec(compile(code, "developer.md", "exec"), space)
        from specnu import Session
        from specnu.models import _registry
        try:
            s = Session("my-linear-rotor")
            s.update({"mode": "rotational", "params": {"jmax": 10, "mu_a": 1.0, "mu_b": 0.0}})
            lines = s.simulate().lines
            np.testing.assert_allclose(np.sort(lines.freq)[:3], 2 * 1.9 * np.arange(1, 4))
        finally:
            _registry.pop("my-linear-rotor", None)


class Servers(unittest.TestCase):
    def test_standalone_server(self):
        server = Server()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(server.url + "how-it-works.html") as r:
                self.assertIn("<math", r.read().decode())
                self.assertIn("script-src 'self'", r.headers["Content-Security-Policy"])
            with urllib.request.urlopen(server.url + "search.json") as r:
                self.assertTrue(json.loads(r.read()))
            req = urllib.request.Request(server.url, headers={"Host": "evil.example"})
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req)
            self.assertEqual(e.exception.code, 403)
            e.exception.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_the_app_serves_the_docs(self):
        from specnu import Session
        from specnu.server import launch
        app = launch(Session(), open_browser=False, block=False)
        try:
            base = app.url.split("#")[0].rstrip("/")
            with urllib.request.urlopen(base + "/docs/models.html") as r:
                self.assertIn("Symmetric top, A or E state", r.read().decode())
            with urllib.request.urlopen(base + "/") as r:
                self.assertIn('href="/docs/"', r.read().decode())
        finally:
            app.close()


if __name__ == "__main__":
    unittest.main()
