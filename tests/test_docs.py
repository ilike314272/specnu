"""The documentation website: every page renders, formulas convert, links and pictures resolve."""
import json
import re
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

from specnu import docs
from specnu.docs import markdown, tex
from specnu.docs.server import Server

ROOT = Path(__file__).parents[1]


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
            self.assertIn("Alder Lake", html, stem)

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
