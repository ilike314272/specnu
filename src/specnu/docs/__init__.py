"""The specnu documentation as a local website.

    python -m specnu docs         or         python -m specnu.docs

The pages are the Markdown files in this folder; they read the same on GitHub. They are turned into
HTML when asked for, so an edited page shows on the next reload. The running app serves the same
site under /docs/. The menu is :data:`SECTIONS`: pages grouped under headings. Only the files of
:data:`PAGES`, the pictures folder and the two site files are served, never an arbitrary path.
"""
from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path

from .markdown import Renderer

HERE = Path(__file__).parent
PICTURES = HERE / "pictures"
#: The menu: section heading -> [(file stem, title)], in reading order. A page's URL is its file
#: stem, so renaming a file breaks links from outside; change the title instead.
SECTIONS = {
    "Start": [("index", "Home"), ("getting-started", "Getting started")],
    "Using the app": [("guide", "User guide"), ("fitting", "Fitting and statistics")],
    "Models": [("models", "Models overview"), ("spherical-tops", "Spherical tops"),
               ("large-amplitude", "Inversion and internal rotation"),
               ("molecule-types", "Hyperfine, fields, Raman, polyads"),
               ("rovibrational", "Rovibrational calculations")],
    "Calculations": [("abinitio", "Ab initio calculations")],
    "Reference": [("python", "Python interface"), ("how-it-works", "How specnu works")],
    "Developers": [("developer", "Developer guide"), ("benchmarks", "Benchmarks")],
}
#: file stem -> title, in menu order
PAGES = {stem: title for pages in SECTIONS.values() for stem, title in pages}
#: Shown at the bottom of every page.
FOOTER = ("specnu runs on your own computer; nothing you open here leaves it. Its compiled code is "
          "optimized for Intel Alder Lake CPUs (12th-generation Core); without it, specnu runs on any "
          "computer with Python and numpy.")
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".json": "application/json",
         ".png": "image/png", ".svg": "image/svg+xml"}
_cache: dict[str, tuple[float, str, list]] = {}


def _link(target: str):
    """Where a link of a page goes on the site, or None for a file that the site does not have."""
    if target.startswith(("http://", "https://", "mailto:", "#")):
        return target
    path, hash_, anchor = target.partition("#")
    if path.endswith(".md") and "/" not in path and path[:-3] in PAGES:
        return f"{path[:-3]}.html{hash_}{anchor}"
    if path.startswith("pictures/") and (PICTURES / path[9:]).is_file():
        return path
    if path == "../../../README.md":
        return "index.html"
    return None


def _render(stem: str) -> tuple[str, list]:
    """(HTML of the page body, its headings), from the cache while the file is unchanged."""
    path = HERE / f"{stem}.md"
    stamp = path.stat().st_mtime
    hit = _cache.get(stem)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]
    r = Renderer(_link)
    body = r.render(path.read_text(encoding="utf-8"))
    _cache[stem] = (stamp, body, r.headings)
    return body, r.headings


def page(stem: str) -> str:
    """The whole HTML document of one page."""
    body, headings = _render(stem)
    menu = []
    for heading, pages in SECTIONS.items():
        items = []
        for s, title in pages:
            here = ' aria-current="page"' if s == stem else ""
            items.append(f'<li><a href="{s}.html"{here}>{escape(title)}</a>')
            if s == stem:
                subs = [f'<li><a href="#{a}">{escape(t)}</a></li>' for level, a, t in headings if level == 2]
                if subs:
                    items.append('<ul class="sections">' + "".join(subs) + "</ul>")
            items.append("</li>")
        menu.append(f'<li class="group"><span class="group-title">{escape(heading)}</span>'
                    f'<ul>{"".join(items)}</ul></li>')
    names = list(PAGES)
    at = names.index(stem)
    prev = (f'<a class="prev" href="{names[at - 1]}.html">← {escape(PAGES[names[at - 1]])}</a>'
            if at else "<span></span>")
    nxt = (f'<a class="next" href="{names[at + 1]}.html">{escape(PAGES[names[at + 1]])} →</a>'
           if at + 1 < len(names) else "<span></span>")
    title = escape(PAGES[stem])
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · specnu documentation</title>
<link rel="stylesheet" href="site.css">
<script src="site.js" defer></script>
</head>
<body>
<header class="top">
  <button class="menu-button" aria-label="Show the menu" aria-expanded="false">☰</button>
  <a class="brand" href="index.html">specnu <span>documentation</span></a>
  <div class="search">
    <input type="search" placeholder="Search the documentation" aria-label="Search the documentation"
           autocomplete="off">
    <ol class="results" hidden></ol>
  </div>
</header>
<div class="layout">
<nav class="side" aria-label="Pages"><ul>{"".join(menu)}</ul></nav>
<main>
<article>
{body}
</article>
<nav class="pager" aria-label="Previous and next page">{prev}{nxt}</nav>
<footer>{escape(FOOTER)}</footer>
</main>
</div>
</body>
</html>
"""


def search_index() -> list[dict]:
    """Every section of every page: page, anchor, heading and its plain text."""
    out = []
    for stem, title in PAGES.items():
        body, _ = _render(stem)
        parts = re.split(r'(<h[1-4] id="[^"]*">.*?</h[1-4]>)', body)
        anchor, heading = "", title
        for part in parts:
            m = re.match(r'<h[1-4] id="([^"]*)">(.*?)<a class="anchor"', part)
            if m:
                anchor, heading = m.group(1), re.sub(r"<[^>]+>", "", m.group(2))
                continue
            text = re.sub(r"</?(?:math|m[a-z]+)\b[^>]*>", "", part)     # formulas as plain text
            text = re.sub(r"<[^>]+>", " ", text)
            text = " ".join(text.split())
            if text or anchor:
                out.append({"page": f"{stem}.html", "title": title, "anchor": anchor,
                            "heading": heading, "text": text[:4000]})
    return out


def respond(path: str):
    """(body, content type) for a path of the site such as /guide.html, or None if there is none."""
    path = path.split("?", 1)[0].split("#", 1)[0]
    if path in ("", "/", "/index.html"):
        return page("index").encode(), TYPES[".html"]
    m = re.fullmatch(r"/([a-z-]+)\.html", path)
    if m and m.group(1) in PAGES:
        return page(m.group(1)).encode(), TYPES[".html"]
    if path in ("/site.css", "/site.js"):
        return (HERE / path[1:]).read_bytes(), TYPES[path[-4:] if path.endswith(".css") else ".js"]
    if path == "/search.json":
        return json.dumps(search_index(), ensure_ascii=False).encode(), TYPES[".json"]
    m = re.fullmatch(r"/pictures/([A-Za-z0-9_-]+\.(png|svg))", path)
    if m:
        file = PICTURES / m.group(1)
        if file.is_file():
            return file.read_bytes(), TYPES["." + m.group(2)]
    return None


def serve(port: int = 0, host: str = "127.0.0.1", open_browser: bool = True) -> int:
    """Serve the site until Ctrl+C. Returns an exit code."""
    from .server import run
    return run(port, host, open_browser)


__all__ = ["FOOTER", "PAGES", "SECTIONS", "page", "respond", "search_index", "serve"]
