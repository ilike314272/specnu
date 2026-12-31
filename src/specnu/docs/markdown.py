"""The part of Markdown that the documentation uses, turned into HTML, with $...$ math as MathML.

Supported: headings, paragraphs, lists (nested by indentation), tables, fenced and indented code,
block quotes, rules, images, links, inline code, bold and italic, $inline$ and $$display$$ math.
Raw HTML is shown as text, never passed through.
"""
from __future__ import annotations

import re
import unicodedata
from html import escape

from .tex import to_mathml

_BULLET = re.compile(r"( *)([-*]|\d+\.) +(.*)")
_HEADING = re.compile(r"(#{1,6}) +(.*?) *#* *$")
_FENCE = re.compile(r" *```+ *([\w+-]*) *$")
_RULE = re.compile(r" *([-*_])( *\1){2,} *$")
_TABLE_LINE = re.compile(r" *\|?( *:?-+:? *\|)+( *:?-+:? *)?\|? *$")


def slug(text: str) -> str:
    """The anchor GitHub gives a heading, so that links work on GitHub and here alike."""
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    out = []
    for ch in text:
        if ch in " -":
            out.append("-")
        elif ch == "_" or unicodedata.category(ch)[0] in "LN":
            out.append(ch)
    return "".join(out)


class Renderer:
    """Markdown to HTML for one page. `link` maps a link target to an address or None (plain text)."""

    def __init__(self, link=lambda target: target):
        self.link = link
        self.headings: list[tuple[int, str, str]] = []      # (level, anchor, text)
        self._ids: dict[str, int] = {}

    # ---- blocks ----------------------------------------------------------------------------
    def render(self, text: str) -> str:
        return self._blocks(text.replace("\r\n", "\n").replace("\t", "    ").split("\n"))

    def _blocks(self, lines: list[str]) -> str:
        out, i = [], 0
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
                continue
            if m := _FENCE.match(line):
                j = i + 1
                while j < len(lines) and not _FENCE.match(lines[j]):
                    j += 1
                body = "\n".join(lines[i + 1:j])
                if m.group(1) == "math":
                    out.append(f'<div class="math">{to_mathml(body, True)}</div>')
                else:
                    lang = f' class="language-{m.group(1)}"' if m.group(1) else ""
                    out.append(f"<pre><code{lang}>{escape(body)}</code></pre>")
                i = j + 1
                continue
            if line.strip().startswith("$$"):
                j, body = i, line.strip()[2:]
                while not body.rstrip().endswith("$$"):
                    j += 1
                    if j >= len(lines):
                        break
                    body += "\n" + lines[j]
                out.append(f'<div class="math">{to_mathml(body.rstrip().removesuffix("$$"), True)}</div>')
                i = j + 1
                continue
            if m := _HEADING.match(line):
                out.append(self._heading(len(m.group(1)), m.group(2)))
                i += 1
                continue
            if _RULE.match(line) and not _BULLET.match(line.strip() + " x") or line.strip() == "---":
                out.append("<hr>")
                i += 1
                continue
            if line.startswith("    "):
                j = i
                while j < len(lines) and (lines[j].startswith("    ") or not lines[j].strip()):
                    j += 1
                while not lines[j - 1].strip():
                    j -= 1
                body = "\n".join(x[4:] for x in lines[i:j])
                out.append(f'<pre class="formula"><code>{escape(body)}</code></pre>')
                i = j
                continue
            if line.lstrip().startswith(">"):
                j = i
                while j < len(lines) and lines[j].lstrip().startswith(">"):
                    j += 1
                inner = [re.sub(r"^ *> ?", "", x) for x in lines[i:j]]
                out.append(f"<blockquote>{self._blocks(inner)}</blockquote>")
                i = j
                continue
            if "|" in line and i + 1 < len(lines) and _TABLE_LINE.match(lines[i + 1]):
                j = i + 2
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    j += 1
                out.append(self._table(lines[i], lines[i + 2:j]))
                i = j
                continue
            if _BULLET.match(line):
                j = self._list_end(lines, i)
                out.append(self._list(lines[i:j]))
                i = j
                continue
            j = i + 1
            while j < len(lines) and lines[j].strip() and not self._starts_block(lines, j):
                j += 1
            out.append(self._paragraph(" ".join(x.strip() for x in lines[i:j])))
            i = j
        return "\n".join(out)

    def _starts_block(self, lines, j):
        line = lines[j]
        return bool(_HEADING.match(line) or _FENCE.match(line) or _BULLET.match(line)
                    or line.strip().startswith("$$") or line.lstrip().startswith(">")
                    or ("|" in line and j + 1 < len(lines) and _TABLE_LINE.match(lines[j + 1])))

    def _heading(self, level, text):
        anchor = slug(text)
        n = self._ids.get(anchor, 0)
        self._ids[anchor] = n + 1
        if n:
            anchor = f"{anchor}-{n}"
        html = self.inline(text)
        self.headings.append((level, anchor, re.sub(r"<[^>]+>", "", html)))
        return (f'<h{level} id="{anchor}">{html}<a class="anchor" href="#{anchor}" '
                f'aria-label="Link to this section">#</a></h{level}>')

    def _paragraph(self, text):
        m = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)", text)
        if m:                                           # an image on its own: a figure
            src = self.link(m.group(2))
            return (f'<figure><img src="{escape(src or "")}" alt="{escape(m.group(1))}" '
                    f'loading="lazy"><figcaption>{self.inline(m.group(1))}</figcaption></figure>')
        return f"<p>{self.inline(text)}</p>"

    @staticmethod
    def _cells(line):
        line = line.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|") and not line.endswith("\\|"):
            line = line[:-1]
        cells, cur, code = [], "", False
        for ch in line:                 # | inside `code` does not split
            if ch == "`":
                code = not code
            if ch == "|" and not code and not cur.endswith("\\"):
                cells.append(cur)
                cur = ""
            else:
                cur += ch
        cells.append(cur)
        return [c.strip().replace("\\|", "|") for c in cells]

    def _table(self, head, rows):
        h = "".join(f"<th>{self.inline(c)}</th>" for c in self._cells(head))
        body = "".join("<tr>" + "".join(f"<td>{self.inline(c)}</td>" for c in self._cells(r))
                       + "</tr>" for r in rows)
        return f'<div class="table"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'

    @staticmethod
    def _list_end(lines, i):
        """The line after the list that starts at line i."""
        indent = len(_BULLET.match(lines[i]).group(1))
        ordered = _BULLET.match(lines[i]).group(2)[0].isdigit()

        def same(m):
            return m and len(m.group(1)) == indent and m.group(2)[0].isdigit() == ordered
        j = i + 1
        while j < len(lines):
            line = lines[j]
            lead = len(line) - len(line.lstrip())
            bullet = _BULLET.match(line)
            if not line.strip():
                k = j + 1
                while k < len(lines) and not lines[k].strip():
                    k += 1
                nxt = lines[k] if k < len(lines) else ""
                deeper = len(nxt) - len(nxt.lstrip()) > indent
                sibling = same(_BULLET.match(nxt))
                if not (nxt and (deeper or sibling)):
                    return j
                j = k
                continue
            if bullet and (len(bullet.group(1)) < indent
                           or len(bullet.group(1)) == indent and not same(bullet)):
                return j
            if not bullet and lead <= indent:
                # a lazy continuation of the item above, unless another block starts here
                if (_HEADING.match(line) or _FENCE.match(line) or line.lstrip().startswith(("|", ">"))
                        or line.strip().startswith("$$") or not lines[j - 1].strip()):
                    return j
            j += 1
        return j

    def _list(self, lines):
        first = _BULLET.match(lines[0])
        indent = len(first.group(1))
        ordered = first.group(2)[0].isdigit()
        items, cur = [], None
        for line in lines:
            m = _BULLET.match(line)
            if m and len(m.group(1)) == indent:
                cur = [m.group(3)]
                items.append(cur)
            else:
                cur.append(line[indent + 2:] if line[:indent + 2].strip() == "" else line.strip())
        tag = "ol" if ordered else "ul"
        html = []
        for item in items:
            simple = all(x.strip() and not _BULLET.match(x) and not x.startswith("    ")
                         for x in item)
            if simple:
                html.append(f"<li>{self.inline(' '.join(x.strip() for x in item))}</li>")
            else:
                body = self._blocks(item)
                if body.startswith("<p>") and body.count("<p>") == 1:
                    body = body[3:].replace("</p>", "", 1)
                html.append(f"<li>{body}</li>")
        return f"<{tag}>" + "".join(html) + f"</{tag}>"

    # ---- inline ----------------------------------------------------------------------------
    def inline(self, text: str) -> str:
        keep: list[str] = []

        def hold(html):
            keep.append(html)
            return f"\x00{len(keep) - 1}\x00"
        text = re.sub(r"(`+)(.+?)\1", lambda m: hold(f"<code>{escape(m.group(2).strip())}</code>"),
                      text)
        text = re.sub(r"(?<![\\$\w])\$(?=\S)([^$]+?)(?<=\S)\$(?![\w$])",
                      lambda m: hold(to_mathml(m.group(1))), text)
        text = escape(text, quote=False)

        def image(m):
            src = self.link(m.group(2))
            return hold(f'<img src="{escape(src or "")}" alt="{m.group(1)}">')

        def link(m):
            target = self.link(m.group(2).replace("&amp;", "&"))
            if target is None:
                return m.group(1)
            outside = target.startswith(("http://", "https://"))
            extra = ' rel="noopener noreferrer" target="_blank"' if outside else ""
            return hold(f'<a href="{escape(target)}"{extra}>') + m.group(1) + hold("</a>")
        text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", image, text)
        text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
        text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", text)
        text = re.sub(r"(?<![\w])_(?=\S)(.+?)(?<=\S)_(?![\w])", r"<em>\1</em>", text)
        text = text.replace("\\$", "$")
        while "\x00" in text:
            text = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], text)
        return text
