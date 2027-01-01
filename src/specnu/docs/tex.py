"""A small LaTeX to MathML converter for the formulas in the documentation.

Browsers draw MathML themselves, so the pages need no script and no download to show formulas.
Only what the documentation uses is understood: fractions, roots, sub- and superscripts, Greek
letters, accents, fences, text, matrices and aligned equations. Anything else becomes an <merror>,
which the tests look for.
"""
from __future__ import annotations

import re
from html import escape

GREEK = {name: chr(code) for name, code in [
    ("alpha", 0x3B1), ("beta", 0x3B2), ("gamma", 0x3B3), ("delta", 0x3B4), ("epsilon", 0x3F5),
    ("varepsilon", 0x3B5), ("zeta", 0x3B6), ("eta", 0x3B7), ("theta", 0x3B8), ("vartheta", 0x3D1),
    ("iota", 0x3B9), ("kappa", 0x3BA), ("lambda", 0x3BB), ("mu", 0x3BC), ("nu", 0x3BD),
    ("xi", 0x3BE), ("pi", 0x3C0), ("rho", 0x3C1), ("sigma", 0x3C3), ("tau", 0x3C4),
    ("upsilon", 0x3C5), ("phi", 0x3D5), ("varphi", 0x3C6), ("chi", 0x3C7), ("psi", 0x3C8),
    ("omega", 0x3C9), ("Gamma", 0x393), ("Delta", 0x394), ("Theta", 0x398), ("Lambda", 0x39B),
    ("Xi", 0x39E), ("Pi", 0x3A0), ("Sigma", 0x3A3), ("Upsilon", 0x3A5), ("Phi", 0x3A6),
    ("Psi", 0x3A8), ("Omega", 0x3A9), ("ell", 0x2113), ("hbar", 0x210F), ("infty", 0x221E),
    ("partial", 0x2202), ("nabla", 0x2207)]}
OPERATORS = {
    "pm": "\u00b1", "mp": "\u2213", "cdot": "\u22c5", "times": "\u00d7", "le": "\u2264",
    "leq": "\u2264", "ge": "\u2265", "geq": "\u2265", "ne": "\u2260", "neq": "\u2260",
    "approx": "\u2248", "propto": "\u221d", "to": "\u2192", "rightarrow": "\u2192",
    "leftarrow": "\u2190", "leftrightarrow": "\u2194", "Rightarrow": "\u21d2", "equiv": "\u2261",
    "sim": "\u223c", "ll": "\u226a", "gg": "\u226b", "in": "\u2208", "otimes": "\u2297",
    "oplus": "\u2295", "dagger": "\u2020", "ast": "\u2217", "star": "\u22c6", "circ": "\u2218",
    "mid": "|", "ldots": "\u2026", "cdots": "\u22ef", "dots": "\u2026", "langle": "\u27e8",
    "rangle": "\u27e9", "vert": "|", "lvert": "|", "rvert": "|", "Vert": "\u2016",
    "lVert": "\u2016", "rVert": "\u2016", "{": "{", "}": "}", "|": "\u2016", "setminus": "\u2216",
    "lfloor": "\u230a", "rfloor": "\u230b", "lceil": "\u2308", "rceil": "\u2309",
    "forall": "\u2200", "cap": "\u2229", "cup": "\u222a", "prime": "\u2032",
}
BIG = {"sum": "\u2211", "prod": "\u220f", "int": "\u222b", "oint": "\u222e"}
FUNCTIONS = {"exp", "ln", "log", "sin", "cos", "tan", "min", "max", "det", "arg", "lim", "Re",
             "Im", "tr", "sgn", "erf"}
SPACES = {",": "0.1667em", ":": "0.2222em", ";": "0.2778em", "!": "-0.1667em",
          "quad": "1em", "qquad": "2em", " ": "0.25em"}
ACCENTS = {"hat": "^", "bar": "\u00af", "tilde": "~", "dot": "\u02d9", "ddot": "\u00a8",
           "vec": "\u2192", "overline": "\u00af"}
STYLES = {"mathrm": "normal", "mathbf": "bold", "mathit": "italic", "mathcal": "script",
          "operatorname": "normal", "boldsymbol": "bold-italic"}
ENVIRONMENTS = {"pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|"),
                "Bmatrix": ("{", "}"), "matrix": ("", ""), "cases": ("{", ""), "aligned": ("", ""), "array": ("", "")}

_TOKEN = re.compile(r"\\([A-Za-z]+)\s*|\\(.)|(\d+(?:\.\d+)?)|(\s+)|(.)", re.S)


class TexError(ValueError):
    pass


def _tokens(tex):
    out = []
    for m in _TOKEN.finditer(tex):
        word, symbol, number, space, char = m.groups()
        if word is not None:
            out.append(("cmd", word))
        elif symbol is not None:
            out.append(("cmd", symbol))
        elif number is not None:
            out.append(("num", number))
        elif space is not None:
            out.append(("space", space))
        else:
            out.append(("char", char))
    return out


def _mo(text, **attrs):
    extra = "".join(f' {k}="{v}"' for k, v in attrs.items())
    return f"<mo{extra}>{escape(text)}</mo>"


def _row(items):
    return items[0] if len(items) == 1 else "<mrow>" + "".join(items) + "</mrow>"


class _Parser:
    def __init__(self, tex):
        self.tokens, self.i = _tokens(tex), 0

    def peek(self, skip_space=True):
        j = self.i
        while skip_space and j < len(self.tokens) and self.tokens[j][0] == "space":
            j += 1
        return self.tokens[j] if j < len(self.tokens) else None

    def take(self, skip_space=True):
        while skip_space and self.i < len(self.tokens) and self.tokens[self.i][0] == "space":
            self.i += 1
        if self.i >= len(self.tokens):
            raise TexError("unexpected end")
        t = self.tokens[self.i]
        self.i += 1
        return t

    def raw_group(self):
        """The text of a {...} group, unparsed (for \\text and environment names)."""
        if self.take() != ("char", "{"):
            raise TexError("expected {")
        depth, parts = 1, []
        while True:
            kind, value = self.take(skip_space=False)
            if (kind, value) == ("char", "{"):
                depth += 1
            elif (kind, value) == ("char", "}"):
                depth -= 1
                if not depth:
                    return "".join(parts)
            parts.append("\\" + value if kind == "cmd" and len(value) > 1 else
                         value if kind != "cmd" else value)

    def expression(self, stop=()):
        """Atoms with their scripts until one of `stop` (not consumed) or the end."""
        items = []
        while True:
            t = self.peek()
            if t is None or t in stop:
                return items
            if t == ("char", "}"):
                raise TexError("unbalanced }")
            items.append(self.scripted())

    def argument(self):
        """One argument: a {group} or a single token."""
        t = self.peek()
        if t == ("char", "{"):
            self.take()
            items = self.expression(stop=(("char", "}"),))
            self.take()
            return _row(items) if items else "<mrow></mrow>"
        if t and t[0] == "num" and len(t[1]) > 1:       # as in TeX, \frac12 takes one digit at a time
            self.take()
            self.i -= 1
            self.tokens[self.i:self.i + 1] = [("num", t[1][0]), ("num", t[1][1:])]
        return self.atom()

    def scripted(self):
        base, big = self.atom(with_big=True)
        sub = sup = None
        while self.peek() in (("char", "_"), ("char", "^"), ("char", "'")):
            kind = self.take()[1]
            if kind == "'":
                primes = "\u2032"
                while self.peek(skip_space=False) == ("char", "'"):
                    self.take()
                    primes += "\u2032"
                sup = _mo(primes) if sup is None else _row([sup, _mo(primes)])
            elif kind == "_":
                sub = self.argument()
            else:
                sup = self.argument()
        if sub is None and sup is None:
            return base
        if big:
            tag = "munderover" if sub and sup else "munder" if sub else "mover"
        else:
            tag = "msubsup" if sub and sup else "msub" if sub else "msup"
        parts = [p for p in (base, sub, sup) if p is not None]
        return f"<{tag}>" + "".join(parts) + f"</{tag}>"

    def atom(self, with_big=False):
        kind, value = self.take()
        big = False
        if kind == "num":
            out = f"<mn>{value}</mn>"
        elif kind == "char":
            if value == "{":
                self.i -= 1
                out = self.argument()
            elif value.isalpha():
                out = f"<mi>{escape(value)}</mi>"
            elif value == "~":
                out = '<mspace width="0.25em"></mspace>'
            elif value in "&":
                raise TexError("& outside a matrix")
            elif value in "()[]|":
                out = _mo(value, stretchy="false")        # only \left and \right stretch
            else:
                out = _mo({"-": "\u2212", "*": "\u2217"}.get(value, value))
        else:
            out, big = self.command(value)
        return (out, big) if with_big else out

    def command(self, name):
        if name in GREEK:
            ch = GREEK[name]
            normal = name[0].isupper() or name in ("infty", "partial", "nabla", "hbar")
            return (f'<mi mathvariant="normal">{ch}</mi>' if normal else f"<mi>{ch}</mi>"), False
        if name in BIG:
            return _mo(BIG[name], largeop="true"), name != "int" and name != "oint"
        if name in OPERATORS:
            fence = name in ("langle", "rangle", "{", "}", "lvert", "rvert", "vert", "Vert",
                             "lVert", "rVert", "|", "lfloor", "rfloor", "lceil", "rceil")
            return (_mo(OPERATORS[name], stretchy="false") if fence else _mo(OPERATORS[name])), False
        if name in FUNCTIONS:
            return f"<mi>{name}</mi><mo>\u2061</mo>", name in ("lim", "min", "max")
        if name in SPACES:
            return f'<mspace width="{SPACES[name]}"></mspace>', False
        if name in ("frac", "tfrac", "dfrac"):
            return f"<mfrac>{self.argument()}{self.argument()}</mfrac>", False
        if name == "sqrt":
            if self.peek() == ("char", "["):
                self.take()
                index = self.expression(stop=(("char", "]"),))
                self.take()
                return f"<mroot>{self.argument()}{_row(index)}</mroot>", False
            return f"<msqrt>{self.argument()}</msqrt>", False
        if name in ("text", "textrm", "mbox"):
            return f"<mtext>{escape(self.raw_group())}</mtext>", False
        if name in STYLES:
            inner = self.raw_group()
            if re.fullmatch(r"[A-Za-z]+", inner):
                return f'<mi mathvariant="{STYLES[name]}">{escape(inner)}</mi>', False
            sub = _Parser(inner)
            return f'<mstyle mathvariant="{STYLES[name]}">{_row(sub.expression() or [""])}</mstyle>', False
        if name in ACCENTS:
            return (f'<mover accent="true">{self.argument()}{_mo(ACCENTS[name], stretchy="false")}'
                    "</mover>"), False
        if name == "left":
            opening = self.fence()
            items = self.expression(stop=(("cmd", "right"),))
            self.take()
            closing = self.fence()
            return _row([opening, *items, closing]), False
        if name in ("big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr"):
            return self.fence(stretchy="false"), False
        if name == "begin":
            return self.environment(self.raw_group()), False
        return f"<merror><mtext>\\{escape(name)}</mtext></merror>", False

    def fence(self, stretchy="true"):
        kind, value = self.take()
        if kind == "char" and value == ".":
            return "<mo></mo>"
        text = OPERATORS.get(value, value) if kind == "cmd" else value
        return _mo(text, fence="true", stretchy=stretchy)

    def environment(self, name):
        if name not in ENVIRONMENTS:
            raise TexError(f"unknown environment {name}")
        if name == "array":
            self.raw_group()                                # column specification
        rows, cells, current = [], [], []
        while True:
            t = self.peek()
            if t is None:
                raise TexError(f"\\begin{{{name}}} without \\end")
            if t == ("cmd", "end"):
                self.take()
                self.raw_group()
                break
            if t == ("char", "&"):
                self.take()
                cells.append(current)
                current = []
            elif t == ("cmd", "\\"):
                self.take()
                cells.append(current)
                rows.append(cells)
                cells, current = [], []
            else:
                current.append(self.scripted())
        if current or cells:
            cells.append(current)
            rows.append(cells)
        if name == "aligned":
            align = ' columnalign="right left"'
            body = "".join("<mtr>" + "".join(
                f"<mtd>{_row(c) if c else ''}</mtd>" if k % 2 == 0 else
                f"<mtd><mrow><mi></mi>{''.join(c)}</mrow></mtd>"
                for k, c in enumerate(r)) + "</mtr>" for r in rows)
        else:
            align = ' columnalign="left"' if name == "cases" else ""
            body = "".join("<mtr>" + "".join(f"<mtd>{_row(c) if c else ''}</mtd>" for c in r)
                           + "</mtr>" for r in rows)
        table = f"<mtable{align}>{body}</mtable>"
        left, right = ENVIRONMENTS[name]
        if not (left or right):
            return table
        return _row([_mo(left, fence="true") if left else "<mo></mo>", table,
                     _mo(right, fence="true") if right else "<mo></mo>"])


def to_mathml(tex: str, display: bool = False) -> str:
    """MathML for one formula. Errors give a visible <merror> instead of an exception."""
    try:
        p = _Parser(tex)
        items = p.expression()
        body = _row(items) if items else ""
    except TexError as e:
        body = f"<merror><mtext>{escape(str(e))}: {escape(tex)}</mtext></merror>"
    mode = ' display="block"' if display else ""
    return f'<math xmlns="http://www.w3.org/1998/Math/MathML"{mode}>{body}</math>'
