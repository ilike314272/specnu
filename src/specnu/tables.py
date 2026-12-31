"""Tables of levels and lines with filters.

A filter is a text such as ``J<=5 Ka=1 E<100``: conditions that must all hold, separated by spaces,
commas or "and". A condition is a column, one of = != < <= > >=, and a number; ``Ka=0..2`` is a range.
``J`` always works, also where the quantum number is 2J. In the table of lines, ``J'`` is the upper
level and ``J''`` the lower one, and ``dJ`` is upper minus lower.
"""
from __future__ import annotations

import operator
import re

import numpy as np

from .core import units as U
from .session import InputError, spin_weights

_OPS = {"=": operator.eq, "==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le,
        ">": operator.gt, ">=": operator.ge}
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?:/2)?"
_CONDITION = re.compile(rf"""\s*([^\s<>=!,]+?)\s*(<=|>=|!=|==|=|<|>)\s*
                        (?:({_NUMBER})(?:\s*\.\.\s*({_NUMBER}))?|([ef]))(?=[\s,]|$)""", re.X)
_WORDS = {"e": 1.0, "f": -1.0}


def _value(text):
    return float(text[:-2]) / 2 if text.endswith("/2") else float(text)


def select(text, columns) -> np.ndarray:
    """Indices of the rows that satisfy the filter `text`. `columns` maps names to arrays."""
    n = len(next(iter(columns.values())))
    keep, at = np.ones(n, bool), 0
    known = {k.lower(): k for k in columns}
    text = re.sub(r"\band\b|,", " ", text.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
                  .replace("−", "-").replace("″", "''").replace('"', "''").replace("′", "'")
                  .replace("Δ", "d")).strip()
    while at < len(text):
        m = _CONDITION.match(text, at)
        if not m:
            raise InputError(f"This part of the filter is not understood: {text[at:at + 40].strip()}. "
                             "Example: J<=5 Ka=1", "filter")
        name, op, low, high, word = m.groups()
        # exact spelling first: E and e may be different columns
        key = name if name in columns else known.get(name.lower())
        if key is None:
            raise InputError(f"There is no column {name!r}. Columns: {', '.join(columns)}.", "filter")
        column = columns[key]
        if high is not None:
            if op not in ("=", "=="):
                raise InputError(f"Write a range with =, for example {name}=0..2.", "filter")
            keep &= (column >= _value(low)) & (column <= _value(high))
        else:
            keep &= _OPS[op](column, _WORDS[word] if word else _value(low))
        at = m.end()
        while at < len(text) and text[at] == " ":
            at += 1
    return np.flatnonzero(keep)


def _quantum(model, qn, mark=""):
    out = {f"{name}{mark}": qn[:, k] for k, name in enumerate(model.qn_names)}
    if "2J" in model.qn_names:
        out[f"J{mark}"] = qn[:, model.qn_names.index("2J")] / 2
    if "2F" in model.qn_names:
        out[f"F{mark}"] = qn[:, model.qn_names.index("2F")] / 2
    return out


def level_columns(session, result, state) -> dict[str, np.ndarray]:
    """Columns of the level table of one state: quantum numbers, E, and pop for the lower state."""
    if state not in ("ground", "excited"):
        raise InputError("The state must be ground or excited.", "state")
    lower = state == "ground" or session.state["mode"] == "rotational"
    levels = result.lower if lower else result.upper
    out = _quantum(session.model, levels.qn) | {"E": levels.energy}
    if lower:
        p = session.state["params"]
        w = (2 * levels.J + 1) * np.exp(-(levels.energy - levels.energy.min())
                                        / U.kt(p["temperature"], session.state["units"]))
        weights = spin_weights(session.model, p)
        if weights is not None:
            w = w * weights[session.model.spin_class(levels)]
        out["pop"] = w / w.sum()
    return out


def line_columns(session, result) -> dict[str, np.ndarray]:
    """Columns of the line table: nu, int (strongest = 1), both levels, their energies."""
    L, m = result.lines, session.model
    lo, up = result.lower.qn[L.lower], result.upper.qn[L.upper]
    low, high = _quantum(m, lo), _quantum(m, up)
    return ({"nu": L.freq, "int": L.intensity / L.intensity.max(initial=1e-300)}
            | {f"{k}'": v for k, v in high.items()} | {f"{k}''": v for k, v in low.items()}
            | {f"d{k}": high[k] - low[k] for k in low}
            | {"E'": result.upper.energy[L.upper], "E''": result.lower.energy[L.lower]})


def _page(columns, text, sort, descending, offset, limit):
    rows = select(text, columns)
    if sort:
        if sort not in columns:
            raise InputError(f"There is no column {sort!r}.", "sort")
        key = columns[sort][rows]
        rows = rows[np.argsort(-key if descending else key, kind="stable")]
    return len(rows), rows[offset:None if limit is None else offset + limit]


def levels(session, state="ground", *, filter="", sort="", descending=False, offset=0, limit=200,
           result=None) -> dict:
    """One page of the level table: {total, columns, rows} with rows {qn, label, E, pop}."""
    result = session.simulate() if result is None else result
    columns = level_columns(session, result, state)
    total, rows = _page(columns, filter, sort, descending, offset, limit)
    names = session.model.qn_names
    qn = np.column_stack([columns[k][rows] for k in names]).tolist()
    e, pop = columns["E"][rows].tolist(), columns.get("pop")
    pop = [None] * len(rows) if pop is None else pop[rows].tolist()
    return {"total": total, "columns": list(columns), "offset": offset,
            "rows": [{"qn": q, "label": session.model.format_qn(q), "E": a, "pop": p}
                     for q, a, p in zip(qn, e, pop)]}


def lines(session, *, filter="", sort="nu", descending=False, offset=0, limit=200, result=None) -> dict:
    """One page of the line table: {total, columns, rows} with rows {index, freq, intensity, ...}."""
    result = session.simulate() if result is None else result
    columns = line_columns(session, result)
    total, rows = _page(columns, filter, sort, descending, offset, limit)
    L, text = result.lines, session.model.format_qn
    return {"total": total, "columns": list(columns), "offset": offset, "rows": [
        {"index": i, "freq": float(L.freq[i]), "intensity": float(columns["int"][i]),
         "lower": result.lower.qn[L.lower[i]].tolist(), "upper": result.upper.qn[L.upper[i]].tolist(),
         "lower_label": text(result.lower.qn[L.lower[i]]),
         "upper_label": text(result.upper.qn[L.upper[i]]), "E": float(columns["E''"][i])}
        for i in rows.tolist()]}


def to_tsv(table) -> str:
    """A table from :func:`levels` or :func:`lines` as tab-separated text."""
    if not table["rows"]:
        return "\n"
    skip = {"qn", "lower", "upper", "index"}
    names = [k for k in table["rows"][0] if k not in skip and table["rows"][0][k] is not None]
    text = ["\t".join(names)]
    text += ["\t".join(repr(r[k]) if isinstance(r[k], float) else str(r[k]) for k in names)
             for r in table["rows"]]
    return "\n".join(text) + "\n"


__all__ = ["levels", "lines", "select", "to_tsv"]
