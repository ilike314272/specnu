"""The numbers behind the diagrams of the page: energy levels, branches (Fortrat diagram),
Loomis-Wood plots and the difference between a measured and the simulated spectrum.

A *series* is a set of lines that differ only in J: the same change of J, and the same other
quantum numbers in both levels, such as the R branch of Ka = 1 <- 0 with Ka + Kc = J in the lower
level. Where N is a good quantum number it takes the place of J.
"""
from __future__ import annotations

import math

import numpy as np

from .core import profile as P
from .core import units as U
from .models import get_model
from .session import InputError, spin_weights

MAX_LEVELS, MAX_LINES, MAX_SERIES, MAX_ROWS = 6000, 20_000, 400, 200
LETTERS = {-4: "M", -3: "N", -2: "O", -1: "P", 0: "Q", 1: "R", 2: "S", 3: "T", 4: "U"}
_GROUPS = ("Ka", "K", "k", "State", "v", "v1", "C", "Sym", "e/f", "Kc")


def _axes(model, levels) -> dict[str, np.ndarray]:
    """What levels can be plotted against: N or J, and F."""
    names, qn, out = model.qn_names, levels.qn, {}
    if "N" in names:
        out["N"] = qn[:, names.index("N")].astype(float)
    out["J"] = (qn[:, names.index("J")].astype(float) if "J" in names
                else qn[:, names.index("2J")] / 2 if "2J" in names else np.asarray(levels.rotational_J, float))
    if "2F" in names:
        out["F"] = qn[:, names.index("2F")] / 2
    return out


def slope(x, energy) -> float:
    """B of the lowest level at each x: the least-squares slope against x(x+1)."""
    if not len(x):
        return 0.0
    at, inverse = np.unique(x, return_inverse=True)
    low = np.full(len(at), np.inf)
    np.minimum.at(low, inverse, energy)
    u = at * (at + 1)
    return float(np.polyfit(u, low, 1)[0]) if len(at) > 2 else 0.0     # two points say nothing


def levels(session) -> dict:
    """The levels of the current band for an energy-level diagram: one entry per state, with the
    energy, the axes J, N or F, the quantum numbers, the label and the relative population."""
    r, st, model = session.simulate(), session.state, session.model
    names = list(model.qn_names)
    groups = [n for n in names if n not in ("J", "N", "2J", "2F")]
    first = next((n for n in _GROUPS if n in groups), groups[0] if groups else "")
    states, rotor = [], not getattr(model, "complete", False)       # an atom does not rotate
    for name, lv in (("ground", r.lower),) + ((("excited", r.upper),) if st["mode"] == "electronic" else ()):
        axes = _axes(model, lv)
        x = next(iter(axes.values()))
        keep = np.arange(len(lv))
        if len(lv) > MAX_LEVELS:        # the lowest J, complete
            ordered = np.sort(x)
            keep = np.flatnonzero(x < ordered[MAX_LEVELS])
            if not len(keep):
                keep = np.sort(np.argsort(lv.energy, kind="stable")[:MAX_LEVELS])
        doc = {"state": name, "total": len(lv), "qn": lv.qn[keep].tolist(), "E": lv.energy[keep].tolist(),
               "label": [model.format_qn(q) for q in lv.qn[keep].tolist()],
               "axes": {k: v[keep].tolist() for k, v in axes.items()},
               "B": {k: slope(v[keep], lv.energy[keep]) if rotor else 0.0 for k, v in axes.items()}, "pop": None}
        if name == "ground" and len(keep):
            p = st["params"]
            e = lv.energy[keep] - lv.energy.min()
            w = (2 * lv.J[keep] + 1) * np.exp(-e / U.kt(p["temperature"], st["units"]))
            weights = spin_weights(model, p)
            if weights is not None:
                w = w * np.asarray(weights)[model.spin_class(lv)[keep]]
            doc["pop"] = (w / w.max(initial=0)).tolist() if w.max(initial=0) > 0 else None
        states.append(doc)
    return {"names": names, "groups": groups, "group": first, "states": states}


# ---- series ------------------------------------------------------------------------------------

def _ladder(model, levels):
    """(x, names, values): the rung of each level, and the quantum numbers that stay the same along
    a ladder of rising J. Those that grow with J are replaced by their difference from it."""
    names, qn = list(model.qn_names), levels.qn
    run = "N" if "N" in names else "J" if "J" in names else "2J" if "2J" in names else None
    x = (np.asarray(levels.rotational_J, float) if run is None
         else qn[:, names.index(run)] / (2 if run == "2J" else 1))
    twice = np.rint(2 * x).astype(np.int64)
    j2 = (qn[:, names.index("2J")].astype(np.int64) if "2J" in names
          else 2 * qn[:, names.index("J")].astype(np.int64) if "J" in names else twice)
    kept, cols = [], []
    for k, name in enumerate(names):
        if name == run:
            continue
        v = qn[:, k].astype(np.int64)
        if name == "Kc" and "Ka" in names:
            v = qn[:, names.index("Ka")] + v - twice // 2
        elif name == "2J":
            v = v - twice
        elif name in ("2F", "2F1", "2F2"):
            v = v - j2
        kept.append(name)
        cols.append(v)
    return x, kept, np.column_stack(cols) if cols else np.empty((len(x), 0), np.int64), run


def _offset(name, run, twice):
    """'J=N+1/2' for the value 1 of 2J - 2N."""
    half = f"{abs(twice)}/2" if twice % 2 else f"{abs(twice) // 2}"
    return f"{name}={run}" + (f"{'+' if twice > 0 else '−'}{half}" if twice else "")


def _describe(names, values, varies, run):
    """The quantum numbers of a ladder in words, leaving out those that are always the same."""
    out = []
    for n, v, on in zip(names, values, varies):
        if not on:
            continue
        if n == "Kc" and "Ka" in names:
            if values[names.index("Ka")]:
                out.append(f"Ka+Kc={run}" + ("+1" if v else ""))
        elif n == "2J":
            out.append(_offset("J", run, v))
        elif n in ("2F", "2F1", "2F2"):
            out.append(_offset(n[1:], "J", v))
        elif n == "e/f":
            out.append("e" if v > 0 else "f")
        elif n in ("2M", "2K"):
            out.append(f"{n[1:]}={v / 2:g}")
        else:
            out.append(f"{n}={v}")
    return " ".join(out)


def _series(session, bands=None):
    """Every line of the spectrum with its series. Returns (spectrum, x, key index, list of series),
    the strongest series first."""
    s = session
    q, title = s.spectrum(bands), {b["id"]: b for b in s.band_list()}
    x, which, entries = np.zeros(len(q)), np.zeros(len(q), np.int64), []
    for k, (bid, r) in enumerate(q.results):
        mine = np.flatnonzero(q.band == k)
        if not len(mine):
            continue
        model, i = get_model(title[bid]["model"]), q.index[mine]
        lo, up = r.lines.lower[i], r.lines.upper[i]
        xl, names, vl, run = _ladder(model, r.lower)
        xu, _, vu, _ = _ladder(model, r.upper)
        x[mine] = xl[lo]
        dj = np.rint(xu[up] - xl[lo]).astype(np.int64)
        rows = np.column_stack([dj, vu[up], vl[lo]])
        found, inverse = np.unique(rows, axis=0, return_inverse=True)
        which[mine] = len(entries) + inverse.ravel()
        n = len(names)
        varies = [len(vl) > 0 and (np.ptp(vl[:, c]) > 0 or np.ptp(vu[:, c]) > 0
                                   or vl[0, c] != vu[0, c]) for c in range(n)]
        several = len(title) > 1
        for row in found.tolist():
            d, u, v = row[0], row[1:1 + n], row[1 + n:]
            a, b = (_describe(names, z, varies, "J" if run in (None, "2J") else run) for z in (u, v))
            letter = LETTERS.get(d, f"Δ{d:+d}")
            text = f"{letter} branch" + (f", {a}" if a == b and a else f", {a or '0'} ← {b or '0'}" if a or b else "")
            entries.append({"key": "|".join([bid, *map(str, row)]), "band": bid, "branch": letter, "dJ": d,
                            "label": text + (f", {title[bid]['title']}" if several else ""),
                            "axis": "N" if run == "N" else "J"})
    strength = np.bincount(which, q.intensity, len(entries)) if len(q) else np.zeros(0)
    count = np.bincount(which, minlength=len(entries)) if len(q) else np.zeros(0, int)
    order = np.argsort(-strength, kind="stable")
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    for e, a, n in zip(entries, strength.tolist(), count.tolist()):
        e |= {"strength": a, "n": int(n)}
    return q, x, rank[which] if len(q) else which, [entries[i] for i in order]


def fortrat(session, bands=None) -> dict:
    """Position against J'' of every line, for a Fortrat diagram."""
    q, x, which, series = _series(session, bands)
    keep = np.arange(len(q))
    if len(q) > MAX_LINES:
        keep = np.sort(np.argpartition(-q.intensity, MAX_LINES)[:MAX_LINES])
    top = float(q.intensity.max(initial=0)) or 1.0
    return {"total": len(q), "series": series[:MAX_SERIES], "n_series": len(series),
            "freq": q.freq[keep].tolist(), "x": x[keep].tolist(), "series_of": which[keep].tolist(),
            "branch": [series[k]["dJ"] for k in which[keep].tolist()], "axis": series[0]["axis"] if series else "J",
            "intensity": (q.intensity[keep] / top).tolist()}


def _default_width(freq, hw) -> float:
    gap = np.abs(np.diff(freq))
    gap = gap[gap > 0]
    w = max(0.4 * float(np.median(gap)) if len(gap) else 0.0, 25 * hw)
    digits = 1 - math.floor(math.log10(w)) if w > 0 else 0
    return round(w, digits) or 1.0


def loomis_wood(session, series="", width=None, bins=400, first=0, count=40, bands=None) -> dict:
    """A Loomis-Wood plot: for every line of a series, by rising J, the spectrum of the current data
    set (the simulation if there is none) within `width` of the calculated position. `first` and
    `count` choose the rows that come with a trace. An unknown series gives the strongest one."""
    s = session
    if width is not None and not width > 0:
        raise InputError("The width must be above 0.", "width")
    q, x, which, entries = _series(s, bands)
    doc = {"series": entries[:MAX_SERIES], "n_series": len(entries), "chosen": None, "rows": [],
           "width": width or 1.0, "data": s.current_data, "first": 0}
    if not entries:
        return doc
    k = next((i for i, e in enumerate(entries) if e["key"] == series), 0)
    at = np.flatnonzero(which == k)
    at = at[np.argsort(x[at], kind="stable")][:MAX_ROWS]
    bid, axis = entries[k]["band"], entries[k]["axis"]
    hw = P.hwhm(s.state["params"]["doppler"], float(np.min(q.lorentz)) if len(q) else 0.0)
    W = float(width) if width else _default_width(q.freq[at], hw)
    b = next(b for b in s.bands() if b.id == bid)
    done = {(tuple(a["lower"]), tuple(a["upper"])): a for a in b.assignments}
    d = next((d for d in s.datasets if d.id == s.current_data), None)
    first = min(max(0, first), max(0, len(at) - 1))
    top, rows = float(q.intensity.max()), []
    for n, i in enumerate(at.tolist()):
        line = s._line(q, i)
        a = done.get((tuple(line["lower"]), tuple(line["upper"])))
        f = line["freq"]
        row = {"J": float(x[i]), "axis": axis, **line, "intensity": line["intensity"] / top,
               "assigned": None if a is None else {"id": a["id"], "observed": a["observed"], "active": a["active"]}}
        if first <= n < first + count:
            lo, hi = f - W, f + W
            if d is not None:
                from .server import _with_neighbours
                xs, low, high = (np.asarray(v) for v in _with_neighbours(d, lo, hi, bins))
            else:
                low, high = s.trace(lo, hi, bins, bands)
                xs = lo + (np.arange(bins) + 0.5) * 2 * W / bins
            row["trace"] = {"x": (xs - f).tolist(), "min": low.tolist(), "max": high.tolist()}
            j, m = np.searchsorted(q.freq, [lo, hi])
            near = j + np.argsort(-q.intensity[j:m], kind="stable")[:30]
            row["lines"] = {"x": (q.freq[near] - f).tolist(), "intensity": (q.intensity[near] / top).tolist()}
        rows.append(row)
    return doc | {"chosen": entries[k]["key"], "width": W, "rows": rows, "first": first}


# ---- difference between the measured and the simulated spectrum ----------------------------------

def difference(session, bands=None):
    """(x, y, info): measured minus scaled simulation at the points of the current data set, or None
    without data. The scale and a constant baseline follow from linear least squares over the whole
    data set, so that they do not change while the plot moves."""
    s = session
    d = next((d for d in s.datasets if d.id == s.current_data), None)
    if d is None or len(d.x) < 3:
        return None
    key = (s.revision, d.id)
    kept = getattr(s, "_difference", None)
    if kept is not None and kept[0] == key:
        return kept[1]
    q, doppler = s.spectrum(bands), s.state["params"]["doppler"]
    lo, hi = float(d.x[0]), float(d.x[-1])
    least = P.hwhm(doppler, float(np.min(q.lorentz))) if len(q) else hi - lo
    want = (hi - lo) / (least / 4) + 2
    n = int(min(max(want, 2), 4_000_000))
    if len(q) and hi > lo:
        y = P.synthesize(lo, (hi - lo) / (n - 1), n, q.freq, q.intensity, doppler, q.lorentz)
        y = np.interp(d.x, np.linspace(lo, hi, n), y)
    else:
        y = np.zeros(len(d.x))
    top = float(y.max(initial=0)) or 1.0
    u = y / top
    spread = float(((u - u.mean()) ** 2).sum())
    scale = max(0.0, float(((u - u.mean()) * (d.y - d.y.mean())).sum()) / spread) if spread > 0 else 0.0
    base = float(d.y.mean() - scale * u.mean())
    rest = d.y - scale * u - base
    out = d.x, rest, {"scale": scale / top, "baseline": base, "rms": float(np.sqrt(np.mean(rest ** 2))),
                      "coarse": want > 4_000_000}
    s._difference = (key, out)
    return out


__all__ = ["difference", "fortrat", "levels", "loomis_wood", "slope"]
