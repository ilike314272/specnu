"""How the page sorts models and constants: the family of a model, the group of a constant.

A model may say so itself with an attribute ``family`` (a heading of the model menu), and with
``groups``, a dict from the name of a constant to a heading. Without them the headings follow from
the quantum numbers, the title and the names of the constants, so a new model always finds a place.
"""
from __future__ import annotations

import re

#: Headings of the model menu, in order. Others that models name follow, then "Other models".
FAMILIES = ("Linear molecules", "Symmetric tops", "Asymmetric tops", "Spherical tops",
            "Internal rotation", "Interacting states", "Hyperfine structure",
            "Electric and magnetic fields", "Raman and two-photon", "From a potential", "Atoms")
OTHER = "Other models"


def family(model) -> str:
    """The heading under which the model menu lists a model."""
    own = getattr(model, "family", None)
    if isinstance(own, str) and own:
        return own
    qn, title = set(model.qn_names), model.title.lower()
    if title.startswith("atom"):
        return "Atoms"
    text = f"{model.name} {title}".lower()
    for words, heading in ((("raman", "two-photon"), "Raman and two-photon"),
                           (("variational", "potential"), "From a potential"),
                           (("internal rotation", "internal rotor", "torsion"), "Internal rotation"),
                           (("field", "stark", "zeeman"), "Electric and magnetic fields"),
                           (("hyperfine", "quadrupole"), "Hyperfine structure"),
                           (("interacting", "coupled", "polyad"), "Interacting states")):
        if any(w in text for w in words):
            return heading
    if qn & {"M", "2M"}:
        return "Electric and magnetic fields"
    if qn & {"F", "2F"}:
        return "Hyperfine structure"
    for words, heading in ((("spherical",), "Spherical tops"), (("asymmetric",), "Asymmetric tops"),
                           (("symmetric",), "Symmetric tops"), (("linear", "diatomic"), "Linear molecules")):
        if any(w in title for w in words):
            return heading
    return "Asymmetric tops" if {"Ka", "Kc"} <= qn else OTHER


def order(models) -> list:
    """(model, family) pairs sorted by family; the models of a family keep their order."""
    pairs = [(m, family(m)) for m in models]
    extra = [f for _, f in pairs if f not in FAMILIES and f != OTHER]
    rank = {f: i for i, f in enumerate(dict.fromkeys([*FAMILIES, *extra, OTHER]))}
    return sorted(pairs, key=lambda p: rank[p[1]])


_RULES = (      # names of constants -> heading; the first that matches
    (r"[ABC]|[ABC]e", "Rotation"),
    (r"D|D[JKN]+|d[JKN]|d[12]|Dt", "Quartic distortion"),
    (r"H|H[JKN]+|h[JKN]+|H\dt", "Sextic distortion"),
    (r"L|L[JKN]+|l[JKN]+|l[1-4]", "Octic distortion"),
    (r"e(aa|bb|cc|ab|bc|ac)|gamma.*", "Spin-rotation"),
    (r"(chi|eQq|C)_?.*", "Hyperfine structure"),
    (r"J\d\d", "Coupling of the nuclei"),
    (r"lambda.*|Dss|Ess|Aso|Azt|[opq]D?", "Fine structure and doubling"),
    (r"Azeta|Bzeta|eta|eta[JK]|aD|h[1-4][NK]?|e1|e2[ab]", "Coriolis and Jahn–Teller coupling"),
    (r"muE.*|gB.*", "Field"),
)


def constant_group(model, constant) -> str:
    """The heading under which the page lists a constant."""
    own = getattr(constant, "group", "") or (getattr(model, "groups", None) or {}).get(constant.name)
    if own:
        return own
    name, names = constant.name, {c.name for c in model.constants}
    if {"G1", "G2"} <= names:           # the same constants of several states: A1, B1, A2, B2
        if m := re.fullmatch(r"[A-Za-z]+([1-9])", name):
            return "Transition moments" if name.startswith("HW") else f"State {m[1]}"
        if name not in ("states", "HWQ"):
            return "Coupling of the states"
    if m := re.fullmatch(r"(?:2I|chi_.*|eQq|C|C_.*)_(\d)", name):
        return f"Nucleus {m[1]}"
    if constant.kind == "count":
        return "Settings"
    if constant.kind == "dipole":
        return "Transition moments"
    if re.fullmatch(r"[a-zA-Z]+2-[a-zA-Z]+", name):
        return "State 2 minus state 1"
    if "states" in names and re.fullmatch(r"dE|G[abc]|a[abc]", name):
        return "Coupling of the states"
    if re.fullmatch(r"m_[A-Z]", name):
        return "Masses"
    if "v max" in names or "n_r" in names:      # variational: constants of the potential
        return "Rotation" if name == "Be" else "Potential"
    if name in ("h1", "h2", "h3") and not {"eta", "e1"} & names:
        return "Sextic distortion"              # of the S reduction
    return next((heading for rule, heading in _RULES if re.fullmatch(rule, name)), "Other constants")


__all__ = ["FAMILIES", "constant_group", "family", "order"]
