"""Quartic and sextic centrifugal distortion constants from a cubic force field.

To leading order in the ratio of rotational to vibrational energy, the distortion constants follow
from classical mechanics (M. R. Aliev and J. K. G. Watson, in Molecular Spectroscopy: Modern Research,
vol. III (1985)). In the notation of specnu.rovib.polyatomic, each coordinate is displaced by the rotation to

    u_s(J) = -f_s/w_s,   f_s = -2 J.B^(1/2) R_s B^(1/2).J

and the canonical transformations that remove the terms linear in y and p from the classical Hamiltonian leave

    H4 = -1/2 sum_s f_s^2 / w_s
    H6 = 3 J.B^(1/2) U^2 B^(1/2).J + 1/6 sum phi_rst u_r u_s u_t - 1/2 sum_s h_s^2 / w_s,   U = sum_s R_s u_s
    h_s = -du_s/dt - 2 sum_b B_b J_b sum_r zeta^b_rs (w_s/w_r)^(1/2) u_r,

where du/dt is taken along the free rotation, dJ/dt = J x 2BJ. H2 + H4 + H6 is a polynomial in the
components of J. Watson's reduction removes the terms that cannot be found from levels by two more canonical
transformations, with the generators J_x J_y J_z times a constant and times a quadratic form in J.

Representation I^r: z = a, x = b, y = c. The quartic constants carry the minus signs of specnu's
Hamiltonians, the sextic ones are positive there.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

# A polynomial in J_a, J_b, J_c: {(powers of a, b, c): coefficient}


def add(*polys) -> dict:
    out = defaultdict(float)
    for p in polys:
        for k, c in p.items():
            out[k] += c
    return dict(out)


def scale(p: dict, c: float) -> dict:
    return {k: c * v for k, v in p.items()}


def multiply(p: dict, q: dict) -> dict:
    out = defaultdict(float)
    for (a, b, c), x in p.items():
        for (d, e, f), y in q.items():
            out[a + d, b + e, c + f] += x * y
    return dict(out)


def derivative(p: dict, axis: int) -> dict:
    out = {}
    for k, c in p.items():
        if k[axis]:
            e = list(k)
            e[axis] -= 1
            out[tuple(e)] = c * k[axis]
    return out


def bracket(p: dict, q: dict) -> dict:
    """Poisson bracket for body-fixed components, {J_a, J_b} = -J_c: {p, q} = -J.(grad p x grad q)."""
    out = {}
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        cross = add(multiply(derivative(p, b), derivative(q, c)),
                    scale(multiply(derivative(p, c), derivative(q, b)), -1.0))
        e = [0, 0, 0]
        e[a] = 1
        out = add(out, multiply(cross, {tuple(e): -1.0}))
    return out


def evaluate(p: dict, J) -> float:
    return sum(c * J[0] ** k[0] * J[1] ** k[1] * J[2] ** k[2] for k, c in p.items())


def quadratic(m) -> dict:
    """J.m.J"""
    out = defaultdict(float)
    for a in range(3):
        for b in range(3):
            e = [0, 0, 0]
            e[a] += 1
            e[b] += 1
            out[tuple(e)] += float(m[a][b])
    return dict(out)


def rotational_hamiltonian(ff) -> tuple[dict, dict, dict]:
    """(H2, H4, H6) of a `ForceField` as polynomials in J_a, J_b, J_c, in cm-1."""
    n, w = ff.n, ff.omega
    B = np.where(np.isfinite(ff.B), ff.B, 0.0)          # a linear molecule does not turn about a
    if ff.linear:
        B[0] = 0.0
    root = np.sqrt(B)
    H2 = quadratic(np.diag(B))
    F = [-2 * root[:, None] * ff.R[s] * root[None, :] for s in range(n)]
    f = [quadratic(m) for m in F]
    u = [scale(p, -1 / w[s]) for s, p in enumerate(f)]
    H4, H6 = {}, {}
    for s in range(n):
        H4 = add(H4, scale(multiply(f[s], f[s]), -0.5 / w[s]))
    for r in range(n):
        for s in range(n):
            m = 3 * root[:, None] * (ff.R[r] @ np.diag((B > 0).astype(float)) @ ff.R[s]) * root[None, :]
            H6 = add(H6, multiply(quadratic(m), multiply(u[r], u[s])))
            for t in range(n):
                if ff.phi3[r, s, t]:
                    H6 = add(H6, scale(multiply(u[r], multiply(u[s], u[t])), ff.phi3[r, s, t] / 6))
    for s in range(n):
        h = scale(bracket(u[s], H2), -1.0)
        for b in range(3):
            e = [0, 0, 0]
            e[b] = 1
            for r in range(n):
                z = ff.zeta[b, r, s]
                if z and B[b]:
                    h = add(h, multiply({tuple(e): -2 * B[b] * z * np.sqrt(w[s] / w[r])}, u[r]))
        H6 = add(H6, scale(multiply(h, h), -0.5 / w[s]))
    return H2, H4, H6


JJ = {(2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): 1.0}      # J^2
ZZ = {(2, 0, 0): 1.0}                                      # J_z^2
XY = {(0, 2, 0): 1.0, (0, 0, 2): -1.0}                     # J_x^2 - J_y^2
XYZ = {(1, 1, 1): 1.0}


def _power(p, n):
    out = {(0, 0, 0): 1.0}
    for _ in range(n):
        out = multiply(out, p)
    return out


def _product(j, z, d) -> dict:
    return multiply(_power(JJ, j), multiply(_power(ZZ, z), _power(XY, d)))


_RHO = add(JJ, scale(ZZ, -1.0))
_J4 = add(scale(_product(0, 0, 2), 4.0), scale(_power(_RHO, 2), -2.0))                       # J+^4 + J-^4
_J6 = add(scale(_product(0, 0, 3), 8.0), scale(multiply(XY, _power(_RHO, 2)), -6.0))         # J+^6 + J-^6

#: The terms of Watson's reduced Hamiltonians as polynomials (J+^2 + J-^2 = 2 (J_x^2 - J_y^2)).
_TERMS = {
    "A": ({"DJ": scale(_product(2, 0, 0), -1), "DJK": scale(_product(1, 1, 0), -1),
           "DK": scale(_product(0, 2, 0), -1), "dJ": scale(_product(1, 0, 1), -2),
           "dK": scale(_product(0, 1, 1), -2)},
          {"HJ": _product(3, 0, 0), "HJK": _product(2, 1, 0), "HKJ": _product(1, 2, 0),
           "HK": _product(0, 3, 0), "hJ": scale(_product(2, 0, 1), 2), "hJK": scale(_product(1, 1, 1), 2),
           "hK": scale(_product(0, 2, 1), 2)}),
    "S": ({"DJ": scale(_product(2, 0, 0), -1), "DJK": scale(_product(1, 1, 0), -1),
           "DK": scale(_product(0, 2, 0), -1), "d1": scale(_product(1, 0, 1), 2), "d2": _J4},
          {"HJ": _product(3, 0, 0), "HJK": _product(2, 1, 0), "HKJ": _product(1, 2, 0),
           "HK": _product(0, 3, 0), "h1": scale(_product(2, 0, 1), 2), "h2": multiply(JJ, _J4),
           "h3": _J6}),
}


def _monomials(degree: int) -> list:
    return [(a, b, degree - a - b) for a in range(degree + 1) for b in range(degree + 1 - a)]


def _solve(target: dict, terms: list[dict], keys: list) -> np.ndarray:
    M = np.array([[t.get(k, 0.0) for t in terms] for k in keys])
    norm = np.linalg.norm(M, axis=0)
    norm[norm < 1e-12 * norm.max()] = np.inf
    x, *_ = np.linalg.lstsq(M / norm, np.array([target.get(k, 0.0) for k in keys]), rcond=1e-10)
    return x / norm


def reduce(H2: dict, H4: dict, H6: dict, reduction: str = "A") -> dict:
    """Watson's reduced quartic and sextic constants (the units of the input). Quartic terms odd in a
    component of J, which molecules of low symmetry have, are removed by the first transformation too;
    the odd sextic ones change no level in first order and are left out."""
    quartic, sextic = _TERMS[reduction.upper()]
    cubic = [{k: 1.0} for k in _monomials(3)]
    x = _solve(H4, [*quartic.values(), *(bracket(c, H2) for c in cubic)], _monomials(4))
    out = dict(zip(quartic, map(float, x)))
    S3 = {next(iter(c)): -float(v) for c, v in zip(cubic, x[len(quartic):])}
    # exp of the bracket with S3 on H2 + H4, the part of degree 6
    H6 = add(H6, bracket(S3, H4), scale(bracket(S3, bracket(S3, H2)), 0.5))
    S5 = [bracket(multiply(XYZ, q), H2) for q in (JJ, ZZ, XY)]
    even = [k for k in _monomials(6) if not any(e % 2 for e in k)]
    x = _solve(H6, [*sextic.values(), *S5], even)
    out.update(zip(sextic, map(float, x[:len(sextic)])))
    return out


def constants(ff, reduction: str = "A") -> dict:
    """Quartic and sextic constants in cm-1. A linear molecule has DJ and HJ only. A symmetric or
    spherical top uses the S reduction whatever is asked, because the A reduction does not exist there."""
    H2, H4, H6 = rotational_hamiltonian(ff)
    if ff.linear:
        return {"DJ": -H4.get((0, 4, 0), 0.0), "HJ": H6.get((0, 6, 0), 0.0)}
    if reduction.upper() == "A" and abs(ff.B[1] - ff.B[2]) < 1e-5 * ff.B[0]:
        reduction = "S"
    return reduce(H2, H4, H6, reduction)
