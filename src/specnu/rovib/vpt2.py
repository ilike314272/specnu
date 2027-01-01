"""Second-order vibrational perturbation theory (VPT2) from a quartic force field.

The potential in dimensionless normal coordinates y (cm-1):

    V = 1/2 sum omega_r y_r^2 + 1/6 sum phi_rst y_r y_s y_t + 1/24 sum phi_rstu y_r y_s y_t y_u

gives the anharmonicity constants (I. M. Mills 1972; V. Barone, J. Chem. Phys. 122, 014108 (2005))

    x_rr = phi_rrrr/16 - sum_s phi_rrs^2 (8 omega_r^2 - 3 omega_s^2) / (16 omega_s (4 omega_r^2 - omega_s^2))

    x_rs = phi_rrss/4 - sum_t phi_rrt phi_sst / (4 omega_t)
           - sum_t phi_rst^2 omega_t (omega_t^2 - omega_r^2 - omega_s^2) / (2 Delta_rst)
           + (omega_r/omega_s + omega_s/omega_r) sum_a B_a (zeta^a_rs)^2

    Delta_rst = (w_r + w_s + w_t)(w_r - w_s - w_t)(-w_r + w_s - w_t)(-w_r - w_s + w_t)

and E(v) - E(0) from sum omega_r (v_r + 1/2) + sum_(r <= s) x_rs (v_r + 1/2)(v_s + 1/2). These
formulas were checked here, not copied: for a Morse oscillator they give x_11 = -omega_e x_e exactly
(see the tests), and for a triatomic the fundamentals agree with the variational ones of
specnu.rovib.triatomic within a few cm-1 where the surface is weakly anharmonic.

Fermi resonances (|2 w_r - w_s| or |w_r + w_s - w_t| small) make the terms above blow up; they are
flagged, and `deperturbed=True` drops the resonant terms (the "DVPT2" energies), which a 2 x 2
treatment can then couple.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import units


@dataclass
class VPT2:
    omega: np.ndarray                   # harmonic wavenumbers
    x: np.ndarray                       # anharmonicity constants, symmetric
    fermi: list = field(default_factory=list)   # (kind, modes, gap in cm-1)

    @property
    def fundamentals(self) -> np.ndarray:
        n = len(self.omega)
        return np.array([self.omega[r] + 2 * self.x[r, r]
                         + 0.5 * sum(self.x[r, s] for s in range(n) if s != r) for r in range(n)])

    def energy(self, v) -> float:
        """E(v) - E(0) in cm-1 for the quanta v."""
        v = np.asarray(v, float)
        h = v + 0.5
        h0 = np.full_like(v, 0.5)
        term = lambda q: float(self.omega @ q + sum(self.x[r, s] * q[r] * q[s]
                                                     for r in range(len(q)) for s in range(r, len(q))))
        return term(h) - term(h0)


def anharmonic(omega, phi3, phi4, B=None, zeta=None, *, fermi_gap: float = 100.0,
               deperturbed: bool = False) -> VPT2:
    """VPT2 constants from omega (n,), phi3 (n, n, n), phi4 (n, n, n, n) in cm-1, the rotational
    constants B (3,) and Coriolis constants zeta (3, n, n)."""
    w = np.asarray(omega, float)
    n = len(w)
    f3, f4 = np.asarray(phi3, float), np.asarray(phi4, float)
    x = np.zeros((n, n))
    flags = []
    for r in range(n):
        for s in range(n):
            if abs(2 * w[r] - w[s]) < fermi_gap and r != s:
                flags.append(("2w_r = w_s", (r, s), float(2 * w[r] - w[s])))
    for r in range(n):
        for s in range(r + 1, n):
            for t in range(n):
                if t not in (r, s) and abs(w[r] + w[s] - w[t]) < fermi_gap:
                    flags.append(("w_r + w_s = w_t", (r, s, t), float(w[r] + w[s] - w[t])))
    resonant = {(m[1], m[0]) for k, m, _ in flags if k == "2w_r = w_s"}     # (s, r): w_s ~ 2 w_r
    for r in range(n):
        acc = f4[r, r, r, r] / 16
        for s in range(n):
            den = 16 * w[s] * (4 * w[r] ** 2 - w[s] ** 2)
            if deperturbed and (s, r) in resonant:
                # drop the 1/(2w_r - w_s) part: 1/(w_s(4w_r^2 - w_s^2)) = ... keep the regular part
                acc -= f3[r, r, s] ** 2 * (1 / (8 * w[s]) + 1 / (32 * (2 * w[r] + w[s])))
                continue
            acc -= f3[r, r, s] ** 2 * (8 * w[r] ** 2 - 3 * w[s] ** 2) / den
        x[r, r] = acc
    for r in range(n):
        for s in range(r + 1, n):
            acc = f4[r, r, s, s] / 4
            for t in range(n):
                acc -= f3[r, r, t] * f3[s, s, t] / (4 * w[t])
                d = ((w[r] + w[s] + w[t]) * (w[r] - w[s] - w[t]) * (-w[r] + w[s] - w[t])
                     * (-w[r] - w[s] + w[t]))
                if d != 0:
                    acc -= f3[r, s, t] ** 2 * w[t] * (w[t] ** 2 - w[r] ** 2 - w[s] ** 2) / (2 * d)
            if B is not None and zeta is not None:
                acc += (w[r] / w[s] + w[s] / w[r]) * sum(B[a] * zeta[a, r, s] ** 2 for a in range(3))
            x[r, s] = x[s, r] = acc
    return VPT2(w, x, flags)


def derivatives(V, n: int, step: float = 0.02):
    """(Hessian, phi3, phi4) of a function V(y) of n dimensionless normal coordinates by central
    differences: phi3 from differences of the Hessian, phi4 only for the rrss and rrrr elements that
    VPT2 needs. The Hessian's diagonal should be omega."""
    def hess(y0):
        H = np.zeros((n, n))
        for a in range(n):
            for b in range(a, n):
                def v(da, db):
                    y = y0.copy()
                    y[a] += da * step
                    y[b] += db * step
                    return V(y)
                if a == b:
                    H[a, a] = (-v(2, 0) + 16 * v(1, 0) - 30 * v(0, 0) + 16 * v(-1, 0) - v(-2, 0)) / (12 * step ** 2)
                else:
                    H[a, b] = H[b, a] = (v(1, 1) - v(1, -1) - v(-1, 1) + v(-1, -1)) / (4 * step ** 2)
        return H
    zero = np.zeros(n)
    H0 = hess(zero)
    phi3 = np.zeros((n, n, n))
    phi4 = np.zeros((n, n, n, n))
    for t in range(n):
        e = np.zeros(n)
        e[t] = step
        hp, hm = hess(zero + e), hess(zero - e)
        phi3[:, :, t] = (hp - hm) / (2 * step)
        d2 = (hp - 2 * H0 + hm) / step ** 2
        for r in range(n):
            phi4[r, r, t, t] = phi4[t, t, r, r] = d2[r, r]
    # symmetrise phi3 over all index orders
    sym = sum(np.transpose(phi3, p) for p in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]) / 6
    for r in range(n):
        phi4[r, r, r, r] = (hess(zero + step * np.eye(n)[r])[r, r] - 2 * H0[r, r]
                            + hess(zero - step * np.eye(n)[r])[r, r]) / step ** 2
    return H0, sym, phi4


def diatomic(potential, mu: float) -> dict:
    """VPT2 of a diatomic potential V(r) (cm-1, angstrom) for the reduced mass mu (u): omega_e,
    omega_e x_e (= -x_11), and alpha_e = -(6 B_e^2/omega_e)(1 + a1) with Dunham's
    a1 = V''' re / (3 V'')."""
    re = potential.re
    h = 1e-3 * re
    d2 = float(potential.derivative(np.array([re]), 2, h)[0])
    d3 = float(potential.derivative(np.array([re]), 3, h)[0])
    d4 = float(potential.derivative(np.array([re]), 4, 2 * h)[0])
    omega = math.sqrt(2 * units.F * d2 / mu)
    scale = math.sqrt(2 * units.F / (mu * omega))          # dr = scale * y
    res = anharmonic([omega], [[[d3 * scale ** 3]]], [[[[d4 * scale ** 4]]]])
    Be = units.rotational_constant(mu, re)
    a1 = d3 * re / (3 * d2)
    return {"we": omega, "wexe": -res.x[0, 0], "Be": Be, "alpha_e": -6 * Be ** 2 / omega * (1 + a1),
            "x": res}


def triatomic(tri, step: float = 0.02) -> tuple[VPT2, dict]:
    """VPT2 of a specnu.rovib.triatomic.Triatomic from its surface, in rectilinear (Cartesian) normal
    coordinates about the minimum. Returns (VPT2, details: omega, B, zeta, phi3, phi4, modes)."""
    from . import triatomic as T
    q0 = tri.equilibrium_geometry()
    m = tri.mol.masses
    X0 = T.positions(tri.mol, *q0, "bisector")                     # (3 atoms, 3)
    I = sum(m[i] * (X0[i] @ X0[i] * np.eye(3) - np.outer(X0[i], X0[i])) for i in range(3))
    Iw, axes = np.linalg.eigh(I)
    X0 = X0 @ axes                                                  # principal axes

    def valence(X):
        b1, b2 = X[0] - X[1], X[2] - X[1]
        r1, r2 = np.linalg.norm(b1), np.linalg.norm(b2)
        return r1, r2, math.acos(max(-1.0, min(1.0, float(b1 @ b2) / (r1 * r2))))

    def V_cart(X):
        return float(tri.pes(*valence(X.reshape(3, 3))))
    # mass-weighted Hessian, with translations and rotations projected out
    x0 = X0.ravel()
    sm = np.repeat(np.sqrt(m), 3)
    hc = 1e-3
    N = 9
    Hc = np.zeros((N, N))
    for a in range(N):
        for b in range(a, N):
            def v(da, db):
                x = x0.copy()
                x[a] += da * hc
                x[b] += db * hc
                return V_cart(x)
            Hc[a, b] = Hc[b, a] = (v(1, 1) - v(1, -1) - v(-1, 1) + v(-1, -1)) / (4 * hc * hc)
    Hm = Hc / np.outer(sm, sm)
    ext = []
    for k in range(3):
        t = np.zeros((3, 3))
        t[:, k] = 1
        ext.append((t * np.sqrt(m)[:, None]).ravel())
        e = np.zeros(3)
        e[k] = 1
        ext.append((np.cross(e, X0) * np.sqrt(m)[:, None]).ravel())
    Q, _ = np.linalg.qr(np.array(ext).T)          # 9 x 6: a nonlinear molecule has 6 of them
    P = np.eye(N) - Q @ Q.T
    lam, L = np.linalg.eigh(P @ Hm @ P)
    keep = np.argsort(lam)[-3:]
    lam, L = lam[keep], L[:, keep]
    omega = np.sqrt(2 * units.F * lam)
    disp = L / sm[:, None] * np.sqrt(2 * units.F / omega)[None, :]      # Cartesian per unit y

    def V_y(y):
        return V_cart(x0 + disp @ y)
    _, phi3, phi4 = derivatives(V_y, 3, step)
    B = units.F / Iw
    l3 = L.reshape(3, 3, 3)                                          # (atom, xyz, mode)
    zeta = np.zeros((3, 3, 3))
    for r in range(3):
        for s in range(3):
            zeta[:, r, s] = np.cross(l3[:, :, r], l3[:, :, s]).sum(0)
    res = anharmonic(omega, phi3, phi4, B, zeta)
    return res, {"omega": omega, "B": B, "zeta": zeta, "phi3": phi3, "phi4": phi4, "modes": L,
                 "coords": X0, "masses": np.asarray(m)}
