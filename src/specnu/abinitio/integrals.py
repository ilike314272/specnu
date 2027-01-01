"""Gaussian integrals by the McMurchie-Davidson scheme (numpy version).

References: L. E. McMurchie and E. R. Davidson, J. Comp. Phys. 26 (1978) 218; T. Helgaker,
P. Jørgensen and J. Olsen, *Molecular Electronic-Structure Theory* (Wiley, 2000), ch. 9.

**Hermite expansion.** The product of two Cartesian Gaussians on centres A and B with exponents
$a, b$ is a Gaussian on $P = (aA + bB)/p$, $p = a + b$, times $K_{AB} = e^{-\\mu |AB|^2}$,
$\\mu = ab/p$. Along x it is expanded in Hermite Gaussians $\\Lambda_t$:
$x_A^i x_B^j e^{\\dots} = K \\sum_t E^{ij}_t \\Lambda_t$, with the recursion
$E^{i+1,j}_t = \\frac{1}{2p} E^{ij}_{t-1} + X_{PA} E^{ij}_t + (t+1) E^{ij}_{t+1}$ (and the same
in $j$ with $X_{PB}$).

**Integrals.** Overlap $S = E^{ij}_0 E^{kl}_0 E^{mn}_0 (\\pi/p)^{3/2}$; kinetic energy from
overlaps with $j \\pm 2$; nuclear attraction
$V = -Z_C \\frac{2\\pi}{p} \\sum_{tuv} E_t E_u E_v R_{tuv}(p, \\mathbf{R}_{PC})$; electron
repulsion
$$ (ab|cd) = \\frac{2\\pi^{5/2}}{pq\\sqrt{p+q}} \\sum_{tuv} E^{ab}_{tuv}
   \\sum_{\\tau\\nu\\phi} (-1)^{\\tau+\\nu+\\phi} E^{cd}_{\\tau\\nu\\phi}
   R_{t+\\tau,u+\\nu,v+\\phi}(\\alpha, \\mathbf{R}_{PQ}), \\quad \\alpha = \\frac{pq}{p+q}. $$
The Hermite Coulomb integrals come from $R^n_{000} = (-2\\alpha)^n F_n(\\alpha R^2)$ and
$R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X R^{n+1}_{tuv}$ (same in u, v), with the Boys function
$F_n(T) = \\int_0^1 s^{2n} e^{-Ts^2} ds$.

**Derivatives.** Moving the centre of a Cartesian Gaussian:
$\\partial/\\partial A_x\\, x_A^{l} e^{-a x_A^2} = 2a\\, x_A^{l+1} e^{\\dots} - l\\, x_A^{l-1} e^{\\dots}$.
A derivative integral is therefore a combination of ordinary integrals over a shell with
$l+1$ (coefficients times $2a$) and one with $l-1$. ``RawShell`` carries such shells.

The functions here work on whole classes of shell pairs at once so that numpy does the loops.
The compiled kernel in ``native/`` computes the same numbers shell quartet by shell quartet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import erf

from .basis import cart_components, cart_norms

# ---------------------------------------------------------------------------- Boys function

T_SWITCH = 30.0      # series below, erf and upward recursion above


def boys(nmax: int, t) -> np.ndarray:
    """F_n(T) for n = 0..nmax; result shape (nmax+1,) + shape of T.

    For T < 30 the series $F_m(T) = e^{-T}\\sum_k (2T)^k / [(2m+1)(2m+3)\\cdots(2m+2k+1)]$ gives
    $F_{nmax}$, then downward recursion $F_{n-1} = (2T F_n + e^{-T})/(2n-1)$. For larger T,
    $F_0 = \\frac12\\sqrt{\\pi/T}\\,\\mathrm{erf}(\\sqrt T)$ and upward recursion
    $F_{n+1} = [(2n+1)F_n - e^{-T}]/(2T)$, which is stable there.
    """
    t = np.asarray(t, float)
    out = np.empty((nmax + 1,) + t.shape)
    small = t < T_SWITCH
    if small.any():
        ts = t[small]
        e = np.exp(-ts)
        term = np.full(ts.shape, 1.0 / (2 * nmax + 1))
        total = term.copy()
        k = 0
        while True:
            k += 1
            term = term * (2.0 * ts) / (2 * nmax + 2 * k + 1)
            total += term
            if (term <= 1e-17 * total).all():
                break
        f = total * e
        out[nmax][small] = f
        for n in range(nmax, 0, -1):
            f = (2.0 * ts * f + e) / (2 * n - 1)
            out[n - 1][small] = f
    big = ~small
    if big.any():
        tb = t[big]
        e = np.exp(-tb)
        f = 0.5 * np.sqrt(math.pi / tb) * erf(np.sqrt(tb))
        out[0][big] = f
        for n in range(nmax):
            f = ((2 * n + 1) * f - e) / (2.0 * tb)
            out[n + 1][big] = f
    return out


# ---------------------------------------------------------------------------- Hermite helpers

@lru_cache(maxsize=None)
def hermite_index(L: int):
    """(list of (t,u,v) with t+u+v <= L, dict (t,u,v) -> position)."""
    tuv = [(t, u, v) for n in range(L + 1) for t in range(n, -1, -1)
           for u in range(n - t, -1, -1) for v in [n - t - u]]
    return tuv, {x: i for i, x in enumerate(tuv)}


@lru_cache(maxsize=None)
def _r_plan(L: int):
    """Index arrays for building R^n from R^{n+1} on the flat (t,u,v) list of order L."""
    tuv, pos = hermite_index(L)
    plans = []
    for n in range(L - 1, -1, -1):
        m = L - n
        tgt, a, b, coef, axis = [], [], [], [], []
        for (t, u, v) in tuv[1:len(hermite_index(m)[0])]:
            if v > 0:
                tgt.append(pos[(t, u, v)]), a.append(pos[(t, u, v - 1)]), axis.append(2)
                b.append(pos[(t, u, v - 2)] if v > 1 else 0), coef.append(v - 1)
            elif u > 0:
                tgt.append(pos[(t, u, 0)]), a.append(pos[(t, u - 1, 0)]), axis.append(1)
                b.append(pos[(t, u - 2, 0)] if u > 1 else 0), coef.append(u - 1)
            else:
                tgt.append(pos[(t, 0, 0)]), a.append(pos[(t - 1, 0, 0)]), axis.append(0)
                b.append(pos[(t - 2, 0, 0)] if t > 1 else 0), coef.append(t - 1)
        plans.append((n, np.array(tgt), np.array(a), np.array(b), np.array(coef, float)[:, None],
                      np.array(axis)))
    return plans


def hermite_r(L: int, alpha, xyz) -> np.ndarray:
    """R_{tuv}(alpha, R) for all t+u+v <= L. alpha has shape S, xyz shape S + (3,).
    Returns (n_tuv,) + S in the order of ``hermite_index(L)``."""
    alpha = np.asarray(alpha, float)
    shape = alpha.shape
    a = alpha.ravel()
    x = np.asarray(xyz, float).reshape(-1, 3)
    f = boys(L, a * (x * x).sum(1))
    ntuv = len(hermite_index(L)[0])
    # r[k] holds R^n for the current n; entries beyond the size of level n are unused.
    r = np.zeros((ntuv, a.size))
    r[0] = (-2.0 * a) ** L * f[L]
    xt = x.T
    for n, tgt, ia, ib, coef, axis in _r_plan(L):
        new = np.empty((len(tgt) + 1, a.size))
        new[0] = (-2.0 * a) ** n * f[n]
        new[1:] = coef * r[ib] + xt[axis] * r[ia]
        r[:len(new)] = new
    return r.reshape((ntuv,) + shape)


def hermite_e(imax: int, jmax: int, p, xpa, xpb) -> np.ndarray:
    """E^{ij}_t for i <= imax, j <= jmax, t <= i+j; shape S + (imax+1, jmax+1, imax+jmax+1)."""
    p = np.asarray(p, float)
    e = np.zeros(p.shape + (imax + 1, jmax + 1, imax + jmax + 2))
    e[..., 0, 0, 0] = 1.0
    h = 0.5 / p
    for i in range(imax):
        for t in range(i + 2):
            v = xpa * e[..., i, 0, t] + (t + 1) * e[..., i, 0, t + 1]
            if t:
                v = v + h * e[..., i, 0, t - 1]
            e[..., i + 1, 0, t] = v
    for j in range(jmax):
        for i in range(imax + 1):
            for t in range(i + j + 2):
                v = xpb * e[..., i, j, t] + (t + 1) * e[..., i, j, t + 1]
                if t:
                    v = v + h * e[..., i, j, t - 1]
                e[..., i, j + 1, t] = v
    return e[..., :imax + jmax + 1]


# ---------------------------------------------------------------------------- shells

@dataclass(frozen=True)
class RawShell:
    """A shell for the integral code: angular momentum, exponents, coefficients (primitive
    and contraction normalisation included), centre, and a factor per Cartesian component."""
    l: int
    exps: np.ndarray
    coefs: np.ndarray
    center: np.ndarray
    scale: np.ndarray


def raw(shell) -> RawShell:
    return RawShell(shell.l, shell.exps, shell.coefs, shell.center, cart_norms(shell.l))


def raised(shell) -> RawShell:
    """x^(l+1) shell with coefficients 2a c (no component normalisation)."""
    return RawShell(shell.l + 1, shell.exps, 2.0 * shell.exps * shell.coefs, shell.center,
                    np.ones((shell.l + 2) * (shell.l + 3) // 2))


def lowered(shell) -> RawShell | None:
    if shell.l == 0:
        return None
    return RawShell(shell.l - 1, shell.exps, shell.coefs, shell.center,
                    np.ones(shell.l * (shell.l + 1) // 2))


@lru_cache(maxsize=None)
def derivative_maps(l: int):
    """Matrices (3, ncart(l), ncart(l+1)) and (3, ncart(l), ncart(l-1)) such that
    d/dA_k of the normalised component i = sum_j Mp[k,i,j] raised_j + Mm[k,i,j] lowered_j."""
    comps = cart_components(l)
    up = {c: i for i, c in enumerate(cart_components(l + 1))}
    down = {c: i for i, c in enumerate(cart_components(l - 1))} if l else {}
    norm = cart_norms(l)
    mp = np.zeros((3, len(comps), len(up)))
    mm = np.zeros((3, len(comps), max(len(down), 1)))
    for i, c in enumerate(comps):
        for k in range(3):
            cu = list(c)
            cu[k] += 1
            mp[k, i, up[tuple(cu)]] = norm[i]
            if c[k]:
                cd = list(c)
                cd[k] -= 1
                mm[k, i, down[tuple(cd)]] = -c[k] * norm[i]
    return mp, mm


def _e3(la, lb, ex, ey, ez):
    """Combine 1-D Hermite coefficients to E[..., ca, cb, h] over the (t,u,v) list of la+lb."""
    tuv, pos = hermite_index(la + lb)
    ca, cb = cart_components(la), cart_components(lb)
    out = np.zeros(ex.shape[:-3] + (len(ca), len(cb), len(tuv)))
    for i, a in enumerate(ca):
        for j, b in enumerate(cb):
            for t in range(a[0] + b[0] + 1):
                xt = ex[..., a[0], b[0], t]
                for u in range(a[1] + b[1] + 1):
                    xu = xt * ey[..., a[1], b[1], u]
                    for v in range(a[2] + b[2] + 1):
                        out[..., i, j, pos[(t, u, v)]] = xu * ez[..., a[2], b[2], v]
    return out


class PairBatch:
    """Primitive-pair data of several shell pairs with the same (la, lb, na, nb)."""

    def __init__(self, pairs: list[tuple[RawShell, RawShell]]):
        a0, b0 = pairs[0]
        self.la, self.lb = a0.l, b0.l
        A = np.array([a.center for a, _ in pairs])[:, None, None, :]
        B = np.array([b.center for _, b in pairs])[:, None, None, :]
        ea = np.array([a.exps for a, _ in pairs])[:, :, None]
        eb = np.array([b.exps for _, b in pairs])[:, None, :]
        ca = np.array([a.coefs for a, _ in pairs])[:, :, None]
        cb = np.array([b.coefs for _, b in pairs])[:, None, :]
        p = ea + eb
        P = (ea[..., None] * A + eb[..., None] * B) / p[..., None]
        ab = A - B
        k = np.exp(-ea * eb / p * (ab * ab).sum(-1)) * ca * cb
        n = len(pairs)
        self.p = p.reshape(n, -1)
        self.P = P.reshape(n, -1, 3)
        pa = (P - A).reshape(n, -1, 3)
        pb = (P - B).reshape(n, -1, 3)
        ex, ey, ez = (hermite_e(self.la, self.lb, self.p, pa[..., i], pb[..., i])
                      for i in range(3))
        e = _e3(self.la, self.lb, ex, ey, ez) * k.reshape(n, -1)[..., None, None, None]
        sa = np.array([a.scale for a, _ in pairs])
        sb = np.array([b.scale for _, b in pairs])
        self.E = e * sa[:, None, :, None, None] * sb[:, None, None, :, None]
        self.n = n


def eri_batch(x: PairBatch, y: PairBatch, limit: int = 4_000_000) -> np.ndarray:
    """(ab|cd) for every pair in x with every pair in y: [nx, ca, cb, ny, cc, cd]."""
    L1, L2 = x.la + x.lb, y.la + y.lb
    tuv1, _ = hermite_index(L1)
    tuv2, _ = hermite_index(L2)
    _, pos = hermite_index(L1 + L2)
    idx = np.array([[pos[(a[0] + b[0], a[1] + b[1], a[2] + b[2])] for b in tuv2] for a in tuv1])
    sign = np.array([(-1.0) ** sum(b) for b in tuv2])
    ey = y.E * sign
    npp, nqq = x.p.shape[1], y.p.shape[1]
    out = np.empty((x.n, x.E.shape[2], x.E.shape[3], y.n, y.E.shape[2], y.E.shape[3]))
    per = len(tuv1) * len(tuv2) * npp * nqq
    step = max(1, limit // max(per * y.n, 1))
    for s in range(0, x.n, step):
        sl = slice(s, s + step)
        p = x.p[sl, :, None, None]
        q = y.p[None, None]
        alpha = p * q / (p + q)
        pq = x.P[sl, :, None, None, :] - y.P[None, None]
        pref = 2.0 * math.pi ** 2.5 / (p * q * np.sqrt(p + q))
        r = hermite_r(L1 + L2, alpha, pq) * pref
        g = r[idx]                                  # [h1, h2, x, P, y, Q]
        out[sl] = np.einsum("xPabh,yQcdg,hgxPyQ->xabycd", x.E[sl], ey, g, optimize=True)
    return out


# ---------------------------------------------------------------------------- one-electron

def _pair_1d(la, lb, a, b, A, B, extra=0):
    """Per primitive pair: p, P, K (with coefficients) and Ex, Ey, Ez up to lb+extra."""
    ea, eb = a[:, None], b[None, :]
    p = ea + eb
    P = (ea[..., None] * A + eb[..., None] * B) / p[..., None]
    k = np.exp(-ea * eb / p * ((A - B) ** 2).sum())
    es = [hermite_e(la, lb + extra, p, P[..., i] - A[i], P[..., i] - B[i]) for i in range(3)]
    return p, P, k, es


def one_electron_block(sa: RawShell, sb: RawShell, kind: str, charges=None, origin=None):
    """Integrals between two raw shells: kind = 'S', 'T', 'V' or 'D' (dipole, 3 blocks).
    For 'V', `charges` is a list of (Z, position); for 'D', `origin` is the origin."""
    la, lb = sa.l, sb.l
    extra = 2 if kind == "T" else 1 if kind == "D" else 0
    p, P, k, (ex, ey, ez) = _pair_1d(la, lb, sa.exps, sb.exps, sa.center, sb.center, extra)
    c = sa.coefs[:, None] * sb.coefs[None, :] * k
    ca, cb = cart_components(la), cart_components(lb)
    scale = sa.scale[:, None] * sb.scale[None, :]
    if kind == "S":
        f = (math.pi / p) ** 1.5 * c
        out = np.array([[(f * ex[..., a[0], b[0], 0] * ey[..., a[1], b[1], 0] *
                          ez[..., a[2], b[2], 0]).sum() for b in cb] for a in ca])
        return out * scale
    if kind == "T":
        s1 = np.sqrt(math.pi / p)
        e = (ex, ey, ez)
        bexp = sb.exps[None, :]

        def s(d, i, j):
            return e[d][..., i, j, 0] * s1 if j >= 0 else 0.0

        def t(d, i, j):
            return (-2 * bexp ** 2 * s(d, i, j + 2) + bexp * (2 * j + 1) * s(d, i, j)
                    - 0.5 * j * (j - 1) * s(d, i, j - 2))
        out = np.empty((len(ca), len(cb)))
        for i, a in enumerate(ca):
            for j, b in enumerate(cb):
                sx, sy, sz = (s(d, a[d], b[d]) for d in range(3))
                tx, ty, tz = (t(d, a[d], b[d]) for d in range(3))
                out[i, j] = (c * (tx * sy * sz + sx * ty * sz + sx * sy * tz)).sum()
        return out * scale
    if kind == "D":
        s1 = np.sqrt(math.pi / p)
        e = (ex, ey, ez)
        out = np.empty((3, len(ca), len(cb)))
        for i, a in enumerate(ca):
            for j, b in enumerate(cb):
                s0 = [e[d][..., a[d], b[d], 0] * s1 for d in range(3)]
                for d in range(3):
                    m1 = (e[d][..., a[d], b[d], 1] + (P[..., d] - origin[d]) *
                          e[d][..., a[d], b[d], 0]) * s1
                    prod = m1 * s0[(d + 1) % 3] * s0[(d + 2) % 3]
                    out[d, i, j] = (c * prod).sum()
        return out * scale
    if kind == "V":
        L = la + lb
        e3 = _e3(la, lb, ex, ey, ez)                     # [pa, pb, ca, cb, h]
        out = np.zeros((len(ca), len(cb)))
        for z, rc in charges:
            r = hermite_r(L, p, P - rc)                  # [h, pa, pb]
            out -= z * np.einsum("ijabh,hij,ij->ab", e3, r, c * 2 * math.pi / p)
        return out * scale
    raise ValueError(kind)


def _derivative_combine(fn, sa, sb, with_a=True):
    """d/dA of fn(sa, sb) (with_a) as [3, ..., ca, cb] using raised/lowered shells."""
    mp, mm = derivative_maps(sa.l)
    up = fn(raised(sa), sb)
    out = np.einsum("kij,...jb->k...ib", mp, up)
    low = lowered(sa)
    if low is not None:
        out = out + np.einsum("kij,...jb->k...ib", mm[:, :, :low.scale.size], fn(low, sb))
    return out


def one_electron(basis, kind: str, molecule=None, origin=None) -> np.ndarray:
    """Matrix over the Cartesian functions of the basis: 'S', 'T', 'V' (all nuclei of
    `molecule`) or 'D' (three dipole matrices about `origin`, electron charge not included)."""
    n = basis.ncart
    shape = (3, n, n) if kind == "D" else (n, n)
    out = np.zeros(shape)
    charges = [(float(z), r) for z, r in zip(molecule.numbers, molecule.coords)] \
        if kind == "V" else None
    off = basis.shell_offsets
    shells = basis.shells
    for i, a in enumerate(shells):
        for j in range(i + 1):
            b = shells[j]
            blk = one_electron_block(raw(a), raw(b), kind, charges, origin)
            si = slice(off[i], off[i + 1])
            sj = slice(off[j], off[j + 1])
            out[..., si, sj] = blk
            out[..., sj, si] = np.swapaxes(blk, -1, -2)
    return out


def one_electron_derivatives(basis, molecule, kind: str) -> np.ndarray:
    """d X_ab / d(centre of a), shape [3, n, n] (row a differentiated), for X = 'S' or 'T'.
    The full derivative of X_ab with respect to atom A is the sum over a and b on A of
    this matrix and its transpose."""
    n = basis.ncart
    out = np.zeros((3, n, n))
    off = basis.shell_offsets
    for i, a in enumerate(basis.shells):
        for j, b in enumerate(basis.shells):
            blk = _derivative_combine(lambda x, y: one_electron_block(x, y, kind), a, raw(b))
            out[:, off[i]:off[i + 1], off[j]:off[j + 1]] = blk
    return out


def nuclear_derivative_gradient(basis, molecule, P: np.ndarray) -> np.ndarray:
    """Gradient of sum_ab P_ab V_ab (V = all nuclear attractions), P over Cartesian functions.
    Includes the moving basis functions and the moving nuclei (operator derivative), the
    latter by translational invariance: d/dC = -(d/dA + d/dB) for the 1/r_C part."""
    nat = molecule.natom
    g = np.zeros((nat, 3))
    off = basis.shell_offsets
    shells = basis.shells
    for c, (z, rc) in enumerate(zip(molecule.numbers, molecule.coords)):
        charges = [(float(z), rc)]
        for i, a in enumerate(shells):
            for j, b in enumerate(shells):
                blk = _derivative_combine(
                    lambda x, y: one_electron_block(x, y, "V", charges), a, raw(b))
                d = np.einsum("kab,ab->k", blk,
                              P[off[i]:off[i + 1], off[j]:off[j + 1]])
                # row-a derivative: counts twice (a and b roles) by symmetry of P and V
                g[a.atom] += 2.0 * d
                g[c] -= 2.0 * d
    return g


# ---------------------------------------------------------------------------- two-electron

def _pair_batches(items):
    """Group (key, RawShell a, RawShell b) by class; returns list of (keys, PairBatch)."""
    groups: dict = {}
    for key, a, b in items:
        groups.setdefault((a.l, b.l, a.exps.size, b.exps.size), []).append((key, a, b))
    return [([k for k, _, _ in g], PairBatch([(a, b) for _, a, b in g])) for g in groups.values()]


def eri_tensor(basis) -> np.ndarray:
    """All (ab|cd) over the Cartesian functions, shape (n, n, n, n), chemists' notation."""
    shells = basis.shells
    off = basis.shell_offsets
    n = basis.ncart
    out = np.zeros((n, n, n, n))
    items = [((i, j), raw(shells[i]), raw(shells[j]))
             for i in range(len(shells)) for j in range(i + 1)]
    batches = _pair_batches(items)

    def funcs(keys, which):
        return np.array([np.arange(off[k[which]], off[k[which] + 1]) for k in keys])

    for ix, (kx, bx) in enumerate(batches):
        fa, fb = funcs(kx, 0), funcs(kx, 1)
        for ky, by in batches[:ix + 1]:
            blk = eri_batch(bx, by)
            fc, fd = funcs(ky, 0), funcs(ky, 1)
            A = fa[:, :, None, None, None, None]
            B = fb[:, None, :, None, None, None]
            C = fc[None, None, None, :, :, None]
            D = fd[None, None, None, :, None, :]
            for (p, q, r, s) in ((A, B, C, D), (B, A, C, D), (A, B, D, C), (B, A, D, C)):
                out[p, q, r, s] = blk
                out[r, s, p, q] = blk
    return out


def eri_gradient(basis, molecule, P, Pa, Pb, kx: float = 1.0) -> np.ndarray:
    """Gradient of the two-electron energy
    $E_2 = \\frac12\\sum P_{ab}P_{cd}(ab|cd) - \\frac{k_x}{2}\\sum_\\sigma\\sum
    P^\\sigma_{ac}P^\\sigma_{bd}(ab|cd)$
    (P = Pa + Pb, all over Cartesian functions). $k_x$ = 1 for Hartree-Fock, the exact-exchange
    fraction for hybrid functionals, 0 for pure functionals."""
    shells = basis.shells
    off = basis.shell_offsets
    g = np.zeros((molecule.natom, 3))
    ns = len(shells)
    cd_items = [((k, l), raw(shells[k]), raw(shells[l])) for k in range(ns) for l in range(ns)]
    cd_batches = _pair_batches(cd_items)
    for i, a in enumerate(shells):
        mp, mm = derivative_maps(a.l)
        up_items = [((i, j), raised(a), raw(shells[j])) for j in range(ns)]
        for keys, bx in _pair_batches(up_items):
            lw = [((i, j), lowered(a), raw(shells[j])) for (i, j) in keys] if a.l else None
            bl = PairBatch([(s1, s2) for _, s1, s2 in lw]) if lw else None
            jb = [k[1] for k in keys]
            fa = np.arange(off[i], off[i + 1])
            fb = np.array([np.arange(off[j], off[j + 1]) for j in jb])
            for ky, by in cd_batches:
                blk = np.einsum("kij,xjbycd->kxibycd", mp, eri_batch(bx, by))
                if bl is not None:
                    blk += np.einsum("kij,xjbycd->kxibycd", mm, eri_batch(bl, by))
                fc = np.array([np.arange(off[k[0]], off[k[0] + 1]) for k in ky])
                fd = np.array([np.arange(off[k[1]], off[k[1] + 1]) for k in ky])
                pab = P[fa[None, :, None], fb[:, None, :]]                  # x a b
                pcd = P[fc[:, :, None], fd[:, None, :]]                     # y c d
                t1 = np.einsum("kxaby cd,xab,ycd->k".replace(" ", ""), blk, pab, pcd,
                               optimize=True)
                t2 = 0.0
                for S in (Pa, Pb):
                    pac = S[fa[:, None, None], fc[None, :, :]]              # a y c
                    pbd = S[fb[:, :, None, None], fd[None, None, :, :]]     # x b y d
                    t2 = t2 + np.einsum("kxabycd,ayc,xbyd->k", blk, pac, pbd, optimize=True)
                g[a.atom] += 4.0 * (0.5 * t1 - 0.5 * kx * t2)
    return g
