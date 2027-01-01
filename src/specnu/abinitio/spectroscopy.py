"""Rotational spectroscopic constants from an equilibrium structure and its harmonic force
field.

**Rotational constants.** The inertia tensor about the centre of mass is diagonalised;
$I_a \\le I_b \\le I_c$ and $A = h/(8\\pi^2 I_a)$, etc. (equilibrium constants $A_e, B_e, C_e$;
no vibration-rotation corrections). specnu uses the $I^r$ representation: $z = a$, $x = b$,
$y = c$.

**Quartic centrifugal distortion** (Kivelson and Wilson; J. K. G. Watson, in *Vibrational
Spectra and Structure* vol. 6, ed. J. R. Durig, Elsevier 1977; Papoušek and Aliev, *Molecular
Vibrational-Rotational Spectra*, 1982). With the inertia derivatives
$a_k^{\\alpha\\beta} = \\partial I_{\\alpha\\beta}/\\partial Q_k$ at equilibrium and the harmonic
force constants $\\lambda_k = \\omega_k^2$,
$$ \\tau_{\\alpha\\beta\\gamma\\delta} = -\\frac{\\hbar^4}{2}\\sum_k
\\frac{a_k^{\\alpha\\beta} a_k^{\\gamma\\delta}}{I_\\alpha I_\\beta I_\\gamma I_\\delta\\,\\lambda_k}, $$
and $H_d = \\frac14\\sum\\tau_{\\alpha\\beta\\gamma\\delta}J_\\alpha J_\\beta J_\\gamma J_\\delta$. To
quartic order $H_d = \\sum_\\alpha T_{\\alpha\\alpha}J_\\alpha^4 + \\sum_{\\alpha<\\beta}
T_{\\alpha\\beta}(J_\\alpha^2J_\\beta^2 + J_\\beta^2J_\\alpha^2)$ with $T_{\\alpha\\alpha} =
\\tau_{\\alpha\\alpha\\alpha\\alpha}/4$, $T_{\\alpha\\beta} = (\\tau_{\\alpha\\alpha\\beta\\beta} +
2\\tau_{\\alpha\\beta\\alpha\\beta})/4$.

Watson's reduction: the contact transformation with $S = s(J_xJ_yJ_z + J_zJ_yJ_x)$ changes
$T_{xy}, T_{xz}, T_{yz}$ by $\\epsilon(B_x - B_y)$, $\\epsilon(B_z - B_x)$, $\\epsilon(B_y - B_z)$.
Writing $H_d$ with $J^2$, $J_z^2$, $J_x^2 - J_y^2$ and $J_\\pm^4$ gives

* coefficient of $J^4$: $c_1 = \\frac38(T_{xx}+T_{yy}) + \\frac14 T_{xy}$, so $\\Delta_J = -c_1$;
* $\\Delta_{JK} = 2c_1 - T_{xz} - T_{yz}$, $\\Delta_K = -(c_1 - T_{xz} - T_{yz} + T_{zz})$;
* $\\delta_J = -(T_{xx} - T_{yy})/4$, $\\delta_K = -[(T_{xz}-T_{yz})/2 - (T_{xx}-T_{yy})/4]$;
* coefficient of $J_+^4 + J_-^4$: $d_2 = (T_{xx}+T_{yy})/16 - T_{xy}/8$.

The **A reduction** chooses $\\epsilon$ so that $d_2 = 0$; the **S reduction** so that the
$J_z^2(J_+^2 + J_-^2)$ term vanishes, leaving $D_J, D_{JK}, D_K$, $d_1 = (T_{xx}-T_{yy})/4$
and $d_2$. The two sets satisfy Watson's relations $\\Delta_J = D_J - 2d_2$,
$\\Delta_{JK} = D_{JK} + 12 d_2$, $\\Delta_K = D_K - 10 d_2$, $\\delta_J = -d_1$, which the
tests check. For a linear molecule $D = -\\tau_{bbbb}/4 = 4B^3/\\omega^2$.
"""
from __future__ import annotations

import math

import numpy as np

from .constants import (AMU_KG, AU_DEBYE, BOHR_ANGSTROM, BOHR_M, HARTREE_J, HBAR, H_PLANCK,
                        MHZ_PER_CM, ROT_MHZ)


def principal_axes(molecule, masses=None):
    """Principal moments (u * Å^2, ascending) and axes (columns a, b, c) about the centre of
    mass."""
    mol = molecule if masses is None else molecule.copy(masses=masses)
    it = mol.inertia_tensor() * BOHR_ANGSTROM ** 2
    w, v = np.linalg.eigh(it)
    # a fixed sign convention: the largest component of each axis is positive
    for k in range(3):
        if v[np.argmax(np.abs(v[:, k])), k] < 0:
            v[:, k] = -v[:, k]
    if np.linalg.det(v) < 0:
        v[:, 2] = -v[:, 2]
    return w, v


def rotor_type(moments, tol: float = 1e-4) -> str:
    ia, ib, ic = moments
    if ia < tol * max(ic, 1e-12):
        return "linear"
    if abs(ib - ia) < tol * ic and abs(ic - ib) < tol * ic:
        return "spherical top"
    if abs(ib - ia) < tol * ic:
        return "oblate symmetric top"
    if abs(ic - ib) < tol * ic:
        return "prolate symmetric top"
    return "asymmetric top"


def rotational_constants(molecule, masses=None) -> dict:
    """A, B, C in MHz and cm-1, moments of inertia, inertial defect, Ray's kappa."""
    w, v = principal_axes(molecule, masses)
    with np.errstate(divide="ignore"):
        mhz = np.where(w > 1e-10, ROT_MHZ / np.maximum(w, 1e-300), np.inf)
    a, b, c = mhz
    kappa = (2 * b - a - c) / (a - c) if np.isfinite(a) and a != c else float("nan")
    return {"MHz": mhz, "cm-1": mhz / MHZ_PER_CM, "moments": w, "axes": v,
            "inertial_defect": float(w[2] - w[0] - w[1]), "kappa": float(kappa),
            "type": rotor_type(w)}


def inertia_derivatives(molecule, modes_mw, masses) -> np.ndarray:
    """dI_ab/dQ_k in the principal-axis frame, shape (nmode, 3, 3), u^1/2 * bohr."""
    m = np.asarray(masses)
    mol = molecule.copy(masses=m)
    r = mol.coords - mol.center_of_mass()
    _, axes = principal_axes(mol)
    r = r @ axes                                           # principal-axis coordinates
    nmode = len(modes_mw)
    L = modes_mw.reshape(nmode, -1, 3) @ axes              # modes in the same frame
    sq = np.sqrt(m)
    out = np.zeros((nmode, 3, 3))
    for k in range(nmode):
        d = L[k] * sq[:, None]                             # sqrt(m) * L (mass-weighted -> m dx)
        # dI_ab = sum_i m_i (2 r.dr delta_ab - r_a dr_b - dr_a r_b), dr = L/sqrt(m)
        rd = (r * d).sum(1)
        out[k] = 2 * rd.sum() * np.eye(3) - r.T @ d - d.T @ r
    return out


def tau_constants(molecule, vib, masses=None):
    """tau_{abgd} in MHz in the principal-axis frame (a, b, c order), shape (3,3,3,3), and the
    principal moments."""
    m = vib.masses if masses is None else masses
    w, _ = principal_axes(molecule, m)
    if (vib.frequencies <= 0).any():
        raise ValueError("The structure has imaginary frequencies; it is not a minimum, so "
                         "centrifugal distortion constants are meaningless. Optimise first.")
    a = inertia_derivatives(molecule, vib.modes_mw, m)     # u^1/2 bohr
    lam = vib.eigenvalues                                  # Eh / (bohr^2 u)
    a_si = a * math.sqrt(AMU_KG) * BOHR_M
    lam_si = lam * HARTREE_J / (BOHR_M ** 2 * AMU_KG)
    I_si = w * AMU_KG * 1e-20
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(I_si > 0, 1.0 / I_si, 0.0)
    tau = -0.5 * HBAR ** 4 * np.einsum("kab,kcd,k->abcd", a_si, a_si, 1.0 / lam_si)
    tau = tau * inv[:, None, None, None] * inv[None, :, None, None] * \
        inv[None, None, :, None] * inv[None, None, None, :]
    return tau / H_PLANCK * 1e-6, w                         # J -> MHz


def watson(tau: np.ndarray, rot_mhz) -> dict:
    """A- and S-reduced quartic constants (MHz) in the I^r representation from tau (a,b,c
    order) and the rotational constants (A, B, C) in MHz."""
    A, B, C = rot_mhz
    # I^r: x = b, y = c, z = a
    idx = {"x": 1, "y": 2, "z": 0}

    def t(p, q):
        i, j = idx[p], idx[q]
        if i == j:
            return tau[i, i, i, i] / 4
        return (tau[i, i, j, j] + 2 * tau[i, j, i, j]) / 4
    Txx, Tyy, Tzz = t("x", "x"), t("y", "y"), t("z", "z")
    Txy, Txz, Tyz = t("x", "y"), t("x", "z"), t("y", "z")
    Bx, By, Bz = B, C, A
    out = {}
    if not np.isfinite(A):                                   # linear
        d = -tau[1, 1, 1, 1] / 4
        z = 0.0
        out["A"] = {"DJ": d, "DJK": z, "DK": z, "dJ": z, "dK": z}
        out["S"] = {"DJ": d, "DJK": z, "DK": z, "d1": z, "d2": z}
        return out

    def reduced(eps):
        txy = Txy + eps * (Bx - By)
        txz = Txz + eps * (Bz - Bx)
        tyz = Tyz + eps * (By - Bz)
        c1 = 3 * (Txx + Tyy) / 8 + txy / 4
        return {"DJ": -c1, "DJK": 2 * c1 - txz - tyz, "DK": -(c1 - txz - tyz + Tzz),
                "dJ": -(Txx - Tyy) / 4, "dK": -((txz - tyz) / 2 - (Txx - Tyy) / 4),
                "d1": (Txx - Tyy) / 4, "d2": (Txx + Tyy) / 16 - txy / 8}
    denom_s = 2 * Bz - Bx - By
    eps_s = ((Txx - Tyy) / 2 - (Txz - Tyz)) / denom_s if abs(denom_s) > 1e-9 * Bz else 0.0
    s = reduced(eps_s)
    out["S"] = {k: s[k] for k in ("DJ", "DJK", "DK", "d1", "d2")}
    if abs(Bx - By) > 1e-6 * Bz:
        a = reduced(((Txx + Tyy) / 2 - Txy) / (Bx - By))
        out["A"] = {k: a[k] for k in ("DJ", "DJK", "DK", "dJ", "dK")}
    else:
        # prolate symmetric top: the A reduction is undefined; the symmetric-top constants
        # are the S-reduced D's (d1 = d2 = 0 by symmetry)
        out["A"] = {"DJ": s["DJ"], "DJK": s["DJK"], "DK": s["DK"], "dJ": 0.0, "dK": 0.0}
        out["A_note"] = "symmetric top: DJ, DJK, DK are the symmetric-top constants"
    return out


def dipole_components(mu_au, axes) -> dict:
    """mu_a, mu_b, mu_c in debye (signs follow the principal-axis convention of
    principal_axes and have no physical meaning on their own)."""
    d = np.asarray(mu_au) @ axes * AU_DEBYE
    return {"mu_a": float(d[0]), "mu_b": float(d[1]), "mu_c": float(d[2]),
            "total": float(np.linalg.norm(mu_au) * AU_DEBYE)}


def spectroscopic_constants(molecule, vib=None, dipole_au=None, masses=None) -> dict:
    """Everything for one isotopologue. Energies in MHz and cm-1."""
    m = molecule.masses if masses is None else np.asarray(masses, float)
    rot = rotational_constants(molecule, m)
    out = {"type": rot["type"], "masses": m.tolist(),
           "rotational_MHz": dict(zip("ABC", map(float, rot["MHz"]))),
           "rotational_cm-1": dict(zip("ABC", map(float, rot["cm-1"]))),
           "moments_uA2": dict(zip("abc", map(float, rot["moments"]))),
           "inertial_defect_uA2": rot["inertial_defect"], "kappa": rot["kappa"]}
    if dipole_au is not None:
        out["dipole_D"] = dipole_components(dipole_au, rot["axes"])
    if vib is not None:
        from .vibrations import analyze
        v = vib if masses is None else analyze(molecule, vib.hessian, None, m)
        tau, _ = tau_constants(molecule, v, m)
        red = watson(tau, rot["MHz"])
        out["tau_MHz"] = tau
        out["A_reduced_MHz"] = red["A"]
        out["S_reduced_MHz"] = red["S"]
        out["A_reduced_cm-1"] = {k: v / MHZ_PER_CM for k, v in red["A"].items()}
        out["S_reduced_cm-1"] = {k: v / MHZ_PER_CM for k, v in red["S"].items()}
        if "A_note" in red:
            out["note"] = red["A_note"]
        out["harmonic_cm-1"] = v.frequencies.tolist()
    return out
