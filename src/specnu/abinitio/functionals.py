"""Exchange-correlation functionals and their derivatives.

Every functional is written once, as the energy per volume $f(\\rho_\\alpha, \\rho_\\beta,
\\sigma_{\\alpha\\alpha}, \\sigma_{\\alpha\\beta}, \\sigma_{\\beta\\beta})$ with
$\\sigma_{\\sigma\\sigma'} = \\nabla\\rho_\\sigma\\cdot\\nabla\\rho_{\\sigma'}$. The derivatives
needed for the Kohn-Sham potential are taken by the *complex step*:
$\\partial f/\\partial x = \\mathrm{Im}\\, f(x + ih)/h$ with $h \\approx 10^{-20} x$. There is no
subtraction, so the result is exact to rounding (about 1e-15 relative), and the code cannot get
out of step with the formula. The tests compare with finite differences.

Formulas:

* **Slater exchange:** $f = -\\frac32\\left(\\frac{3}{4\\pi}\\right)^{1/3}
  (\\rho_\\alpha^{4/3} + \\rho_\\beta^{4/3})$.
* **Becke 88 exchange** (A. D. Becke, Phys. Rev. A 38 (1988) 3098): Slater plus
  $-\\beta\\sum_\\sigma \\rho_\\sigma^{4/3}\\frac{x_\\sigma^2}{1 + 6\\beta x_\\sigma
  \\sinh^{-1}x_\\sigma}$, $x_\\sigma = |\\nabla\\rho_\\sigma|/\\rho_\\sigma^{4/3}$, $\\beta = 0.0042$.
* **VWN correlation** (S. H. Vosko, L. Wilk, M. Nusair, Can. J. Phys. 58 (1980) 1200):
  $\\varepsilon(x) = A\\left[\\ln\\frac{x^2}{X} + \\frac{2b}{Q}\\tan^{-1}\\frac{Q}{2x+b}
  - \\frac{b x_0}{X_0}\\left(\\ln\\frac{(x-x_0)^2}{X} + \\frac{2(b+2x_0)}{Q}
  \\tan^{-1}\\frac{Q}{2x+b}\\right)\\right]$ with $x = \\sqrt{r_s}$, $X = x^2 + bx + c$,
  $Q = \\sqrt{4c - b^2}$, and the spin interpolation
  $\\varepsilon = \\varepsilon_P + \\alpha_c \\frac{f(\\zeta)}{f''(0)}(1-\\zeta^4)
  + (\\varepsilon_F - \\varepsilon_P) f(\\zeta)\\zeta^4$. Two parameter sets: **VWN5** (fit to
  the Ceperley-Alder electron gas, VWN's "functional V") and **VWN-RPA** (fit to the
  random-phase approximation, "functional III" in Gaussian's naming).
* **LYP correlation** (C. Lee, W. Yang, R. G. Parr, Phys. Rev. B 37 (1988) 785) in the form
  without Laplacians of B. Miehlich, A. Savin, H. Stoll, H. Preuss, Chem. Phys. Lett. 157
  (1989) 200, with a = 0.04918, b = 0.132, c = 0.2533, d = 0.349.

Combinations (``FUNCTIONALS``):

* ``lda`` / ``svwn5``: Slater + VWN5.  ``svwn`` (= ``svwn_rpa``): Slater + VWN-RPA.
* ``blyp``: Becke 88 + LYP.
* ``b3lyp``: $0.08\\,E_x^{Slater} + 0.72\\,E_x^{B88} + 0.20\\,E_x^{HF} + 0.19\\,E_c^{VWN-RPA}
  + 0.81\\,E_c^{LYP}$ - the mixing of P. J. Stephens, F. J. Devlin, C. F. Chabalowski and
  M. J. Frisch, J. Phys. Chem. 98 (1994) 11623, with VWN-RPA as in the Gaussian program, so
  energies agree with Gaussian's B3LYP (and with programs that follow it).
* ``b3lyp5``: the same with VWN5 (as in Turbomole's b3-lyp and some other programs).
  The two B3LYP variants differ by a few mEh in total energy; geometries and frequencies
  differ very little.
"""
from __future__ import annotations

import math

import numpy as np

CX = 1.5 * (3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)
B88_BETA = 0.0042
VWN5 = {"para": (0.0310907, -0.10498, 3.72744, 12.9352),
        "ferro": (0.01554535, -0.32500, 7.06042, 18.0578),
        "stiff": (-1.0 / (6.0 * math.pi ** 2), -0.0047584, 1.13107, 13.0045)}
VWN_RPA = {"para": (0.0310907, -0.409286, 13.0720, 42.7198),
           "ferro": (0.01554535, -0.743294, 20.1231, 101.578),
           "stiff": (-1.0 / (6.0 * math.pi ** 2), -0.228344, 1.06835, 11.4813)}
FZ20 = 4.0 / (9.0 * (2.0 ** (1.0 / 3.0) - 1.0))       # f''(0) = 1.709921...
LYP = (0.04918, 0.132, 0.2533, 0.349)


def _cbrt(x):
    return x ** (1.0 / 3.0)


def slater(ra, rb, saa, sab, sbb):
    return -CX * (ra ** (4.0 / 3.0) + rb ** (4.0 / 3.0))


def b88_correction(ra, rb, saa, sab, sbb):
    """The gradient part of Becke 88 (without Slater)."""
    out = 0.0
    for r, s in ((ra, saa), (rb, sbb)):
        r43 = r ** (4.0 / 3.0)
        x = np.sqrt(s) / r43
        out = out - B88_BETA * r43 * x * x / (1.0 + 6.0 * B88_BETA * x * np.arcsinh(x))
    return out


def _vwn_eps(x, p):
    A, x0, b, c = p
    X = x * x + b * x + c
    X0 = x0 * x0 + b * x0 + c
    Q = math.sqrt(4 * c - b * b)
    at = np.arctan(Q / (2 * x + b))
    return A * (np.log(x * x / X) + 2 * b / Q * at
                - b * x0 / X0 * (np.log((x - x0) ** 2 / X) + 2 * (b + 2 * x0) / Q * at))


def _vwn(ra, rb, params):
    rho = ra + rb
    rs = _cbrt(3.0 / (4.0 * math.pi * rho))
    x = np.sqrt(rs)
    zeta = (ra - rb) / rho
    ep = _vwn_eps(x, params["para"])
    ef = _vwn_eps(x, params["ferro"])
    ac = _vwn_eps(x, params["stiff"])
    fz = ((1 + zeta) ** (4.0 / 3.0) + (1 - zeta) ** (4.0 / 3.0) - 2) / (2 ** (4.0 / 3.0) - 2)
    z4 = zeta ** 4
    return rho * (ep + ac * fz / FZ20 * (1 - z4) + (ef - ep) * fz * z4)


def vwn5(ra, rb, saa, sab, sbb):
    return _vwn(ra, rb, VWN5)


def vwn_rpa(ra, rb, saa, sab, sbb):
    return _vwn(ra, rb, VWN_RPA)


def lyp(ra, rb, saa, sab, sbb):
    a, b, c, d = LYP
    rho = ra + rb
    rm13 = rho ** (-1.0 / 3.0)
    den = 1.0 + d * rm13
    omega = np.exp(-c * rm13) / den * rho ** (-11.0 / 3.0)
    delta = c * rm13 + d * rm13 / den
    cf = 0.3 * (3.0 * math.pi ** 2) ** (2.0 / 3.0)
    sigma = saa + 2.0 * sab + sbb
    t1 = -4.0 * a / den * ra * rb / rho
    inner = (2.0 ** (11.0 / 3.0) * cf * (ra ** (8.0 / 3.0) + rb ** (8.0 / 3.0))
             + (47.0 / 18.0 - 7.0 / 18.0 * delta) * sigma
             - (2.5 - delta / 18.0) * (saa + sbb)
             - (delta - 11.0) / 9.0 * (ra / rho * saa + rb / rho * sbb))
    t2 = -a * b * omega * (ra * rb * inner
                           - 2.0 / 3.0 * rho * rho * sigma
                           + (2.0 / 3.0 * rho * rho - ra * ra) * sbb
                           + (2.0 / 3.0 * rho * rho - rb * rb) * saa)
    return t1 + t2


#: name -> (list of (weight, term, needs gradient), exact-exchange fraction)
FUNCTIONALS = {
    "hf": ([], 1.0),
    "slater": ([(1.0, slater, False)], 0.0),
    "lda": ([(1.0, slater, False), (1.0, vwn5, False)], 0.0),
    "svwn5": ([(1.0, slater, False), (1.0, vwn5, False)], 0.0),
    "svwn": ([(1.0, slater, False), (1.0, vwn_rpa, False)], 0.0),
    "svwn_rpa": ([(1.0, slater, False), (1.0, vwn_rpa, False)], 0.0),
    "b88": ([(1.0, slater, False), (1.0, b88_correction, True)], 0.0),
    "blyp": ([(1.0, slater, False), (1.0, b88_correction, True), (1.0, lyp, True)], 0.0),
    "b3lyp": ([(0.08, slater, False), (0.72, slater, False), (0.72, b88_correction, True),
               (0.19, vwn_rpa, False), (0.81, lyp, True)], 0.20),
    "b3lyp5": ([(0.08, slater, False), (0.72, slater, False), (0.72, b88_correction, True),
                (0.19, vwn5, False), (0.81, lyp, True)], 0.20),
}
ALIASES = {"b3lyp-g": "b3lyp", "b3lyp/g": "b3lyp", "b3lypg": "b3lyp", "b3lyp-vwn5": "b3lyp5",
           "svwn-rpa": "svwn_rpa", "lsda": "lda", "s-vwn": "lda"}


def lookup(name: str):
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    if key not in FUNCTIONALS:
        from .elements import InputError
        raise InputError(f"Unknown functional '{name}'. Available: "
                         f"{', '.join(k for k in FUNCTIONALS if k != 'hf')}.")
    return key, FUNCTIONALS[key]


def evaluate(terms, ra, rb, saa, sab, sbb, restricted: bool, need_gradient: bool):
    """Energy density f and its partial derivatives at each point.

    Returns f, (f_ra, f_rb, f_saa, f_sab, f_sbb); for a restricted density f_rb and f_sbb
    equal f_ra and f_saa and are not computed separately.
    """
    x = [ra, rb, saa, sab, sbb]

    def total(v):
        out = 0.0
        for w, fn, grad in terms:
            out = out + w * fn(*v)
        return out
    f = np.real(total(x))
    which = [0, 2, 3] if restricted else [0, 1, 2, 3, 4]
    if not need_gradient:
        which = [0] if restricted else [0, 1]
    d = [None] * 5
    for k in which:
        h = 1e-20 * np.maximum(np.abs(x[k]), 1e-20)
        v = list(x)
        v[k] = x[k] + 1j * h
        d[k] = np.imag(total(v)) / h
    if restricted:
        d[1] = d[0]
        d[4] = d[2]
    for k in range(5):
        if d[k] is None:
            d[k] = np.zeros_like(f)
    return f, d
