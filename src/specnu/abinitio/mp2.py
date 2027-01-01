"""Second-order Møller-Plesset perturbation theory (MP2).

Restricted (closed shell), with occupied orbitals i, j and virtual orbitals a, b:
$$ E^{(2)} = \\sum_{ijab} \\frac{(ia|jb)\\,[2(ia|jb) - (ib|ja)]}
{\\varepsilon_i + \\varepsilon_j - \\varepsilon_a - \\varepsilon_b}. $$
Unrestricted: $E^{(2)} = E_{\\alpha\\alpha} + E_{\\beta\\beta} + E_{\\alpha\\beta}$ with
$E_{\\sigma\\sigma} = \\frac12\\sum \\frac{|(ia|jb) - (ib|ja)|^2}{\\Delta}$ over spin-orbitals of
one spin and $E_{\\alpha\\beta} = \\sum \\frac{|(ia|jb)|^2}{\\Delta}$
(Szabo and Ostlund, *Modern Quantum Chemistry*, ch. 6).

``frozen_core=True`` leaves the inner-shell orbitals (1s of Li-Ne, 1s2s2p of Na-Ar, ...)
uncorrelated, as is usual for comparison with experiment; the default correlates all
electrons.
"""
from __future__ import annotations

import numpy as np

CORE = {1: 0, 2: 0, 3: 1, 11: 5, 19: 9, 31: 14, 37: 18}


def core_orbitals(numbers) -> int:
    """Number of doubly occupied core orbitals of the atoms."""
    n = 0
    for z in numbers:
        n += max(v for k, v in CORE.items() if z >= k)
    return n


def mp2_energy(scf, frozen_core: bool = False) -> dict:
    """MP2 correlation energy of an RHF or UHF result. Returns a dict with 'correlation',
    'total', and for UHF the spin components."""
    if scf.method not in ("rhf", "uhf"):
        raise ValueError("MP2 needs a Hartree-Fock reference (rhf or uhf).")
    eri = scf.ints.eri
    nfc = core_orbitals(scf.molecule.numbers) if frozen_core else 0
    if scf.method == "rhf":
        e, c, occ = scf.mo_energy[0], scf.mo_coeff[0], scf.mo_occ[0]
        no = int(round(occ.sum() / 2))
        co, cv = c[:, nfc:no], c[:, no:]
        ovov = _ovov(eri, co, cv, co, cv)
        d = (e[nfc:no, None, None, None] - e[None, no:, None, None] +
             e[None, None, nfc:no, None] - e[None, None, None, no:])
        t = ovov / d
        ecorr = float((t * (2.0 * ovov - ovov.transpose(0, 3, 2, 1))).sum())
        return {"correlation": ecorr, "total": scf.energy + ecorr,
                "same_spin": float((t * (ovov - ovov.transpose(0, 3, 2, 1))).sum()),
                "opposite_spin": float((t * ovov).sum()), "frozen_core": nfc}
    parts = {}
    occs = [int(round(o.sum())) for o in scf.mo_occ]
    es = scf.mo_energy
    cs = scf.mo_coeff
    for s in (0, 1):
        co, cv = cs[s][:, nfc:occs[s]], cs[s][:, occs[s]:]
        ovov = _ovov(eri, co, cv, co, cv)
        eo, ev = es[s][nfc:occs[s]], es[s][occs[s]:]
        d = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - \
            ev[None, None, None, :]
        anti = ovov - ovov.transpose(0, 3, 2, 1)
        parts["aa" if s == 0 else "bb"] = float(0.5 * (ovov * anti / d).sum())
    ca_o, ca_v = cs[0][:, nfc:occs[0]], cs[0][:, occs[0]:]
    cb_o, cb_v = cs[1][:, nfc:occs[1]], cs[1][:, occs[1]:]
    ovov = _ovov(eri, ca_o, ca_v, cb_o, cb_v)
    ea_o, ea_v = es[0][nfc:occs[0]], es[0][occs[0]:]
    eb_o, eb_v = es[1][nfc:occs[1]], es[1][occs[1]:]
    d = ea_o[:, None, None, None] - ea_v[None, :, None, None] + eb_o[None, None, :, None] - \
        eb_v[None, None, None, :]
    parts["ab"] = float((ovov * ovov / d).sum())
    ecorr = parts["aa"] + parts["bb"] + parts["ab"]
    return {"correlation": ecorr, "total": scf.energy + ecorr, "same_spin": parts["aa"] +
            parts["bb"], "opposite_spin": parts["ab"], "frozen_core": nfc}


def _ovov(eri, c1, c2, c3, c4):
    """(ia|jb) with i, a, j, b from the columns of c1..c4. The occupied orbitals go first, because they
    are few and make the remaining steps smaller."""
    n, i, j = len(eri), c1.shape[1], c3.shape[1]
    t = (eri.reshape(n ** 3, n) @ c3).reshape(n, n * n * j)     # p q s j, as (pq|rs) = (pq|sr)
    t = (c1.T @ t).reshape(i, n, n, j)                          # i q s j
    t = np.tensordot(t, c4, axes=([2], [0]))                    # i q j b
    return np.tensordot(t, c2, axes=([1], [0])).transpose(0, 3, 1, 2)
