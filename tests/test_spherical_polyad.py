"""Interacting vibrational states of spherical tops: couplings, degeneracies, decoupled limits, an
exactly solvable case, strengths with interference, and a fit."""
import unittest

import numpy as np

from specnu.models import get_model, tensorial as tn
from specnu.models.spherical_polyad import (A2, E, F1, F2, SphericalTopPolyad, _diagonal, _dominant,
                                            _frame, _lam, _pair, _Rep, coupling)

TD, OH = get_model("spherical-top-polyad"), get_model("spherical-top-oh-polyad")


def constants(model, **values):
    c = np.array([k.default for k in model.constants], float)
    for name, v in values.items():
        c[[k.name for k in model.constants].index(name)] = v
    return c


MIXED = {"states": 3, "sym1": F2, "sym2": E, "sym3": F2, "B1": 5.2, "B2": 5.3, "B3": 5.1, "G2": 30.0, "G3": 55.0,
         "Dt1": 3e-4, "Dt2": 1e-4, "H6t3": 2e-6, "Bzeta1": 2.3, "Bzeta3": .3, "etaJ1": 1e-3, "T_E1": .05,
         "T_F1": -.03, "T_E2": .04, "T_32": .01, "X12": 6.0, "ZF12": .1, "W13": 3.0, "WJ13": .01, "X13": 1.0,
         "ZE13": .04, "ZF13": -.05, "X23": -2.0, "ZF23": .07}


def full(model, J, c):
    """The whole Hamiltonian in the product basis, without symmetry."""
    value = dict(zip(model._names, c))
    states = model._states(c)
    at = np.cumsum([0] + [tn.DIM[s] * (2 * J + 1) for s in states])
    H = np.zeros((at[-1], at[-1]))
    for i, s in enumerate(states):
        a = slice(at[i], at[i + 1])
        H[a, a] = sum(value[f"{k}{i + 1}"] * m for k, m in _diagonal(s, J).items())
        for j in range(i + 1, len(states)):
            b = slice(at[j], at[j + 1])
            H[a, b] = sum(value[f"{k}{i + 1}{j + 1}"] * m for k, m in _pair(s, states[j], J).items())
            H[b, a] = H[a, b].T
    return H, at


class Couplings(unittest.TestCase):
    def test_species_and_norms(self):
        chars = tn.characters()
        for a in range(5):
            for b in range(5):
                for c in range(5):
                    n = round(float((chars[a] * chars[b] * chars[c]).sum() / 24))
                    V = coupling(a, b, c)
                    self.assertEqual(V is not None, n == 1, (a, b, c))
                    if V is None:
                        continue
                    self.assertAlmostEqual((V ** 2).sum(), tn.DIM[c])
                    G = tn.irreps()
                    for g in range(24):                 # V_s transforms as component s of species c
                        got = np.einsum("ij,sjk,lk->sil", G[a][g], V, G[b][g])
                        np.testing.assert_allclose(got, np.einsum("ts,til->sil", G[c][g], V), atol=1e-12)

    def test_hamiltonian_commutes_with_the_group(self):
        c = constants(TD, **MIXED)
        for J in (1, 4):
            H, at = full(TD, J, c)
            reps = [_Rep(s, J) for s in TD._states(c)]
            for g in range(24):
                T = np.zeros(H.shape, complex)
                for i, r in enumerate(reps):
                    T[at[i]:at[i + 1], at[i]:at[i + 1]] = np.kron(r.U[g], r.D[g])
                self.assertLess(np.abs(T @ H - H @ T).max(), 1e-10)


class Energies(unittest.TestCase):
    def test_blocks_reproduce_the_full_matrix_and_its_degeneracies(self):
        for states in (MIXED, MIXED | {"sym3": F1}, MIXED | {"sym1": 0, "sym3": A2}):
            c = constants(TD, **states)
            lv = TD.levels(c, 7)
            for J in range(8):
                e = np.linalg.eigvalsh(full(TD, J, c)[0])
                at = lv.J == J
                d = np.array(tn.DIM)[lv.qn[at, 1]]
                np.testing.assert_allclose(np.sort(np.repeat(lv.energy[at], d)), e, atol=1e-10)

    def test_decoupled_states_are_the_existing_models(self):
        v = dict(B=5.19, D=1e-4, H=1e-8, Dt=3e-5, H4t=1e-7, H6t=1e-7, Bzeta=.3, etaJ=1e-3, T_E=.02, T_F=-.01)
        for model, one, name, s in ((TD, "spherical-top-f2", "F2 state", F2), (OH, "spherical-top-oh-f1u",
                                                                              "F1u state", F1)):
            one = get_model(one)
            lo1, lo = one.levels(constants(one, B=5.24, Dt=4e-5), 7), model.levels(constants(model, B1=5.24, Dt1=4e-5,
                                                                                   D1=one.constants[1].default), 7)
            np.testing.assert_allclose(lo.energy[np.lexsort(lo.qn.T)], lo1.energy[np.lexsort(lo1.qn[:, :3].T)],
                                       atol=1e-10)
            up1 = one.levels(constants(one, **v, **{name: 1}), 7)
            cu = constants(model, states=2, sym1=0, sym2=s, G1=-500, m2=1.0, **{k + "2": x for k, x in v.items()})
            up = model.levels(cu, 7)
            mu = model.dipole((0, 0, 0), constants(model), cu)
            find = {tuple(q): i for i, q in enumerate(up1.qn[:, :3].tolist())}
            # the F state keeps its own numbers: n counts after the levels of state 1
            first = {}
            for i in np.flatnonzero(up.qn[:, 3] == 2):
                J, C, n, _ = up.qn[i].tolist()
                first.setdefault((J, C), n - 1)
                self.assertAlmostEqual(up.energy[i], up1.energy[find[J, C, n - first[J, C]]], places=9)
            a = self.total(model, lo, up, mu)
            b = self.total(one, lo1, up1, (0.0, 1.0, 0.0))
            np.testing.assert_allclose(a, b, atol=1e-8)

    @staticmethod
    def total(model, lo, up, mu):
        """Sorted strengths of all lines."""
        S = [model.strengths(lo, a, up, b, mu).ravel() for a, b in model.block_pairs(lo, up)]
        S = np.sort(np.concatenate(S))
        return S[S > 1e-9]

    def test_five_components_of_a_d_shell(self):
        """E + F2 are the components of an angular momentum L = 2. With |Bzeta| = 1/2 and X = 2 the
        couplings add up to J.L, whose energies follow from R = |J - 2| ... J + 2."""
        L = [m.conj() for m in tn.jmat(2)]
        for J in (1, 2, 5):
            Js = tn.jmat(J)
            X = J * (J + 1)
            jl = np.array([(X + 6 - R * (R + 1)) / 2 for R in range(abs(J - 2), J + 3)
                           for _ in range(2 * R + 1)])
            dot = sum(np.kron(l, j) for l, j in zip(L, Js))
            np.testing.assert_allclose(np.linalg.eigvalsh(dot), np.sort(jl), atol=1e-10)
            c = constants(TD, states=2, sym1=F2, sym2=E, B1=0, B2=0, D1=0, D2=0, Bzeta1=-.5, X12=2.0)
            # F2 in L = 2 carries -l
            lv = TD.levels(c, J)
            at = lv.J == J
            got = np.sort(np.repeat(lv.energy[at], np.array(tn.DIM)[lv.qn[at, 1]]))
            best = min((np.abs(got - np.sort(s * jl)).max(), s) for s in (1, -1))
            self.assertLess(best[0], 1e-10)

    def test_second_order_terms_in_the_d_shell(self):
        """The rank-2 tensors of L = 2, whose components are products of its matrices, are multiples
        of the coupled operators V_s, each with one reduced element."""
        x, y, z = (m.conj() for m in tn.jmat(2))
        # real d components in the order of the polyad: F2 (yz, zx, xy), E (z^2, x^2 - y^2)
        k = {m: np.eye(5)[m + 2] for m in range(-2, 3)}
        s = np.sqrt(.5)
        U = np.array([1j * s * (k[-1] + k[1]), s * (k[-1] - k[1]), 1j * s * (k[-2] - k[2]), k[0],
                      s * (k[2] + k[-2])]).T
        sym = {E: [(2 * z @ z - x @ x - y @ y) / np.sqrt(6), (x @ x - y @ y) * s],
               F2: [(y @ z + z @ y) * s, (z @ x + x @ z) * s, (x @ y + y @ x) * s]}
        for c, mats in sym.items():
            for a, b, sa, sb in ((F2, F2, slice(0, 3), slice(0, 3)), (F2, E, slice(0, 3), slice(3, 5)),
                                 (E, E, slice(3, 5), slice(3, 5))):
                V = coupling(a, b, c)
                W = np.array([(U.conj().T @ m @ U)[sa, sb] for m in mats])
                if V is None:
                    self.assertLess(np.abs(W).max(), 1e-12)
                    continue
                scale = (V.conj() * W).sum() / tn.DIM[c]
                np.testing.assert_allclose(W, scale * V, atol=1e-12)

    def test_fermi_pair(self):
        """Two F2 states with equal rotation: both branches are G+- + the uncoupled rotation."""
        one = constants(TD, states=1, sym1=F2, B1=5.0, Bzeta1=.4, D1=0)
        two = constants(TD, states=2, sym1=F2, sym2=F2, B1=5.0, B2=5.0, Bzeta1=.4, Bzeta2=.4, D1=0, D2=0,
                        G2=10.0, W12=4.0)
        a, b = TD.levels(one, 6), TD.levels(two, 6)
        split = np.hypot(5.0, 4.0)
        want = np.sort(np.concatenate([a.energy + 5 - split, a.energy + 5 + split]))
        np.testing.assert_allclose(np.sort(b.energy), want, atol=1e-10)
        share = TD.shares(b)
        np.testing.assert_allclose(share.sum(1), 1)
        np.testing.assert_allclose(share.max(1), (1 + 5 / split) / 2, atol=1e-10)

    def test_coriolis_perturbation(self):
        """A weak Coriolis coupling shifts the E state by the second-order sum."""
        base = dict(states=2, sym1=E, sym2=F2, B1=5.0, B2=5.0, D1=0, D2=0, G2=1000.0)
        lv = TD.levels(constants(TD, **base, X12=.5), 5)
        for J in range(1, 6):
            at = (lv.J == J) & (lv.qn[:, 3] == 1)
            d = np.array(tn.DIM)[lv.qn[at, 1]]
            shift = (lv.energy[at] - 5.0 * J * (J + 1)) @ d
            # trace of V V^T over the E state: X^2 (norm 1 for each of 3 components) Tr J_s^2
            want = -.25 * J * (J + 1) * (2 * J + 1) / 1000.0
            self.assertAlmostEqual(shift / want, 1, places=4)

    def test_derivatives(self):
        c = constants(TD, **MIXED)
        lv = TD.levels(c, 4)
        d = TD.derivatives(lv, np.arange(len(lv)))
        linear = [k for k, q in enumerate(TD.constants) if q.kind == "energy"]
        np.testing.assert_allclose(d[:, linear] @ c[linear], lv.energy, atol=1e-9)
        for k in linear:
            h = 1e-5 / max(1, np.abs(d[:, k]).max()) * (np.arange(len(c)) == k)
            fd = (TD.levels(c + h, 4).energy - TD.levels(c - h, 4).energy) / (2 * h[k])
            np.testing.assert_allclose(d[:, k], fd, atol=1e-5 * max(1, np.abs(d[:, k]).max()),
                                       err_msg=TD.constants[k].name)


class Strengths(unittest.TestCase):
    def test_interference_against_all_components(self):
        """Strengths with borrowed intensity, against |<upper|mu|lower>|^2 of the full matrices summed
        over degenerate components. Both point groups."""
        for model, s, vector in ((TD, F2, F2), (OH, F1, F1)):
            cl = constants(model, B1=5.24, Dt1=4e-4)
            cu = constants(model, **MIXED | {"sym1": s, "sym3": s, "m3": -.5, "m2": 7.0})
            lo, up = model.levels(cl, 5), model.levels(cu, 5)
            mu = model.dipole((0, 1.0, 0), cl, cu)
            self.assertEqual(mu, (1.0, 7.0, -.5, 0.0))      # the E state has no moment of its own
            n = 0
            for a, b in model.block_pairs(lo, up):
                Jl, Cl, Ju = lo.qn[lo.offset[a], 0], lo.qn[lo.offset[a], 1], up.qn[up.offset[b], 0]
                lam = _lam(int(Jl), int(Ju))
                cart = ((lam[-1] - lam[1]) * np.sqrt(.5), 1j * (lam[-1] + lam[1]) * np.sqrt(.5), lam[0])
                dip = sum(np.kron(_frame(vector)[:, [k]], cart[k]) for k in range(3))
                zero = np.zeros((2 * (2 * Ju + 1), 2 * Jl + 1))
                A = np.vstack([mu[0] * dip, zero, mu[2] * dip])
                e1, v1 = np.linalg.eigh(full(model, Ju, cu)[0])
                e0, v0 = np.linalg.eigh(full(model, Jl, cl)[0])
                every = np.abs(v1.T @ A @ v0) ** 2
                S = model.strengths(lo, a, up, b, mu) * tn.DIM[Cl]
                for i, j in np.ndindex(S.shape):
                    x = np.abs(e1 - up.energy[up.offset[b] + j]) < 1e-8
                    y = np.abs(e0 - lo.energy[lo.offset[a] + i]) < 1e-8
                    if x.sum() <= 3 and y.sum() <= 3:
                        self.assertAlmostEqual(S[i, j], every[np.ix_(x, y)].sum(), places=8)
                        n += 1
            self.assertGreater(n, 200)

    def test_sum_rule(self):
        cu = constants(TD, **MIXED, m3=.5)
        lo, up = TD.levels(constants(TD), 6), TD.levels(cu, 6)
        mu, total = TD.dipole((0, 1.0, 0), constants(TD), cu), np.zeros(len(lo))
        for a, b in TD.block_pairs(lo, up):
            total[lo.offset[a]:lo.offset[a + 1]] += TD.strengths(lo, a, up, b, mu).sum(1)
        at = lo.J < 6
        np.testing.assert_allclose(total[at], 3 * (1 + .25) * (2 * lo.J[at] + 1), atol=1e-8)


class Use(unittest.TestCase):
    def test_labels_are_one_to_one(self):
        c = constants(TD, **MIXED)
        lv = TD.levels(c, 6)
        plain = TD.levels(constants(TD, **{k: v for k, v in MIXED.items() if k[0] not in "XZW"}), 6)
        for J in range(7):
            for C in range(5):
                a, b = (np.sort(x.qn[(x.J == J) & (x.qn[:, 1] == C), 3]) for x in (lv, plain))
                np.testing.assert_array_equal(a, b)
        self.assertEqual(TD._states_of(lv), (F2, E, F2))
        np.testing.assert_array_equal(_dominant(np.eye(3), [(0, 1), (2, 2)]), [1, 3, 3])

    def test_nine_states(self):
        """The pentad of CH4: nu1, nu3, 2 nu2 (A1 + E), nu2 + nu4 (F1 + F2), 2 nu4 (A1 + E + F2), with
        19 components in all."""
        m = SphericalTopPolyad(9, "ch4-pentad")
        species = (0, 4, 0, 2, 3, 4, 0, 2, 4)
        self.assertEqual(sum(tn.DIM[s] for s in species), 19)
        c = constants(m, states=9, **{f"sym{i}": s for i, s in enumerate(species, 1)},
                      **{f"G{i}": 50.0 * i for i in range(1, 10)}, X25=3.0, W26=5.0, W13=10.0)
        lv = m.levels(c, 3)
        for J in range(4):
            self.assertEqual(np.array(tn.DIM)[lv.qn[lv.J == J, 1]].sum(), 19 * (2 * J + 1))
        with self.assertRaises(ValueError):
            SphericalTopPolyad(10)

    def test_fit_of_a_dyad(self):
        from specnu import Session
        s = Session("spherical-top-polyad")
        truth = {"B1": 5.23, "B2": 5.31, "Bzeta1": 2.31, "G2": 222.1, "X12": 7.7, "T_E2": .01}
        s.update({"te": 1310.8, "constants": {"ground": {"Dt1": 4.4e-6}, "excited": truth},
                  "params": {"jmax": 7, "temperature": 200.0, "cutoff": 1e-6, "mu_b": .05}})
        r = s.simulate()
        state = r.upper.qn[r.lines.upper, 3]
        self.assertGreater((state == 2).sum(), 50)          # nu2 lines borrow all their intensity
        for i in range(0, len(r.lines), 3):
            q = s.line(i)
            s.assign(q["lower"], q["upper"], q["freq"])
        s.update({"te": 1310.7, "constants": {"excited": {"B1": 5.231, "B2": 5.309, "Bzeta1": 2.312,
                                                          "G2": 222.2, "X12": 7.72, "T_E2": 0.0}},
                  "vary": {"excited": list(truth), "te": True}})
        fit = s.fit()
        self.assertLess(fit.rms, 1e-6)
        got = {p["name"]: p["value"] for p in fit.params}
        for k, v in truth.items():
            self.assertAlmostEqual(got[k], v, 5, k)


if __name__ == "__main__":
    unittest.main()
