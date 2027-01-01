"""Tetrahedral spherical tops: group theory, the ground state, the F2 fundamental and their use in a
session. Every number is checked against a closed formula, a character formula or a brute-force
calculation with all degenerate components."""
import math
import unittest

import numpy as np

from specnu.models import tensorial as tn
from specnu.models.spherical_top import (SphericalTopF2, SphericalTopGround, _amplitude, _full_ops,
                                         _Product, _state)

# correlation O(3) -> O, computed independently from the character formula (xtds-spec, Feature 1)
CONTENT = {0: (1, 0, 0, 0, 0), 1: (0, 0, 0, 1, 0), 2: (0, 0, 1, 0, 1), 3: (0, 1, 0, 1, 1),
           4: (1, 0, 1, 1, 1), 5: (0, 0, 1, 2, 1), 6: (1, 1, 1, 1, 2), 7: (0, 1, 1, 2, 2),
           8: (1, 0, 2, 2, 2), 9: (1, 1, 1, 3, 2), 10: (1, 1, 2, 2, 3), 11: (0, 1, 2, 3, 3),
           12: (2, 1, 2, 3, 3)}
# eigenvalues of O4 and O6 per species (exact diagonalisation, xtds-spec Feature 4)
O4 = {2: {"F2": -48, "E": 72}, 3: {"A2": -720, "F2": -120, "F1": 360},
      4: {"F2": -1560, "E": 240, "F1": 840, "A1": 1680}, 5: {"E": -2520, "F2": 1680},
      6: {"A1": -7560, "A2": 3960, "E": 6840}}
O6 = {3: {"A2": -8640, "F1": -3600, "F2": 6480},
      4: {"A1": -100800, "F2": -25200, "F1": 5040, "E": 80640}, 5: {"E": -120960, "F2": 302400}}


def constants(model, **values):
    c = np.array([k.default for k in model.constants], float)
    for name, v in values.items():
        c[[k.name for k in model.constants].index(name)] = v
    return c


def species_eigenvalues(J, op):
    """{species: sorted eigenvalues} of a rotational operator in the symmetry-adapted blocks."""
    out = {}
    for C, (B, _, _) in _state(J, 0).items():
        out[tn.SPECIES[C]] = np.linalg.eigvalsh(B.T @ op @ B)
    return out


class Group(unittest.TestCase):
    def test_character_table_is_orthonormal(self):
        chi = tn.characters()
        np.testing.assert_allclose(chi @ chi.T / 24, np.eye(5), atol=1e-12)
        self.assertEqual(sorted(tn.classes().count(c) for c in tn.CLASSES), [1, 3, 6, 6, 8])

    def test_irreps_are_representations(self):
        _, M = tn.group()
        where = {np.rint(m).astype(int).tobytes(): i for i, m in enumerate(M)}
        for rep in tn.irreps():
            for a in range(24):
                for b in range(24):
                    c = where[np.rint(M[a] @ M[b]).astype(int).tobytes()]
                    np.testing.assert_allclose(rep[a] @ rep[b], rep[c], atol=1e-12)

    def test_content_of_D_J(self):
        for J, want in CONTENT.items():
            self.assertEqual(tn.content(J), want, J)
        for J in range(0, 41):
            self.assertEqual(sum(d * n for d, n in zip(tn.DIM, tn.content(J))), 2 * J + 1)

    def test_rotation_matrices_have_the_characters_of_D_J(self):
        angle = {"E": 0, "8C3": 2 * math.pi / 3, "3C2": math.pi, "6C4": math.pi / 2,
                 "6C2'": math.pi}
        for J in (0, 1, 4, 7):
            D = tn.rotation_matrices(J)
            for g, c in enumerate(tn.classes()):
                a = angle[c]
                want = 2 * J + 1 if a == 0 else math.sin((J + 0.5) * a) / math.sin(a / 2)
                self.assertAlmostEqual(np.trace(D[g]).real, want, places=10)
                np.testing.assert_allclose(D[g] @ D[g].conj().T, np.eye(2 * J + 1), atol=1e-12)

    def test_adapted_bases_are_orthonormal_and_transform_correctly(self):
        for J in (5, 9):
            T = tn.rotation_matrices(J)
            for C, (B, bases, _) in _state(J, 0).items():
                self.assertEqual(B.shape[1], tn.content(J)[C])
                np.testing.assert_allclose(B.T @ B, np.eye(B.shape[1]), atol=1e-12)
                # the kept component is an eigenvector of the diagonal projector of its species
                P = tn.projector(T, C, tn.COMPONENT[C], tn.COMPONENT[C])
                np.testing.assert_allclose(P @ B, B, atol=1e-10)
                for other in bases.values():
                    np.testing.assert_allclose(other.T @ other, np.eye(B.shape[1]), atol=1e-10)

    def test_a1_operators_need_ranks_0_4_6_8_9_10_12(self):
        have = [K for K in range(13) if tn.content(K)[0]]
        self.assertEqual(have, [0, 4, 6, 8, 9, 10, 12])


class CubicOperators(unittest.TestCase):
    def test_O4_and_O6_commute_with_the_group(self):
        for J in (3, 6, 10):
            o4, o6 = tn.stevens(J)
            for D in tn.rotation_matrices(J):
                self.assertLess(np.abs(D @ o4 - o4 @ D).max(), 1e-8 * np.abs(o4).max())
                self.assertLess(np.abs(D @ o6 - o6 @ D).max(), 1e-8 * np.abs(o6).max())

    def test_eigenvalues_match_the_table(self):
        for table, k in ((O4, 0), (O6, 1)):
            for J, values in table.items():
                got = species_eigenvalues(J, tn.stevens(J)[k])
                for C, want in values.items():
                    np.testing.assert_allclose(got[C], want, rtol=1e-10, err_msg=f"J={J} {C}")
        f1 = species_eigenvalues(5, tn.stevens(5)[0])["F1"]
        np.testing.assert_allclose(f1, [-720 * math.sqrt(21), 720 * math.sqrt(21)], rtol=1e-12)
        f2 = species_eigenvalues(6, tn.stevens(6)[0])["F2"]
        np.testing.assert_allclose(f2, [-3724.388, 6124.388], atol=1e-3)

    def test_weighted_traces_vanish(self):
        for J in range(0, 15):
            for op in tn.stevens(J):
                self.assertAlmostEqual(np.trace(op) / max(1, np.abs(op).max()), 0.0, places=9)

    def test_classical_form_of_T4(self):
        """Jx^4 + Jy^4 + Jz^4 = O4/20 + X(3X - 1)/5; the constant is 236 at J = 4."""
        for J in (2, 4, 7):
            Jx, Jy, Jz = tn.jmat(J)
            s = sum(np.linalg.matrix_power(a, 4) for a in (Jx, Jy, Jz)).real
            X = J * (J + 1)
            np.testing.assert_allclose(s, tn.stevens(J)[0] / 20 + X * (3 * X - 1) / 5 * np.eye(2 * J + 1),
                                       atol=1e-9)
        self.assertEqual(20 * 59 // 5, 236)

    def test_tensorial_normalisation(self):
        """O4 = 4 sqrt 30 R^4(4,A1) and O6 = 8 sqrt 462 R^6(6,A1), with R^(K) the recursively
        coupled product of molecule-fixed J and the A1 combinations of the cubic literature."""
        J = 6
        R4 = tn.coupled_tensor(J, 4)
        a4 = math.sqrt(7 / 12) * R4[0] + math.sqrt(5 / 24) * (R4[4] + R4[-4])
        R6 = tn.coupled_tensor(J, 6)
        a6 = math.sqrt(1 / 8) * R6[0] - math.sqrt(7 / 16) * (R6[4] + R6[-4])
        o4, o6 = tn.stevens(J)
        np.testing.assert_allclose(o4, 4 * math.sqrt(30) * a4.real, atol=1e-8)
        np.testing.assert_allclose(o6, 8 * math.sqrt(462) * a6.real, atol=1e-6)
        self.assertLess(max(np.abs(a4.imag).max(), np.abs(a6.imag).max()), 1e-9)


class SpinWeights(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(tn.spin_weights_td(1), (5, 5, 2, 3, 3))          # CH4, SiH4, CF4
        self.assertEqual(tn.spin_weights_td(2), (15, 15, 12, 18, 18))     # CD4
        self.assertEqual(tn.spin_weights_oh(1), (2, 10, 8, 6, 6))         # SF6 (O labels)

    def test_high_J_average_is_16_over_12(self):
        g = tn.spin_weights_td(1)
        J = 200
        ratio = sum(a * b for a, b in zip(g, tn.content(J))) / (2 * J + 1)
        self.assertAlmostEqual(ratio, 16 / 12, delta=0.02)

    def test_model_weights_follow_2I(self):
        m = SphericalTopF2()
        np.testing.assert_array_equal(m.spin_weights_for(constants(m)), [5, 2, 3])
        np.testing.assert_array_equal(m.spin_weights_for(constants(m, **{"2I": 2})), [15, 12, 18])


class GroundState(unittest.TestCase):
    model = SphericalTopGround()

    def test_scalar_limit_is_degenerate_with_the_right_counts(self):
        B, D = 5.2410, 1.11e-4
        lv = self.model.levels(constants(self.model, B=B, D=D), 20)
        X = lv.J * (lv.J + 1.0)
        np.testing.assert_allclose(lv.energy, B * X - D * X * X, rtol=1e-12, atol=1e-10)
        d = np.array(tn.DIM)[lv.qn[:, 1]]
        for J in range(21):
            self.assertEqual(d[lv.J == J].sum(), 2 * J + 1)
        # literature check of the scalar part (xtds-spec Feature 7, 12CH4)
        self.assertAlmostEqual(lv.energy[lv.J == 1][0], 10.4816, places=3)
        self.assertAlmostEqual(lv.energy[lv.J == 2][0], 31.442, places=3)

    def test_tensor_splitting_follows_O4(self):
        lv = self.model.levels(constants(self.model, B=0.0, D=0.0, Dt=1.0), 6)
        for J, values in O4.items():
            for C, want in values.items():
                at = (lv.J == J) & (lv.qn[:, 1] == tn.SPECIES.index(C))
                np.testing.assert_allclose(np.sort(lv.energy[at]), np.atleast_1d(want) / 20,
                                           rtol=1e-10)
        # J = 0 and 1 are not split; at J = 2, E lies 6 Dt above F2
        e2 = {tn.SPECIES[c]: lv.energy[(lv.J == 2) & (lv.qn[:, 1] == c)][0] for c in (2, 4)}
        self.assertAlmostEqual(e2["E"] - e2["F2"], 6.0)

    def test_repeated_species_are_diagonalised_not_added(self):
        c = constants(self.model, Dt=3e-6, H4t=1e-9, H6t=2e-9)
        lv = self.model.levels(c, 8)
        for J in (5, 8):
            Jx, Jy, Jz = tn.jmat(J)
            X = J * (J + 1.0)
            o4, o6 = tn.stevens(J)
            H = (c[0] * X - c[1] * X * X) * np.eye(2 * J + 1) + (c[3] + c[4] * X) * o4 / 20 \
                + c[5] * o6 / 1848
            got = np.sort(np.repeat(lv.energy[lv.J == J], np.array(tn.DIM)[lv.qn[lv.J == J, 1]]))
            np.testing.assert_allclose(got, np.linalg.eigvalsh(H), atol=1e-9)

    def test_derivatives(self):
        m = self.model
        c = constants(m, Dt=4e-3, H4t=2e-5, H6t=3e-6, H=1e-7)
        lv = m.levels(c, 9)
        idx = np.arange(len(lv))
        d = m.derivatives(lv, idx)
        energy = [k for k, q in enumerate(m.constants) if q.kind == "energy"]
        np.testing.assert_allclose(d[:, energy] @ c[energy], lv.energy, rtol=1e-9, atol=1e-9)
        for k in energy:
            h = 1e-5 / max(1.0, np.abs(d[:, k]).max())      # moves every level by <= 1e-5
            up, dn = c.copy(), c.copy()
            up[k] += h
            dn[k] -= h
            fd = (m.levels(up, 9).energy - m.levels(dn, 9).energy) / (2 * h)
            np.testing.assert_allclose(d[:, k], fd, rtol=1e-5, atol=1e-6)

    def test_pure_rotation_obeys_the_selection_rules(self):
        m = self.model
        lv = m.levels(constants(m, Dt=4e-6), 6)
        pairs = m.block_pairs(lv, lv)
        self.assertTrue(pairs)
        species = lv.qn[lv.offset[:-1], 1]
        for a, b in pairs:
            self.assertEqual(species[b], tn.TIMES_A2[species[a]])
        self.assertGreater(sum(m.strengths(lv, a, lv, b, (1.0, 0, 0)).sum() for a, b in pairs), 0)
        self.assertTrue(all(not m.operators(lv, a, lv, b, (0.0, 1.0, 0)) for a, b in pairs))


class F2Band(unittest.TestCase):
    model = SphericalTopF2()
    B, BZ = 5.2410, 5.2410 * 0.055

    def levels(self, jmax=8, **extra):
        m = self.model
        lo = m.levels(constants(m, B=self.B, D=0.0), jmax)
        up = m.levels(constants(m, B=self.B, D=0.0, Bzeta=self.BZ, **{"F2 state": 1}, **extra), jmax)
        return lo, up

    def lines(self, lo, up):
        m, out = self.model, []
        for a, b in m.block_pairs(lo, up):
            S = m.strengths(lo, a, up, b, (0.0, 1.0, 0.0))
            for i, j in zip(*np.nonzero(S > 1e-12)):
                li, uj = lo.offset[a] + i, up.offset[b] + j
                out.append((li, uj, S[i, j]))
        return out

    def test_operators_commute_with_the_group(self):
        for J in (2, 5):
            T = _Product(J)
            for op in _full_ops(J, 1):
                for g in range(24):
                    self.assertLess(np.abs(T[g] @ op - op @ T[g]).max(), 1e-8)

    def test_first_order_levels_and_species(self):
        lo, up = self.levels()
        R = self.model.sublevel(up)
        X = up.J * (up.J + 1.0)
        jl = (X + 2 - R * (R + 1)) / 2
        np.testing.assert_allclose(up.energy, self.B * X - 2 * self.BZ * jl, atol=1e-9)
        d = np.array(tn.DIM)[up.qn[:, 1]]
        for J in range(9):
            at = up.J == J
            for r in (J - 1, J, J + 1):
                if r < abs(J - 1):          # R couples with l = 1 to J
                    continue
                self.assertEqual(d[at & (R == r)].sum(), 2 * r + 1)
                # the sublevel R holds the species of D(R) times A2
                want = [tn.content(r)[tn.TIMES_A2[c]] for c in range(5)]
                got = [int(((up.qn[:, 1] == c) & at & (R == r)).sum()) for c in range(5)]
                self.assertEqual(got, want, (J, r))
        # J = 1: R = 0 (A2), R = 1 (F2), R = 2 (E + F1)
        at = up.J == 1
        self.assertEqual({tn.SPECIES[c]: int(r) for c, r in zip(up.qn[at, 1], R[at])},
                         {"A2": 0, "F2": 1, "E": 2, "F1": 2})

    def test_branches_follow_the_closed_forms(self):
        lo, up = self.levels()
        R = self.model.sublevel(up)
        nu0 = -2 * self.BZ
        step = 2 * self.B * (1 - self.BZ / self.B)
        total = {}
        for li, uj, s in self.lines(lo, up):
            J, dJ = int(lo.J[li]), int(up.J[uj] - lo.J[li])
            self.assertEqual(R[uj], J)                      # R is conserved at lowest order
            nu = up.energy[uj] - lo.energy[li]
            want = {1: nu0 + step * (J + 1), 0: nu0, -1: nu0 - step * J}[dJ]
            self.assertAlmostEqual(nu, want, places=9)
            key = J, dJ
            total[key] = total.get(key, 0.0) + s * tn.DIM[lo.qn[li, 1]]
        for J in range(8):
            self.assertAlmostEqual(total.get((J, 1), 0), (2 * J + 1) * (2 * J + 3), places=8)
            self.assertAlmostEqual(total.get((J, 0), 0), (2 * J + 1) ** 2 if J else 0, places=8)
            self.assertAlmostEqual(total.get((J, -1), 0), (2 * J + 1) * (2 * J - 1) if J else 0,
                                   places=8)
        # line spacing 2B(1 - zeta) = 9.905 for zeta3 = 0.055
        self.assertAlmostEqual(step, 9.905, places=3)

    def test_one_component_carries_the_whole_line(self):
        """Summing |<C' s'|mu|C'' s''>|^2 over all components and dividing by d_C'' gives what
        the model computes from its one component per level, also with tensor terms."""
        m = self.model
        lo = m.levels(constants(m, Dt=2e-3), 5)
        up = m.levels(constants(m, Dt=1e-3, Bzeta=0.3, T_E=0.05, T_F=-0.03, etaJ=1e-3,
                                **{"F2 state": 1}), 5)
        for a, b in m.block_pairs(lo, up):
            Jl, Cl = (int(x) for x in lo.qn[lo.offset[a], :2])
            Ju, Cu = (int(x) for x in up.qn[up.offset[b], :2])
            got = m.strengths(lo, a, up, b, (0.0, 1.0, 0.0))
            A = _amplitude(Jl, 0, Ju, 1)
            Tl, Tu = tn.rotation_matrices(Jl), _Product(Ju)
            Bl, Bu = _state(Jl, 0)[Cl][0], _state(Ju, 1)[Cu][0]
            full = np.zeros_like(got)
            for sl in range(tn.DIM[Cl]):
                bl = _transfer(Tl, Cl, sl) @ Bl
                for su in range(tn.DIM[Cu]):
                    bu = _transfer(Tu, Cu, su) @ Bu
                    amp = (bl @ lo.vectors[a]).conj().T @ A.T @ (bu @ up.vectors[b])
                    full += np.abs(amp) ** 2
            np.testing.assert_allclose(got, full / tn.DIM[Cl], atol=1e-10, err_msg=f"{a} {b}")

    def test_dipole_is_of_species_A2(self):
        """No amplitude between a lower species and any upper species but C'' x A2."""
        for Jl, Ju in ((2, 3), (3, 3), (4, 3)):
            A = _amplitude(Jl, 0, Ju, 1)
            for Cl, (Bl, _, _) in _state(Jl, 0).items():
                for Cu, (_, bases, _) in _state(Ju, 1).items():
                    if Cu == tn.TIMES_A2[Cl]:
                        continue
                    for Bu in _all_components(Ju, 1, Cu):
                        for bl in _all_components(Jl, 0, Cl):
                            self.assertLess(np.abs(Bu.conj().T @ A @ bl).max(), 1e-10)

    def test_tensor_terms_split_sublevels_and_keep_sum_rules(self):
        m = self.model
        lo, up = self.levels(T_E=0.02, T_F=-0.015)
        split = up.energy[(up.J == 3)]
        self.assertGreater(len(np.unique(np.round(split, 6))), 3)
        # total strength from every lower level is still 3 (2J+1) mu^2, whatever the mixing
        per = {}
        for li, uj, s in self.lines(lo, up):
            per[li] = per.get(li, 0.0) + s
        for li, s in per.items():
            if lo.J[li] < 8:                # the top J lacks its R lines
                self.assertAlmostEqual(s, 3 * (2 * lo.J[li] + 1), places=8)

    def test_derivatives(self):
        m = self.model
        c = constants(m, Dt=3e-3, H4t=1e-5, Bzeta=0.3, etaJ=2e-3, T_E=0.04, T_F=-0.02,
                      **{"F2 state": 1})
        lv = m.levels(c, 6)
        d = m.derivatives(lv, np.arange(len(lv)))
        energy = [k for k, q in enumerate(m.constants) if q.kind == "energy"]
        np.testing.assert_allclose(d[:, energy] @ c[energy], lv.energy, atol=1e-9)
        for k in energy:
            h = 1e-5 / max(1.0, np.abs(d[:, k]).max())      # moves every level by <= 1e-5
            up, dn = c.copy(), c.copy()
            up[k] += h
            dn[k] -= h
            fd = (m.levels(up, 6).energy - m.levels(dn, 6).energy) / (2 * h)
            np.testing.assert_allclose(d[:, k], fd, rtol=1e-5, atol=1e-6, err_msg=m.constants[k].name)

    def test_batch_matrices_rebuild_the_levels(self):
        from specnu.core.batch import _matrices
        m = self.model
        c = constants(m, Dt=3e-3, Bzeta=0.3, T_E=0.04, T_F=-0.02, **{"F2 state": 1})
        fixed = tuple((k, float(c[k])) for k, q in enumerate(m.constants) if q.kind == "count")
        ref, blocks = _matrices(m, fixed, 5)
        lv = m.levels(c, 5)
        for b, (n, at, coef, _) in enumerate(blocks):
            H = np.zeros(n * n)
            H[at] = coef @ c
            H = H.reshape(n, n)
            H = np.tril(H) + np.tril(H, -1).T
            np.testing.assert_allclose(np.linalg.eigvalsh(H), lv.energy[lv.offset[b]:lv.offset[b + 1]],
                                       atol=1e-9)

    def test_partition_function_bookkeeping(self):
        m = self.model
        lo = m.levels(constants(m), 40)
        per_level = np.array([1.0, 2.0, 3.0])[m.spin_class(lo)]       # weights d_C: no spin
        for J in range(41):
            self.assertAlmostEqual(per_level[lo.J == J].sum() * (2 * J + 1), (2 * J + 1) ** 2)
        g = m.spin_weights_for(constants(m))[m.spin_class(lo)]          # CH4: 5, 2, 3
        kt = 0.6950348 * 296.0
        q = (g * (2 * lo.J + 1) * np.exp(-lo.energy / kt)).sum()
        classical = 16 / 12 * math.sqrt(math.pi) * (kt / 5.2410) ** 1.5
        self.assertAlmostEqual(q / classical, 1.0, delta=0.03)


class InSession(unittest.TestCase):
    def test_models_run_in_a_session(self):
        from specnu.models import register_model
        from specnu.session import Session
        register_model(SphericalTopF2())
        register_model(SphericalTopGround())
        s = Session("spherical-top-f2")
        s.update({"params": {"jmax": 8, "temperature": 150.0, "mu_b": 0.05, "mu_a": 0.0,
                             "spin_1": 5, "spin_2": 2, "spin_3": 3}})
        r = s.simulate()
        self.assertGreater(len(r.lines), 20)
        s = Session("spherical-top")
        s.update({"mode": "rotational",
                  "constants": {"ground": {"Dt": 4e-6}},
                  "params": {"jmax": 8, "temperature": 150.0, "mu_a": 2e-5}})
        r = s.simulate()
        self.assertGreater(len(r.lines), 5)


    def test_fit_recovers_the_constants(self):
        """Lines of a CH4 nu3-like band from known constants; a fit from shifted values gets them
        back (Hellmann-Feynman derivatives, labels by energy within each J and species)."""
        from specnu.models import register_model
        from specnu.session import Session
        register_model(SphericalTopF2())
        truth = {"ground": {"B": 5.2410, "D": 1.11e-4, "Dt": 4.4e-6},
                 "excited": {"B": 5.19, "D": 1.1e-4, "Dt": 4e-6, "Bzeta": 0.29, "T_E": 0.02,
                             "T_F": -0.01}}
        s = Session("spherical-top-f2")
        s.update({"te": 3019.5, "constants": truth,
                  "params": {"jmax": 7, "temperature": 150.0, "mu_b": 0.05, "cutoff": 1e-6}})
        r = s.simulate()
        for i in range(len(r.lines)):
            lo, up = r.lower.qn[r.lines.lower[i]], r.upper.qn[r.lines.upper[i]]
            s.assign(lo.tolist(), up.tolist(), float(r.lines.freq[i]))
        start = {"ground": {"B": 5.24}, "excited": {"B": 5.18, "Bzeta": 0.28, "T_E": 0.018}}
        s.update({"te": 3019.4, "constants": start,
                  "vary": {"ground": ["B"], "excited": ["B", "Bzeta", "T_E", "T_F"], "te": True}})
        res = s.fit()
        self.assertTrue(res.converged, res.message)
        self.assertLess(res.rms, 1e-6)
        got = {(p["state"], p["name"]): p["value"] for p in res.params}
        for st, values in truth.items():
            for name in ("B", "Bzeta", "T_E", "T_F"):
                if (st, name) in got:
                    self.assertAlmostEqual(got[st, name], values[name], places=6, msg=name)
        self.assertAlmostEqual(got["te", "te"], 3019.5, places=5)

def _transfer(T, C, comp):
    """Complex transfer operator from the kept component to `comp` (F components x and y
    come out imaginary in this phase convention)."""
    G = tn.irreps()[C][:, comp, tn.COMPONENT[C]]
    return tn.DIM[C] / 24 * sum(G[g] * T[g] for g in range(24) if G[g])


def _all_components(J, v, C):
    T = tn.rotation_matrices(J) if v == 0 else _Product(J)
    B = _state(J, v)[C][0]
    return [_transfer(T, C, s) @ B for s in range(tn.DIM[C])]


if __name__ == "__main__":
    unittest.main()


class SessionSpinDefaults(unittest.TestCase):
    def test_switching_to_a_spherical_top_sets_ch4_weights(self):
        from specnu.session import Session
        s = Session()
        s.update({"model": "spherical-top-f2"})
        p = s.state["params"]
        self.assertEqual((p["spin_1"], p["spin_2"], p["spin_3"]), (5.0, 2.0, 3.0))
        s.update({"model": "asymmetric-top"})
        self.assertEqual(s.state["params"]["spin_2"], 1.0)
