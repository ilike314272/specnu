"""A linear molecule without any of the algebra of the models, to test them against.

One electron shell with l = 1 and a spin S sits on a rigid rotor with the axis n. Everything is written
with laboratory components in the basis |R M_R>|l m_l>|S M_S>|I M_I>: products of matrices of simple
angular momenta and the direction n, whose matrix elements connect R with R +- 1. The component of l
along n is Lambda: the functions with l.n = 0 make a Sigma+ state, those with l.n = +-1 a Pi state.
Inside them l behaves as an electron in a p orbital does, and the constants of an effective
Hamiltonian follow from expectation values such as <3 cos^2 - 1> = -2/5.

F is known for every level from F^2, and a level is complete if F is well below the highest R.
"""
from math import sqrt

import numpy as np
import scipy.sparse as sp

from specnu.models.angular import cg2


def spin(j2):
    """j_x, j_y, j_z for 2j = `j2`, m from j down."""
    m = j2 / 2 - np.arange(j2 + 1)
    up = np.diag(np.sqrt(j2 / 2 * (j2 / 2 + 1) - m[1:] * (m[1:] + 1)), 1)
    return [(up + up.T) / 2, (up - up.T) / 2j, np.diag(m).astype(complex)]


class Molecule:
    """Operators in the space of the given spins (doubled) with the projection `M2`/2 of F."""

    def __init__(self, rmax, spins, M2):
        rotor = [(R, M) for R in range(rmax + 1) for M in range(R, -R - 1, -1)]
        n = len(rotor)
        Rx, Ry, Rz = (np.zeros((n, n), complex) for _ in range(3))
        sph = {p: np.zeros((n, n), complex) for p in (-1, 0, 1)}
        at = 0
        for R in range(rmax + 1):
            for big, small in zip((Rx, Ry, Rz), spin(2 * R)):
                big[at:at + 2 * R + 1, at:at + 2 * R + 1] = small
            at += 2 * R + 1
        for i, (R, M) in enumerate(rotor):
            for k, (Q, K) in enumerate(rotor):
                if abs(R - Q) == 1 and abs(M - K) <= 1:     # <R M|C^1_p|Q K>
                    sph[M - K][i, k] = sqrt((2 * Q + 1) / (2 * R + 1)) * cg2(2 * Q, 0, 2, 0, 2 * R, 0) \
                        * cg2(2 * Q, 2 * K, 2, 2 * (M - K), 2 * R, 2 * M)
        axis = [(sph[-1] - sph[1]) / sqrt(2), 1j * (sph[-1] + sph[1]) / sqrt(2), sph[0]]
        sizes = [n] + [s + 1 for s in spins]
        m2 = np.array([2 * M for _, M in rotor])
        for s in spins:
            m2 = np.add.outer(m2, s - 2 * np.arange(s + 1)).ravel()
        keep = np.flatnonzero(m2 == M2)

        def full(m, place):
            # the matrices do not keep M one by one, so products are taken before the cut
            out = np.eye(1)
            for i, size in enumerate(sizes):
                out = np.kron(out, m if i == place else np.eye(size))
            return out
        self.R = [full(x, 0) for x in (Rx, Ry, Rz)]
        self.n = [full(x, 0) for x in axis]
        self.j = [[full(x, i + 1) for x in spin(s)] for i, s in enumerate(spins)]
        self.parity = full(np.diag([(-1.0) ** R for R, _ in rotor]), 0)
        self.keep = keep

    def cut(self, m):
        return m[np.ix_(self.keep, self.keep)]


def dot(a, b):
    return sum(x @ y for x, y in zip(a, b))


def levels(H, F_squared, parity, projector, fmax2):
    """{(2F, parity +1 or -1): sorted energies} of H inside the space of the projector."""
    w, v = np.linalg.eigh(projector)
    v = v[:, w > .5]
    out, sub = {}, [v.conj().T @ m @ v for m in (H, F_squared, parity)]
    w, u = np.linalg.eigh(sub[1] + 1e3 * sub[2])        # F and parity together
    label = [(s, int(round(sqrt(max(4 * (x - 1e3 * s) + 1, 0)) - 1))) for x in w for s in [1 if x > 0 else -1]]
    for key in sorted(set(label)):
        if key[1] <= fmax2:
            at = [i for i, k in enumerate(label) if k == key]
            out[key[1], key[0]] = np.linalg.eigvalsh(u[:, at].conj().T @ sub[0] @ u[:, at])
    return out


class Top:
    """A rigid asymmetric top |N K M> with spins, |S M_S>|I M_I>...: `N`[g] and `j`[i][g] are the components of
    N and of the spins along the molecular axes g = a, b, c (z, x, y), `lab`[i] the spins and `L` the angular
    momentum N in the laboratory, all as sparse matrices."""

    def __init__(self, nmax, spins, M2):
        from specnu.models.asymmetric_top import _cg
        basis = [(N, K, M) for N in range(nmax + 1) for K in range(-N, N + 1) for M in range(N, -N - 1, -1)]
        n, where = len(basis), {b: i for i, b in enumerate(basis)}
        D = {}                  # <N' K' M'|D^1*_pq|N K M>
        for p in (-1, 0, 1):
            for q in (-1, 0, 1):
                m = D[p, q] = np.zeros((n, n), complex)
                for k, (N, K, M) in enumerate(basis):
                    for N2 in (N - 1, N, N + 1):
                        i = where.get((N2, K + q, M + p))
                        if i is not None and N + N2:
                            m[i, k] = sqrt((2 * N + 1) / (2 * N2 + 1)) * _cg(N, np.array([M]), p, N2)[0] \
                                * _cg(N, np.array([K]), q, N2)[0]
        r = sqrt(.5)
        unit = {"a": {0: 1}, "b": {1: -r, -1: r}, "c": {1: -1j * r, -1: -1j * r}}
        cosine = {}
        for g, parts in unit.items():
            v = {p: sum(u * D[p, q] for q, u in parts.items()) for p in (-1, 0, 1)}
            for P, m in (("X", r * (v[-1] - v[1])), ("Y", 1j * r * (v[-1] + v[1])), ("Z", v[0])):
                assert np.abs(m - m.conj().T).max() < 1e-12
                cosine[P, g] = m
        up = np.zeros((n, n))                   # <K+1|N_b - i N_c|K>, anomalous commutators
        for (N, K, M), i in where.items():
            if K < N:
                up[where[N, K + 1, M], i] = sqrt(N * (N + 1) - K * (K + 1))
        Ng = [np.diag([complex(K) for _, K, _ in basis]), (up + up.T) / 2, (up - up.T) * .5j]
        lab, at = [np.zeros((n, n), complex) for _ in range(3)], 0
        for N in range(nmax + 1):
            for K in range(2 * N + 1):
                for big, small in zip(lab, spin(2 * N)):
                    big[at:at + 2 * N + 1, at:at + 2 * N + 1] = small
                at += 2 * N + 1
        sizes = [n] + [s + 1 for s in spins]
        m2 = np.array([2 * M for _, _, M in basis])
        for s in spins:
            m2 = np.add.outer(m2, s - 2 * np.arange(s + 1)).ravel()
        self.keep = np.flatnonzero(m2 == M2)

        def full(m, place):
            out = sp.identity(1, format="csr")
            for i, size in enumerate(sizes):
                out = sp.kron(out, m if i == place else sp.identity(size), format="csr")
            return out
        self.N, self.L = [full(x, 0) for x in Ng], [full(x, 0) for x in lab]
        phi = {k: full(x, 0) for k, x in cosine.items()}
        self.lab = [[full(x, i + 1) for x in spin(s)] for i, s in enumerate(spins)]
        self.j = [[sum(phi[P, g] @ x for P, x in zip("XYZ", s)) for g in "abc"] for s in self.lab]

    def cut(self, m):
        return m[self.keep][:, self.keep].toarray()
