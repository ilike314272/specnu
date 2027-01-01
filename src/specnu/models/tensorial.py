"""Group theory of the cube for spherical-top molecules: O (isomorphic to Td), its irreducible
representations, rotation matrices in |J k>, the cubic tensor operators and nuclear-spin weights.

Everything here is computed numerically from the angular-momentum matrices; nothing is tabulated.

Conventions (kept throughout specnu.models.spherical_top):

- The rotational basis is |J k>, k = -J..J, with k the projection on the molecule-fixed z axis,
  which lies along a C4 (S4 in Td) axis; x and y lie along the other two.
- The molecule-fixed angular momentum obeys the anomalous commutation relations
  [Jx, Jy] = -i Jz. Its matrices are the complex conjugates of the standard ones:
  Jx and Jz as usual, Jy with the opposite sign, so that J+ = Jx + i Jy lowers k.
- N = -J obeys the normal relations and generates the rotations: the rotation by theta about the
  unit vector n acts on |J k> as exp(-i theta n.N). The vibrational angular momentum l of a
  triply degenerate mode is a normal angular momentum (spin 1) in the basis m = -1, 0, +1.
- The 24 rotations of the cube are built from C4 about z and C4 about y. g -> M(g), the 3 x 3
  rotation matrix, is read back from the rotation matrices, so the representations below are all
  representations of one and the same group.
- Irreducible representations (O labels, the same as the Td labels through the usual isomorphism
  C4 <-> S4, C2' <-> sigma_d): A1 = 1, A2 = chi(g) = sign of the axis permutation of M(g),
  E = the action of |M(g)| on (2z^2 - x^2 - y^2)/sqrt 6, (x^2 - y^2)/sqrt 2, F1 = M(g) on
  (x, y, z), F2 = chi(g) M(g).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

SPECIES = ("A1", "A2", "E", "F1", "F2")
DIM = (1, 1, 2, 3, 3)
#: species of C x A2 for every species C
TIMES_A2 = (1, 0, 2, 4, 3)
#: the component kept for each species (E: the first, F: z) and the component of C x A2 that an
#: operator of species A2 carries it to. E x A2 swaps the two E components; F1 x A2 = F2 keeps them.
COMPONENT = (0, 0, 0, 2, 2)
PARTNER = (0, 0, 1, 2, 2)
CLASSES = ("E", "8C3", "3C2", "6C4", "6C2'")
_ANGLE = {"E": 0.0, "8C3": 2 * math.pi / 3, "3C2": math.pi, "6C4": math.pi / 2, "6C2'": math.pi}
_E_BASIS = np.array([[-1.0, -1.0, 2.0], [1.0, -1.0, 0.0]]).T / np.array([math.sqrt(6), math.sqrt(2)])


# ---- angular momentum ----------------------------------------------------------------------

@lru_cache(256)
def spin_matrices(j):
    """Standard (normal) Sx, Sy, Sz of angular momentum j in the basis m = -j..j."""
    m = np.arange(-j, j + 1, dtype=float)
    up = np.sqrt(j * (j + 1.0) - m[:-1] * (m[:-1] + 1))      # <m+1|S+|m>
    Sp = np.diag(up, -1)
    Sx = (Sp + Sp.T) / 2
    Sy = (Sp - Sp.T) / 2j
    return Sx.astype(complex), Sy, np.diag(m).astype(complex)


@lru_cache(256)
def jmat(J):
    """Molecule-fixed (anomalous) Jx, Jy, Jz in |J k>."""
    Sx, Sy, Sz = spin_matrices(J)
    return Sx, -Sy, Sz


def _expm_h(theta, A):
    """exp(-i theta A) of a Hermitian A with integer or half-integer eigenvalues."""
    w, v = np.linalg.eigh(A)
    return (v * np.exp(-1j * theta * w)) @ v.conj().T


# ---- the group -----------------------------------------------------------------------------

def _generators(N):
    """Rotation matrices of C4z and C4y for the normal angular momentum N = (Nx, Ny, Nz)."""
    return _expm_h(math.pi / 2, N[2]), _expm_h(math.pi / 2, N[1])


def _adjoint(D, N):
    """The 3 x 3 matrix M with D N_b D^H = sum_a M_ab N_a."""
    M = np.empty((3, 3))
    for b in range(3):
        rotated = D @ N[b] @ D.conj().T
        for a in range(3):
            M[a, b] = (np.trace(N[a].conj().T @ rotated) / np.trace(N[a].conj().T @ N[a])).real
    return M


@lru_cache(1)
def group():
    """The 24 rotations of the cube: (words, M) where words[g] is a tuple of generator indices
    (0 = C4z, 1 = C4y) whose product, left to right, is element g, and M[g] its rotation matrix."""
    Sx, Sy, Sz = spin_matrices(1)
    N = (-Sx, Sy, -Sz)          # N = -J for J = 1, a normal angular momentum
    gens = [np.rint(_adjoint(D, N)) for D in _generators(N)]
    # the vibrational angular momentum l generates the same rotations
    l_gens = [np.rint(_adjoint(D, (Sx, Sy, Sz))) for D in _generators((Sx, Sy, Sz))]
    assert all(np.array_equal(a, b) for a, b in zip(gens, l_gens))
    words, mats = [()], [np.eye(3)]
    seen = {np.eye(3).astype(int).tobytes()}
    at = 0
    while at < len(words):
        for k, G in enumerate(gens):
            M = np.rint(mats[at] @ G)
            key = M.astype(int).tobytes()
            if key not in seen:
                seen.add(key)
                words.append(words[at] + (k,))
                mats.append(M)
        at += 1
    if len(words) != 24:
        raise RuntimeError("The cube group did not close on 24 elements.")
    return tuple(words), np.array(mats)


@lru_cache(1)
def classes():
    """Class name of every element."""
    _, M = group()
    out = []
    for m in M:
        tr = int(round(np.trace(m)))
        chi = int(round(np.linalg.det(np.abs(m))))
        out.append({3: "E", 0: "8C3", 1: "6C4"}.get(tr) or ("3C2" if chi > 0 else "6C2'"))
    return tuple(out)


@lru_cache(1)
def irreps():
    """Matrices of the five irreducible representations, irreps()[C][g]."""
    _, M = group()
    chi = np.array([np.linalg.det(np.abs(m)) for m in M]).round()
    E = np.array([_E_BASIS.T @ np.abs(m) @ _E_BASIS for m in M])
    return (np.ones((24, 1, 1)), chi[:, None, None], E, M.copy(), chi[:, None, None] * M)


@lru_cache(1)
def characters():
    """Character table: characters()[C][g]."""
    return np.array([[np.trace(r) for r in rep] for rep in irreps()])


def content(J):
    """Multiplicity n_C(J) of every species in D(J), from the character formula
    chi(alpha) = sin((J + 1/2) alpha) / sin(alpha / 2)."""
    chi_j = []
    for c in classes():
        a = _ANGLE[c]
        chi_j.append(2 * J + 1.0 if a == 0 else math.sin((J + 0.5) * a) / math.sin(a / 2))
    n = characters() @ np.array(chi_j) / 24
    return tuple(int(round(x)) for x in n)


def _word_product(words, gens):
    out = []
    for w in words:
        D = np.eye(len(gens[0]), dtype=complex)
        for k in w:
            D = D @ gens[k]
        out.append(D)
    return out


@lru_cache(16)
def rotation_matrices(J):
    """D(g) on |J k> for the 24 elements, as exp(-i theta n.N) with N = -J (molecule fixed)."""
    Jx, Jy, Jz = jmat(J)
    words, _ = group()
    return np.array(_word_product(words, _generators((-Jx, -Jy, -Jz))))


@lru_cache(1)
def vibration_matrices():
    """The F2 representation on the three components m = -1, 0, +1 of a triply degenerate
    vibration: chi(g) exp(-i theta n.l)."""
    l = spin_matrices(1)
    words, _ = group()
    chi = irreps()[1][:, 0, 0]
    return np.array(_word_product(words, _generators(l))) * chi[:, None, None]


def projector(T, species, row, col):
    """The transfer operator (d/24) sum_g Gamma_C(g)[row, col] T(g); with row = col the projector
    on component `row` of species C. Real for the components used here."""
    G = irreps()[species][:, row, col]
    if hasattr(T, "weighted"):                       # a representation that sums itself
        P = T.weighted(G)
    else:
        P = np.tensordot(G, np.asarray(T), axes=1)
    P = DIM[species] / 24 * np.asarray(P)
    if np.abs(P.imag).max(initial=0) > 1e-9:
        raise RuntimeError("A symmetry projector came out complex.")
    return P.real


def adapted_basis(T, species, component):
    """Orthonormal real columns spanning component `component` of species C in the
    representation T: an array [24, n, n], or an object whose weighted(w) is sum_g w_g T(g)."""
    P = projector(T, species, component, component)
    P = (P + P.T) / 2
    rank = int(round(np.trace(P)))
    # the range of P from P times a fixed random matrix, orthonormalised twice for accuracy
    probe = np.random.default_rng(12345).standard_normal((len(P), rank))
    Q = np.linalg.qr(P @ probe)[0]
    Q = np.linalg.qr(P @ Q)[0]
    if rank and (np.abs(P @ Q - Q).max() > 1e-8 or abs(np.trace(P @ P) - rank) > 1e-8):
        raise RuntimeError("A symmetry projector is not idempotent.")
    return Q


# ---- cubic tensor operators ----------------------------------------------------------------

@lru_cache(256)
def stevens(J):
    """The cubic invariants O4 = O4^0 + 5 O4^4 and O6 = O6^0 - 21 O6^4 (real, |J k>)."""
    Jx, Jy, Jz = jmat(J)
    X = J * (J + 1.0)
    I = np.eye(2 * J + 1)
    z = Jz.real
    Jp = (Jx + 1j * Jy).real
    Jm = Jp.T
    p4 = np.linalg.matrix_power(Jp, 4) + np.linalg.matrix_power(Jm, 4)
    z2 = z @ z
    z4 = z2 @ z2
    o40 = 35 * z4 - 30 * X * z2 + 25 * z2 + (3 * X * X - 6 * X) * I
    o44 = p4 / 2
    o60 = (231 * z4 @ z2 - 315 * X * z4 + 735 * z4 + 105 * X * X * z2 - 525 * X * z2 + 294 * z2
           + (-5 * X ** 3 + 40 * X * X - 60 * X) * I)
    a = 11 * z2 - (X + 38) * I
    o64 = (a @ p4 + p4 @ a) / 4
    return o40 + 5 * o44, o60 - 21 * o64


#: T4 = O4 / 20 = Jx^4 + Jy^4 + Jz^4 - X (3X - 1)/5 and T6 = O6 / 1848, whose leading classical
#: term is Jx^2 Jy^2 Jz^2 (O6 = 1848 Jx^2Jy^2Jz^2 + 84 J^2 (Jx^4+Jy^4+Jz^4) - 68 J^6 classically).
#: In the tensorial normalisation, O4 = 4 sqrt(30) R^4(4,A1) and O6 = 8 sqrt(462) R^6(6,A1).
T4_SCALE, T6_SCALE = 1 / 20, 1 / 1848


# ---- Clebsch-Gordan coefficients and coupled tensors ---------------------------------------

def clebsch(j1, m1, j2, m2, j, m):
    """<j1 m1 j2 m2 | j m> for integer or half-integer arguments (Racah's formula)."""
    if m1 + m2 != m or not abs(j1 - j2) <= j <= j1 + j2 or abs(m1) > j1 or abs(m2) > j2 \
            or abs(m) > j:
        return 0.0
    f = math.factorial

    def i(x):
        return int(round(x))
    pre = math.sqrt((2 * j + 1) * f(i(j1 + j2 - j)) * f(i(j1 - j2 + j)) * f(i(-j1 + j2 + j))
                    / f(i(j1 + j2 + j + 1)))
    pre *= math.sqrt(f(i(j1 + m1)) * f(i(j1 - m1)) * f(i(j2 + m2)) * f(i(j2 - m2)) * f(i(j + m))
                     * f(i(j - m)))
    s = 0.0
    for k in range(0, i(j1 + j2 - j) + 1):
        a = [i(j1 + j2 - j - k), i(j1 - m1 - k), i(j2 + m2 - k), i(j - j2 + m1 + k),
             i(j - j1 - m2 + k)]
        if min(a) < 0:
            continue
        s += (-1) ** k / (f(k) * math.prod(f(x) for x in a))
    return pre * s


def spherical_j(J):
    """Spherical components J_q, q = -1, 0, +1, of the molecule-fixed angular momentum:
    J_(+-1) = -+(Jx +- i Jy)/sqrt 2, J_0 = Jz."""
    Jx, Jy, Jz = jmat(J)
    return {1: -(Jx + 1j * Jy) / math.sqrt(2), 0: Jz, -1: (Jx - 1j * Jy) / math.sqrt(2)}


def coupled_tensor(J, rank):
    """R^(rank) = [...[[J x J]^(2) x J]^(3) ... x J]^(rank), the recursively coupled product of
    molecule-fixed J, as {q: matrix}."""
    one = spherical_j(J)
    T = dict(one)
    for k in range(2, rank + 1):
        new = {}
        for q in range(-k, k + 1):
            acc = np.zeros_like(one[0])
            for q1 in range(-(k - 1), k):
                q2 = q - q1
                if abs(q2) <= 1:
                    c = clebsch(k - 1, q1, 1, q2, k, q)
                    if c:
                        acc = acc + c * (T[q1] @ one[q2])
            new[q] = acc
        T = new
    return T


# ---- nuclear-spin statistics ---------------------------------------------------------------

# Number of cycles of the ligand permutation of each class of O, and whether it is odd.
# XY4 in Td(M): C3 ~ (123), C2 ~ (12)(34), C4 ~ (1234)*, C2' ~ (12)*.
_XY4_CYCLES = {"E": 4, "8C3": 2, "3C2": 2, "6C4": 1, "6C2'": 3}
# XY6 in O (rotations of the octahedron): C4 fixes two ligands and cycles four.
_XY6_CYCLES = {"E": 6, "8C3": 2, "3C2": 4, "6C4": 3, "6C2'": 3}


def _spin_rep(cycles, two_i):
    return np.array([(two_i + 1.0) ** cycles[c] for c in classes()])


def _multiplicity(chi):
    return characters() @ chi / 24


def spin_weights_td(two_i):
    """Nuclear-spin weights g(C), C = A1, A2, E, F1, F2, of an XY4 molecule in Td(M) with ligand
    spin I = two_i / 2. All pure permutations of Td(M) are even, so both A1 and A2 are allowed for
    the complete wavefunction and g(C) = n(A1 in C x Gns) + n(A2 in C x Gns).
    Weights per level: they already include the d_C components of the level."""
    ns = _spin_rep(_XY4_CYCLES, two_i)
    chars = characters()
    out = []
    for c in range(5):
        prod = chars[c] * ns
        out.append(_multiplicity(prod)[0] + _multiplicity(prod)[1])
    return tuple(int(round(x)) for x in out)


def spin_weights_oh(two_i):
    """Nuclear-spin weights of an octahedral XY6 molecule, in O labels (g and u alike), with ligand
    spin I = two_i / 2. C4 and C2' are odd permutations of the ligands, so the complete
    wavefunction must be A2 in O for fermions and A1 for bosons."""
    ns = _spin_rep(_XY6_CYCLES, two_i)
    chars = characters()
    allowed = 1 if two_i % 2 else 0
    return tuple(int(round(_multiplicity(chars[c] * ns)[allowed])) for c in range(5))


__all__ = ["SPECIES", "DIM", "TIMES_A2", "COMPONENT", "PARTNER", "CLASSES", "adapted_basis",
           "characters", "classes", "clebsch", "content", "coupled_tensor", "group", "irreps",
           "jmat", "projector", "rotation_matrices", "spherical_j", "spin_matrices",
           "spin_weights_oh", "spin_weights_td", "stevens", "vibration_matrices"]
