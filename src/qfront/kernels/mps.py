"""Exact matrix-product-state (MPS) evaluation of the encodings and their kernels (extension protocol X3).

Proposition 3 of the paper: across the cut between qubits k and k+1, the Schmidt rank of a state prepared by a
circuit is at most 2^m, with m the number of two-qubit gates acting across the cut (a CNOT and a diagonal two-qubit
phase each have operator Schmidt rank 2). As implemented in `qfront.encodings.states`:
    E2p  m <= 2  (ring gate k -> k+1 and the closing gate n-1 -> 0)          bond dimension <= 4
    E5   m <= L = 2 (one ZZ phase per layer, linear chain)                   bond dimension <= 4
    E6   m <= 2L = 6 (two ring gates per layer, L = 3)                         bond dimension <= 64
for every n. E1 and E2 are product states (bond dimension 1); E3 has a closed form (`kernels.quantum.fqk_closed`).

The states are built gate by gate with the conventions of `encodings/states.py` (qubit 0 is site 0 and the most
significant bit). A two-qubit gate between neighbours is applied directly and split by SVD; the closing gate of a
ring is applied as a bond-2 matrix-product operator and the MPS is recompressed. Singular values below
`CUT` x the largest are dropped, which is exact to rounding (decision, extension protocol section 1, X3).

    states = encode_mps("E6", X, s)          # list of MPS, one per row
    K = fqk_mps(states_a, states_b)          # |<a|b>|^2, by MPS overlap, O(n chi^3) per pair
    rho = rdm1_mps(states)                   # (N, n, 2, 2) one-qubit reduced density matrices -> kernels.quantum.pqk_from_rdms
"""
from __future__ import annotations

import numpy as np

from qfront.encodings.states import E6_LAYERS, n_qubits

CUT = 1e-14
BOUND = {"E1": 1, "E2": 1, "E2p": 4, "E5": 4, "E6": 64}

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_P0 = np.diag([1.0, 0.0]).astype(complex)
_P1 = np.diag([0.0, 1.0]).astype(complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_CNOT = np.kron(_P0, np.eye(2)) + np.kron(_P1, _X)          # control = first (left) factor


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


class MPS:
    """Tensors A[q] of shape (chi_left, 2, chi_right); |psi> = sum A[0][:, b0, :] ... A[n-1][:, b_n-1, :]."""

    def __init__(self, n: int):
        self.A = [np.zeros((1, 2, 1), dtype=complex) for _ in range(n)]
        for a in self.A:
            a[0, 0, 0] = 1.0
        self.max_bond = 1

    @property
    def n(self) -> int:
        return len(self.A)

    def bonds(self) -> list[int]:
        return [a.shape[2] for a in self.A[:-1]]

    def _note(self):
        self.max_bond = max(self.max_bond, max(self.bonds(), default=1))

    def apply1(self, U: np.ndarray, q: int):
        self.A[q] = np.einsum("ab,lbr->lar", U, self.A[q])

    def apply2(self, G: np.ndarray, q: int):
        """4x4 gate G on neighbours (q, q+1), q the more significant (left) factor; exact SVD split."""
        a, b = self.A[q], self.A[q + 1]
        th = np.einsum("lis,sjr->lijr", a, b)
        th = np.einsum("ijkl,aklr->aijr", G.reshape(2, 2, 2, 2), th)
        L, _, _, R = th.shape
        u, sv, vh = np.linalg.svd(th.reshape(L * 2, 2 * R), full_matrices=False)
        k = max(1, int((sv > CUT * sv[0]).sum()))
        self.A[q] = u[:, :k].reshape(L, 2, k)
        self.A[q + 1] = (sv[:k, None] * vh[:k]).reshape(k, 2, R)
        self._note()

    def cnot(self, c: int, t: int):
        if abs(c - t) == 1:
            G = _CNOT if c < t else np.kron(np.eye(2), _P0) + np.kron(_X, _P1)
            self.apply2(G, min(c, t))
        else:
            self._long_controlled(c, t, _X)

    def _long_controlled(self, c: int, t: int, V: np.ndarray):
        """Controlled-V between distant sites as the bond-2 MPO P0_c (x) I_t + P1_c (x) V_t, then recompression."""
        lo, hi = min(c, t), max(c, t)
        ops_c, ops_t = (_P0, _P1), (np.eye(2, dtype=complex), V)
        for q in range(lo, hi + 1):
            a = self.A[q]
            l, _, r = a.shape
            if q == lo:
                W = np.stack([ops_c[i] if q == c else ops_t[i] for i in range(2)], axis=-1)     # (2, 2, 2): out, in, bond
                new = np.einsum("oiw,lir->lowr", W, a).reshape(l, 2, 2 * r)
            elif q == hi:
                W = np.stack([ops_c[i] if q == c else ops_t[i] for i in range(2)], axis=0)      # (bond, out, in)
                new = np.einsum("woi,lir->wlor", W, a).reshape(2 * l, 2, r)
            else:
                new = np.einsum("wv,lir->wlivr", np.eye(2), a).reshape(2 * l, 2, 2 * r)
            self.A[q] = new
        self.compress()

    def compress(self):
        """Left-to-right QR, then right-to-left SVD with the relative cut CUT (exact up to rounding)."""
        for q in range(self.n - 1):
            l, _, r = self.A[q].shape
            Q, Rm = np.linalg.qr(self.A[q].reshape(l * 2, r))
            self.A[q] = Q.reshape(l, 2, -1)
            self.A[q + 1] = np.einsum("ab,bjr->ajr", Rm, self.A[q + 1])
        for q in range(self.n - 1, 0, -1):
            l, _, r = self.A[q].shape
            u, sv, vh = np.linalg.svd(self.A[q].reshape(l, 2 * r), full_matrices=False)
            k = max(1, int((sv > CUT * sv[0]).sum()))
            self.A[q] = vh[:k].reshape(k, 2, r)
            self.A[q - 1] = np.einsum("lir,rk->lik", self.A[q - 1], u[:, :k] * sv[:k])
        self._note()

    def dense(self) -> np.ndarray:
        out = self.A[0].reshape(2, -1)
        for a in self.A[1:]:
            out = np.einsum("pl,lir->pir", out, a).reshape(-1, a.shape[2])
        return out.reshape(-1)


# ---------- encodings, gate by gate (conventions of encodings/states.py) ----------
def _e2_unitary(a, phi):
    c, sn, e = np.cos(a), np.sin(a), np.exp(1j * phi)
    return np.array([[c, -sn], [e * sn, e * c]], dtype=complex)


def _ring(m: MPS):
    n = m.n
    if n == 1:
        return
    pairs = [(0, 1), (1, 0)] if n == 2 else [(j, (j + 1) % n) for j in range(n)]
    for c, t in pairs:
        m.cnot(c, t)


def _state(encoding: str, x: np.ndarray, s: float, layers: int = 2) -> MPS:
    R = len(x)
    n = n_qubits(encoding, R)
    m = MPS(n)
    if encoding == "E1":
        for q in range(n):
            m.apply1(_ry(2 * s * x[q]), q)
    elif encoding in ("E2", "E2p"):
        Us = [_e2_unitary(s * x[2 * q], 2 * s * x[2 * q + 1]) for q in range(n)]
        for q in range(n):
            m.apply1(Us[q], q)
        if encoding == "E2p":
            _ring(m)
            for q in range(n):
                m.apply1(Us[q], q)
    elif encoding == "E5":
        y = s * x
        for _ in range(layers):
            for q in range(n):
                m.apply1(_H, q)
            for q in range(n):                         # exp(-i y_q z_q), z = +1 on |0>
                m.apply1(np.diag([np.exp(-1j * y[q]), np.exp(1j * y[q])]), q)
            for q in range(n - 1):                     # exp(-i c z_q z_q+1), c = (pi - y_q)(pi - y_q+1)
                c = (np.pi - y[q]) * (np.pi - y[q + 1])
                m.apply2(np.diag(np.exp(-1j * c * np.array([1, -1, -1, 1]))), q)
    elif encoding == "E6":
        for _ in range(E6_LAYERS):
            for q in range(n):
                m.apply1(_ry(2 * s * x[q]), q)
            _ring(m)
    else:
        raise ValueError(f"{encoding}: no MPS construction (E3 has a closed form)")
    return m


def encode_mps(encoding: str, X: np.ndarray, s: float) -> list[MPS]:
    return [_state(encoding, np.asarray(x, dtype=float), float(s)) for x in np.asarray(X, dtype=float)]


# ---------- kernels ----------
def _padded(states: list[MPS]) -> list[np.ndarray]:
    """Stack the tensors of all states, zero-padded to the largest bond at each position (exact)."""
    n = states[0].n
    out = []
    for q in range(n):
        l = max(s.A[q].shape[0] for s in states)
        r = max(s.A[q].shape[2] for s in states)
        T = np.zeros((len(states), l, 2, r), dtype=complex)
        for i, s in enumerate(states):
            a = s.A[q]
            T[i, :a.shape[0], :, :a.shape[2]] = a
        out.append(T)
    return out


def overlaps(states_a: list[MPS], states_b: list[MPS]) -> np.ndarray:
    """<a|b> for every pair, row by row of a, batched over b; O(n chi^3) per pair."""
    Tb = _padded(states_b)
    G = np.empty((len(states_a), len(states_b)), dtype=complex)
    for i, a in enumerate(states_a):
        E = np.ones((len(states_b), 1, 1), dtype=complex)                 # (Nb, chi_a, chi_b)
        for q, B in enumerate(Tb):                                     # batched matrix products (BLAS)
            Aq = a.A[q].conj()
            Nb, ca, cb = E.shape
            ca2 = Aq.shape[2]
            T = np.swapaxes(E, 1, 2) @ Aq.reshape(ca, 2 * ca2)           # (Nb, cb, 2 ca2): sum over a
            T = T.reshape(Nb, cb * 2, ca2)
            E = np.swapaxes(T, 1, 2) @ B.reshape(Nb, cb * 2, B.shape[3])  # (Nb, ca2, cd): sum over b and i
        G[i] = E[:, 0, 0]
    return G


def fqk_mps(states_a: list[MPS], states_b: list[MPS]) -> np.ndarray:
    return np.abs(overlaps(states_a, states_b)) ** 2


def rdm1_mps(states: list[MPS]) -> np.ndarray:
    """(N, n, 2, 2) one-qubit reduced density matrices from left and right environments."""
    N, n = len(states), states[0].n
    out = np.empty((N, n, 2, 2), dtype=complex)
    for i, m in enumerate(states):
        Ls = [np.ones((1, 1), dtype=complex)]
        for a in m.A[:-1]:
            Ls.append(np.einsum("ab,aic,bid->cd", Ls[-1], a.conj(), a))
        Rr = np.ones((1, 1), dtype=complex)
        for q in range(n - 1, -1, -1):
            a = m.A[q]
            # rho[i, j] = sum psi(..i..) psi*(..j..); L is (bra, ket), R is (ket, bra)
            out[i, q] = np.einsum("ab,bid,ajc,dc->ij", Ls[q], a, a.conj(), Rr)
            Rr = np.einsum("aic,bid,cd->ab", a, a.conj(), Rr)
        tr = np.trace(out[i, 0])
        out[i] /= tr
    return out
