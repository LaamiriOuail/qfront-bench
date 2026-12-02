"""L4 encodings as exact statevectors (protocol section 4.2).

Input: X of shape (N, R), already min-max scaled to [-1, 1] on the training subsample (layer L3), and the
bandwidth s, which rescales the input before the circuit (LR120: x~ = c x; LR151 eq. 3).

Conventions:
    RY(t) = exp(-i t Y / 2), RZ(t) = exp(-i t Z / 2), P(phi) = diag(1, e^{i phi}).
    Qubit 0 is the most significant bit of the basis index; Z|b> = (-1)^b |b>.

Qubit counts: E1 R, E2 R/2, E2p R/2, E3 log2(R) + 1, E5 R, E6 R.
"""
from __future__ import annotations

import numpy as np

CDTYPE = np.complex128
E6_LAYERS = 3          # protocol section 4.2 [decision]


def n_qubits(encoding: str, R: int) -> int:
    if encoding in ("E1", "E5", "E6"):
        return R
    if encoding in ("E2", "E2p"):
        return R // 2
    if encoding == "E3":
        return int(np.log2(R)) + 1
    raise ValueError(encoding)


# ---------- small helpers ----------
def _kron_rows(single: np.ndarray) -> np.ndarray:
    """single: (N, n, 2) per-qubit amplitudes -> (N, 2**n) product state, qubit 0 most significant."""
    out = single[:, 0, :]
    for q in range(1, single.shape[1]):
        out = (out[:, :, None] * single[:, q, None, :]).reshape(out.shape[0], -1)
    return out


def _apply_1q(psi: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
    """Apply per-sample 2x2 unitaries U (N, 2, 2) to qubit q of psi (N, 2**n)."""
    N = psi.shape[0]
    t = psi.reshape(N, 2**q, 2, 2 ** (n - q - 1))
    t = np.einsum("nab,nibj->niaj", U, t)
    return t.reshape(N, -1)


def _apply_cnot(psi: np.ndarray, c: int, t: int, n: int) -> np.ndarray:
    idx = np.arange(2**n)
    cbit = (idx >> (n - 1 - c)) & 1
    flipped = idx ^ (cbit << (n - 1 - t))
    return psi[:, flipped]


def _fwht(a: np.ndarray) -> np.ndarray:
    """Normalised Walsh-Hadamard transform (= H on every qubit) along the last axis."""
    a = a.copy()
    n = a.shape[-1]
    h = 1
    while h < n:
        a = a.reshape(a.shape[:-1] + (n // (2 * h), 2, h))
        x = a[..., 0, :].copy()
        y = a[..., 1, :].copy()
        a[..., 0, :] = x + y
        a[..., 1, :] = x - y
        a = a.reshape(a.shape[:-3] + (n,))
        h *= 2
    return a / np.sqrt(n)


def _z_signs(n: int) -> np.ndarray:
    """(2**n, n) matrix of Z eigenvalues z_i = (-1)^{b_i}, qubit 0 most significant."""
    b = (np.arange(2**n)[:, None] >> np.arange(n)[::-1]) & 1
    return 1 - 2 * b


def cnot_ring_permutation(n: int) -> np.ndarray:
    """Index array of the ring of CNOTs j -> j+1 mod n, applied in order (none for n = 1): psi -> psi[:, perm]."""
    perm = np.arange(2**n)
    for c in range(n if n > 1 else 0):
        t = (c + 1) % n
        idx = np.arange(2**n)
        perm = perm[idx ^ (((idx >> (n - 1 - c)) & 1) << (n - 1 - t))]
    return perm


# ---------- encodings ----------
def e1(X: np.ndarray, s: float) -> np.ndarray:
    """Angle: (x) RY(2 s x_i)|0> = cos(s x_i)|0> + sin(s x_i)|1>  (Schuld & Killoran, LR033)."""
    a = s * X
    single = np.stack([np.cos(a), np.sin(a)], axis=-1).astype(CDTYPE)
    return _kron_rows(single)


def _e2_single(X: np.ndarray, s: float) -> np.ndarray:
    a = s * X[:, 0::2]
    phi = 2 * s * X[:, 1::2]
    return np.stack([np.cos(a), np.exp(1j * phi) * np.sin(a)], axis=-1).astype(CDTYPE)


def e2(X: np.ndarray, s: float) -> np.ndarray:
    """Dense angle: cos(s x_2j)|0> + e^{2 i s x_2j+1} sin(s x_2j)|1>  (LaRose & Coyle, LR049, Def. 2)."""
    return _kron_rows(_e2_single(X, s))


def _e2_unitaries(X: np.ndarray, s: float) -> np.ndarray:
    """Per-sample, per-qubit U = P(2 s x_2j+1) RY(2 s x_2j); U|0> is the E2 single-qubit state."""
    a = s * X[:, 0::2]
    phi = 2 * s * X[:, 1::2]
    c, sn, e = np.cos(a), np.sin(a), np.exp(1j * phi)
    U = np.empty(a.shape + (2, 2), dtype=CDTYPE)
    U[..., 0, 0] = c
    U[..., 0, 1] = -sn
    U[..., 1, 0] = e * sn
    U[..., 1, 1] = e * c
    return U


def e2p(X: np.ndarray, s: float) -> np.ndarray:
    """Entangled dense angle: E2 layer -> CNOT ring (j -> j+1 mod n; none if n = 1) -> E2 layer (decision)."""
    U = _e2_unitaries(X, s)
    N, n = U.shape[0], U.shape[1]
    psi = np.zeros((N, 2**n), dtype=CDTYPE)
    psi[:, 0] = 1.0
    for q in range(n):
        psi = _apply_1q(psi, U[:, q], q, n)
    if n > 1:
        pairs = [(0, 1), (1, 0)] if n == 2 else [(j, (j + 1) % n) for j in range(n)]
        for c, t in pairs:
            psi = _apply_cnot(psi, c, t, n)
    for q in range(n):
        psi = _apply_1q(psi, U[:, q], q, n)
    return psi


def e3(X: np.ndarray, s: float) -> np.ndarray:
    """Padded amplitude: (s x_1..s x_R, kappa..kappa)/norm, 2R amplitudes, kappa = 1/2**n (Bowles et al., LR130)."""
    N, R = X.shape
    if R & (R - 1):
        raise ValueError(f"E3 needs R to be a power of two (got {R})")
    n = n_qubits("E3", R)
    kappa = 1.0 / 2**n
    v = np.concatenate([s * X, np.full((N, R), kappa)], axis=1).astype(CDTYPE)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def e5_phases(Y: np.ndarray) -> np.ndarray:
    """f_z(y) = sum_i y_i z_i + sum_(i,i+1) (pi - y_i)(pi - y_i+1) z_i z_i+1, linear chain (LR034; LR151 eq. 2-4)."""
    N, n = Y.shape
    Z = _z_signs(n)
    f = Y @ Z.T
    for i in range(n - 1):
        f += np.outer((np.pi - Y[:, i]) * (np.pi - Y[:, i + 1]), Z[:, i] * Z[:, i + 1])
    return f


def e5(X: np.ndarray, s: float, layers: int = 2) -> np.ndarray:
    """IQP/ZZ: [D(s x) H^n]^L |0>, D(y)|z> = exp(-i f_z(y))|z>  (Qiskit ZZFeatureMap, reps = L, linear)."""
    N, n = X.shape
    D = np.exp(-1j * e5_phases(s * X))
    psi = np.full((N, 2**n), 2 ** (-n / 2), dtype=CDTYPE)  # H^n |0>
    psi = D * psi
    for _ in range(layers - 1):
        psi = D * _fwht(psi)
    return psi


def e6(X: np.ndarray, s: float, layers: int = E6_LAYERS) -> np.ndarray:
    """Angle re-uploading: L repetitions of [(x) RY(2 s x_i), CNOT ring] on |0> (LR035, LR038; L = 3 is a decision)."""
    N, n = X.shape
    a = s * X
    c, sn = np.cos(a), np.sin(a)
    U = np.stack([np.stack([c, -sn], -1), np.stack([sn, c], -1)], -2).astype(CDTYPE)
    perm = cnot_ring_permutation(n)
    psi = np.zeros((N, 2**n), dtype=CDTYPE)
    psi[:, 0] = 1.0
    for _ in range(layers):
        for q in range(n):
            psi = _apply_1q(psi, U[:, q], q, n)
        psi = psi[:, perm]
    return psi


ENCODERS = {"E1": e1, "E2": e2, "E2p": e2p, "E3": e3, "E5": e5, "E6": e6}


def encode(encoding: str, X: np.ndarray, s: float, batch: int | None = None) -> np.ndarray:
    """Statevectors for all rows of X. With `batch`, rows are encoded in chunks so the temporary arrays of the
    E5 construction (phases, diagonal, two transform copies) stay at batch x 2^n instead of N x 2^n."""
    X = np.asarray(X, dtype=float)
    f = ENCODERS[encoding]
    if batch is None or len(X) <= batch:
        return f(X, float(s))
    first = f(X[:batch], float(s))
    out = np.empty((len(X), first.shape[1]), dtype=CDTYPE)
    out[:batch] = first
    for i in range(batch, len(X), batch):
        out[i:i + batch] = f(X[i:i + batch], float(s))
    return out


def iter_encode(encoding: str, X: np.ndarray, s: float, batch: int = 256):
    """Yield (row slice, statevectors) chunk by chunk; nothing larger than batch x 2^n is held."""
    X = np.asarray(X, dtype=float)
    for i in range(0, len(X), batch):
        yield slice(i, i + batch), ENCODERS[encoding](X[i:i + batch], float(s))
