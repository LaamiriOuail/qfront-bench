"""L5 quantum kernels from statevectors, and the closed forms of the classical-by-construction encodings.

FQK  k(x, x') = |<psi(x)|psi(x')>|^2                                (Huang et al. 2021, LR036)
PQK  k(x, x') = exp(-gamma sum_q ||rho_q(x) - rho_q(x')||_F^2)        (LR036; rho_q = one-qubit RDM)

Closed forms (protocol section 4.3), each cost polynomial in R:
    E1, E2: product states -> FQK is a product of single-qubit overlaps; ||rho - rho'||_F^2 = |r - r'|^2 / 2
            with r the Bloch vector of each qubit.
    E3:     FQK = (s^2 x.x' + R kappa^2)^2 / ((s^2 |x|^2 + R kappa^2)(s^2 |x'|^2 + R kappa^2)).
"""
from __future__ import annotations

import numpy as np

from qfront.encodings.states import n_qubits


# ---------- from statevectors ----------
def fqk(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A: (Na, 2^n), B: (Nb, 2^n) statevectors -> (Na, Nb) fidelity kernel."""
    return np.abs(A.conj() @ B.T) ** 2


def rdm1(psi: np.ndarray) -> np.ndarray:
    """(N, 2^n) -> (N, n, 2, 2) one-qubit reduced density matrices."""
    N, dim = psi.shape
    n = int(np.log2(dim))
    out = np.empty((N, n, 2, 2), dtype=np.complex128)
    for q in range(n):
        t = psi.reshape(N, 2**q, 2, 2 ** (n - q - 1))
        out[:, q] = np.einsum("niaj,nibj->nab", t, t.conj())
    return out


def _rdm_features(rho: np.ndarray) -> np.ndarray:
    """Real feature vector f with |f - f'|^2 = sum_q ||rho_q - rho'_q||_F^2."""
    N = rho.shape[0]
    flat = rho.reshape(N, -1)
    return np.concatenate([flat.real, flat.imag], axis=1)


def sq_dists(F: np.ndarray, G: np.ndarray) -> np.ndarray:
    d = (F**2).sum(1)[:, None] + (G**2).sum(1)[None, :] - 2 * F @ G.T
    return np.maximum(d, 0.0)


def pqk_from_rdms(rho_a: np.ndarray, rho_b: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * sq_dists(_rdm_features(rho_a), _rdm_features(rho_b)))


def pqk(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    return pqk_from_rdms(rdm1(A), rdm1(B), gamma)


# ---------- closed forms (classical by construction) ----------
def _bloch_e1(X, s):
    a = 2 * s * X
    return np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], axis=-1)  # (N, R, 3)


def _bloch_e2(X, s):
    a = 2 * s * X[:, 0::2]
    phi = 2 * s * X[:, 1::2]
    return np.stack([np.sin(a) * np.cos(phi), np.sin(a) * np.sin(phi), np.cos(a)], axis=-1)


def fqk_closed(encoding: str, X: np.ndarray, Y: np.ndarray, s: float) -> np.ndarray:
    if encoding == "E1":
        d = s * (X[:, None, :] - Y[None, :, :])
        return np.prod(np.cos(d) ** 2, axis=-1)
    if encoding == "E2":
        a, b = s * X[:, 0::2], s * Y[:, 0::2]
        p, q = 2 * s * X[:, 1::2], 2 * s * Y[:, 1::2]
        ov = (np.cos(a)[:, None] * np.cos(b)[None]
              + np.exp(1j * (q[None] - p[:, None])) * np.sin(a)[:, None] * np.sin(b)[None])
        return np.prod(np.abs(ov) ** 2, axis=-1)
    if encoding == "E3":
        R = X.shape[1]
        kappa = 1.0 / 2 ** n_qubits("E3", R)
        num = (s**2 * X @ Y.T + R * kappa**2) ** 2
        nx = s**2 * (X**2).sum(1) + R * kappa**2
        ny = s**2 * (Y**2).sum(1) + R * kappa**2
        return num / (nx[:, None] * ny[None, :])
    raise ValueError(f"{encoding} has no closed form; simulate it")


def pqk_closed(encoding: str, X: np.ndarray, Y: np.ndarray, s: float, gamma: float) -> np.ndarray:
    if encoding == "E1":
        bx, by = _bloch_e1(X, s), _bloch_e1(Y, s)
    elif encoding == "E2":
        bx, by = _bloch_e2(X, s), _bloch_e2(Y, s)
    else:
        raise ValueError(f"{encoding}: PQK closed form only for product states (E3 uses its 2R-vector directly)")
    F, G = bx.reshape(len(X), -1), by.reshape(len(Y), -1)
    return np.exp(-gamma * 0.5 * sq_dists(F, G))


CLOSED_FORM = {"E1", "E2", "E3"}      # FQK closed forms; E3's PQK uses its O(R)-sized state directly
SIMULATED = {"E2p", "E5", "E6"}
