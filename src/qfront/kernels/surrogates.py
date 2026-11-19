"""Classical comparators for the simulated kernels (protocol section 4.3).

rbf:   exp(-gamma |x - x'|^2)                                              tuned like the quantum bandwidth (LR120)
poly2: 1 - d + d^2 / 2, d = scale^2 |x - x'|^2                             degree-2 Taylor truncation of the RBF (LR120)
twin:  exp(-s^2 u^T G u), u = x - x', G = Re[J^H (I - |psi0><psi0|) J]      Gaussian twin (Tekeli 2026, LR151, Prop. 3)
       J = d|psi(y)>/dy at y = 0 (y = s x), computed by central differences. For one ZZ layer G = I + pi^2 Q (Prop. 1).
"""
from __future__ import annotations

import numpy as np

from qfront.encodings.states import encode, n_qubits
from qfront.kernels.quantum import sq_dists


def rbf(X, Y, gamma):
    return np.exp(-gamma * sq_dists(X, Y))


def poly2(X, Y, scale):
    d = scale**2 * sq_dists(X, Y)
    return 1.0 - d + 0.5 * d**2


def twin_metric(encoding: str, R: int, h: float = 1e-5, state_fn=None) -> np.ndarray:
    """Real part of the quantum geometric tensor of the encoding at x = 0, in the input coordinates y = s x."""
    f = state_fn or (lambda Y: encode(encoding, Y, 1.0))
    psi0 = f(np.zeros((1, R)))[0]
    J = np.empty((psi0.size, R), dtype=np.complex128)
    for i in range(R):
        e = np.zeros((2, R))
        e[0, i], e[1, i] = h, -h
        pp, pm = f(e)
        J[:, i] = (pp - pm) / (2 * h)
    # Re[J^H (I - |psi0><psi0|) J] = Re[J^H J - (J^H psi0)(psi0^H J)]; never forms the 2^n x 2^n projector
    v = J.conj().T @ psi0
    return np.real(J.conj().T @ J - np.outer(v, v.conj()))


def twin(X, Y, s, G):
    """exp(-s^2 u^T G u) via u^T G u = |G^(1/2) u|^2, without forming the N1 x N2 x R difference array."""
    w, V = np.linalg.eigh((G + G.T) / 2)
    Gh = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    return np.exp(-(s**2) * sq_dists(X @ Gh, Y @ Gh))


def signless_laplacian_chain(n: int) -> np.ndarray:
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    return np.diag(A.sum(1)) + A
