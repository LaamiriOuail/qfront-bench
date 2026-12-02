"""Optional PyTorch backend for the simulated encodings E2p, E5 and E6 (protocol section 10: rented GPU).

Same circuits, conventions and double precision (complex128) as encodings/states.py, which stays the reference;
tests/test_torch_backend.py requires agreement to 1e-10. Devices: "cuda" for runs, "cpu" for tests.
"""
from __future__ import annotations

import numpy as np
import torch

from qfront.encodings.states import E6_LAYERS, cnot_ring_permutation, n_qubits

C128 = torch.complex128


def _apply_1q(psi, U, q):
    N, d = psi.shape
    t = psi.view(N, 2**q, 2, d >> (q + 1))
    a, b = t[:, :, 0], t[:, :, 1]
    u = U[:, :, :, None, None]
    return torch.stack([u[:, 0, 0] * a + u[:, 0, 1] * b, u[:, 1, 0] * a + u[:, 1, 1] * b], 2).reshape(N, d)


def _fwht(a):
    N, d = a.shape
    h = 1
    while h < d:
        v = a.view(N, d // (2 * h), 2, h)
        a = torch.stack([v[:, :, 0] + v[:, :, 1], v[:, :, 0] - v[:, :, 1]], 2).reshape(N, d)
        h *= 2
    return a / d**0.5


def _rot(angle, phase=None):
    c, s = torch.cos(angle), torch.sin(angle)
    e = torch.ones_like(c, dtype=C128) if phase is None else torch.polar(torch.ones_like(phase), phase)
    return torch.stack([torch.stack([c + 0j, -s + 0j], -1), torch.stack([e * s, e * c], -1)], -2)   # (N, n, 2, 2)


def _zero(N, n, device):
    psi = torch.zeros((N, 2**n), dtype=C128, device=device)
    psi[:, 0] = 1
    return psi


def _layered(U, pattern):
    """pattern: 'U' = one rotation layer, 'C' = the CNOT ring."""
    N, n = U.shape[:2]
    psi = _zero(N, n, U.device)
    perm = torch.as_tensor(cnot_ring_permutation(n), device=U.device)
    for p in pattern:
        if p == "C":
            psi = psi[:, perm]
        else:
            for q in range(n):
                psi = _apply_1q(psi, U[:, q], q)
    return psi


def encode(encoding: str, X, s: float, device: str):
    X = torch.as_tensor(np.asarray(X, dtype=float), device=device)
    n = n_qubits(encoding, X.shape[1])
    if encoding == "E6":
        return _layered(_rot(s * X), "UC" * E6_LAYERS)
    if encoding == "E2p":
        return _layered(_rot(s * X[:, 0::2], 2 * s * X[:, 1::2]), "UCU")
    if encoding == "E5":
        Y = s * X
        bits = (torch.arange(2**n, device=device)[:, None] >> torch.arange(n - 1, -1, -1, device=device)) & 1
        Z = (1 - 2 * bits).to(torch.float64)
        F = torch.cat([Y, (np.pi - Y[:, :-1]) * (np.pi - Y[:, 1:])], 1)
        f = F @ torch.cat([Z, Z[:, :-1] * Z[:, 1:]], 1).T
        D = torch.polar(torch.ones_like(f), -f)
        return D * _fwht(D * 2 ** (-n / 2))
    raise ValueError(f"{encoding} is not simulated")


def fqk(A, B):
    return (A.conj() @ B.T).abs() ** 2


def rdm_features(psi):
    """Same layout as kernels.quantum._rdm_features: real parts of all (q, a, b), then imaginary parts."""
    N, d = psi.shape
    n = int(np.log2(d))
    out = torch.empty((N, n, 2, 2), dtype=C128, device=psi.device)
    for q in range(n):
        t = psi.view(N, 2**q, 2, d >> (q + 1))
        a, b = t[:, :, 0].reshape(N, -1), t[:, :, 1].reshape(N, -1)
        out[:, q, 0, 0] = (a.abs() ** 2).sum(1)
        out[:, q, 1, 1] = (b.abs() ** 2).sum(1)
        c = (a * b.conj()).sum(1)
        out[:, q, 0, 1], out[:, q, 1, 0] = c, c.conj()
    flat = out.reshape(N, -1)
    return torch.cat([flat.real, flat.imag], 1)


def encode_all(encoding, X, s, device, batch):
    return torch.cat([encode(encoding, X[i:i + batch], s, device) for i in range(0, len(X), batch)])


def peak_gb(device) -> float:
    return torch.cuda.max_memory_allocated() / 1e9 if str(device).startswith("cuda") else 0.0
