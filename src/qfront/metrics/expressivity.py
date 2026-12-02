"""Encoding expressivity on data (protocol section 6, class E; Sim et al. 2020, LR074).

expressibility   D_KL(P(F) || P_Haar(F)) over 75 bins, from 5 000 random pairs of rows; the Haar mass of a bin [l, u] is
                 (1-l)^(N-1) - (1-u)^(N-1), evaluated in logs because it underflows for N = 2^16
entangling       mean Meyer-Wallach Q = 2 (1 - (1/n) sum_j tr rho_j^2)
"""
from __future__ import annotations

import numpy as np

BINS, PAIRS = 75, 5000


def haar_log_mass(n_qubits: int, bins: int = BINS) -> np.ndarray:
    N = 2**n_qubits
    e = np.linspace(0, 1, bins + 1)
    with np.errstate(divide="ignore"):
        lo, hi = (N - 1) * np.log1p(-e[:-1]), (N - 1) * np.log1p(-e[1:])
        return lo + np.log1p(-np.exp(hi - lo))


def expressibility(K_fid, n_qubits: int, rng) -> tuple[float, np.ndarray]:
    """K_fid: fidelity Gram matrix. Returns (KL, histogram of counts)."""
    iu = np.triu_indices(len(K_fid), 1)
    pick = rng.choice(len(iu[0]), min(PAIRS, len(iu[0])), replace=False)
    F = np.clip(K_fid[iu[0][pick], iu[1][pick]], 0.0, 1.0)
    h, _ = np.histogram(F, bins=BINS, range=(0.0, 1.0))
    p, m = h / h.sum(), h > 0
    return float((p[m] * (np.log(p[m]) - haar_log_mass(n_qubits)[m])).sum()), h


def entangling(rdm_feats, n_qubits: int) -> float:
    """rdm_feats: rows with |f|^2 = sum_j tr rho_j^2 (kernels.quantum._rdm_features)."""
    return float(np.mean(2 * (1 - (np.asarray(rdm_feats) ** 2).sum(1) / n_qubits)))
