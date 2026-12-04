"""Encoding expressivity on data (protocol section 6, class E; Sim et al. 2020, LR074).

expressibility      D_KL(P(F) || P_Haar(F)) over 75 bins, from 5 000 random pairs of rows; the Haar mass of a bin
                    [l, u] is (1-l)^(N-1) - (1-u)^(N-1), evaluated in logs because it underflows for N = 2^16.
expressibility_tv   the same histogram against the same Haar masses, as total variation 1/2 sum |p_k - h_k| in
                    [0, 1] (0 = Haar-like, 1 = every pair in one bin where Haar puts no mass).

Why both (2026-12-04): the Haar mass of the top bin is (1/75)^(N-1), so with N = 2^n >= 16 qubits any pair that lands
there adds about (N-1) ln 75 to the KL: the largest value the estimate can take is exactly (N-1) ln 75 (12.95 at 2
qubits, 64.8 at 4, 1101 at 8), and with 5000 pairs the KL is decided by whether a single pair falls in that bin. It is
therefore not comparable across R and its mean over datasets is meaningless; it is kept unchanged because it is the
pre-registered metric of section 6, and the bounded total variation is recorded beside it for every cell.
entangling          mean Meyer-Wallach Q = 2 (1 - (1/n) sum_j tr rho_j^2)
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


def fidelity_hist(K_fid, rng) -> np.ndarray:
    """Counts of the fidelities of up to PAIRS random pairs of rows, over BINS equal bins of [0, 1]."""
    iu = np.triu_indices(len(K_fid), 1)
    pick = rng.choice(len(iu[0]), min(PAIRS, len(iu[0])), replace=False)
    F = np.clip(K_fid[iu[0][pick], iu[1][pick]], 0.0, 1.0)
    return np.histogram(F, bins=BINS, range=(0.0, 1.0))[0]


def expressibility_both(K_fid, n_qubits: int, rng) -> dict:
    """K_fid: fidelity Gram matrix. One sample of pairs, both distances to the Haar distribution and the histogram."""
    h = fidelity_hist(K_fid, rng)
    p, m = h / h.sum(), h > 0
    haar_log = haar_log_mass(n_qubits)
    kl = float((p[m] * (np.log(p[m]) - haar_log[m])).sum())
    # a bin whose Haar mass underflows to 0 contributes p/2: the total variation stays in [0, 1]
    tv = float(0.5 * np.abs(p - np.exp(haar_log)).sum())
    return {"expressibility": kl, "expressibility_tv": tv, "hist": h}


def expressibility(K_fid, n_qubits: int, rng) -> tuple[float, np.ndarray]:
    """K_fid: fidelity Gram matrix. Returns (KL, histogram of counts)."""
    h = fidelity_hist(K_fid, rng)
    p, m = h / h.sum(), h > 0
    return float((p[m] * (np.log(p[m]) - haar_log_mass(n_qubits)[m])).sum()), h


def expressibility_tv(K_fid, n_qubits: int, rng) -> tuple[float, np.ndarray]:
    """Total variation between the fidelity histogram and the Haar one, in [0, 1]. Returns (TV, histogram)."""
    h = fidelity_hist(K_fid, rng)
    p = h / h.sum()
    return float(0.5 * np.abs(p - np.exp(haar_log_mass(n_qubits))).sum()), h


def entangling(rdm_feats, n_qubits: int) -> float:
    """rdm_feats: rows with |f|^2 = sum_j tr rho_j^2 (kernels.quantum._rdm_features)."""
    return float(np.mean(2 * (1 - (np.asarray(rdm_feats) ** 2).sum(1) / n_qubits)))
