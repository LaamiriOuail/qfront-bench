"""Kernel diagnostics on training Gram matrices (protocol section 6: quantum preservation and mechanistic families).

cka            centred kernel alignment, HSIC(K,L)/sqrt(HSIC(K,K) HSIC(L,L)), HSIC = tr(KHLH)/(n-1)^2
               (Kornblith et al. 2019, LR152, eqs. 3-4)
kta            kernel-target alignment with labels rescaled by class size (Hubregtsen et al. 2022, LR106, section IV)
eff_rank       exp(entropy of the normalised eigenvalues) of K
var_offdiag    Var_D[K] over off-diagonal entries (Thanasilp et al. 2024, LR117)
shots_needed   ceil(0.25 / Var_D[K]) (protocol decision)
geometric_difference  g(K_C||K_Q) = sqrt(|| sqrt(K_Q) K_C^-1 sqrt(K_Q) ||_inf), both trace-normalised to N,
               ridge 1e-6 N on K_C (Huang et al. 2021, LR036, eq. 5)
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def _center(K):
    n = len(K)
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def cka(K, L) -> float:
    Kc, Lc = _center(K), _center(L)
    hkl, hkk, hll = (Kc * Lc).sum(), (Kc * Kc).sum(), (Lc * Lc).sum()
    return float(hkl / np.sqrt(hkk * hll)) if hkk > 0 and hll > 0 else np.nan


def kta(K, y) -> float:
    y = np.asarray(y)
    t = np.where(y == 1, 1.0 / max((y == 1).sum(), 1), -1.0 / max((y == 0).sum(), 1))
    T = np.outer(t, t)
    return float((K * T).sum() / np.sqrt((K * K).sum() * (T * T).sum()))


def eff_rank(K) -> float:
    w = np.clip(np.linalg.eigvalsh(K), 0, None)
    p = w / w.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def var_offdiag(K) -> float:
    m = ~np.eye(len(K), dtype=bool)
    return float(K[m].var())


def shots_needed(K) -> float:
    v = var_offdiag(K)
    return float(np.ceil(0.25 / v)) if v > 0 else np.inf


def _psd_sqrt(K):
    w, V = eigh(K)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def geometric_difference(K_C, K_Q, ridge=1e-6) -> float:
    n = len(K_C)
    Kc = K_C * n / np.trace(K_C)
    Kq = K_Q * n / np.trace(K_Q)
    S = _psd_sqrt(Kq)
    M = S @ np.linalg.solve(Kc + ridge * n * np.eye(n), S)
    return float(np.sqrt(np.linalg.norm(M, 2)))


def negative_eigen_mass(K) -> float:
    """Share of |eigenvalue| mass that is negative (Phase II: noisy kernels can be indefinite, LR110)."""
    w = np.linalg.eigvalsh((K + K.T) / 2)
    return float(-w[w < 0].sum() / np.abs(w).sum())


def frobenius_rel(K_C, K_Q) -> float:
    """||K_Q - K_C||_F / ||K_C||_F, both trace-normalised to N (decision; LR120 compares Gram matrices entry by entry)."""
    n = len(K_C)
    a, b = K_C * n / np.trace(K_C), K_Q * n / np.trace(K_Q)
    return float(np.linalg.norm(b - a) / np.linalg.norm(a))


def eta_max(K) -> float:
    """Largest eigenvalue of K / N (LR120 tracks the largest eigenvalue across bandwidths)."""
    return float(np.linalg.eigvalsh((K + K.T) / 2)[-1] / len(K))
