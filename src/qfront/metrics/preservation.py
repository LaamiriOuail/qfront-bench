"""Classical preservation of the DR step (protocol section 6), measured on the test partition: the preprocessed
high-dimensional rows P versus their reduced, scaled embedding Z (the input the encodings and classical models see).

trustworthiness  are the embedding's k nearest neighbours true neighbours?      (Kaski et al. 2003, LR099)
continuity       are the true k nearest neighbours kept in the embedding?       trustworthiness with roles swapped (LR099)
knn_overlap      mean |N_k(P) & N_k(Z)| / k: the precision (= recall, at equal k) of neighbourhood retrieval
                 (Venna et al. 2010, LR026)
qnx_auc, lcmc_*  co-ranking Q_NX(K) and LCMC(K) = Q_NX(K) - K/(N-1) for K = 1..50; qnx_auc = mean Q_NX over K (LR124;
                 the range and the mean are decisions). Ties in distance are broken by neighbour order.
label_t, label_c Label-T&C with distance consistency (Jeon et al. 2024, LR129, section 4): per class pair, m = 1 - 2 w,
                 clipped to [0, 1], with w the share of points nearer the other class's centroid; D = m(P) - m(Z);
                 label_t = 1 - mean max(D, 0), label_c = 1 - mean max(-D, 0). LR129 prints the rescaling as 2(1 - DSC)
                 with DSC in [0.5, 1]; this reading gives the stated range and direction (to be compared with the
                 authors' code, github.com/hj-n/ltnc, before the freeze)
recon_error      |X - X^|^2 / |X|^2, for arms with a reconstruct() method
k = 10 and at most 2 000 rows (decision).
"""
from __future__ import annotations

import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors

K_NEIGHBOURS = 10


def _knn(A, k):
    # kneighbors() without an argument leaves each point out of its own list, also when other rows duplicate it
    return NearestNeighbors(n_neighbors=k).fit(A).kneighbors(return_distance=False)


def preservation(P: np.ndarray, Z: np.ndarray, k: int = K_NEIGHBOURS) -> dict:
    k = min(k, len(P) // 2 - 1)
    if k < 1:
        return {"trustworthiness": np.nan, "continuity": np.nan, "knn_overlap": np.nan}
    a, b = _knn(P, k), _knn(Z, k)
    overlap = np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)])
    return {"trustworthiness": float(trustworthiness(P, Z, n_neighbors=k)),
            "continuity": float(trustworthiness(Z, P, n_neighbors=k)),
            "knn_overlap": float(overlap)}


def coranking(P, Z, kmax: int = 50) -> dict:
    n = len(P)
    kmax = min(kmax, n - 2)
    if kmax < 1:
        return {"qnx_auc": np.nan, "lcmc_auc": np.nan, "qnx_curve": []}
    a, b = _knn(P, kmax), _knn(Z, kmax)
    counts = np.zeros(kmax + 1)
    for x, y in zip(a, b):
        _, i, j = np.intersect1d(x, y, return_indices=True)
        np.add.at(counts, np.maximum(i, j) + 1, 1)           # a shared neighbour counts from K = its larger rank on
    K = np.arange(1, kmax + 1)
    q = counts.cumsum()[1:] / (n * K)
    return {"qnx_auc": float(q.mean()), "lcmc_auc": float((q - K / (n - 1)).mean()), "qnx_curve": q.tolist()}


def _wrong_centroid_share(A, la, lb):
    X, lab = np.vstack([A[la], A[lb]]), np.r_[np.zeros(la.sum()), np.ones(lb.sum())]
    ca, cb = A[la].mean(0), A[lb].mean(0)
    da, db = ((X - ca) ** 2).sum(1), ((X - cb) ** 2).sum(1)
    return float(np.mean(np.where(lab == 0, db < da, da < db)))


def label_tc(P, Z, y) -> dict:
    cl = np.unique(y)
    if len(cl) < 2:
        return {"label_t": np.nan, "label_c": np.nan}
    def m(A, a, b):                  # class separation of one pair in [0, 1], higher is better (LR129, section 4.2)
        return max(0.0, 1.0 - 2.0 * _wrong_centroid_share(A, y == a, y == b))

    d = np.array([m(P, a, b) - m(Z, a, b) for i, a in enumerate(cl) for b in cl[i + 1:]])   # LR129: M(X) - M(Z)
    return {"label_t": float(1 - np.maximum(d, 0).mean()), "label_c": float(1 - np.maximum(-d, 0).mean())}


def recon_error(arm, P) -> float:
    if not hasattr(arm, "reconstruct"):
        return np.nan
    return float(((P - arm.reconstruct(P)) ** 2).sum() / (P**2).sum())
