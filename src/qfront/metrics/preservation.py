"""Classical preservation of the DR step (protocol section 6), measured on the test partition: the preprocessed
high-dimensional rows P versus their reduced, scaled embedding Z (the input the encodings and classical models see).

trustworthiness  are the embedding's k nearest neighbours true neighbours?      (Kaski et al. 2003, LR099)
continuity       are the true k nearest neighbours kept in the embedding?       trustworthiness with roles swapped (LR099)
knn_overlap      mean |N_k(P) & N_k(Z)| / k: the precision (= recall, at equal k) of neighbourhood retrieval
                 (Venna et al. 2010, LR026)
k = 10 and at most 2 000 rows (decision). Label-T&C (Jeon et al. 2024, LR129) is computed post hoc from the saved
reduced features (see pipeline: features are stored per R).
"""
from __future__ import annotations

import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors

K_NEIGHBOURS = 10


def _knn(A, k):
    return NearestNeighbors(n_neighbors=k + 1).fit(A).kneighbors(A, return_distance=False)[:, 1:]


def preservation(P: np.ndarray, Z: np.ndarray, k: int = K_NEIGHBOURS) -> dict:
    k = min(k, len(P) // 2 - 1)
    if k < 1:
        return {"trustworthiness": np.nan, "continuity": np.nan, "knn_overlap": np.nan}
    a, b = _knn(P, k), _knn(Z, k)
    overlap = np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)])
    return {"trustworthiness": float(trustworthiness(P, Z, n_neighbors=k)),
            "continuity": float(trustworthiness(Z, P, n_neighbors=k)),
            "knn_overlap": float(overlap)}
