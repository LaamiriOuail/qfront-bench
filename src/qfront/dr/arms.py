"""L2 dimensionality reduction: the six core arms, none tuned (protocol section 4.4; configs/dr_arms.yaml).

All arms expose fit(Z, y) / transform(Z) and are fitted on the training subsample only. No PCA pre-reduction
precedes any arm (UMAP is not robust to it: Huang et al. 2022, LR009).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA, FastICA, KernelPCA
from sklearn.neighbors import NeighborhoodComponentsAnalysis


class _SK:
    supervised = False

    def __init__(self, est):
        self.est = est

    def fit(self, Z, y=None):
        self.est.fit(Z, y) if self.supervised else self.est.fit(Z)
        return self

    def transform(self, Z):
        return self.est.transform(Z)


class PCAArm(_SK):                                   # Cunningham & Ghahramani 2015 (LR005)
    def __init__(self, R, seed):
        super().__init__(PCA(n_components=R, svd_solver="full"))


class KernelPCAArm:                                  # RBF, gamma by the median heuristic (decision)
    def __init__(self, R, seed):
        self.R, self.seed = R, seed

    def fit(self, Z, y=None):
        med = np.median(pdist(Z, "sqeuclidean"))
        self.gamma = 1.0 / med if med > 0 else 1.0
        self.est = KernelPCA(n_components=self.R, kernel="rbf", gamma=self.gamma, random_state=self.seed).fit(Z)
        return self

    def transform(self, Z):
        return self.est.transform(Z)


class ICAArm(_SK):                                   # FastICA, as in Alomari & Kumar 2023 (LR140)
    def __init__(self, R, seed):
        super().__init__(FastICA(n_components=R, whiten="unit-variance", random_state=seed, max_iter=1000))


class NCAArm(_SK):                                   # non-square d x D projection (Goldberger et al. 2004, LR149)
    supervised = True

    def __init__(self, R, seed):
        super().__init__(NeighborhoodComponentsAnalysis(n_components=R, random_state=seed))


class UMAPArm:                                       # umap-learn transform() places validation/test points
    def __init__(self, R, seed, n_neighbors=15, min_dist=0.1):
        self.kw = dict(n_components=R, n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)

    def fit(self, Z, y=None):
        import umap  # optional at import time so the rest of the package works without it

        self.est = umap.UMAP(**self.kw).fit(Z)
        return self

    def transform(self, Z):
        return self.est.transform(Z)


def ae_widths(D: int, R: int) -> list[int]:
    """Halving rule (Kolle et al. 2023, LR141, section 4.1.1), stopping at R: D -> D//2 -> ... -> R."""
    widths, w = [D], D
    while w // 2 > R:
        w //= 2
        widths.append(w)
    widths.append(R)
    return widths


class AutoencoderArm:
    """Vanilla undercomplete AE (Odagiu et al. 2025, LR150, App. B1): ReLU hidden layers, linear latent and output,
    MSE, Adam lr 1e-3, batch 128, <= 500 epochs, early stopping (patience 10) on a 10 % hold-out of the training
    subsample (LR141, LR150; hold-out is a protocol decision)."""

    def __init__(self, R, seed, lr=1e-3, batch=128, max_epochs=500, patience=10, holdout=0.1):
        self.R, self.seed = R, seed
        self.lr, self.batch, self.max_epochs, self.patience, self.holdout = lr, batch, max_epochs, patience, holdout

    def _net(self, D):
        import torch.nn as nn

        w = ae_widths(D, self.R)
        enc, dec = [], []
        for i in range(len(w) - 1):
            enc.append(nn.Linear(w[i], w[i + 1]))
            if i < len(w) - 2:
                enc.append(nn.ReLU())
        r = w[::-1]
        for i in range(len(r) - 1):
            dec.append(nn.Linear(r[i], r[i + 1]))
            if i < len(r) - 2:
                dec.append(nn.ReLU())
        return nn.Sequential(*enc), nn.Sequential(*dec)

    def fit(self, Z, y=None):
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        Z = np.asarray(Z, dtype=np.float32)
        perm = rng.permutation(len(Z))
        n_hold = max(1, int(round(self.holdout * len(Z))))
        tr, ho = torch.from_numpy(Z[perm[n_hold:]]), torch.from_numpy(Z[perm[:n_hold]])
        self.enc, self.dec = self._net(Z.shape[1])
        params = list(self.enc.parameters()) + list(self.dec.parameters())
        opt = torch.optim.Adam(params, lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.max_epochs):
            order = torch.randperm(len(tr))
            for i in range(0, len(tr), self.batch):
                b = tr[order[i:i + self.batch]]
                opt.zero_grad()
                loss = loss_fn(self.dec(self.enc(b)), b)
                loss.backward()
                opt.step()
            with torch.no_grad():
                h = loss_fn(self.dec(self.enc(ho)), ho).item()
            if h < best - 1e-12:
                best, bad = h, 0
                best_state = ([p.detach().clone() for p in self.enc.parameters()],
                              [p.detach().clone() for p in self.dec.parameters()])
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is None:
            raise RuntimeError("autoencoder hold-out loss was never finite (diverged or degenerate input)")
        with torch.no_grad():
            for p, q in zip(self.enc.parameters(), best_state[0]):
                p.copy_(q)
        self.epochs_run, self.holdout_mse = epoch + 1, best
        return self

    def transform(self, Z):
        import torch

        with torch.no_grad():
            return self.enc(torch.from_numpy(np.asarray(Z, dtype=np.float32))).numpy().astype(float)


ARMS = {"pca": PCAArm, "kernel_pca": KernelPCAArm, "fastica": ICAArm, "nca": NCAArm,
        "umap": UMAPArm, "autoencoder": AutoencoderArm}


def make_arm(name: str, R: int, seed: int):
    return ARMS[name](R, seed)
