"""L2 dimensionality reduction: the eight core arms, none tuned (protocol section 4.4; configs/dr_arms.yaml).

All arms expose fit(Z, y) / transform(Z) and are fitted on the training subsample only. No PCA pre-reduction
precedes any arm (UMAP is not robust to it: Huang et al. 2022, LR009).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA, FastICA, KernelPCA
from sklearn.feature_selection import mutual_info_classif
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

    def info(self) -> dict:
        """What the fit itself reports (protocol section 6, per-stage records): scalars go into every result row,
        arrays into R<R>_diagnostics.npz."""
        return {}


class RandomProjectionArm:                           # the null reduction (LR017; protocol section 4.1)
    """Gaussian matrix with N(0, 1/R) entries, drawn once per (seed, R, D)."""

    def __init__(self, R, seed):
        self.R, self.seed = R, seed

    def fit(self, Z, y=None):
        self.W = np.random.default_rng(self.seed).normal(0.0, 1.0 / np.sqrt(self.R), (Z.shape[1], self.R))
        return self

    def transform(self, Z):
        return Z @ self.W

    def reconstruct(self, Z):
        return (Z @ self.W) @ np.linalg.pinv(self.W)

    def info(self):
        return {"column_norms": np.linalg.norm(self.W, axis=0)}


class MutualInfoArm:                                 # selection of columns (LR142, LR145, LR053; protocol section 4.1)
    """The R columns with the largest estimated mutual information with the label (3 neighbours, decision).
    Ties keep the column order, so the choice is deterministic given the seed."""

    supervised = True

    def __init__(self, R, seed):
        self.R, self.seed = R, seed

    def fit(self, Z, y):
        mi = self.mi = mutual_info_classif(Z, y, n_neighbors=3, random_state=self.seed)
        self.columns = np.argsort(-mi, kind="stable")[:self.R]
        v = np.var(Z, axis=0)
        self.retained_variance = float(v[self.columns].sum() / v.sum())
        return self

    def transform(self, Z):
        return np.asarray(Z)[:, self.columns]

    def info(self):
        return {"columns": np.asarray(self.columns), "mutual_information": self.mi}


class PCAArm(_SK):                                   # Cunningham & Ghahramani 2015 (LR005)
    def __init__(self, R, seed):
        super().__init__(PCA(n_components=R, svd_solver="full"))

    @property
    def retained_variance(self):
        return float(self.est.explained_variance_ratio_.sum())

    def reconstruct(self, Z):
        return self.est.inverse_transform(self.est.transform(Z))

    def info(self):
        return {"explained_variance_ratio": self.est.explained_variance_ratio_}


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

    def reconstruct(self, Z):
        """Learned pre-image (protocol section 6, decision): a separate fit, so the DR timing is untouched."""
        e = KernelPCA(n_components=self.R, kernel="rbf", gamma=self.gamma, random_state=self.seed,
                      fit_inverse_transform=True).fit(self.est.X_fit_)
        return e.inverse_transform(e.transform(Z))

    def info(self):
        return {"gamma": float(self.gamma), "eigenvalues": self.est.eigenvalues_}


def _iterations(est) -> dict:
    return {"n_iter": int(est.n_iter_), "converged": bool(est.n_iter_ < est.max_iter)}


class ICAArm(_SK):                                   # FastICA, as in Alomari & Kumar 2023 (LR140)
    """Fitted as before; only when that fit fails does it refit on the columns that vary in the training subsample.

    Constant columns (pixels that are blank in every training image of Fashion-MNIST) make scikit-learn's FastICA
    return sources of zero variance, and the division by that variance ends in "A has a NaN entry". The fallback
    leaves every fit that worked unchanged (deviation log, section 14)."""

    def __init__(self, R, seed):
        self.R, self.seed = R, seed
        super().__init__(self._new())
        self.keep = None                             # columns kept by the fallback; None = all

    def _new(self):
        return FastICA(n_components=self.R, whiten="unit-variance", random_state=self.seed, max_iter=1000)

    def _sound(self, Z):
        try:
            S = self.est.transform(Z)
        except ValueError:
            return False
        return bool(np.isfinite(S).all() and (S.std(0) > 0).all())

    def fit(self, Z, y=None):
        try:
            self.est.fit(Z)
            if self._sound(Z):
                return self
        except ValueError:
            pass
        self.keep = Z.std(0) > 0
        self.est = self._new().fit(Z[:, self.keep])
        return self

    def transform(self, Z):
        return self.est.transform(Z if self.keep is None else Z[:, self.keep])

    def info(self):
        return {**_iterations(self.est), "ica_dropped_constant_columns": 0 if self.keep is None else int((~self.keep).sum())}


class NCAArm(_SK):                                   # non-square d x D projection (Goldberger et al. 2004, LR149)
    supervised = True

    def __init__(self, R, seed):
        # max_iter 500: protocol v0.13 [decision]; the default 50 stopped many fits early
        super().__init__(NeighborhoodComponentsAnalysis(n_components=R, random_state=seed, max_iter=500))

    def info(self):
        return _iterations(self.est)


class UMAPArm:                                       # umap-learn transform() places validation/test points
    def __init__(self, R, seed, n_neighbors=15, min_dist=0.1):
        self.kw = dict(n_components=R, n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)

    def fit(self, Z, y=None):
        import umap  # optional at import time so the rest of the package works without it

        self.est = umap.UMAP(**self.kw).fit(Z)
        return self

    def transform(self, Z):
        return self.est.transform(Z)

    def info(self):
        return {"n_neighbors": self.kw["n_neighbors"], "min_dist": self.kw["min_dist"]}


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
        with torch.no_grad():                              # the best epoch's encoder and decoder
            for p, q in zip(params, best_state[0] + best_state[1]):
                p.copy_(q)
        self.epochs_run, self.holdout_mse = epoch + 1, best
        return self

    def transform(self, Z):
        import torch

        with torch.no_grad():
            return self.enc(torch.from_numpy(np.asarray(Z, dtype=np.float32))).numpy().astype(float)

    def info(self):
        return {"epochs_run": int(self.epochs_run), "holdout_mse": float(self.holdout_mse),
                "converged": bool(self.epochs_run < self.max_epochs)}

    def reconstruct(self, Z):
        import torch

        with torch.no_grad():
            return self.dec(self.enc(torch.from_numpy(np.asarray(Z, dtype=np.float32)))).numpy().astype(float)


ARMS = {"pca": PCAArm, "kernel_pca": KernelPCAArm, "fastica": ICAArm, "nca": NCAArm,
        "umap": UMAPArm, "autoencoder": AutoencoderArm, "random_projection": RandomProjectionArm,
        "mutual_info": MutualInfoArm}


def make_arm(name: str, R: int, seed: int):
    return ARMS[name](R, seed)


# ---------- extension arms (docs/protocol_extension.md, X1; not part of the core design) ----------
class NCAPermArm(NCAArm):
    """NCA fitted on the training labels permuted once (extension protocol X1). Downstream models use the true
    labels. The permutation stream is _rng(seed, R, dataset, "nca_perm", "labels"); run_task sets `dataset`."""
    dataset = None

    def __init__(self, R, seed):
        super().__init__(R, seed)
        self.R, self.seed = R, seed

    def fit(self, Z, y=None):
        import zlib
        if self.dataset is None:
            raise ValueError("NCAPermArm needs its dataset name for the permutation stream")
        keys = [self.dataset, "nca_perm", "labels"]
        rng = np.random.default_rng([self.seed, self.R] + [zlib.crc32(str(k).encode()) for k in keys])
        self.permutation = rng.permutation(len(y))
        self.est.fit(Z, np.asarray(y)[self.permutation])
        return self


class PLSArm:
    """Partial least squares, R components, fitted on the training subsample with y in {0, 1} (extension protocol X1;
    Wold et al. PLS as implemented in scikit-learn; scale=False because the inputs are already standardised)."""
    supervised = True

    def __init__(self, R, seed):
        from sklearn.cross_decomposition import PLSRegression
        self.est = PLSRegression(n_components=R, scale=False)

    def fit(self, Z, y=None):
        self.est.fit(Z, np.asarray(y, dtype=float))
        return self

    def transform(self, Z):
        return self.est.transform(Z)

    def info(self) -> dict:
        return {}


ARMS.update({"nca_perm": NCAPermArm, "pls": PLSArm})
