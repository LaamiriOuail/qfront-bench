"""Splits, leakage control, DR arms and an end-to-end smoke run on a small synthetic dataset."""
import numpy as np
import pandas as pd
import pytest
import yaml

from qfront.data.loaders import CONFIGS
from qfront.data.splits import duplicate_groups, duplicate_stats, make_split
from qfront.dr.arms import ae_widths, make_arm
from qfront.metrics import kernel_diag as kd
from qfront.pipeline import run_task


def test_split_sizes_disjoint_and_stratified():
    y = np.r_[np.zeros(8000, int), np.ones(2000, int)]
    sp = make_split(y, seed=3)
    assert len(sp.val) == len(sp.test) == 2000 and len(sp.train) == 1000
    parts = [set(sp.train), set(sp.val), set(sp.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert set(sp.train) <= set(sp.pool)
    assert abs(y[sp.train].mean() - 0.2) < 0.01


def test_small_dataset_trains_on_whole_pool():
    y = np.r_[np.zeros(300, int), np.ones(222, int)]          # kc2-sized
    sp = make_split(y, seed=0)
    assert len(sp.train) == len(sp.pool) == 522 - 2 * 104


def test_duplicates_never_cross_partitions():
    rng = np.random.default_rng(0)
    base = pd.DataFrame(rng.integers(0, 3, size=(300, 4)))          # many exact duplicates
    y = (base.sum(axis=1) > 4).to_numpy().astype(int)
    g = duplicate_groups(base)
    assert g.max() + 1 < len(base)
    sp = make_split(y, seed=5, groups=g)
    parts = {"tr": set(g[sp.pool]), "va": set(g[sp.val]), "te": set(g[sp.test])}
    assert not (parts["tr"] & parts["va"]) and not (parts["tr"] & parts["te"]) and not (parts["va"] & parts["te"])
    assert len(sp.pool) + len(sp.val) + len(sp.test) == len(base)    # every row kept
    st = duplicate_stats(g, y)
    assert st["duplicate_rows"] > 0


@pytest.mark.parametrize("D,R,expected", [(784, 2, [784, 392, 196, 98, 49, 24, 12, 6, 3, 2]),
                                          (256, 16, [256, 128, 64, 32, 16]), (20, 16, [20, 16])])
def test_ae_halving_rule(D, R, expected):
    assert ae_widths(D, R) == expected


@pytest.mark.parametrize("arm", ["pca", "kernel_pca", "fastica", "nca", "autoencoder", "umap"])
def test_dr_arms_shape(arm):
    if arm == "umap":
        pytest.importorskip("umap")
    rng = np.random.default_rng(0)
    Z, y = rng.normal(size=(120, 10)), rng.integers(0, 2, 120)
    a = make_arm(arm, 4, 0)
    if arm == "autoencoder":
        a.max_epochs = 20
    out = a.fit(Z, y).transform(Z[:7])
    assert out.shape == (7, 4) and np.isfinite(out).all()


def test_kernel_diagnostics_on_identical_kernels():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 3))
    K = np.exp(-((A[:, None] - A[None]) ** 2).sum(-1))
    assert abs(kd.cka(K, K) - 1) < 1e-12
    assert abs(kd.geometric_difference(K, K) - 1) < 1e-3


def test_end_to_end_smoke():
    rng = np.random.default_rng(0)
    n, D = 600, 12
    Xn = rng.normal(size=(n, D))
    y = (Xn[:, 0] + 0.5 * Xn[:, 1] ** 2 > 0.5).astype(int)
    X = pd.DataFrame(Xn, columns=[f"f{i}" for i in range(D)])
    X["cat"] = rng.choice(["a", "b", "c"], n)               # exercises the one-hot path
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["tuning"]["trials"] = 3
    df = run_task("smoke", X, y, seed=1, dr="pca", cfg=cfg, R_values=[2, 4], encodings=["E1", "E3", "E5"])
    ok = df[df.status == "ok"]
    assert set(ok.side) == {"classical", "quantum", "surrogate"}   # poly2 per R; twin for the simulated E5
    assert ok.groupby("R").feature_sha256.nunique().eq(1).all()      # identical features for every model
    q = ok[ok.side == "quantum"]
    assert len(q) == 2 * 3 * 2 and q.test_balanced_accuracy.between(0, 1).all()
    assert (ok.test_balanced_accuracy > 0.55).any()


def test_fastica_survives_constant_columns():
    """Blank pixels (constant training columns) made FastICA return zero-variance sources and fail with NaN."""
    from sklearn.decomposition import FastICA
    rng = np.random.default_rng(0)
    X = rng.random((300, 200)) * (rng.random((300, 200)) < 0.5) * rng.random(200)     # sparse, pixel-like
    X[:, :3] = 0
    s = X.std(0)
    Z = (X - X.mean(0)) / np.where(s == 0, 1, s)
    with pytest.raises(ValueError):                                                    # plain FastICA fails here
        FastICA(n_components=2, whiten="unit-variance", random_state=0, max_iter=1000).fit(Z)
    a = make_arm("fastica", 2, 0).fit(Z)
    out = a.transform(Z[:5])
    assert out.shape == (5, 2) and np.isfinite(out).all()
    assert a.info()["ica_dropped_constant_columns"] == 3
    assert np.allclose(a.transform(Z).std(0), 1.0)


def test_fastica_unchanged_without_constant_columns():
    from sklearn.decomposition import FastICA
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(80, 8))
    plain = FastICA(n_components=3, whiten="unit-variance", random_state=0, max_iter=1000).fit(Z).transform(Z)
    a = make_arm("fastica", 3, 0).fit(Z)
    assert np.array_equal(a.transform(Z), plain) and a.info()["ica_dropped_constant_columns"] == 0
