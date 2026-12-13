"""Extension protocol (docs/protocol_extension.md): new arms, orientation transforms, Bloch identity, block runners."""
import numpy as np
import pandas as pd
import pytest
import yaml

from qfront import extension as ex
from qfront.data.loaders import CONFIGS
from qfront.dr.arms import make_arm
from qfront.encodings.states import encode
from qfront.kernels import quantum as qk


def _data(n=120, D=10, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, D))
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.standard_normal(n) > 0).astype(int)
    return X, y


def test_nca_perm_uses_permuted_labels():
    X, y = _data()
    a = make_arm("nca_perm", 2, 1)
    with pytest.raises(ValueError):
        a.fit(X, y)
    a.dataset = "toy"
    a.fit(X, y)
    assert sorted(a.permutation) == list(range(len(y))) and (a.permutation != np.arange(len(y))).any()
    b = make_arm("nca_perm", 2, 1)
    b.dataset = "toy"
    assert np.allclose(b.fit(X, y).transform(X), a.transform(X))          # reproducible stream
    assert not np.allclose(make_arm("nca", 2, 1).fit(X, y).transform(X), a.transform(X))


def test_pls_arm_shape():
    X, y = _data()
    assert make_arm("pls", 4, 1).fit(X, y).transform(X).shape == (len(X), 4)


@pytest.mark.parametrize("kind", ["perm", "sign", "rot"])
def test_orientation_is_orthogonal(kind):
    M = ex.orientation_matrix(kind, 6, np.random.default_rng(3))
    assert np.allclose(M @ M.T, np.eye(6))


def test_e1_fqk_invariant_to_permutation_and_sign():
    Z = np.random.default_rng(0).uniform(-1, 1, (20, 4))
    K = qk.fqk_closed("E1", Z, Z, 0.9)
    for kind in ("perm", "sign"):
        W = Z @ ex.orientation_matrix(kind, 4, np.random.default_rng(1))
        assert np.allclose(qk.fqk_closed("E1", W, W, 0.9), K)


@pytest.mark.parametrize("enc", ["E1", "E5", "E6"])
def test_pqk_is_gaussian_on_bloch_features(enc):
    Z = np.random.default_rng(2).uniform(-1, 1, (15, 4))
    F = ex.bloch_features(enc, Z, 0.7)
    K = np.exp(-0.3 * qk.sq_dists(F, F))
    assert np.allclose(K, qk.pqk(encode(enc, Z, 0.7), encode(enc, Z, 0.7), 0.3))


def _fake_core(tmp_path, dataset="toy", seed=1, dr="pca"):
    X, y = _data(200)
    d = tmp_path / f"{dataset}__s{seed}__{dr}"
    d.mkdir()
    for R in (2, 4):
        Z = np.clip(X[:, :R] / 3, -1, 1)
        np.savez(d / f"R{R}_features.npz", Ztr=Z[:120], Zva=Z[120:160], Zte=Z[160:], y_train=y[:120],
                 y_val=y[120:160], y_test=y[160:])
        rows = [{"side": "quantum", "model": m, "encoding": e, "params": repr({"s": 0.8, "C": 1.0, "gamma": 0.5})}
                for e in ("E1", "E2", "E2p", "E3", "E5", "E6") for m in ("fqk", "pqk")]
        pd.DataFrame(rows).to_parquet(d / f"R{R}.parquet")
    return tmp_path


def test_blocks_run(tmp_path):
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["tuning"]["trials"] = 3
    core = _fake_core(tmp_path)
    b = ex.block_baselines(core, "toy", 1, cfg, drs=["pca"], R_values=[2, 4])
    assert set(b.model) == {"rbf_svm_check", *ex.BASELINES} and b.test_balanced_accuracy.between(0, 1).all()
    assert ex.block_bloch(core, "toy", 1, cfg, drs=["pca"], R_values=[2]).shape[0] == 3 * len(ex.BLOCH_ENC)
    o = ex.block_orientation(core, "toy", 1, cfg, drs=["pca"], R_values=[4])
    r = o[o.model == "rbf_svm"].test_balanced_accuracy                    # RBF: invariant to every transform
    assert r.nunique() == 1
    d = ex.block_diagnostics(core, "toy", 1, cfg, drs=["pca"], R_values=[2])
    assert (d.d_eff > 0).all() and (d.fourth_moment >= 0).all()
