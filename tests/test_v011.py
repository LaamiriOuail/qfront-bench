"""Protocol v0.11: new arms, E6, torch backend, metrics, saved artefacts, resumable local runner."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

import qfront.models as mdl
import qfront.pipeline as pl
from qfront import campaign as cp
from qfront.data.loaders import CONFIGS
from qfront.dr.arms import make_arm
from qfront.encodings import states as st
from qfront.encodings.resources import resources
from qfront.kernels import quantum as qk
from qfront.metrics import expressivity as ex
from qfront.metrics import preservation as pr

rng = np.random.default_rng(3)


def _data(n=300, D=8):
    r = np.random.default_rng(0)
    Xn = r.normal(size=(n, D))
    return pd.DataFrame(Xn, columns=[f"f{i}" for i in range(D)]), (Xn[:, 0] > 0).astype(int)


def _cfg(trials=2):
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["tuning"]["trials"] = trials
    return cfg


# ---------- arms ----------
def test_random_projection_moments_and_seed():
    a = make_arm("random_projection", 4, 1).fit(np.zeros((5, 5000)))
    assert abs(a.W.var() - 1 / 4) < 0.01
    assert np.array_equal(a.W, make_arm("random_projection", 4, 1).fit(np.zeros((9, 5000))).W)
    assert not np.array_equal(a.W, make_arm("random_projection", 4, 2).fit(np.zeros((9, 5000))).W)


def test_mutual_info_finds_the_informative_column():
    Z = rng.normal(size=(400, 10))
    a = make_arm("mutual_info", 2, 0).fit(Z, (Z[:, 7] > 0).astype(int))
    assert a.columns[0] == 7 and np.array_equal(a.transform(Z)[:, 0], Z[:, 7])


@pytest.mark.parametrize("arm", ["random_projection", "mutual_info"])
def test_new_arms_never_see_validation_or_test(arm, monkeypatch):
    X, y = _data()
    seen = []
    real = pl.make_arm

    def spy(*a):
        m = real(*a)
        f = m.fit
        m.fit = lambda Z, yy=None: (seen.append(len(Z)), f(Z, yy))[1]
        return m

    monkeypatch.setattr(pl, "make_arm", spy)
    df = pl.run_task("t", X, y, seed=1, dr=arm, cfg=_cfg(), R_values=[2], encodings=["E1"])
    assert df.status.eq("ok").all() and seen == [df.n_train.iloc[0]]


# ---------- E6 and the torch backend ----------
def test_e6_reduces_to_e1_and_is_normalised():
    X = rng.uniform(-1, 1, (5, 1))
    assert np.allclose(st.e6(X, 0.7, layers=1), st.e1(X, 0.7))          # one qubit: no CNOT
    assert np.allclose(np.linalg.norm(st.encode("E6", rng.uniform(-1, 1, (5, 8)), 0.7), axis=1), 1)


@pytest.mark.parametrize("n", [2, 4])
def test_e6_matches_pennylane(n):
    qml = pytest.importorskip("pennylane")
    x, s = rng.uniform(-1, 1, n), 0.7

    @qml.qnode(qml.device("default.qubit", wires=n))
    def circ():
        for _ in range(3):
            for i in range(n):
                qml.RY(2 * s * x[i], wires=i)
            for i in range(n):
                qml.CNOT(wires=[i, (i + 1) % n])
        return qml.state()

    assert np.allclose(np.asarray(circ()), st.encode("E6", x[None], s)[0], atol=1e-10)


def _devices():
    torch = pytest.importorskip("torch")
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("enc,R", [("E2p", 2), ("E2p", 4), ("E2p", 8), ("E5", 2), ("E5", 8), ("E6", 2), ("E6", 8),
                                   ("E5", 10), ("E6", 10)])
def test_torch_backend_agrees_with_numpy(enc, R):
    Z = [rng.uniform(-1, 1, (k, R)) for k in (9, 7, 5)]
    ref = mdl.KernelBuilder(enc, *Z, batch=4)
    for dev in _devices():
        b = mdl.KernelBuilder(enc, *Z, batch=4, device=dev)
        for part in ("tr", "va", "te"):
            assert np.allclose(b.gram("fqk", 0.8, part), ref.gram("fqk", 0.8, part), atol=1e-10, rtol=0)
            assert np.allclose(b.gram("pqk", 0.8, part, 0.6), ref.gram("pqk", 0.8, part, 0.6), atol=1e-10, rtol=0)


def test_resources_e3_e6():
    assert resources("E3", 2)["two_qubit_gates"] == 2 and resources("E3", 2)["logical_depth"] == 5
    assert resources("E6", 4)["two_qubit_gates"] == 12 and resources("E6", 4)["logical_depth"] == 15


# ---------- metrics ----------
def test_coranking_identity_and_definition():
    P = rng.normal(size=(60, 5))
    assert np.allclose(pr.coranking(P, P)["qnx_curve"], 1)
    Z = rng.normal(size=(60, 2))
    q = pr.coranking(P, Z, 10)["qnx_curve"]
    for K in (1, 4, 10):
        a, b = pr._knn(P, K), pr._knn(Z, K)
        assert abs(q[K - 1] - np.mean([len(set(x) & set(y)) / K for x, y in zip(a, b)])) < 1e-12


def test_label_tc_directions():
    y = np.repeat([0, 1], 100)
    sep, mix = rng.normal(size=(200, 2)) + 10 * y[:, None], rng.normal(size=(200, 2))
    assert pr.label_tc(sep, sep, y) == {"label_t": 1.0, "label_c": 1.0}
    lost, made = pr.label_tc(sep, mix, y), pr.label_tc(mix, sep, y)
    assert lost["label_t"] < 0.8 and lost["label_c"] == 1 and made["label_c"] < 0.8 and made["label_t"] == 1


@pytest.mark.parametrize("arm", ["pca", "random_projection", "kernel_pca", "autoencoder", "fastica"])
def test_recon_error(arm):
    P = rng.normal(size=(150, 6))
    a = make_arm(arm, 3, 0)
    if arm == "autoencoder":
        a.max_epochs = 5
    e = pr.recon_error(a.fit(P, None), P)
    assert np.isnan(e) if arm == "fastica" else e > 0
    if arm == "pca":
        full = make_arm("pca", 6, 0).fit(P)
        assert pr.recon_error(full, P) < 1e-20 and abs(full.retained_variance - 1) < 1e-12


@pytest.mark.parametrize("n", [1, 3, 16])
def test_haar_mass_is_finite_and_normalised(n):
    m = ex.haar_log_mass(n)
    assert np.isfinite(m).all() and abs(np.exp(m).sum() - 1) < 1e-9


def test_expressibility_haar_is_near_zero_and_constant_is_large():
    v = rng.normal(size=(400, 4)) + 1j * rng.normal(size=(400, 4))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    haar, _ = ex.expressibility(qk.fqk(v, v), 2, rng)
    assert haar < 0.05 < ex.expressibility(np.ones((400, 400)), 2, rng)[0]


def test_entangling_product_and_bell():
    f = lambda psi: qk._rdm_features(qk.rdm1(psi))
    assert abs(ex.entangling(f(st.encode("E1", rng.uniform(-1, 1, (6, 4)), 0.7)), 4)) < 1e-12
    assert abs(ex.entangling(f(np.array([[1, 0, 0, 1]]) / np.sqrt(2) + 0j), 2) - 1) < 1e-12


# ---------- artefacts, pilot scores, local runner ----------
def test_artefacts_are_saved_and_core_never_scores_test_per_trial(tmp_path):
    X, y = _data()
    cfg = _cfg()
    cfg["seeds"]["primary_datasets"] = ["t"]
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=cfg, R_values=[4], encodings=["E1", "E3", "E6"],
                     checkpoint_dir=tmp_path)
    assert df.status.eq("ok").all()
    q = df[df.side == "quantum"]
    assert q[["expressibility", "expressibility_uniform", "entangling"]].notna().all().all()
    assert df[["qnx_auc", "lcmc_auc", "label_t", "recon_error", "retained_variance"]].notna().all().all()
    pred = np.load(tmp_path / "R4_predictions.npz")
    assert {"gbt__pred", "E6_fqk__score", "E6_twin__pred"} <= set(pred.files)
    assert "E6_pqk_spectrum" in np.load(tmp_path / "R4_diagnostics.npz").files
    assert "E1_fqk_test" in np.load(tmp_path / "R4_kernels.npz").files
    assert "test_ba" not in pd.read_parquet(tmp_path / "trials" / "R4.parquet")
    df2 = pl.run_task("t", X, y, seed=1, dr="pca", cfg={**cfg, "pilot_test_scores": True}, R_values=[4],
                      encodings=["E6"], checkpoint_dir=tmp_path / "pilot")
    assert pd.read_parquet(tmp_path / "pilot" / "trials" / "R4.parquet").test_ba.notna().all()
    a = df[(df.encoding == "E6") & (df.side == "quantum")].test_balanced_accuracy.tolist()
    assert a == df2[(df2.encoding == "E6") & (df2.side == "quantum")].test_balanced_accuracy.tolist()


def test_missing_gpu_fails_early(monkeypatch):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    monkeypatch.setenv("QFRONT_DEVICE", "cuda")
    with pytest.raises(RuntimeError):
        pl._device()


def test_run_local_resumes_and_matches_uninterrupted(tmp_path, monkeypatch):
    X, y = _data()
    import qfront.data.loaders as ld
    monkeypatch.setattr(ld, "dataset_registry", lambda: {"kc2": lambda: (X, y)})
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path))
    for name in ("whole", "cut"):
        cp.main(["init", name, "--seeds", "1", "--datasets", "kc2", "--dr", "pca", "--R", "2", "4", "--encodings", "E1"])
        p = tmp_path / name / "config_snapshot" / "phase1.yaml"
        snap = yaml.safe_load(p.read_text()); snap["tuning"]["trials"] = 2
        p.write_text(yaml.safe_dump(snap))
    run = lambda name: cp._run_one(tmp_path / name, cp.load(name)[2].loc[0])
    run("whole")
    real, calls = pl.make_arm, []

    def dies(*a):
        calls.append(a)
        if len(calls) == 2:
            raise KeyboardInterrupt                       # killed at the second R
        return real(*a)

    monkeypatch.setattr(pl, "make_arm", dies)
    with pytest.raises(KeyboardInterrupt):
        run("cut")
    d = tmp_path / "cut" / "results" / "kc2__s1__pca"
    assert (d / "R2.parquet").exists() and not (d / "DONE.json").exists()
    monkeypatch.setattr(pl, "make_arm", real)
    run("cut")
    assert json.loads((d / "DONE.json").read_text())["failed_cells"] == 0
    for R in (2, 4):
        a, b = (pd.read_parquet(tmp_path / n / "results" / "kc2__s1__pca" / f"R{R}.parquet") for n in ("whole", "cut"))
        for c in ("val_ba", "test_balanced_accuracy", "params", "feature_sha256"):
            assert a[c].tolist() == b[c].tolist()


def test_stop_after_R_keeps_the_design_and_resumes(tmp_path, monkeypatch):
    """Section 0.18: R above the limit is added later to the same tasks, with the same results as one run."""
    X, y = _data()
    import qfront.data.loaders as ld
    from qfront.analysis import assemble
    monkeypatch.setattr(ld, "dataset_registry", lambda: {"kc2": lambda: (X, y)})
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path))
    for name in ("whole", "staged"):
        cp.main(["init", name, "--seeds", "1", "--datasets", "kc2", "--dr", "pca", "--R", "2", "4", "--encodings", "E1"])
        p = tmp_path / name / "config_snapshot" / "phase1.yaml"
        snap = yaml.safe_load(p.read_text()); snap["tuning"]["trials"] = 2
        p.write_text(yaml.safe_dump(snap))
    run = lambda name, stop=None: cp._run_one(tmp_path / name, cp.load(name)[2].loc[0], stop)
    run("whole")
    d = tmp_path / "staged" / "results" / "kc2__s1__pca"
    assert run("staged", 2)["failed_cells"] == 0
    assert (d / "DONE_R2.json").exists() and not (d / "DONE.json").exists() and not (d / "R4.parquet").exists()
    assert run("staged", 2) is None                                  # nothing left below the limit
    data = assemble.load(tmp_path / "staged")
    rows, cfg = assemble.restrict_R(data["rows"], data["cfg"], [2])
    assert len(assemble.check(rows, data["tasks"], cfg)["missing"]) == 0
    assert len(assemble.check(data["rows"], data["tasks"], data["cfg"])["missing"]) > 0
    run("staged")
    assert (d / "DONE.json").exists()
    for R in (2, 4):
        a, b = (pd.read_parquet(tmp_path / n / "results" / "kc2__s1__pca" / f"R{R}.parquet") for n in ("whole", "staged"))
        for c in ("val_ba", "test_balanced_accuracy", "params", "feature_sha256"):
            assert a[c].tolist() == b[c].tolist()
    both = assemble.load(tmp_path / "staged")["rows"]
    assert both.config_sha256.nunique() == 1


def test_confirmatory_only_at_the_registered_scope():
    from qfront.analysis import assemble
    rows = pd.DataFrame({"dataset": ["a"], "seed": [1], "R": [2], "git_commit": ["x"]})
    report = {k: pd.DataFrame() for k in ("missing", "duplicated", "unexpected", "inconsistent")}
    cfg = {"factors": {"R": [2, 4, 8, 16]}, "analysis": {"confirmatory_R": [2, 4, 8]}}
    scoped = lambda c: any("confirmatory scope" in w for w in assemble.blockers(report, rows, c))
    assert scoped(cfg)
    assert not scoped(assemble.restrict_R(rows, cfg, [2, 4, 8])[1])
    assert scoped(assemble.restrict_R(rows, cfg, [2, 4])[1])
