"""Regression tests for the implementation review of 2026-12-01 (ids A*, B* as in the review report)."""
import json
import resource
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import yaml

import qfront.models as mdl
import qfront.pipeline as pl
from qfront import campaign as cp
from qfront import cli, pilot, power
from qfront import replication as rep
from qfront.data.loaders import CONFIGS
from qfront.dr.arms import AutoencoderArm, make_arm
from qfront.metrics import kernel_diag as kd
from qfront.metrics import preservation as pr
from qfront.selection import best_option_score

rng = np.random.default_rng(11)


def _data(n=300, D=8):
    r = np.random.default_rng(0)
    Xn = r.normal(size=(n, D))
    return pd.DataFrame(Xn, columns=[f"f{i}" for i in range(D)]), (Xn[:, 0] + 0.4 * r.normal(size=n) > 0).astype(int)


def _cfg(trials=2):
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["tuning"]["trials"] = trials
    return cfg


@pytest.fixture(scope="module")
def task(tmp_path_factory):
    """One small checkpointed task shared by the tests that only read its output."""
    X, y = _data()
    d = tmp_path_factory.mktemp("task")
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(3), R_values=[4], encodings=["E1", "E2p", "E5"],
                     checkpoint_dir=d)
    return d, df


# ---------- B: code against method ----------
def test_b1_autoencoder_restores_encoder_and_decoder():
    r = np.random.default_rng(0)
    Z = r.normal(size=(300, 5)) @ r.normal(size=(5, 30)) + 0.3 * r.normal(size=(300, 30))
    a = AutoencoderArm(4, 1).fit(Z)
    n_hold = int(round(0.1 * len(Z)))
    ho = Z[np.random.default_rng(1).permutation(len(Z))[:n_hold]].astype(np.float32)
    assert abs(((a.reconstruct(ho) - ho) ** 2).mean() - a.holdout_mse) < 1e-5


def test_b2_neighbours_exclude_self_with_duplicates():
    P = np.vstack([rng.normal(size=(60, 4))] * 3)
    A = pr._knn(P, 8)
    assert not any(i in A[i] for i in range(len(P)))


def test_b3_frobenius_follows_lr120_eq9():
    A, B = rng.normal(size=(20, 20)), rng.normal(size=(20, 20))
    K_C, K_Q = A @ A.T + np.eye(20), B @ B.T + 3 * np.eye(20)
    assert np.isclose(kd.frobenius_rel(K_C, K_Q), np.linalg.norm(K_C - K_Q) / np.linalg.norm(K_Q))


def test_b4_polynomial_reference_at_s(task):
    q = task[1][task[1].side == "quantum"]
    assert q[["poly2_at_s_var_offdiag", "poly2_at_s_eta_max"]].notna().all().all()


def test_b6_replication_has_balanced_rerun_and_is_deterministic():
    r = np.random.default_rng(1)
    X = r.normal(size=(1200, 6))
    y = (X[:, 0] + 0.3 * r.normal(size=1200) > 0.8).astype(int)
    a = pd.DataFrame(rep.run_variant(X, y, "standard", "fold", 0))
    assert {"logistic_regression_balanced", "svm_balanced", "cart_balanced", "naive_bayes_balanced"} <= set(a.model)
    assert a.ba.tolist() == pd.DataFrame(rep.run_variant(X, y, "standard", "fold", 0)).ba.tolist()


def test_b7_simulation_time_adds_up(task):
    q = task[1][task[1].side == "quantum"]
    assert np.allclose(q.simulation_seconds, q.simulation_shared_s / 2 + q.simulation_final_s)
    assert q.groupby("encoding").simulation_shared_s.nunique().eq(1).all()


def test_b7_peak_memory_is_per_task_not_process_lifetime():
    big = np.ones(150_000_000)                       # 1.2 GB used and released before the task starts
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    del big
    X, y = _data()
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(), R_values=[2], encodings=["E1"])
    assert df.peak_rss_gb.max() < high - 0.6


def test_b8_slurm_entry_point_saves_artefacts(tmp_path, monkeypatch):
    X, y = _data()
    monkeypatch.setattr(cli, "dataset_registry", lambda: {"t": lambda: (X, y)})
    import qfront.data.loaders as ld
    monkeypatch.setattr(ld, "dataset_registry", lambda: {"t": lambda: (X, y)})
    cfg = _cfg()
    cfg["factors"].update(R=[2], encoding=["E1"])
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    (tmp_path / "tasks.csv").write_text("task,dataset,seed,dr\n0,t,1,pca\n")
    cli.run_task([str(tmp_path / "tasks.csv"), "0", "--out", str(tmp_path / "out"), "--config",
                  str(tmp_path / "c.yaml")])
    d = tmp_path / "out" / "t__s1__pca"
    for f in ("R2.parquet", "R2_predictions.npz", "R2_features.npz", "trials/R2.parquet", "DONE.json"):
        assert (d / f).exists(), f
    assert list((d / "telemetry").glob("steps_*.parquet")) and (tmp_path / "out" / "t__s1__pca.parquet").exists()


def test_b9_label_tc_stays_in_unit_interval():
    P = np.r_[np.zeros(4), 100 + np.zeros(4)][:, None]
    Z = np.array([-10, 1, 1, 1, 10, -1, -1, -1.0])[:, None]
    m = pr.label_tc(P, Z, np.r_[np.zeros(4), np.ones(4)])
    assert 0 <= m["label_t"] <= 1 and 0 <= m["label_c"] <= 1


# ---------- A: validity ----------
def test_a1_pilot_seeds_are_disjoint_from_core_seeds():
    s = cp._seeds(cp.PILOT_SLICE["seeds"])
    assert len(s) == 8 and min(s) > 100          # core seeds are 1..40 at most (n_core 30 + 10 primary extra)


def test_a2_tuning_draws_depend_on_dataset(tmp_path):
    X, y = _data()
    t = {}
    for name in ("a", "b"):
        pl.run_task(name, X, y, seed=1, dr="pca", cfg=_cfg(4), R_values=[2], encodings=["E5"],
                    checkpoint_dir=tmp_path / name)
        t[name] = pd.read_parquet(tmp_path / name / "trials" / "R2.parquet")
    for model in ("linear_svm", "rbf_svm", "gbt", "fqk", "pqk", "poly2", "twin"):
        a, b = (t[n][t[n].model == model].C.dropna() if model != "gbt" else
                t[n][t[n].model == model].learning_rate for n in "ab")
        assert not np.allclose(a.to_numpy(), b.to_numpy()), model


def test_a7_tied_options_are_averaged():
    g = pd.DataFrame({"val_ba": [0.7, 0.7, 0.6], "test_balanced_accuracy": [0.6, 0.8, 0.9]})
    assert np.isclose(best_option_score(g), 0.7)


def test_a7_ties_within_a_run_are_broken_at_random():
    wins = np.zeros(4)
    for k in range(2000):
        best = mdl.Best(np.random.default_rng(k))
        for i, v in enumerate([0.5, 0.9, 0.9, 0.9]):
            if best.offer(v):
                best.item = i
        wins[best.item] += 1
        assert best.n_tied == 3
    assert wins[0] == 0 and np.all(np.abs(wins[1:] / 2000 - 1 / 3) < 0.05)


def test_a8_dr_failure_writes_every_cell(monkeypatch):
    X, y = _data()
    monkeypatch.setattr(pl, "make_arm", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(), R_values=[4], encodings=["E1", "E5"])
    assert len(df) == 3 + 1 + 2 * 2 + 1 and df.status.str.startswith("failed").all()
    assert len(df[df.side == "quantum"][["encoding", "model"]].drop_duplicates()) == 4


def test_a8_quantum_failure_writes_every_model(monkeypatch):
    X, y = _data()
    monkeypatch.setattr(pl, "tune_quantum", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(), R_values=[4], encodings=["E5"])
    bad = df[df.status.str.startswith("failed")]
    assert set(zip(bad.side, bad.model)) == {("quantum", "fqk"), ("quantum", "pqk"), ("surrogate", "twin")}


def test_a8_diagnostic_failure_keeps_the_scores(monkeypatch):
    X, y = _data()
    monkeypatch.setattr(pl.kd, "kta", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(), R_values=[4], encodings=["E5"])
    q = df[df.side == "quantum"]
    assert q.status.eq("ok").all() and q.test_balanced_accuracy.notna().all() and q.diag_error.str.contains("boom").all()


def test_a9_power_cells_and_seed_sd_bound():
    import inspect
    assert inspect.signature(power.power).parameters["cells"].default == 32
    assert power.sd_upper(3.0, 4) > 4.5 > power.sd_upper(3.0, 400) > 3.0


def test_a10_rbf_gets_the_matched_first_trial(task):
    t = pd.read_parquet(task[0] / "trials" / "R4.parquet")
    first = t[(t.model == "rbf_svm") & (t.trial == 0)]
    assert np.isclose(first.gamma.iloc[0], (np.pi / 4) ** 2)


def test_a10_expected_test_conditional_on_fixed_trial():
    r = np.random.default_rng(0)
    for ties in (False, True):
        v = r.integers(0, 3, 7) / 10 if ties else r.permutation(7) / 10
        t, f = r.random(7), 2
        u = pilot.expected_test(v, t, fixed=f)
        others = [i for i in range(7) if i != f]
        for n in range(1, 8):
            vals = []
            for c in combinations(others, n - 1):
                s = [f, *c]
                top = max(v[i] for i in s)
                vals.append(np.mean([t[i] for i in s if v[i] == top]))
            assert abs(u[n - 1] - np.mean(vals)) < 1e-12, (ties, n)    # exact under a random tie-break


# ---------- stage data (review table C) ----------
def test_stage_columns_are_recorded(task):
    d, df = task
    every = ["openml_data_id", "data_sha256", "train_pos_share", "val_pos_share", "test_pos_share",
             "preprocessed_sha256", "n_numeric_columns", "n_categorical_columns", "n_dropped_columns",
             "dr_info", "dr_warnings", "out_of_range_val", "out_of_range_test", "config_sha256", "git_commit",
             "v_pennylane"]
    for c in every:
        assert c in df.columns, c
    ok = df[df.status == "ok"]
    model = ["train_balanced_accuracy", "val_balanced_accuracy", "val_macro_f1", "n_tied_trials", "n_iter"]
    assert ok[model].notna().all().all()
    q = ok[ok.side == "quantum"]
    assert q[["classical_by_construction", "negative_eigen_mass", "g_vs_rbf_ridge_1e-08",
              "g_vs_rbf_ridge_1e-02"]].notna().all().all()
    assert q[q.encoding == "E5"].phase_convention.eq("shifted").all()
    assert q[q.encoding == "E1"].classical_by_construction.all()
    assert not q[q.encoding == "E5"].classical_by_construction.any()
    kern = ok[ok.model.isin(["rbf_svm", "poly2", "twin"])]
    assert kern[["var_offdiag", "eff_rank", "kta", "eta_max", "negative_eigen_mass", "n_support"]].notna().all().all()
    assert ok[ok.model == "twin"][["twin_cka_vs_fqk", "twin_frobenius_vs_fqk"]].notna().all().all()
    t = pd.read_parquet(d / "trials" / "R4.parquet")
    assert t.train_ba.notna().all()
    assert t[t.side == "quantum"][["var_offdiag", "eta_max", "n_support"]].notna().all().all()
    pred = np.load(d / "R4_predictions.npz")
    assert {"E5_fqk__pred_val", "E5_fqk__score_val", "gbt__pred_train", "rbf_svm__score_train"} <= set(pred.files)
    assert "dr_explained_variance_ratio" in np.load(d / "R4_diagnostics.npz").files


@pytest.mark.parametrize("arm,keys", [("pca", {"explained_variance_ratio"}), ("kernel_pca", {"gamma", "eigenvalues"}),
                                      ("fastica", {"n_iter", "converged"}), ("nca", {"n_iter", "converged"}),
                                      ("autoencoder", {"epochs_run", "holdout_mse", "converged"}),
                                      ("random_projection", {"column_norms"}),
                                      ("mutual_info", {"columns", "mutual_information"})])
def test_arm_info(arm, keys):
    Z, y = rng.normal(size=(120, 10)), rng.integers(0, 2, 120)
    a = make_arm(arm, 4, 0)
    if arm == "autoencoder":
        a.max_epochs = 15
    assert keys <= set(a.fit(Z, y).info())


def test_eta_max_matches_the_full_eigendecomposition():
    from qfront.kernels.surrogates import poly2, rbf

    Z = rng.uniform(-1, 1, (150, 4))
    for K in (rbf(Z, Z, 30.0), rbf(Z, Z, 0.01), poly2(Z, Z, 3.0), np.eye(60), np.ones((60, 60)), np.eye(2),
              np.eye(80) - np.ones((80, 80)) / 80):
        assert np.isclose(kd.eta_max(K), np.linalg.eigvalsh((K + K.T) / 2)[-1] / len(K), rtol=1e-9, atol=1e-12)


def test_run_local_limits_every_thread_pool(tmp_path, monkeypatch):
    """scipy's OpenBLAS and the OpenMP pool load after the worker starts: the limit must reach them too."""
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        monkeypatch.delenv(v, raising=False)
    cp.main(["init", "th", "--seeds", "1", "--datasets", "hidden-manifold-m4-D256", "--dr", "pca", "--R", "2",
             "--encodings", "E1"])
    p = tmp_path / "th" / "config_snapshot" / "phase1.yaml"
    snap = yaml.safe_load(p.read_text()); snap["tuning"]["trials"] = 1
    p.write_text(yaml.safe_dump(snap))
    cp.main(["run-local", "th", "--jobs", "1", "--threads", "1"])
    d = tmp_path / "th" / "results" / "hidden-manifold-m4-D256__s1__pca" / "telemetry"
    steps = pd.read_parquet(d / "steps_1.parquet")
    assert (d.parent / "DONE.json").exists() and len(steps)
    done = json.loads((d.parent / "DONE.json").read_text())
    pools = json.loads((d / "thread_pools_1.json").read_text())
    assert done["failed_cells"] == 0 and len(pools) >= 2 and all(x["threads"] == 1 for x in pools), pools
    import os
    assert os.environ["NUMBA_NUM_THREADS"] == "1"


def test_nca_may_run_to_convergence():
    """Protocol v0.13: scikit-learn's default of 50 iterations stopped 51 of 120 fits before convergence."""
    from qfront.dr.arms import make_arm

    assert make_arm("nca", 2, 1).est.max_iter == 500
