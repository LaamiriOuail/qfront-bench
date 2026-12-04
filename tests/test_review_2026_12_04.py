"""Regression tests for the implementation review of 2026-12-04 (findings F1-F10 of that review)."""
import inspect

import numpy as np
import pandas as pd
import pytest
import yaml

import qfront.models as mdl
import qfront.pipeline as pl
from qfront import campaign as cp, pilot
from qfront.analysis import assemble, hypotheses as hy, secondary
from qfront.data.loaders import CONFIGS
from qfront.encodings import states as st
from qfront.metrics import expressivity as ex

DR, R, ENC, QM = ["pca", "nca", "random_projection"], [2, 4], ["E1", "E5", "E6"], ["fqk", "pqk"]
FAMILY = ["jm1", "kc1", "kc2"]


def _cfg(trials=2):
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["tuning"]["trials"] = trials
    return cfg


# ---------- F1: the N_train covariate with the software-defect family merged ----------
def _gap_rows(datasets, n_train, seeds=(1, 2)):
    """One quantum and one classical option per (dataset, seed); gap = -2 + 3 (n_train - 1000)/1000 points."""
    rows = []
    for d, n in zip(datasets, n_train):
        q = 0.7 + (-2.0 + 3.0 * (n - 1000) / 1000) / 100
        for s in seeds:
            rows.append(dict(dataset=d, seed=s, dr="pca", R=2, side="quantum", model="fqk", encoding="E5",
                             status="ok", val_ba=q, test_balanced_accuracy=q, n_train=n))
            rows.append(dict(dataset=d, seed=s, dr="pca", R=2, side="classical", model="rbf_svm", encoding=None,
                             status="ok", val_ba=0.7, test_balanced_accuracy=0.7, n_train=n))
    return pd.DataFrame(rows)


def test_h3_n_train_with_the_software_defect_family_does_not_crash():
    """F1: the merged family unit has no training-set size, so the regression used to receive a NaN row and LAPACK
    aborted the whole analysis. It now regresses on the datasets themselves."""
    rows = _gap_rows(FAMILY + ["a", "b", "c"], [1000, 800, 300, 500, 600, 1000])
    r = hy.h3_n_train(rows, [1, 2])
    assert r["n_datasets"] == 6 and r["df"] == 4
    assert np.isclose(r["mean"], -2.0, atol=1e-6) and np.isclose(r["slope_per_1000_rows"], 3.0, atol=1e-6)
    assert np.isfinite(r["ci90_low"]) and np.isfinite(r["ci90_high"]) and np.isfinite(r["p"])


def test_h3_n_train_uses_the_analysed_seeds_only():
    """F8: n_train is averaged over the seeds of the analysis, not over every seed present in the rows."""
    rows = _gap_rows(["a", "b", "c", "d"], [400, 600, 800, 1000], seeds=(1, 2))
    extra = _gap_rows(["a", "b", "c", "d"], [1000, 1000, 1000, 1000], seeds=(99,))
    r = hy.h3_n_train(pd.concat([rows, extra], ignore_index=True), [1, 2])
    assert np.isclose(r["mean"], -2.0, atol=1e-6)


def test_h3_sensitivities_survive_the_family_merge():
    rows = _gap_rows(FAMILY + ["a", "b", "c"], [1000, 800, 300, 500, 600, 1000])
    t = hy.h3_sensitivities(rows, rows, [1, 2])
    cov = t[t.variant.str.startswith("N_train")]
    assert len(cov) == 1 and np.isfinite(cov["mean"].iloc[0])
    assert "not merged" in cov.variant.iloc[0]


def test_h3_n_train_without_a_training_size_is_not_testable():
    rows = _gap_rows(["a", "b", "c"], [400, 600, 800]).drop(columns=["n_train"])
    r = hy.h3_n_train(rows, [1, 2])
    assert np.isnan(r["mean"]) and hy.classify(r, 1.0, False) == "not testable"


# ---------- F3-F5: H1 sensitivities, estimate and scale ----------
def _Y(datasets, ns=3, seed=0):
    rng = np.random.default_rng(seed)
    nd = len(datasets)
    Y = 0.7 + rng.normal(0, 0.08, (nd, 1, 1, 1, 1, 1)) + rng.normal(0, 0.01, (nd, ns, len(DR), len(R), len(ENC), 2))
    a = np.array([-1.5, -0.5, 0.5]) / np.sqrt(1.25)
    return Y + (0.03 * a)[None, None, :, None, None, None]


def test_h1_sensitivities_are_variations_of_the_primary_specification():
    """F3: the primary H1 is logit(family-merged); every sensitivity row must be that same specification with one
    variation, so the rows can be compared with the primary estimate."""
    names = FAMILY + ["a", "b"]
    Y = _Y(names)
    levels = {"DR": DR, "R": R, "Enc": ENC, "QModel": QM}
    base, merged = hy.merge_family(Y, names)
    primary = hy.h1(hy.logit_scale(base))["estimate"]
    t = hy.h1_sensitivities(Y, levels, names)
    assert "software-defect datasets merged" not in set(t.variant)          # the merge is the primary, not a variant
    sim = [i for i, e in enumerate(ENC) if e in ("E2p", "E5", "E6")]
    want = {
        "software-defect family not merged": hy.h1(hy.logit_scale(Y))["estimate"],
        "simulated encodings only": hy.h1(hy.logit_scale(base)[:, :, :, :, sim])["estimate"],
        "without random projection": hy.h1(hy.logit_scale(base)[:, :, :2])["estimate"],
    }
    assert set(want) <= set(t.variant)
    for variant, estimate in want.items():
        assert np.isclose(t[t.variant == variant].estimate.iloc[0], estimate), variant
    assert not np.isclose(want["software-defect family not merged"], primary)   # the merge changes the estimate


def test_h1_estimate_is_the_centre_of_its_interval():
    """F4: the reported estimate is the jackknife bias-corrected value, the centre of the interval."""
    Y = _Y(["a", "b", "c", "d", "e"])
    r = hy.h1(Y, B=0)
    assert np.isclose((r["low"] + r["high"]) / 2, r["estimate"]) and "plug_in" in r
    j = hy.anova.jackknife(Y, lambda Z: hy.anova.omega2_difference(Z))
    assert np.isclose(r["estimate"], j["corrected"]) and np.isclose(r["plug_in"], j["estimate"])


def test_per_dataset_omega2_is_on_the_logit_scale():
    """F5: the per-dataset repeat of section 7.2 uses the scale of the H1 decision."""
    names = ["a", "b", "c"]
    Y = _Y(names)
    t = hy.h1_per_dataset(Y, names)
    Z = hy.logit_scale(Y[0])[:, None]
    o = hy.anova.omega2_terms(hy.anova.sums_of_squares(Z, hy.anova.FACTORS), ("DR", "Enc"))
    assert np.isclose(t.omega2_DR.iloc[0], o["DR"]["omega2_within"])
    raw = hy.anova.omega2_terms(hy.anova.sums_of_squares(Y[0][:, None], hy.anova.FACTORS), ("DR", "Enc"))
    assert not np.isclose(t.omega2_DR.iloc[0], raw["DR"]["omega2_within"])


# ---------- F2: expressibility ----------
def test_expressibility_kl_is_capped_by_the_top_histogram_bin():
    """F2: with every pair in the top bin the KL is exactly (N-1) ln 75, i.e. it is set by the bin count, not by the
    encoding; the total variation beside it stays in [0, 1]."""
    for n in (2, 4, 8):
        kl, h = ex.expressibility(np.ones((400, 400)), n, np.random.default_rng(0))
        assert h[-1] == h.sum() and np.isclose(kl, (2**n - 1) * np.log(ex.BINS))
        tv, _ = ex.expressibility_tv(np.ones((400, 400)), n, np.random.default_rng(0))
        assert 0.99 < tv <= 1.0


def test_expressibility_tv_is_bounded_and_small_for_haar_states():
    rng = np.random.default_rng(0)
    for n in (2, 4):
        v = rng.normal(size=(300, 2**n)) + 1j * rng.normal(size=(300, 2**n))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        K = np.abs(v.conj() @ v.T) ** 2
        tv, _ = ex.expressibility_tv(K, n, np.random.default_rng(1))
        assert 0.0 <= tv < 0.1, (n, tv)


def test_expressibility_both_draws_one_sample_and_matches_the_single_metrics():
    rng = np.random.default_rng(2)
    v = rng.normal(size=(200, 4)) + 1j * rng.normal(size=(200, 4))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    K = np.abs(v.conj() @ v.T) ** 2
    both = ex.expressibility_both(K, 2, np.random.default_rng(3))
    assert np.isclose(both["expressibility"], ex.expressibility(K, 2, np.random.default_rng(3))[0])
    assert np.isclose(both["expressibility_tv"], ex.expressibility_tv(K, 2, np.random.default_rng(3))[0])


def test_pipeline_records_the_bounded_expressibility(tmp_path):
    r = np.random.default_rng(0)
    Xn = r.normal(size=(300, 8))
    X, y = pd.DataFrame(Xn, columns=[f"f{i}" for i in range(8)]), (Xn[:, 0] + 0.4 * r.normal(size=300) > 0).astype(int)
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(2), R_values=[4], encodings=["E5"],
                     classical_models=["rbf_svm"], checkpoint_dir=tmp_path)
    q = df[df.side == "quantum"]
    for c in ("expressibility", "expressibility_tv", "expressibility_uniform", "expressibility_uniform_tv"):
        assert q[c].notna().all(), c
    assert q.expressibility_tv.between(0, 1).all() and q.expressibility_uniform_tv.between(0, 1).all()


def test_stage_to_outcome_correlates_the_bounded_expressibility_outside_the_bh_family():
    """The pre-registered KL keeps its place in the BH-adjusted family; the added total variation does not enter it."""
    rows = []
    for i, d in enumerate("ab"):
        rows.append(dict(dataset=d, seed=1, dr="pca", R=2, side="classical", model="rbf_svm", encoding=None,
                         status="ok", val_ba=0.7, test_balanced_accuracy=0.7))
        for j, e in enumerate(("E1", "E5")):
            rows.append(dict(dataset=d, seed=1, dr="pca", R=2, side="quantum", model="fqk", encoding=e, status="ok",
                             val_ba=0.7, test_balanced_accuracy=0.6 + 0.05 * i + 0.02 * j, g_vs_rbf=1.0 + i + j,
                             expressibility=10.0 * (1 + i + j), expressibility_tv=0.1 * (1 + i + j)))
    t = secondary.stage_to_outcome(pd.DataFrame(rows))
    assert {"expressibility", "expressibility_tv"} <= set(t.metric)
    assert (t[t.metric == "expressibility_tv"].status == "added 2026-12-04").all()
    assert t[t.metric == "expressibility"].p_bh.notna().all() and t[t.metric == "expressibility_tv"].p_bh.isna().all()


# ---------- F6: skipped cells ----------
def test_blockers_flag_skipped_cells():
    cfg = {"factors": {"R": [2], "dr": ["pca"], "encoding": ["E1"], "quantum_model": ["fqk"],
                       "classical_model": ["rbf_svm"]}}
    tasks = pd.DataFrame([{"dataset": "a", "seed": 1, "dr": "pca"}])
    rows = pd.DataFrame([dict(dataset="a", seed=1, dr="pca", R=2, side=s, model=m, encoding=e,
                              status="skipped: R >= D (2)", val_ba=np.nan, test_balanced_accuracy=np.nan)
                         for s, m, e in pl._cells(["E1"], ["fqk"], ["rbf_svm"])])
    chk = assemble.check(rows, tasks, cfg)
    assert not len(chk["missing"]) and not len(chk["failed"])          # a skipped cell is neither
    assert any("skipped" in w for w in assemble.blockers(chk, rows, cfg))


# ---------- F7: settings that must not drift from the configuration ----------
def test_class_weight_comes_from_the_config():
    assert mdl._class_weight({}) == "balanced" and mdl._class_weight({"class_weight": None}) is None
    r = np.random.default_rng(0)
    Z, y = r.normal(size=(120, 4)), np.r_[np.zeros(60, int), np.ones(60, int)]
    tune = {"trials": 1, "svm_C": {"log10_low": -1, "log10_high": 0},
            "rbf_gamma": {"log10_low": -2, "log10_high": 0}, "class_weight": None}
    for name in ("linear_svm", "rbf_svm", "gbt"):
        b = mdl.tune_classical(name, Z, y, Z, y, Z, tune, np.random.default_rng(0), 0)
        assert b["clf"].class_weight is None, name


def test_hardcoded_settings_match_the_config():
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    assert st.E6_LAYERS == cfg["encodings"]["E6"]["layers"]
    assert inspect.signature(st.e5).parameters["layers"].default == cfg["encodings"]["E5"]["layers"]
    assert cfg["encodings"]["E3"]["pad_constant"] == "1/2**n"
    kappa = 1 / 2 ** st.n_qubits("E3", 4)
    s = st.e3(np.array([[1.0, 0.0, 0.0, 0.0]]), 1.0)[0]
    assert np.isclose(s[4] / s[0], kappa)                              # the padding constant of the code
    assert cp.PILOT_SLICE["seeds"] == cfg["seeds"]["pilot"]
    assert cfg["tuning"]["class_weight"] == mdl._class_weight({})


# ---------- F9: the pilot extrapolation ----------
def test_full_task_estimate_skips_a_task_without_target_dimensions(tmp_path, monkeypatch):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path))
    d = tmp_path / "p" / "results" / "t__s1__pca" / "telemetry"
    d.mkdir(parents=True)
    pd.DataFrame([{"step": "load_data", "wall_s": 1.0, "R": np.nan, "encoding": None},
                  {"step": "preprocess", "wall_s": 2.0, "R": np.nan, "encoding": None}]).to_parquet(d / "steps_1.parquet")
    assert pilot.full_task_estimate(tmp_path / "p", {"factors": {"R": [2, 4], "dr": ["pca"], "encoding": ["E1"]},
                                                    "tuning": {"trials": 20}}).empty
