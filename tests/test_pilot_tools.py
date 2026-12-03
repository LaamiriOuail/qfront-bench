"""Replication grid (LR051), pilot report and environment snapshot."""
import json

import numpy as np
import pandas as pd
import yaml

from qfront import campaign as cp
from qfront import pilot, replication as rep
from qfront.power import seed_rule


# ---------- replication ----------
def test_lda_halves_gives_two_features():
    r = np.random.default_rng(0)
    X, y = r.normal(size=(200, 7)), r.integers(0, 2, 200)
    Z = rep.LDAHalves().fit(X, y).transform(X)
    assert Z.shape == (200, 2)


def test_variant_runs_and_grid_is_preregistered():
    assert len(rep.VARIANTS) == 32 and len(rep.TARGETS) == 6       # 8 pre-registered x 4 feature scalings (v0.14)
    assert list(rep.QSVC_SCALINGS) == ["raw", "[-1,1]", "[0,1]", "[0,pi]"]
    r = np.random.default_rng(1)
    X = r.normal(size=(1500, 6))
    y = (X[:, 0] + 0.3 * r.normal(size=1500) > 0.8).astype(int)
    rows = pd.DataFrame(rep.run_variant(X, y, "standard", "fold", 0))
    assert set(rows.model) >= {"qsvc", "knn", "cart", "naive_bayes"}
    assert rows.groupby(["qsvc_scaling", "reduction", "model"]).fold.nunique().eq(10).all()
    c = rows[rows.model != "qsvc"].pivot_table(index=["reduction", "model", "fold"], columns="qsvc_scaling", values="ba")
    assert c.nunique(axis=1).eq(1).all()                            # the scaling reaches the quantum model only


def test_judge_applies_two_sd_rule():
    recs = []
    for norm, idcol, fit, scaling in rep.VARIANTS:
        for (model, red), (tgt, sd) in rep.TARGETS.items():
            on = (norm, idcol, fit, scaling) == ("minmax", "kept", "all", "[0,1]")
            off = 0.0 if on else 3 * sd                                     # only one variant on target
            recs += [{"normalisation": norm, "id_column": idcol, "dr_fit": fit, "qsvc_scaling": scaling, "subsample_seed": 0,
                      "model": model, "reduction": red, "ba": tgt + off}]
    v = rep.judge(pd.DataFrame(recs))
    assert v.reproduces.sum() == 1
    assert bool(v[(v.normalisation == "minmax") & (v.id_column == "kept") & (v.dr_fit == "all")
                  & (v.qsvc_scaling == "[0,1]")].reproduces.iloc[0])


# ---------- pilot report ----------
def test_seed_rule_thresholds():
    assert [seed_rule(x) for x in (3.0, 3.3, 3.4, 4.7, 4.8, 6.0)] == [10, 10, 20, 20, 30, 30]


def _fake_campaign(tmp_path, monkeypatch, seed_sd=5.0):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path / "campaigns"))
    r = tmp_path / "campaigns" / "pilot"
    (r / "config_snapshot").mkdir(parents=True)
    from qfront.data.loaders import CONFIGS
    (r / "config_snapshot" / "phase1.yaml").write_text(open(CONFIGS / "phase1.yaml").read())
    rng = np.random.default_rng(0)
    for ds in ("a", "b"):
        for seed in range(1, 6):
            shift = rng.normal(0, seed_sd) / 100            # seed-level effect on the gap, in BA units
            for dr in ("pca", "nca"):
                d = r / "results" / f"{ds}__s{seed}__{dr}"
                d.mkdir(parents=True)
                rows = []
                for R in (2, 4):
                    base = dict(dataset=ds, seed=seed, dr=dr, R=R, status="ok")
                    rows.append({**base, "side": "classical", "model": "rbf_svm", "encoding": None,
                                 "val_ba": 0.7, "test_balanced_accuracy": 0.70, "params": "{}"})
                    rows.append({**base, "side": "quantum", "model": "fqk", "encoding": "E5", "val_ba": 0.8,
                                 "test_balanced_accuracy": 0.70 + shift,
                                 "params": repr({"s": 0.011, "C": 1.0, "gamma": None})})   # s at the low edge
                pd.DataFrame(rows).to_parquet(d / "R2.parquet")
                (d / "DONE.json").write_text(json.dumps({"seconds_this_attempt": 3600, "peak_rss_gb": 3.0,
                                                         "failed_cells": 0}))
    return r


def test_pilot_report_values(tmp_path, monkeypatch):
    r = _fake_campaign(tmp_path, monkeypatch, seed_sd=5.0)
    text = pilot.report("pilot")
    d = pilot.gaps(pilot.load_results("pilot"))
    sp = pilot.spreads(d)
    assert 2.0 < sp["sigma_seed"] < 9.0 and sp["sigma_cell"] < 1e-9     # planted seed effect, no cell noise
    assert "n_core =" in text and "widen these ranges" in text and "E5/fqk s" in text
    assert "--time=01:30:00" in text and "--mem=16G" in text
    assert (r / "pilot_report.md").exists()


# ---------- environment snapshot ----------
def test_init_records_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path / "c"))
    cp.main(["init", "e1", "--seeds", "1", "--datasets", "kc2", "--dr", "pca"])
    env = (tmp_path / "c" / "e1" / "config_snapshot" / "environment.txt").read_text()
    assert env.startswith("# python ") and "numpy==" in env


# ---------- pilot slice (section 11) ----------
def test_init_pilot_slice(tmp_path, monkeypatch):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path / "c"))
    cp.main(["init", "p", "--pilot"])
    r = tmp_path / "c" / "p"
    tasks = pd.read_csv(r / "tasks.csv")
    assert len(tasks) == 2 * 8 * 3                                  # 2 datasets x 8 pilot seeds x 3 DR arms
    assert set(tasks.dr) == {"pca", "nca", "umap"}
    snap = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))
    assert snap["factors"]["R"] == [2, 8, 16] and snap["factors"]["encoding"] == ["E1", "E5", "E6"]
    assert snap["tuning"]["trials"] == 40 and snap["planned_trials"] == 20 and snap["pilot_test_scores"]
    assert snap["factors"]["quantum_model"] == ["fqk", "pqk"] and len(snap["factors"]["classical_model"]) == 3
    assert snap["slice"]["full_factors"]["R"] == [2, 4, 8, 16]


def test_init_rejects_values_outside_protocol(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path / "c"))
    with pytest.raises(SystemExit):
        cp.main(["init", "x", "--seeds", "1", "--R", "3"])


def test_full_task_estimate_scales_slice(tmp_path):
    cfg = {"factors": {"R": [2, 8], "encoding": ["E1", "E5"], "dr": ["pca"]},
           "slice": {"full_factors": {"R": [2, 4, 8, 16], "encoding": ["E1", "E2", "E2p", "E3", "E5"],
                                      "dr": ["pca"]}, "restricted": {}}}
    d = tmp_path / "results" / "a__s1__pca" / "telemetry"
    d.mkdir(parents=True)
    st = [{"step": "split", "R": None, "encoding": None, "wall_s": 1.0}]
    for R, c in ((2, 1.0), (8, 4.0)):
        st += [{"step": "classical_tune", "R": R, "encoding": None, "wall_s": c},
               {"step": "quantum_tune", "R": R, "encoding": "E1", "wall_s": c},
               {"step": "quantum_tune", "R": R, "encoding": "E5", "wall_s": 10 * c},
               {"step": "kernel_diagnostics", "R": R, "encoding": None, "wall_s": 0.5}]   # classical kernel: R-level
    pd.DataFrame(st).to_parquet(d / "steps_1.parquet")
    e = pilot.full_task_estimate(tmp_path, cfg).iloc[0]
    # once 1; R=2: 1 + E1,E2,E3 at 1 + E2p,E5 at 10 = 24; R=4 and 8 use R=8: 2 x (4 + 3x4 + 2x40) = 192; R=16 -> 96
    # plus the 0.5 s classical-kernel step once per full R (4)
    assert e.measured_s == 1 + 12 + 48 + 1 and e.full_task_estimate_s == 1 + 24 + 192 + 96 + 4 * 0.5


def test_expected_test_matches_brute_force():
    from itertools import combinations
    rng = np.random.default_rng(0)
    v, t = rng.permutation(7) / 10, rng.random(7)
    u = pilot.expected_test(v, t)
    for n in range(1, 8):
        brute = np.mean([t[max(c, key=lambda i: v[i])] for c in combinations(range(7), n)])
        assert abs(u[n - 1] - brute) < 1e-12
    assert abs(pilot.expected_test(v, t, biased=True)[0] - t.mean()) < 1e-12


def test_trial_gains_uses_expected_test(tmp_path, monkeypatch):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path / "c"))
    d = tmp_path / "c" / "p" / "results" / "a__s1__pca" / "trials"
    d.mkdir(parents=True)
    rows = []
    for t in range(40):
        base = dict(dataset="a", seed=1, dr="pca", R=2, trial=t)
        rows.append({**base, "side": "classical", "model": "rbf_svm", "encoding": None, "val_ba": 0.7, "test_ba": 0.7})
        for side, m, e in (("quantum", "fqk", "E5"), ("surrogate", "twin", "E5")):
            rows.append({**base, "side": side, "model": m, "encoding": e, "val_ba": 0.6 + 0.01 * t, "test_ba": 0.6 + 0.01 * t})
    pd.DataFrame(rows).to_parquet(d / "R2.parquet")
    g = pilot.trial_gains("p").set_index("family")
    assert not g.loc["rbf_svm", "flag"] and g.loc["fqk/E5", "flag"]
    assert not g.loc["twin", "flag"]                                  # a surrogate cannot define Q or C*


def test_study_scope_limits_R_of_the_estimate():
    """Section 0.18: the pilot sizes the study at the confirmatory R, not at the full design."""
    cfg = {"factors": {"R": [2, 8]}, "slice": {"full_factors": {"R": [2, 4, 8, 16], "dr": ["pca"]}},
           "analysis": {"confirmatory_R": [2, 4, 8]}}
    assert pilot.study_factors(cfg) == {"R": [2, 4, 8], "dr": ["pca"]}


def test_power_at_the_seed_thresholds():
    """Section 7.1, v0.15: at each threshold the chosen seed count keeps power about 0.8 with 21 units."""
    from qfront.power import SEED_SD_10, SEED_SD_20, UNITS, power
    for sd, n in ((SEED_SD_10, 10), (SEED_SD_20, 20)):
        p = power(UNITS, n, 1.0, 1.0, sd, 3.0, cells=24, alpha=0.05 / 3, rule="noninferiority", reps=40000)
        assert p > 0.79
