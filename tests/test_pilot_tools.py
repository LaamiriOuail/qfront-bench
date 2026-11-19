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
    assert len(rep.VARIANTS) == 8 and len(rep.TARGETS) == 6
    r = np.random.default_rng(1)
    X = r.normal(size=(1500, 6))
    y = (X[:, 0] + 0.3 * r.normal(size=1500) > 0.8).astype(int)
    rows = pd.DataFrame(rep.run_variant(X, y, "standard", "fold", 0))
    assert set(rows.model) >= {"qsvc", "knn", "cart", "naive_bayes"}
    assert rows.groupby(["reduction", "model"]).fold.nunique().eq(10).all()


def test_judge_applies_two_sd_rule():
    recs = []
    for norm, idcol, fit in rep.VARIANTS:
        for (model, red), (tgt, sd) in rep.TARGETS.items():
            off = 0.0 if (norm, idcol, fit) == ("minmax", "kept", "all") else 3 * sd   # only one variant on target
            recs += [{"normalisation": norm, "id_column": idcol, "dr_fit": fit, "subsample_seed": 0,
                      "model": model, "reduction": red, "ba": tgt + off}]
    v = rep.judge(pd.DataFrame(recs))
    assert v.reproduces.sum() == 1
    assert bool(v[(v.normalisation == "minmax") & (v.id_column == "kept") & (v.dr_fit == "all")].reproduces.iloc[0])


# ---------- pilot report ----------
def test_seed_rule_thresholds():
    assert [seed_rule(x) for x in (3.0, 4.0, 4.5, 5.5, 6.0)] == [10, 10, 20, 20, 30]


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
