"""Campaign manager (fake sbatch), per-R checkpoint resume, and the metrics added for protocol section 6."""
import json
import os
import stat

import numpy as np
import pandas as pd
import yaml

import qfront.pipeline as pl
from qfront import campaign as cp
from qfront.data.loaders import CONFIGS


def _fake_sbatch(tmp_path, monkeypatch):
    b = tmp_path / "bin"; b.mkdir()
    f = b / "sbatch"
    f.write_text('#!/bin/bash\necho "$@" >> "$(dirname "$0")/calls.txt"\necho $((RANDOM + 1000))\n')
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    return b / "calls.txt"


def test_init_submit_status_cycle(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path / "campaigns"))
    monkeypatch.chdir(tmp_path)
    calls = _fake_sbatch(tmp_path, monkeypatch)
    cp.main(["init", "t1", "--seeds", "1-2", "--datasets", "kc2", "credit-g", "--dr", "pca", "nca"])
    r = tmp_path / "campaigns" / "t1"
    assert len(pd.read_csv(r / "tasks.csv")) == 2 * 2 * 2
    assert (r / "config_snapshot" / "phase1.yaml").exists()
    cfg = yaml.safe_load(open(r / "campaign.yaml"))
    cfg["slurm"].update(partition="p", account="a", array_max=3)
    (r / "campaign.yaml").write_text(yaml.safe_dump(cfg))
    # mark one task done, one partial
    done = r / "results" / "kc2__s1__pca"; done.mkdir(parents=True)
    (done / "DONE.json").write_text(json.dumps({"seconds_this_attempt": 60, "failed_cells": 0, "peak_rss_gb": 1.0}))
    part = r / "results" / "kc2__s1__nca"; part.mkdir(parents=True)
    pd.DataFrame({"R": [2], "status": ["ok"]}).to_parquet(part / "R2.parquet")
    cp.main(["submit", "t1"])
    rounds = (r / "rounds" / "round_0.txt").read_text().split()
    assert len(rounds) == 7                                      # all but the done task
    lines = calls.read_text().splitlines()
    assert len(lines) == 3 + 1                                   # 7 tasks in arrays of 3 -> 3 arrays, + follow-up
    assert "afterany:" in lines[-1]
    att = json.loads((r / "state" / "attempts.json").read_text())
    assert att["kc2__s1__nca"] == 1 and "kc2__s1__pca" not in att
    capsys.readouterr()
    cp.main(["status", "t1"])
    out = capsys.readouterr().out
    assert "1/8 tasks done" in out and "partial" in out
    # attempts cap: after max_attempts submissions nothing is left to submit
    for _ in range(cfg["max_attempts"] - 1):
        cp.main(["submit", "t1"])
    capsys.readouterr()
    cp.main(["submit", "t1"])
    assert "nothing to submit" in capsys.readouterr().out


def _data(n=300, D=8):
    r = np.random.default_rng(0)
    Xn = r.normal(size=(n, D))
    y = (Xn[:, 0] > 0).astype(int)
    return pd.DataFrame(Xn, columns=[f"f{i}" for i in range(D)]), y


def test_checkpoint_resume_skips_finished_R(tmp_path, monkeypatch):
    X, y = _data()
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml")); cfg["tuning"]["trials"] = 2
    kw = dict(seed=1, dr="pca", cfg=cfg, R_values=[2, 4], encodings=["E1"], checkpoint_dir=tmp_path / "ck")
    first = pl.run_task("t", X, y, **kw)
    assert (tmp_path / "ck" / "R2.parquet").exists() and (tmp_path / "ck" / "R4_features.npz").exists()
    monkeypatch.setattr(pl, "make_arm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recomputed")))
    second = pl.run_task("t", X, y, **kw)                        # must load both R from disk
    assert len(second) == len(first)


def test_section6_metrics_are_recorded():
    X, y = _data()
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml")); cfg["tuning"]["trials"] = 2
    df = pl.run_task("t", X, y, seed=1, dr="pca", cfg=cfg, R_values=[4], encodings=["E5"])
    q = df[df.side == "quantum"]
    for col in ["test_balanced_accuracy", "test_macro_f1", "test_roc_auc", "test_mcc",            # predictive
                "trustworthiness", "continuity", "knn_overlap",                                 # classical preservation
                "cka_vs_rbf", "kta", "eff_rank", "var_offdiag",                                 # quantum preservation
                "g_vs_rbf", "frobenius_vs_rbf", "eta_max", "rbf_at_s_var_offdiag", "shots_needed",  # mechanistic
                "n_qubits", "two_qubit_gates", "logical_depth", "dr_seconds", "peak_rss_gb",    # resources
                "simulation_seconds", "feature_sha256"]:
        assert col in q.columns and q[col].notna().all(), col
    assert q.two_qubit_gates.iloc[0] == 2 * 2 * (4 - 1)          # E5, L = 2, linear chain of 4 qubits
