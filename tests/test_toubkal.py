"""Slurm continuation (protocol section 10): data folder of prefetch, no double submission, stop_after_R."""
import argparse
import json
import os
import subprocess

import pandas as pd
import pytest
import yaml

from qfront import campaign as cp


@pytest.fixture
def camp(tmp_path, monkeypatch):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path / "campaigns"))
    cp.main(["init", "t", "--seeds", "1", "--datasets", "hidden-manifold-m4-D256", "--dr", "pca", "nca"])
    r = tmp_path / "campaigns" / "t"
    c = yaml.safe_load(open(r / "campaign.yaml"))
    c["slurm"].update(partition="p", account="a")
    yaml.safe_dump(c, open(r / "campaign.yaml", "w"))
    sent = []
    monkeypatch.setattr(cp, "_sbatch", lambda path, dependency=None, dry=False: sent.append(path) or str(len(sent)))
    monkeypatch.setattr(cp, "_queued_arrays", lambda name: [])
    return r, sent


def _set(r, **kw):
    c = yaml.safe_load(open(r / "campaign.yaml"))
    c.update(kw)
    yaml.safe_dump(c, open(r / "campaign.yaml", "w"))


def _finish(r, task, Rs):
    d = r / "results" / task
    d.mkdir(parents=True, exist_ok=True)
    for R in Rs:
        pd.DataFrame({"R": [R], "status": ["ok"]}).to_parquet(d / f"R{R}.parquet")


def test_submit_refuses_while_jobs_are_queued(camp, monkeypatch):
    r, sent = camp
    monkeypatch.setattr(cp, "_queued_arrays", lambda name: ["12_[0-1] qf-t-r0"])
    with pytest.raises(SystemExit, match="still in the queue"):
        cp.main(["submit", "t"])
    assert not sent and not (r / "state" / "attempts.json").exists()


def test_queued_arrays_ignores_the_follow_up_and_other_campaigns(monkeypatch):
    out = "1_[0-3] qf-core-r2\n7 qf-core-next\n9 qf-core-x-r0\n"
    monkeypatch.setattr(cp.shutil, "which", lambda x: "/usr/bin/squeue")
    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))
    assert cp._queued_arrays("core") == ["1_[0-3] qf-core-r2"]


def test_stop_after_R_limits_the_scope_and_extends_later(camp, capsys):
    r, sent = camp
    _set(r, stop_after_R=8, max_attempts=1)
    keys = [f"hidden-manifold-m4-D256__s1__{d}" for d in ("pca", "nca")]
    _finish(r, keys[0], [2, 4, 8])
    cp.main(["submit", "t"])
    assert (r / "rounds" / "round_0.txt").read_text().split() == ["1"]
    assert json.loads((r / "state" / "attempts.json").read_text()) == {keys[1] + "@R8": 1}
    _set(r, stop_after_R=None)                       # R = 16 is added: both tasks again, with a fresh count
    cp.main(["submit", "t"])
    assert (r / "rounds" / "round_1.txt").read_text().split() == ["0", "1"]


def test_retry_exhausted_gives_new_attempts(camp):
    r, _ = camp
    _set(r, max_attempts=1)
    cp.main(["submit", "t"])
    cp.main(["submit", "t"])
    assert len(list((r / "rounds").glob("round_*.txt"))) == 1
    cp.main(["retry", "t", "--exhausted"])
    cp.main(["submit", "t"])
    assert len(list((r / "rounds").glob("round_*.txt"))) == 2


def test_run_element_passes_the_scope(camp, monkeypatch):
    r, _ = camp
    _set(r, stop_after_R=8)
    cp.main(["submit", "t"])
    seen = []
    monkeypatch.setattr(cp, "_run_one", lambda r_, t, stop=None: seen.append(stop))
    cp.main(["run-element", "t", "0", "0"])
    assert seen == [8]


def test_prefetch_downloads_where_the_jobs_read(camp, monkeypatch, tmp_path):
    from qfront.data import loaders

    r, _ = camp
    _set(r, data_home=str(tmp_path / "shared"))
    monkeypatch.delenv("QFRONT_DATA_HOME", raising=False)
    monkeypatch.setattr(loaders, "DATA_HOME", tmp_path / "elsewhere")
    monkeypatch.setattr(loaders, "dataset_registry",
                        lambda: {"hidden-manifold-m4-D256": lambda: (pd.DataFrame([[0]]), [0])})
    try:
        cp.main(["prefetch", "t"])
        assert loaders.DATA_HOME == tmp_path / "shared"
    finally:
        os.environ.pop("QFRONT_DATA_HOME", None)
