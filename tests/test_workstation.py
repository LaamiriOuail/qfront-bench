"""Workstation tier W (protocol section 10.1): profile inheritance, task list, local runner."""
import io
from contextlib import redirect_stdout

import pandas as pd

from qfront import cli


def test_workstation_profile_only_changes_what_it_lists():
    core, w = cli._cfg(), cli._cfg("workstation.yaml")
    assert w["factors"]["R"] == [2, 4, 8] and w["tier"] == "W"
    for k in ("dr", "encoding", "quantum_model", "classical_model"):
        assert w["factors"][k] == core["factors"][k]
    for k in ("splits", "tuning", "encodings", "seeds", "protocol_version", "primary_metric"):
        assert w[k] == core[k]                     # a W cell is computed exactly like a core cell
    assert "tier" not in core                      # the core rows default to tier "core" (pipeline)


def _tasks(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli.make_tasks(argv)
    return pd.read_csv(io.StringIO(buf.getvalue()), index_col="task")


def test_workstation_tasks_are_primary_datasets_times_core_seeds():
    t = _tasks(["--config", "workstation.yaml"])
    core = cli._cfg()
    assert set(t.dataset) == set(core["seeds"]["primary_datasets"])
    assert sorted(t.seed.unique()) == list(range(1, 11))
    assert len(t) == 5 * 10 * len(core["factors"]["dr"])


def test_explicit_seeds_override_the_profile():
    t = _tasks(["--config", "workstation.yaml", "--seeds", "1-2", "--dr", "pca"])
    assert len(t) == 5 * 2


def test_run_local_skips_finished_tasks(tmp_path, capsys):
    pd.DataFrame([("hidden-manifold-m4-D256", 1, "pca")], columns=["dataset", "seed", "dr"]).to_csv(
        tmp_path / "tasks.csv", index_label="task")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "hidden-manifold-m4-D256__s1__pca.parquet").write_bytes(b"")
    cli.run_local([str(tmp_path / "tasks.csv"), "--out", str(tmp_path / "out"), "--jobs", "1"])
    assert "exists, skipping" in capsys.readouterr().out
