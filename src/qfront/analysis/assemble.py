"""Collect a campaign's rows, check them against the design, and build the arrays the tests need (protocol sections
7.1, 7.5 and 14: every cell is accounted for before anything is tested).

Failed cells (decision D5, after `qfront-campaign retry`):
  complete case (primary)   H1 and H4 use the datasets whose core array is complete; H3 uses the (dataset, seed, DR, R)
                            cells in which every quantum and classical option is available
  imputation (sensitivity)  every missing or failed option scores 0.5 (chance) on validation and test
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qfront.pipeline import _cells
from qfront.selection import KEYS

CELL = KEYS + ["side", "model", "encoding"]
CHANCE = 0.5


def _expand(campaign: Path, pattern: str) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted((campaign / "results").glob(pattern))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load(campaign) -> dict:
    """{"dir", "cfg", "tasks", "rows"} of a campaign folder."""
    campaign = Path(campaign)
    cfg = yaml.safe_load(open(campaign / "config_snapshot" / "phase1.yaml"))
    tasks = pd.read_csv(campaign / "tasks.csv", index_col="task")
    rows = _expand(campaign, "*/R*.parquet")
    if rows.empty:
        raise SystemExit(f"no results under {campaign / 'results'}")
    return {"dir": campaign, "cfg": cfg, "tasks": tasks, "rows": rows}


def trials(campaign) -> pd.DataFrame:
    return _expand(Path(campaign), "*/trials/R*.parquet")


def restrict_R(rows: pd.DataFrame, cfg: dict, R: list[int]) -> tuple[pd.DataFrame, dict]:
    """The rows and the design limited to the target dimensions `R` (protocol section 0.18)."""
    R = sorted(set(R))
    bad = [x for x in R if x not in cfg["factors"]["R"]]
    if bad:
        raise SystemExit(f"R {bad} not in the campaign's design {cfg['factors']['R']}")
    return rows[rows.R.isin(R)], {**cfg, "factors": {**cfg["factors"], "R": R}}


def expected(tasks: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per cell the campaign must produce."""
    f = cfg["factors"]
    cells = pd.DataFrame(_cells(f["encoding"], f["quantum_model"], f["classical_model"]),
                         columns=["side", "model", "encoding"])
    t = tasks[["dataset", "seed", "dr"]].drop_duplicates()
    return t.merge(pd.DataFrame({"R": f["R"]}), how="cross").merge(cells, how="cross")


def _key(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(encoding=df["encoding"].astype(object).where(df["encoding"].notna(), "-"))


def check(rows: pd.DataFrame, tasks: pd.DataFrame, cfg: dict, accept_commits: tuple = ()) -> dict:
    """Tables of everything that stands between these rows and a confirmatory analysis.

    `accept_commits`: code commits (full or abbreviated) that the deviation log (protocol section 14) declares
    equivalent for this campaign. The one-commit check passes when the rows carry only these commits, and fails when
    they carry any other."""
    exp = _key(expected(tasks, cfg))
    got = _key(rows)
    dup = got[got.duplicated(CELL, keep=False)][CELL]
    merged = exp.merge(got.drop_duplicates(CELL)[CELL + ["status"]], on=CELL, how="left", indicator=True)
    missing = merged[merged._merge == "left_only"][CELL]
    status = got.status.fillna("")
    cols = CELL + ["status"]
    failed = got[status.str.contains("failed")][cols]
    lost = got[got.diag_error.notna()][CELL + ["diag_error"]] if "diag_error" in got else got.iloc[0:0]
    extra = got.merge(exp, on=CELL, how="left", indicator=True)
    extra = extra[extra._merge == "left_only"][CELL]
    inconsistent = []

    def same(group, col, what):
        if col not in got:
            return
        n = got.dropna(subset=[col]).groupby(group)[col].nunique() if group else pd.Series([got[col].dropna().nunique()])
        for k, v in n[n > 1].items():
            inconsistent.append({"check": what, "where": str(k), "distinct_values": int(v)})

    same(KEYS, "feature_sha256", "identical reduced features within a cell (section 3, rule 5)")
    same("dataset", "data_sha256", "one data version per dataset")
    same(["dataset", "seed"], "preprocessed_sha256", "one preprocessed matrix per (dataset, seed)")
    same(None, "config_sha256", "one configuration")
    commits = set(got["git_commit"].dropna().astype(str)) if "git_commit" in got else set()
    if accept_commits and commits and all(any(c.startswith(a) or a.startswith(c) for a in accept_commits) for c in commits):
        pass                                                   # every commit is one the deviation log accepts
    else:
        same(None, "git_commit", "one code commit")
    for c in [c for c in got.columns if c.startswith("v_")]:
        same(None, c, f"one version of {c[2:]}")
    if "identity_check_maxdev" in got and (got.identity_check_maxdev > 1e-8).any():
        inconsistent.append({"check": "closed forms equal simulation within 1e-8", "where": "identity_check_maxdev",
                             "distinct_values": int((got.identity_check_maxdev > 1e-8).sum())})
    return {"expected_cells": len(exp), "missing": missing, "failed": failed, "lost_metrics": lost,
            "duplicated": dup, "unexpected": extra, "inconsistent": pd.DataFrame(inconsistent)}


def blockers(report: dict, rows: pd.DataFrame, cfg: dict) -> list[str]:
    """Why the confirmatory tests of this campaign cannot be read as confirmatory (empty: they can)."""
    why = []
    if cfg.get("pilot_test_scores"):
        why.append("pilot campaign: pilot data are never part of the result (section 11)")
    if cfg.get("tier", "core") != "core":
        why.append(f"tier {cfg['tier']}: a smoke test (section 10.2)")
    if cfg.get("slice"):
        why.append(f"the factors were restricted at init: {cfg['slice']['restricted']}")
    scope = cfg.get("analysis", {}).get("confirmatory_R")
    if scope and sorted(cfg["factors"]["R"]) != sorted(scope):
        why.append(f"R {cfg['factors']['R']} analysed; the pre-registered confirmatory scope is R {scope} "
                   "(section 0.18)")
    if rows.dataset.nunique() < 26:
        why.append(f"{rows.dataset.nunique()} datasets, the protocol fixes 26")
    n = rows.groupby("dataset").seed.nunique().min()
    if n < 10:
        why.append(f"{n} seeds on some dataset, the protocol needs at least 10")
    if len(report["missing"]):
        why.append(f"{len(report['missing'])} cells missing (run or resume the campaign)")
    skipped = int(rows.status.fillna("").str.startswith("skipped").sum()) if "status" in rows else 0
    if skipped:
        why.append(f"{skipped} cells skipped (R >= D after preprocessing): a design cell was never computed")
    if len(report["duplicated"]) or len(report["unexpected"]):
        why.append("duplicated or unexpected rows")
    if len(report["inconsistent"]):
        why.append("consistency checks failed: " + "; ".join(sorted(set(report["inconsistent"]["check"]))))
    if "git_commit" not in rows or rows.git_commit.isna().any():
        why.append("the code commit of some rows is unknown (run from a git checkout)")
    if rows.get("git_dirty", pd.Series(False)).fillna(False).astype(bool).any():
        why.append("some rows were produced from a git tree with uncommitted changes")
    return why


def balanced_seeds(rows: pd.DataFrame, n_core: int | None = None) -> list[int]:
    """The seeds present on every dataset (section 7.1: the pooled analyses use seeds 1..n_core on all datasets);
    the extra seeds of the primary datasets are left to the per-dataset analyses."""
    per = rows.groupby("dataset").seed.agg(set)
    common = sorted(set.intersection(*per)) if len(per) else []
    return common[:n_core] if n_core else common


def impute(rows: pd.DataFrame, tasks: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every expected quantum and classical cell, with failed or missing ones at chance (D5 sensitivity)."""
    exp = _key(expected(tasks, cfg))
    exp = exp[exp.side != "surrogate"]
    keep = _key(rows)[CELL + ["status", "val_ba", "test_balanced_accuracy"]].drop_duplicates(CELL)
    m = exp.merge(keep, on=CELL, how="left")
    bad = m.status.fillna("").ne("ok") | m.test_balanced_accuracy.isna()
    m.loc[bad, ["val_ba", "test_balanced_accuracy"]] = CHANCE
    m.loc[bad, "status"] = "ok"
    return m


def complete_cells(rows: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Quantum and classical rows of the (dataset, seed, DR, R) cells in which every option is ok (D5, H3)."""
    f = cfg["factors"]
    need = len(f["encoding"]) * len(f["quantum_model"]) + len(f["classical_model"])
    g = rows[rows.side.isin(["quantum", "classical"]) & rows.status.fillna("").eq("ok")
             & rows.test_balanced_accuracy.notna()]
    return g[g.groupby(KEYS).side.transform("size") == need]


def core_array(rows: pd.DataFrame, cfg: dict, seeds: list, datasets=None) -> tuple[np.ndarray, list, list]:
    """(Y, datasets kept, datasets dropped): Y[dataset, seed, DR, R, encoding, model] = test balanced accuracy of the
    quantum block. A dataset with any missing or failed cell on these seeds is dropped (complete case)."""
    f = cfg["factors"]
    q = rows[(rows.side == "quantum") & rows.status.fillna("").eq("ok") & rows.seed.isin(seeds)]
    datasets = sorted(rows.dataset.unique()) if datasets is None else list(datasets)
    index = pd.MultiIndex.from_product([datasets, seeds, f["dr"], f["R"], f["encoding"], f["quantum_model"]],
                                       names=["dataset", "seed", "dr", "R", "encoding", "model"])
    s = q.drop_duplicates(list(index.names)).set_index(list(index.names)).test_balanced_accuracy.reindex(index)
    Y = s.to_numpy(float).reshape(len(datasets), len(seeds), len(f["dr"]), len(f["R"]), len(f["encoding"]),
                                  len(f["quantum_model"]))
    ok = ~np.isnan(Y).any(axis=(1, 2, 3, 4, 5))
    return Y[ok], [d for d, k in zip(datasets, ok) if k], [d for d, k in zip(datasets, ok) if not k]


def summary_json(report: dict) -> str:
    return json.dumps({k: (v if isinstance(v, int) else len(v)) for k, v in report.items()}, indent=1)
