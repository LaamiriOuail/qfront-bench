"""Command-line entry points.

qfront-make-tasks --seeds 1-10 [--primary-extra-seeds 11-20] [--datasets ...] > tasks.csv     one row per (dataset, seed, DR arm): the Slurm array
qfront-run-task tasks.csv INDEX --out results/                 runs row INDEX and writes results/<dataset>__s<seed>__<dr>.parquet
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

from qfront.data.loaders import CONFIGS, dataset_registry


def _cfg():
    return yaml.safe_load(open(CONFIGS / "phase1.yaml"))


def _seeds(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in spec.split(",")]


def make_tasks(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", required=True, help="e.g. 1-10 or 1,2,3")
    p.add_argument("--datasets", nargs="*", help="default: all 26")
    p.add_argument("--dr", nargs="*", help="default: all six arms")
    p.add_argument("--primary-extra-seeds", help="extra seeds for the primary datasets only (section 7.1), e.g. 11-20")
    a = p.parse_args(argv)
    cfg = _cfg()
    names = a.datasets or list(dataset_registry())
    drs = a.dr or cfg["factors"]["dr"]
    rows = [(d, s, r) for d in names for s in _seeds(a.seeds) for r in drs]
    if a.primary_extra_seeds:
        primary = [d for d in cfg["seeds"]["primary_datasets"] if d in names]
        rows += [(d, s, r) for d in primary for s in _seeds(a.primary_extra_seeds) for r in drs]
    pd.DataFrame(rows, columns=["dataset", "seed", "dr"]).to_csv(sys.stdout, index_label="task")


def run_task(argv=None):
    from qfront.pipeline import run_task as _run

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks")
    p.add_argument("index", type=int)
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)
    t = pd.read_csv(a.tasks, index_col="task").loc[a.index]
    out = Path(a.out) / f"{t.dataset}__s{t.seed}__{t.dr}.parquet"
    if out.exists():
        print(f"exists, skipping: {out}")
        return
    X, y = dataset_registry()[t.dataset]()
    df = _run(t.dataset, X, y, int(t.seed), t.dr, _cfg())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")      # write then rename, so a killed task never leaves a 'done' file
    df.to_parquet(tmp)
    os.replace(tmp, out)
    print(f"wrote {len(df)} rows -> {out}")
