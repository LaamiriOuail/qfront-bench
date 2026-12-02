"""Command-line entry points.

qfront-make-tasks --seeds 1-10 [--primary-extra-seeds 11-20] [--datasets ...] > tasks.csv     one row per (dataset, seed, DR arm): the Slurm array
qfront-run-task tasks.csv INDEX --out results/                 runs row INDEX in results/<dataset>__s<seed>__<dr>/ (rows,
                                                               artefacts, trials, telemetry; resumes per R) and writes
                                                               results/<dataset>__s<seed>__<dr>.parquet

--config selects the design profile: configs/phase1.yaml (default, the core) or configs/workstation.yaml (tier W,
protocol section 10.1). A profile may inherit another one and override part of it.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

from qfront.data.loaders import CONFIGS, dataset_registry


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _cfg(path: str | os.PathLike | None = None) -> dict:
    """Load a design profile. A profile with `inherits: <file>` is that file with `overrides` merged in, key by key."""
    p = Path(path) if path else CONFIGS / "phase1.yaml"
    if not p.is_absolute() and not p.exists():
        p = CONFIGS / p
    raw = yaml.safe_load(open(p))
    if "inherits" not in raw:
        return raw
    cfg = _merge(_cfg(p.parent / raw["inherits"]), raw.get("overrides", {}))
    for k, v in raw.items():
        if k not in ("inherits", "overrides"):
            cfg[k] = v
    return cfg


def _seeds(spec: str) -> list[int]:
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in spec.split(",")]


def make_tasks(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", required=True, help="e.g. 1-10 or 1,2,3")
    p.add_argument("--datasets", nargs="*", help="default: all 26")
    p.add_argument("--dr", nargs="*", help="default: all eight arms")
    p.add_argument("--primary-extra-seeds", help="extra seeds for the primary datasets only (section 7.1), e.g. 11-20")
    p.add_argument("--config", help="design profile (default configs/phase1.yaml)")
    if argv is None:
        argv = sys.argv[1:]
    cfg = _cfg(_config_arg(argv))
    ws = cfg.get("workstation", {})
    if ws and "--seeds" not in argv:           # tier W supplies its own seeds (section 10.1)
        argv = [*argv, "--seeds", ws["seeds"]]
    a = p.parse_args(argv)
    names = a.datasets or (cfg["seeds"]["primary_datasets"] if ws.get("datasets") == "primary"
                           else list(dataset_registry()))
    drs = a.dr or cfg["factors"]["dr"]
    rows = [(d, s, r) for d in names for s in _seeds(a.seeds) for r in drs]
    if a.primary_extra_seeds:
        primary = [d for d in cfg["seeds"]["primary_datasets"] if d in names]
        rows += [(d, s, r) for d in primary for s in _seeds(a.primary_extra_seeds) for r in drs]
    pd.DataFrame(rows, columns=["dataset", "seed", "dr"]).to_csv(sys.stdout, index_label="task")


def run_task(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks")
    p.add_argument("index", type=int)
    p.add_argument("--out", default="results")
    p.add_argument("--config", help="design profile (default configs/phase1.yaml)")
    a = p.parse_args(argv)
    t = pd.read_csv(a.tasks, index_col="task").loc[a.index]
    print(_run_one(t.dataset, int(t.seed), t.dr, a.out, a.config))


def _config_arg(argv) -> str | None:
    for i, x in enumerate(argv):
        if x == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--config="):
            return x.split("=", 1)[1]
    return None


def _run_one(dataset: str, seed: int, dr: str, out_dir, config=None) -> str:
    """The task runs in <out>/<task>/ with all its artefacts (resumable per R); <out>/<task>.parquet collects the
    rows once it is complete."""
    from qfront.campaign import execute

    d = Path(out_dir) / f"{dataset}__s{seed}__{dr}"
    out = d.with_name(d.name + ".parquet")
    if out.exists():
        return f"exists, skipping: {out}"
    execute(d, dataset, seed, dr, _cfg(config))
    df = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("R*.parquet"))], ignore_index=True)
    tmp = out.with_suffix(".parquet.tmp")      # write then rename, so a killed task never leaves a 'done' file
    df.to_parquet(tmp)
    os.replace(tmp, out)
    return f"wrote {len(df)} rows -> {out}"
