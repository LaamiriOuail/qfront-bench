"""Command-line entry points.

qfront-make-tasks --seeds 1-10 [--primary-extra-seeds 11-20] [--datasets ...] > tasks.csv     one row per (dataset, seed, DR arm): the Slurm array
qfront-run-task tasks.csv INDEX --out results/                 runs row INDEX and writes results/<dataset>__s<seed>__<dr>.parquet
qfront-run-local tasks.csv --jobs 3 --out results/             runs every row on this machine, no Slurm (protocol section 10.1)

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
    p.add_argument("--dr", nargs="*", help="default: all six arms")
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
    from qfront.pipeline import run_task as _run

    out = Path(out_dir) / f"{dataset}__s{seed}__{dr}.parquet"
    if out.exists():
        return f"exists, skipping: {out}"
    X, y = dataset_registry()[dataset]()
    df = _run(dataset, X, y, seed, dr, _cfg(config))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")      # write then rename, so a killed task never leaves a 'done' file
    df.to_parquet(tmp)
    os.replace(tmp, out)
    return f"wrote {len(df)} rows -> {out}"


def _local_worker(args):
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    try:
        return _run_one(*args)
    except Exception as e:                     # one failed task must not stop the others; it is rerun later
        return f"FAILED {args[:3]}: {type(e).__name__}: {e}"


def run_local(argv=None):
    """Run every task of tasks.csv on this machine (protocol section 10.1): a process pool instead of a Slurm array.
    Each worker uses one BLAS thread. Finished tasks are skipped on restart; an interrupted task starts again from its beginning."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    p = argparse.ArgumentParser(description=run_local.__doc__)
    p.add_argument("tasks")
    p.add_argument("--out", default="results")
    p.add_argument("--config", help="design profile (default configs/phase1.yaml)")
    p.add_argument("--jobs", type=int, help="worker processes (default: workstation.jobs of the profile, else 1)")
    a = p.parse_args(argv)
    jobs = a.jobs or _cfg(a.config).get("workstation", {}).get("jobs", 1)
    t = pd.read_csv(a.tasks, index_col="task")
    work = [(r.dataset, int(r.seed), r.dr, a.out, a.config) for r in t.itertuples()]
    ctx = mp.get_context("spawn")              # fork from a process with a threaded BLAS can deadlock
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
        for i, f in enumerate(as_completed([ex.submit(_local_worker, w) for w in work]), 1):
            print(f"[{i}/{len(work)}] {f.result()}", flush=True)
