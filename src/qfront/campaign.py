"""Campaign manager for Slurm clusters with a wall-time limit (e.g. 24 h on Toubkal).

  qfront-campaign init     NAME --seeds 1-10 [--primary-extra-seeds 11-20] [--datasets ...]
  qfront-campaign prefetch NAME            download every dataset of the campaign (run on a login node)
  qfront-campaign submit   NAME [--dry-run] submit the unfinished tasks + a follow-up job that resubmits what is left
  qfront-campaign status   NAME [--failures] progress, timings, estimate of time left, Slurm queue
  qfront-campaign run-element NAME ROUND INDEX   (called by the array job) run one task of a submission round
  qfront-campaign retry    NAME [--dry-run] set aside every R with a failed cell, so that it is recomputed
                           [--exhausted]    instead: give tasks that used all their attempts new ones

How continuation works
  * Each task = one (dataset, seed, DR arm). It writes one parquet per R as soon as that R finishes and a DONE.json
    marker at the end, under campaigns/NAME/results/<task>/.
  * `submit` lists the tasks without DONE.json and with attempts < max_attempts, writes them to rounds/round_K.txt,
    and submits one Slurm array over that list (chunked to array_max) plus a small follow-up job that depends on it
    (afterany). When the arrays end, for any reason (finished, wall-time limit, node failure), the follow-up job runs
    `submit` again. A task stopped by the time limit resumes at its first unfinished R.
  * The chain stops when every task is done or has used its attempts (`status` lists those). Nothing is submitted
    twice: `submit` holds a lock file while it runs and refuses while array jobs of the campaign are in the queue.
  * `stop_after_R` in campaign.yaml limits a Slurm campaign to the target dimensions up to it (section 0.18). Removing
    it later computes the remaining R of the same tasks, with a fresh count of attempts.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import re
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

CAMPAIGN_DEFAULTS = {
    "slurm": {
        "partition": "CHANGE_ME",
        "account": "CHANGE_ME",
        "time": "23:50:00",            # below the 24 h limit
        "cpus_per_task": 8,
        "mem": "16G",
        "max_concurrent": 200,         # array throttle (%N)
        "array_max": 1000,             # largest array per sbatch (check MaxArraySize on the cluster)
        "extra_sbatch": [],            # e.g. ["--qos=normal"]
    },
    "setup": [                         # shell lines run before each task, e.g. module loads and venv activation
        "# module load python/3.11",
        "# source $HOME/qfront-bench/.venv/bin/activate",
    ],
    "data_home": "$HOME/qfront_data_cache",
    "max_attempts": 4,
    "stop_after_R": None,              # e.g. 8: run only R <= 8 (section 0.18); null runs every R
    "auto_continue": True,
}


# ---------- paths and small helpers ----------
def root(name) -> Path:
    return Path(os.environ.get("QFRONT_CAMPAIGNS", "campaigns")) / name


def task_key(t) -> str:
    return f"{t.dataset}__s{int(t.seed)}__{t.dr}"


def load(name):
    r = root(name)
    cfg = yaml.safe_load(open(r / "campaign.yaml"))
    tasks = pd.read_csv(r / "tasks.csv", index_col="task")
    return r, cfg, tasks


def attempts(r) -> dict:
    p = r / "state" / "attempts.json"
    return json.loads(p.read_text()) if p.exists() else {}


def task_state(r, key) -> str:
    d = r / "results" / key
    if (d / "DONE.json").exists():
        return "done"
    if d.exists() and any(d.glob("R*.parquet")):
        return "partial"
    return "not started"


def stop_R(r, cfg) -> list | None:
    """The target dimensions a campaign with `stop_after_R` runs; None when it runs every R."""
    stop = cfg.get("stop_after_R")
    if stop is None:
        return None
    R_all = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))["factors"]["R"]
    if stop not in R_all:
        sys.exit(f"stop_after_R {stop} is not one of the campaign's R {R_all}")
    R_run = [R for R in R_all if R <= stop]
    return None if len(R_run) == len(R_all) else R_run


def finished(r, key, R_run) -> bool:
    """Nothing is left to compute for this task within the campaign's scope."""
    return task_state(r, key) == "done" or (R_run is not None and reached(r / "results" / key, R_run))


def att_key(key, R_run) -> str:
    """Attempts are counted per scope, so extending a campaign to more R starts a fresh count."""
    return key if R_run is None else f"{key}@R{max(R_run)}"


def _seeds(spec):
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in spec.split(",")]


# ---------- init ----------
# Protocol section 11: the pilot slice, run on credit card + Bioresponse with 8 seeds
# Eight pilot seeds, disjoint from the core seeds (at most 1-40), so no pilot split recurs in the core (v0.12)
PILOT_SLICE = {"datasets": ["default-of-credit-card-clients", "Bioresponse"], "seeds": "101-108",
               "dr": ["pca", "nca", "umap"], "R": [2, 8, 16], "encoding": ["E1", "E5", "E6"]}
PILOT_TRIALS = 40            # section 11: 2T trials, each scored on validation and test


def cmd_init(a):
    from qfront.data.loaders import CONFIGS, dataset_registry

    r = root(a.name)
    if r.exists():
        sys.exit(f"{r} already exists")
    from qfront.cli import _cfg

    cfg = _cfg(a.config)
    ws = cfg.get("workstation", {})
    if ws:
        a.seeds = a.seeds or ws["seeds"]
        if ws.get("datasets") == "primary":
            a.datasets = a.datasets or cfg["seeds"]["primary_datasets"]
    if a.pilot:                                 # explicit options still override single parts of the slice
        a.datasets = a.datasets or PILOT_SLICE["datasets"]
        a.seeds = a.seeds or PILOT_SLICE["seeds"]
        a.dr = a.dr or PILOT_SLICE["dr"]
        a.R = a.R or PILOT_SLICE["R"]
        a.encodings = a.encodings or PILOT_SLICE["encoding"]
    if not a.seeds:
        sys.exit("--seeds is required (or use --pilot)")
    f = cfg["factors"]
    restricted = {}
    for key, val in (("dr", a.dr), ("R", a.R), ("encoding", a.encodings), ("quantum_model", a.quantum_models)):
        if val:
            bad = [v for v in val if v not in f[key]]
            if bad:
                sys.exit(f"{key} {bad} not in the protocol factors {f[key]}")
            restricted[key] = [v for v in f[key] if v in val]      # keep the protocol's order
    names = a.datasets or list(dataset_registry())
    unknown = [d for d in names if d not in dataset_registry()]
    if unknown:
        sys.exit(f"unknown datasets: {unknown}")
    drs = restricted.get("dr", f["dr"])
    rows = [(d, s, x) for d in names for s in _seeds(a.seeds) for x in drs]
    if a.primary_extra_seeds:
        prim = [d for d in cfg["seeds"]["primary_datasets"] if d in names]
        rows += [(d, s, x) for d in prim for s in _seeds(a.primary_extra_seeds) for x in drs]
    for sub in ("results", "rounds", "logs", "state", "config_snapshot", "slurm"):
        (r / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["dataset", "seed", "dr"]).to_csv(r / "tasks.csv", index_label="task")
    for cf in CONFIGS.glob("*"):
        shutil.copy(cf, r / "config_snapshot" / cf.name)
    if restricted or a.config or a.pilot:       # the snapshot is what the tasks run: write the slice into it
        snap = copy.deepcopy(cfg)
        snap["factors"].update(restricted)
        if restricted:
            snap["slice"] = {"restricted": restricted, "full_factors": f, "pilot": bool(a.pilot)}
        if a.pilot:
            snap["pilot_test_scores"] = True
            snap["planned_trials"] = cfg["tuning"]["trials"]
            snap["tuning"]["trials"] = PILOT_TRIALS
        (r / "config_snapshot" / "phase1.yaml").write_text(
            "# campaign slice of configs/phase1.yaml (factors restricted at init; see `slice`)\n"
            + yaml.safe_dump(snap, sort_keys=False))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    (r / "config_snapshot" / "provenance.json").write_text(json.dumps(
        {"git_commit": commit, "git_dirty": dirty, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
         "host": socket.gethostname(), "n_tasks": len(rows), "slice": restricted or None,
         "pilot": bool(a.pilot)}, indent=2))
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--exclude-editable"],
                            capture_output=True, text=True).stdout
    (r / "config_snapshot" / "environment.txt").write_text(
        f"# python {sys.version.split()[0]} on {socket.gethostname()}, {time.strftime('%Y-%m-%d %H:%M')}\n" + freeze)
    (r / "campaign.yaml").write_text(yaml.safe_dump(CAMPAIGN_DEFAULTS, sort_keys=False))
    print(f"created {r} with {len(rows)} tasks")
    print(f"next: edit {r/'campaign.yaml'} (partition, account, setup lines), then "
          f"`qfront-campaign prefetch {a.name}` on a login node and `qfront-campaign submit {a.name}`")
    if dirty:
        print("warning: the git working tree has uncommitted changes; commit before production runs")


# ---------- prefetch ----------
def cmd_prefetch(a):
    r, cfg, tasks = load(a.name)
    home = os.environ.setdefault("QFRONT_DATA_HOME", os.path.expandvars(cfg["data_home"]))
    from qfront.data import loaders

    loaders.DATA_HOME = Path(home)           # the module reads the variable at import time, which may be earlier
    reg = loaders.dataset_registry()
    print(f"downloading into {home}")
    for d in sorted(tasks.dataset.unique()):
        t0 = time.time()
        X, y = reg[d]()
        print(f"{d:40s} {X.shape[0]:>7} rows {X.shape[1]:>5} features  {time.time() - t0:5.0f} s")


# ---------- submit ----------
SBATCH = """#!/bin/bash
#SBATCH --job-name=qf-{name}-r{round}
#SBATCH --partition={partition}
#SBATCH --account={account}
#SBATCH --time={time}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --array={array}
#SBATCH --output={logs}/r{round}_%A_%a.out
#SBATCH --error={logs}/r{round}_%A_%a.err
{extra}
{setup}
set -uo pipefail
export QFRONT_DATA_HOME={data_home}
export QFRONT_CAMPAIGNS={campaigns}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK    # umap-learn runs on numba, which the limits above do not reach
cd {workdir}
qfront-campaign run-element {name} {round} $(( SLURM_ARRAY_TASK_ID + {offset} ))
"""

FOLLOWUP = """#!/bin/bash
#SBATCH --job-name=qf-{name}-next
#SBATCH --partition={partition}
#SBATCH --account={account}
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output={logs}/next_r{round}_%j.out
{extra}
{setup}
set -uo pipefail
export QFRONT_DATA_HOME={data_home}
export QFRONT_CAMPAIGNS={campaigns}
cd {workdir}
qfront-campaign submit {name}
"""


def _sbatch(path, dependency=None, dry=False):
    cmd = ["sbatch", "--parsable"] + ([f"--dependency=afterany:{dependency}"] if dependency else []) + [str(path)]
    if dry:
        print("would run:", " ".join(cmd))
        return "DRYRUN"
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"sbatch failed: {out.stderr.strip()}")
    return out.stdout.strip().split(";")[0]


def _queued_arrays(name) -> list:
    """Array jobs of this campaign that are still waiting or running (the follow-up job is not one of them)."""
    if not shutil.which("squeue"):
        return []
    cmd = ["squeue", "-u", os.environ.get("USER", ""), "--noheader", "--states=PD,R,CF,S,RQ", "--format=%i %j"]
    for wait in (5, 30, None):
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode == 0:
            break
        if wait is None:
            sys.exit(f"squeue failed, cannot rule out a double submission: {out.stderr.strip()}")
        time.sleep(wait)
    pat = re.compile(rf"qf-{re.escape(name)}-r\d+")
    return [ln for ln in out.stdout.splitlines() if ln.split() and pat.fullmatch(ln.split()[-1])]


def cmd_submit(a):
    r, cfg, tasks = load(a.name)
    sl = cfg["slurm"]
    if not a.dry_run and ("CHANGE_ME" in (sl["partition"], sl["account"])):
        sys.exit(f"set slurm.partition and slurm.account in {r/'campaign.yaml'} first")
    lock = open(r / "state" / "submit.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another submit is running")
    queued = [] if a.dry_run else _queued_arrays(a.name)
    if queued:
        sys.exit(f"not submitted: {len(queued)} array entries of this campaign are still in the queue; "
                 "they resubmit what is left by themselves")
    R_run = stop_R(r, cfg)
    att = attempts(r)
    pending = [i for i, t in tasks.iterrows()
               if not finished(r, task_key(t), R_run) and att.get(att_key(task_key(t), R_run), 0) < cfg["max_attempts"]]
    if not pending:
        n_done = sum(finished(r, task_key(t), R_run) for _, t in tasks.iterrows())
        print(f"nothing to submit: {n_done}/{len(tasks)} done" + (f" for R {R_run}" if R_run else "")
              + (f"; the rest used their {cfg['max_attempts']} attempts" if n_done < len(tasks) else ""))
        return
    k = len(list((r / "rounds").glob("round_*.txt")))
    (r / "rounds" / f"round_{k}.txt").write_text("\n".join(map(str, pending)) + "\n")
    common = dict(name=a.name, round=k, partition=sl["partition"], account=sl["account"], logs=(r / "logs").resolve(),
                  extra="\n".join(f"#SBATCH {x}" for x in sl.get("extra_sbatch", [])),
                  setup="\n".join(cfg.get("setup", [])), data_home=cfg["data_home"],
                  campaigns=root(a.name).parent.resolve(), workdir=Path.cwd().resolve())
    job_ids = []
    for c, off in enumerate(range(0, len(pending), sl["array_max"])):
        size = min(sl["array_max"], len(pending) - off)
        script = r / "slurm" / f"round_{k}_part{c}.sbatch"
        script.write_text(SBATCH.format(**common, time=sl["time"], cpus=sl["cpus_per_task"], mem=sl["mem"],
                                        array=f"0-{size - 1}%{sl['max_concurrent']}", offset=off))
        try:
            job_ids.append(_sbatch(script, dry=a.dry_run))
        except SystemExit as e:
            if not job_ids:
                raise
            print(f"{e}\n{len(pending) - off} tasks wait for the next round")     # e.g. a limit on queued jobs
            pending = pending[:off]
            break
    if not a.dry_run:
        for i in pending:
            key = att_key(task_key(tasks.loc[i]), R_run)
            att[key] = att.get(key, 0) + 1
        (r / "state" / "attempts.json").write_text(json.dumps(att, indent=1))
    msg = f"round {k}: {len(pending)} tasks in {len(job_ids)} array job(s) {','.join(job_ids)}"
    if cfg.get("auto_continue", True):
        f = r / "slurm" / f"followup_{k}.sbatch"
        f.write_text(FOLLOWUP.format(**common))
        nxt = _sbatch(f, dependency=":".join(job_ids), dry=a.dry_run)
        msg += f"; follow-up job {nxt} resubmits whatever is left when they end"
    with open(r / "state" / "submissions.log", "a") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    print(msg)


# ---------- run one element ----------
def _run_one(r, t, stop_after_R: int | None = None) -> dict | None:
    """Run (or resume) one task of campaign folder r; None if it was already done."""
    snap = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))
    return execute(r / "results" / task_key(t), t.dataset, int(t.seed), t.dr, snap, stop_after_R)


def reached(out: Path, R_values) -> bool:
    """Every one of these R is finished in the task folder `out`."""
    return all((out / f"R{R}.parquet").exists() for R in R_values)


def execute(out: Path, dataset: str, seed: int, dr: str, cfg: dict, stop_after_R: int | None = None) -> dict | None:
    """Run or resume one task in its folder `out`, with every artefact, trial and telemetry record, and mark it with
    DONE.json. The one way a production task runs (campaign, run-local and the Slurm array job alike).

    With `stop_after_R` only the target dimensions up to it are run (protocol section 0.18). The configuration is not
    changed, the task is marked DONE_R<R>.json instead of DONE.json, and a later run without the limit computes the
    remaining R: each R draws its randomness from (seed, R, dataset, DR), so the order does not change a result."""
    from qfront.data.loaders import dataset_registry
    from qfront.pipeline import run_task
    from qfront.telemetry import Telemetry

    if (out / "DONE.json").exists():
        return None
    R_all = cfg["factors"]["R"]
    R_run = [R for R in R_all if stop_after_R is None or R <= stop_after_R]
    partial = len(R_run) < len(R_all)
    if partial and reached(out, R_run):
        return None
    key = f"{dataset}__s{seed}__{dr}"
    t0 = time.time()
    tel = Telemetry(out, attempt=Telemetry.attempts(out) + 1)
    try:
        with tel.step("load_data", dataset=dataset):
            X, y = dataset_registry()[dataset]()
        with tel.step("task", dataset=dataset, seed=seed, dr=dr):
            df = run_task(dataset, X, y, seed, dr, cfg, R_values=R_run, checkpoint_dir=out, telemetry=tel)
    finally:
        tel.close()
    status = df["status"].fillna("") if "status" in df else pd.Series(dtype=str)
    hw = tel.hardware
    summary = {"task": key, "rows": len(df), "failed_cells": int(status.str.contains("failed").sum()),
               "skipped_cells": int(status.str.startswith("skipped").sum()),
               "seconds_this_attempt": round(time.time() - t0, 1), "host": socket.gethostname(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
               "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
               "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "cpu_model": hw["cpu_model"], "allocated_cpus": hw["allocated_cpus"],
               "cgroup_memory_limit_gb": hw["cgroup_memory_limit_gb"], **tel.summary(), **Telemetry.totals(out)}
    summary["peak_rss_gb"] = max(summary.get("peak_rss_gb", 0.0), summary.get("peak_rss_gb_all_attempts", 0.0))
    summary["cpu_efficiency"] = round(summary.get("cpu_s", 0.0) / max(summary["wall_s"] * hw["allocated_cpus"], 1e-9), 3)
    mark = out / (f"DONE_R{max(R_run)}.json" if partial else "DONE.json")
    tmp = out / "DONE.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1))
    os.replace(tmp, mark)
    return summary


def cmd_run_element(a):
    r, cfg, tasks = load(a.name)
    ids = (r / "rounds" / f"round_{a.round}.txt").read_text().split()
    t = tasks.loc[int(ids[a.index])]
    R_run = stop_R(r, cfg)
    s = _run_one(r, t, max(R_run) if R_run else None)
    print(json.dumps(s) if s else f"{task_key(t)} already done")


# ---------- rerun failed cells (decision D5) ----------
def cmd_retry(a):
    """For every task with failed cells: move the files of each R that has one into failed_attempts/<k>/ (nothing is
    deleted) and remove the DONE mark, so the next submit or run-local recomputes exactly those R."""
    r, cfg, tasks = load(a.name)
    if a.exhausted:                  # tasks stopped too often by the time limit or by a fault outside the cells
        R_run, att = stop_R(r, cfg), attempts(r)
        keys = [att_key(task_key(t), R_run) for _, t in tasks.iterrows() if not finished(r, task_key(t), R_run)]
        keys = [k for k in keys if att.get(k, 0) >= cfg["max_attempts"]]
        if not a.dry_run:
            for k in keys:
                att.pop(k)
            (r / "state" / "attempts.json").write_text(json.dumps(att, indent=1))
        print(f"{len(keys)} tasks had used all attempts" + (" (dry run)" if a.dry_run else "; they get new ones"))
        return
    moved = 0
    for _, t in tasks.iterrows():
        d = r / "results" / task_key(t)
        bad = []
        for p in sorted(d.glob("R*.parquet")):
            status = pd.read_parquet(p)["status"].fillna("")
            if status.str.contains("failed").any():
                bad.append(p.stem)
        if not bad:
            continue
        print(f"{task_key(t)}: {' '.join(bad)}")
        moved += len(bad)
        if a.dry_run:
            continue
        k = len(list((d / "failed_attempts").glob("*")))
        keep = d / "failed_attempts" / str(k)
        (keep / "trials").mkdir(parents=True)
        for m in [d / "DONE.json", *d.glob("DONE_R*.json")]:
            if m.exists():
                os.replace(m, keep / m.name)
        for R in bad:
            for f in [d / f"{R}.parquet", *d.glob(f"{R}_*.npz")]:
                os.replace(f, keep / f.name)
            if (d / "trials" / f"{R}.parquet").exists():
                os.replace(d / "trials" / f"{R}.parquet", keep / "trials" / f"{R}.parquet")
        att = attempts(r)
        for k in [k for k in att if k.split("@")[0] == task_key(t)]:
            att.pop(k)
        (r / "state" / "attempts.json").write_text(json.dumps(att, indent=1))
    print(f"{moved} (task, R) with failed cells" + (" (dry run: nothing moved)" if a.dry_run else " set aside"))


# ---------- run on this machine (no Slurm; protocol section 10) ----------
def _local_worker(name, index, threads, stop_after_R=None):
    from threadpoolctl import threadpool_limits

    r, _, tasks = load(name)
    t = tasks.loc[index]
    try:
        with threadpool_limits(threads):
            import torch
            torch.set_num_threads(threads)
            s = _run_one(r, t, stop_after_R)
        return f"{task_key(t)}: " + (f"{s['failed_cells']} failed cells, {s['wall_s']:.0f} s" if s else "already done")
    except Exception as e:                     # one failed task must not stop the others; run the command again
        return f"FAILED {task_key(t)}: {type(e).__name__}: {e}"


def cmd_run_local(a):
    """Run the unfinished tasks in worker processes. Stop it at any time: a task resumes at its first unfinished R."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    r, _, tasks = load(a.name)
    lock = open(r / "state" / "submit.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another run of this campaign is active")
    os.environ["QFRONT_DEVICE"] = a.device
    # The workers inherit these, so every BLAS and OpenMP runtime starts limited, also the ones (scipy's, OpenMP) that
    # load only when the task imports them; without it each worker would use all cores for those.
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):   # numba: UMAP
        os.environ[v] = str(a.threads)
    from qfront.pipeline import _device

    _device()                                  # fails now, not after hours, if the GPU is missing
    todo = [i for i, t in tasks.iterrows() if task_state(r, task_key(t)) != "done"]
    stop = a.stop_after_R
    if stop is not None:
        R_all = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))["factors"]["R"]
        if stop not in R_all:
            sys.exit(f"--stop-after-R {stop} is not one of the campaign's R {R_all}")
        R_run = [R for R in R_all if R <= stop]
        todo = [i for i in todo if not reached(r / "results" / task_key(tasks.loc[i]), R_run)]
        print(f"running R {R_run} of {R_all}: {len(todo)} of {len(tasks)} tasks still need them", flush=True)
    todo = todo[:a.max_tasks]
    ctx = mp.get_context("spawn")              # fork from a process with a threaded BLAS can deadlock
    with ProcessPoolExecutor(max_workers=a.jobs, mp_context=ctx) as ex:
        fs = [ex.submit(_local_worker, a.name, i, a.threads, stop) for i in todo]
        failed = 0
        for k, f in enumerate(as_completed(fs), 1):
            msg = f.result()
            failed += msg.startswith("FAILED")
            print(f"[{k}/{len(todo)}] {msg}", flush=True)
    if failed:
        sys.exit(f"{failed} task(s) failed")


def run_local_main(argv=None):
    main(["run-local", *(sys.argv[1:] if argv is None else argv)])


# ---------- status ----------
def _squeue(name):
    if not shutil.which("squeue"):
        return None
    out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "--noheader", "--format=%i %j %T %M %R"],
                         capture_output=True, text=True)        # -u works on older Slurm releases than --me
    return [ln for ln in out.stdout.splitlines() if f"qf-{name}-" in ln]


def cmd_status(a):
    r, cfg, tasks = load(a.name)
    att = attempts(r)
    tasks = tasks.assign(key=[task_key(t) for _, t in tasks.iterrows()])
    tasks["state"] = [task_state(r, k) for k in tasks.key]
    R_run = stop_R(r, cfg) if (r / "config_snapshot" / "phase1.yaml").exists() else None
    tasks["attempts"] = [att.get(att_key(k, R_run), 0) for k in tasks.key]
    left_in_scope = ~tasks.key.map(lambda k: finished(r, k, R_run)).astype(bool)
    gave_up = left_in_scope & (tasks.attempts >= cfg["max_attempts"])
    tasks.loc[gave_up, "state"] = "gave up"
    n = len(tasks)
    c = tasks.state.value_counts()
    done = int(c.get("done", 0))
    print(f"campaign {a.name}: {done}/{n} tasks done ({100 * done / n:.1f} %)")
    snap = r / "config_snapshot" / "phase1.yaml"
    scope = yaml.safe_load(open(snap)).get("analysis", {}).get("confirmatory_R") if snap.exists() else None
    if scope:
        k = sum(reached(r / "results" / key, scope) for key in tasks.key)
        print(f"  confirmatory scope R {scope}: {k}/{n} tasks have all of them ({100 * k / n:.1f} %)")
    for s in ("partial", "not started", "gave up"):
        if c.get(s, 0):
            print(f"  {s:12s} {int(c[s])}")
    summaries = [json.loads(p.read_text()) for p in (r / "results").glob("*/DONE.json")]
    if summaries:
        sec = pd.Series([s.get("wall_s_all_attempts", s["seconds_this_attempt"]) for s in summaries])
        mem = pd.Series([s.get("peak_rss_gb", float("nan")) for s in summaries])
        failed = sum(s["failed_cells"] for s in summaries)
        print(f"  task time   median {sec.median() / 60:.1f} min, max {sec.max() / 3600:.2f} h (all attempts)")
        print(f"  peak memory median {mem.median():.2f} GB, max {mem.max():.2f} GB")
        print(f"  failed cells inside finished tasks: {failed} (see --failures)")
        left = n - done
        if left:
            conc = cfg["slurm"]["max_concurrent"]
            print(f"  estimate: {left} tasks x {sec.median() / 60:.0f} min / {conc} in parallel "
                  f"= about {left * sec.median() / conc / 3600:.1f} h of queue time if the throttle is met")
    by_ds = tasks.groupby("dataset").state.apply(lambda s: f"{(s == 'done').sum()}/{len(s)}")
    print("  per dataset: " + ", ".join(f"{d} {v}" for d, v in by_ds.items()))
    q = _squeue(a.name)
    if q is not None:
        print(f"  Slurm jobs of this campaign: {len(q)}")
        for ln in q[:10]:
            print("    " + ln)
    log = r / "state" / "submissions.log"
    if log.exists():
        print("  last submission: " + log.read_text().strip().splitlines()[-1])
    if a.failures:
        rows = []
        for p in (r / "results").glob("*/R*.parquet"):
            df = pd.read_parquet(p, columns=None)
            if "status" in df:
                bad = df[df.status.fillna("").str.contains("failed")]
                rows += [(p.parent.name, rr.get("R"), rr.get("model"), rr.get("encoding"), rr["status"][:120])
                         for rr in bad.to_dict("records")]
        print(f"\nfailed cells: {len(rows)}")
        for row in rows[:50]:
            print("  ", *row)
        if gave_up.any():
            print("\ntasks that used all attempts:", ", ".join(tasks[gave_up].key[:20]))


# ---------- resources ----------
SACCT_FIELDS = "JobID,JobName,State,ExitCode,NodeList,AllocCPUS,ReqMem,MaxRSS,AveRSS,Elapsed,TotalCPU,CPUTime,Timelimit"


def _sacct(r) -> pd.DataFrame | None:
    """Slurm accounting for every job this campaign submitted (job ids from state/submissions.log)."""
    if not shutil.which("sacct"):
        return None
    log = (r / "state" / "submissions.log")
    text = log.read_text() if log.exists() else ""
    ids = {i for grp in re.findall(r"job\(s\) ([\d,]+)", text) for i in grp.split(",") if i}
    ids |= set(re.findall(r"follow-up job (\d+)", text))
    ids = sorted(ids)
    if not ids:
        return None
    out = subprocess.run(["sacct", "-j", ",".join(ids), "--parsable2", "--noheader", "--units=G",
                          f"--format={SACCT_FIELDS}"], capture_output=True, text=True).stdout
    rows = [ln.split("|") for ln in out.splitlines() if ln]
    return pd.DataFrame(rows, columns=SACCT_FIELDS.split(",")) if rows else None


def resource_tables(r) -> dict:
    """Per-step, per-(encoding, R) and per-task resources over every attempt of every task."""
    from qfront.telemetry import Telemetry

    steps = [pd.read_parquet(p).assign(task=p.parent.parent.name)
             for p in (r / "results").glob("*/telemetry/steps_*.parquet")]
    if not steps:
        return {}
    s = pd.concat(steps, ignore_index=True)
    inner = s[~s.step.isin(["task"])]
    by_step = inner.groupby("step").agg(n=("wall_s", "size"), wall_h_total=("wall_s", lambda x: x.sum() / 3600),
                                        wall_s_median=("wall_s", "median"), wall_s_max=("wall_s", "max"),
                                        cpu_efficiency_median=("cpu_efficiency", "median"),
                                        peak_rss_gb_max=("step_peak_rss_gb", "max")).sort_values(
        "wall_h_total", ascending=False)
    by_step["share_of_time"] = by_step.wall_h_total / by_step.wall_h_total.sum()
    out = {"by_step": by_step.round(3)}
    q = inner[inner.step == "quantum_tune"]
    if not q.empty and {"encoding", "R"} <= set(q.columns) and q[["encoding", "R"]].notna().all(axis=None):
        out["quantum_by_encoding_R"] = q.pivot_table(index="encoding", columns="R", values="wall_s",
                                                     aggfunc="median").round(1)
        out["quantum_peak_gb_by_encoding_R"] = q.pivot_table(index="encoding", columns="R",
                                                             values="step_peak_rss_gb", aggfunc="max").round(2)
    tasks = []                       # from Telemetry.totals, so attempts killed at the wall-time limit count too
    for task in sorted(s.task.unique()):
        t = Telemetry.totals(r / "results" / task)
        tasks.append({"task": task, "attempts": t.get("attempts", 0),
                      "wall_h": t.get("wall_s_all_attempts", 0.0) / 3600,
                      "cpu_h": t.get("cpu_s_all_attempts", 0.0) / 3600,
                      "peak_rss_gb": t.get("peak_rss_gb_all_attempts")})
    out["by_task"] = pd.DataFrame(tasks).set_index("task").round(3)
    return out


def cmd_resources(a):
    r = root(a.name)
    t = resource_tables(r)
    if not t:
        print("no telemetry yet")
        return
    (r / "state").mkdir(exist_ok=True)
    for k, v in t.items():
        v.to_csv(r / "state" / f"resources_{k}.csv")
    print("time and memory per pipeline step (all tasks, all attempts):")
    print(t["by_step"].to_string())
    if "quantum_by_encoding_R" in t:
        print("\nquantum tuning, median wall seconds by encoding (rows) and R (columns):")
        print(t["quantum_by_encoding_R"].to_string())
        print("\nquantum tuning, largest step peak memory in GB:")
        print(t["quantum_peak_gb_by_encoding_R"].to_string())
    bt = t["by_task"]
    print(f"\ntasks with telemetry: {len(bt)}; total {bt.wall_h.sum():.1f} wall-h, {bt.cpu_h.sum():.1f} CPU-h; "
          f"{int((bt.attempts > 1).sum())} needed more than one attempt")
    if a.sacct:
        sa = _sacct(r)
        if sa is None:
            print("\nsacct: not available here or no submitted jobs")
        else:
            sa.to_csv(r / "state" / "sacct.csv", index=False)
            print(f"\nsacct: {len(sa)} records written to state/sacct.csv; states: "
                  + ", ".join(f"{k} {v}" for k, v in sa.State.str.split().str[0].value_counts().items()))
    print(f"\ntables written to {r / 'state'}/resources_*.csv")


def main(argv=None):
    p = argparse.ArgumentParser(prog="qfront-campaign", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("name"); s.add_argument("--seeds"); s.add_argument("--primary-extra-seeds")
    s.add_argument("--datasets", nargs="*"); s.add_argument("--dr", nargs="*")
    s.add_argument("--R", nargs="*", type=int); s.add_argument("--encodings", nargs="*")
    s.add_argument("--quantum-models", nargs="*")
    s.add_argument("--pilot", action="store_true", help="the protocol section 11 slice: credit card + Bioresponse, "
                   "seeds 101-108, PCA/NCA/UMAP, R 2/8/16, E1/E5/E6, 40 trials, FQK/PQK, all classical models")
    s.add_argument("--config", help="design profile (default configs/phase1.yaml), e.g. workstation.yaml")
    s = sub.add_parser("run-local", help="run the unfinished tasks on this machine")
    s.add_argument("name"); s.add_argument("--jobs", type=int, default=1)
    s.add_argument("--threads", type=int, default=1, help="BLAS threads per worker")
    s.add_argument("--device", default="numpy", choices=["numpy", "cpu", "cuda"])
    s.add_argument("--max-tasks", type=int)
    s.add_argument("--stop-after-R", type=int, help="run only the target dimensions up to this one (section 0.18); "
                                                    "a later run without it computes the rest")
    s = sub.add_parser("prefetch"); s.add_argument("name")
    s = sub.add_parser("submit"); s.add_argument("name"); s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("status"); s.add_argument("name"); s.add_argument("--failures", action="store_true")
    s = sub.add_parser("run-element"); s.add_argument("name"); s.add_argument("round", type=int)
    s.add_argument("index", type=int)
    s = sub.add_parser("resources"); s.add_argument("name"); s.add_argument("--sacct", action="store_true")
    s = sub.add_parser("retry", help="set aside every R with a failed cell, to be recomputed")
    s.add_argument("name"); s.add_argument("--dry-run", action="store_true")
    s.add_argument("--exhausted", action="store_true", help="new attempts for tasks that used all of theirs")
    a = p.parse_args(argv)
    {"init": cmd_init, "prefetch": cmd_prefetch, "submit": cmd_submit, "status": cmd_status,
     "run-element": cmd_run_element, "run-local": cmd_run_local, "resources": cmd_resources,
     "retry": cmd_retry}[a.cmd](a)


if __name__ == "__main__":
    main()
