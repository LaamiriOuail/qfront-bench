"""Campaign manager for Slurm clusters with a wall-time limit (e.g. 24 h on Toubkal).

  qfront-campaign init     NAME --seeds 1-10 [--primary-extra-seeds 11-20] [--datasets ...]
  qfront-campaign prefetch NAME            download every dataset of the campaign (run on a login node)
  qfront-campaign submit   NAME [--dry-run] submit the unfinished tasks + a follow-up job that resubmits what is left
  qfront-campaign status   NAME [--failures] progress, timings, estimate of time left, Slurm queue
  qfront-campaign run-element NAME ROUND INDEX   (called by the array job) run one task of a submission round

How continuation works
  * Each task = one (dataset, seed, DR arm). It writes one parquet per R as soon as that R finishes and a DONE.json
    marker at the end, under campaigns/NAME/results/<task>/.
  * `submit` lists the tasks without DONE.json and with attempts < max_attempts, writes them to rounds/round_K.txt,
    and submits one Slurm array over that list (chunked to array_max) plus a small follow-up job that depends on it
    (afterany). When the arrays end, for any reason (finished, wall-time limit, node failure), the follow-up job runs
    `submit` again. A task stopped by the time limit resumes at its first unfinished R.
  * The chain stops when every task is done or has used its attempts (`status` lists those). Nothing is submitted
    twice at once: `submit` holds a lock file.
"""
from __future__ import annotations

import argparse
import fcntl
import json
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


def _seeds(spec):
    a, _, b = spec.partition("-")
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in spec.split(",")]


# ---------- init ----------
def cmd_init(a):
    from qfront.data.loaders import CONFIGS, dataset_registry

    r = root(a.name)
    if r.exists():
        sys.exit(f"{r} already exists")
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    names = a.datasets or list(dataset_registry())
    drs = a.dr or cfg["factors"]["dr"]
    rows = [(d, s, x) for d in names for s in _seeds(a.seeds) for x in drs]
    if a.primary_extra_seeds:
        prim = [d for d in cfg["seeds"]["primary_datasets"] if d in names]
        rows += [(d, s, x) for d in prim for s in _seeds(a.primary_extra_seeds) for x in drs]
    for sub in ("results", "rounds", "logs", "state", "config_snapshot", "slurm"):
        (r / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["dataset", "seed", "dr"]).to_csv(r / "tasks.csv", index_label="task")
    for f in CONFIGS.glob("*"):
        shutil.copy(f, r / "config_snapshot" / f.name)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    (r / "config_snapshot" / "provenance.json").write_text(json.dumps(
        {"git_commit": commit, "git_dirty": dirty, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
         "host": socket.gethostname(), "n_tasks": len(rows)}, indent=2))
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
    from qfront.data.loaders import dataset_registry

    r, cfg, tasks = load(a.name)
    os.environ.setdefault("QFRONT_DATA_HOME", os.path.expandvars(cfg["data_home"]))
    reg = dataset_registry()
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
set -uo pipefail
{setup}
export QFRONT_DATA_HOME={data_home}
export QFRONT_CAMPAIGNS={campaigns}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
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
set -uo pipefail
{setup}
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
    att = attempts(r)
    pending = [i for i, t in tasks.iterrows()
               if task_state(r, task_key(t)) != "done" and att.get(task_key(t), 0) < cfg["max_attempts"]]
    if not pending:
        n_done = sum(task_state(r, task_key(t)) == "done" for _, t in tasks.iterrows())
        print(f"nothing to submit: {n_done}/{len(tasks)} done; the rest used their {cfg['max_attempts']} attempts")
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
        job_ids.append(_sbatch(script, dry=a.dry_run))
    if not a.dry_run:
        for i in pending:
            key = task_key(tasks.loc[i])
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
def cmd_run_element(a):
    import numpy as np  # noqa: F401  (imported here so `status` stays light)

    from qfront.data.loaders import dataset_registry
    from qfront.pipeline import run_task

    r, cfg, tasks = load(a.name)
    ids = (r / "rounds" / f"round_{a.round}.txt").read_text().split()
    t = tasks.loc[int(ids[a.index])]
    out = r / "results" / task_key(t)
    if (out / "DONE.json").exists():
        print(f"{task_key(t)} already done")
        return
    snap = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))
    t0 = time.time()
    X, y = dataset_registry()[t.dataset]()
    df = run_task(t.dataset, X, y, int(t.seed), t.dr, snap, checkpoint_dir=out)
    status = df["status"].fillna("") if "status" in df else pd.Series(dtype=str)
    summary = {"task": task_key(t), "rows": len(df), "failed_cells": int(status.str.startswith("failed").sum()),
               "skipped_R": int(status.str.startswith("skipped").sum()),
               "seconds_this_attempt": round(time.time() - t0, 1), "host": socket.gethostname(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if "peak_rss_gb" in df:
        summary["peak_rss_gb"] = float(df["peak_rss_gb"].max())
    tmp = out / "DONE.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1))
    os.replace(tmp, out / "DONE.json")
    print(json.dumps(summary))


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
    tasks["attempts"] = [att.get(k, 0) for k in tasks.key]
    gave_up = (tasks.state != "done") & (tasks.attempts >= cfg["max_attempts"])
    tasks.loc[gave_up, "state"] = "gave up"
    n = len(tasks)
    c = tasks.state.value_counts()
    done = int(c.get("done", 0))
    print(f"campaign {a.name}: {done}/{n} tasks done ({100 * done / n:.1f} %)")
    for s in ("partial", "not started", "gave up"):
        if c.get(s, 0):
            print(f"  {s:12s} {int(c[s])}")
    summaries = [json.loads(p.read_text()) for p in (r / "results").glob("*/DONE.json")]
    if summaries:
        sec = pd.Series([s["seconds_this_attempt"] for s in summaries])
        mem = pd.Series([s.get("peak_rss_gb", float("nan")) for s in summaries])
        failed = sum(s["failed_cells"] for s in summaries)
        print(f"  task time   median {sec.median() / 60:.1f} min, max {sec.max() / 3600:.2f} h (last attempt)")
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
                bad = df[df.status.fillna("").str.startswith("failed")]
                rows += [(p.parent.name, rr.get("R"), rr.get("model"), rr.get("encoding"), rr["status"][:120])
                         for rr in bad.to_dict("records")]
        print(f"\nfailed cells: {len(rows)}")
        for row in rows[:50]:
            print("  ", *row)
        if gave_up.any():
            print("\ntasks that used all attempts:", ", ".join(tasks[gave_up].key[:20]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="qfront-campaign", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("name"); s.add_argument("--seeds", required=True); s.add_argument("--primary-extra-seeds")
    s.add_argument("--datasets", nargs="*"); s.add_argument("--dr", nargs="*")
    s = sub.add_parser("prefetch"); s.add_argument("name")
    s = sub.add_parser("submit"); s.add_argument("name"); s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("status"); s.add_argument("name"); s.add_argument("--failures", action="store_true")
    s = sub.add_parser("run-element"); s.add_argument("name"); s.add_argument("round", type=int)
    s.add_argument("index", type=int)
    a = p.parse_args(argv)
    {"init": cmd_init, "prefetch": cmd_prefetch, "submit": cmd_submit, "status": cmd_status,
     "run-element": cmd_run_element}[a.cmd](a)


if __name__ == "__main__":
    main()
