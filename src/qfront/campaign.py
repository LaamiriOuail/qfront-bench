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
# Protocol section 11: the pilot slice, run on credit card + Bioresponse with 3 seeds
PILOT_SLICE = {"datasets": ["default-of-credit-card-clients", "Bioresponse"], "seeds": "1-3",
               "dr": ["pca", "nca", "umap"], "R": [2, 8, 16], "encoding": ["E1", "E5"]}


def cmd_init(a):
    from qfront.data.loaders import CONFIGS, dataset_registry

    r = root(a.name)
    if r.exists():
        sys.exit(f"{r} already exists")
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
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
    if restricted:                              # the snapshot is what the tasks run: write the slice into it
        snap = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))
        snap["factors"].update(restricted)
        snap["slice"] = {"restricted": restricted, "full_factors": f, "pilot": bool(a.pilot)}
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
    from qfront.telemetry import Telemetry

    snap = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))
    t0 = time.time()
    tel = Telemetry(out, attempt=Telemetry.attempts(out) + 1)
    try:
        with tel.step("load_data", dataset=t.dataset):
            X, y = dataset_registry()[t.dataset]()
        with tel.step("task", dataset=t.dataset, seed=int(t.seed), dr=t.dr):
            df = run_task(t.dataset, X, y, int(t.seed), t.dr, snap, checkpoint_dir=out, telemetry=tel)
    finally:
        tel.close()
    status = df["status"].fillna("") if "status" in df else pd.Series(dtype=str)
    hw = tel.hardware
    summary = {"task": task_key(t), "rows": len(df), "failed_cells": int(status.str.startswith("failed").sum()),
               "skipped_R": int(status.str.startswith("skipped").sum()),
               "seconds_this_attempt": round(time.time() - t0, 1), "host": socket.gethostname(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
               "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
               "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "cpu_model": hw["cpu_model"], "allocated_cpus": hw["allocated_cpus"],
               "cgroup_memory_limit_gb": hw["cgroup_memory_limit_gb"], **tel.summary(), **Telemetry.totals(out)}
    summary["peak_rss_gb"] = max(summary.get("peak_rss_gb", 0.0), summary.get("peak_rss_gb_all_attempts", 0.0))
    summary["cpu_efficiency"] = round(summary.get("cpu_s", 0.0) / max(summary["wall_s"] * hw["allocated_cpus"], 1e-9), 3)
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
                bad = df[df.status.fillna("").str.startswith("failed")]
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
                   "seeds 1-3, PCA/NCA/UMAP, R 2/8/16, E1/E5, FQK/PQK, all classical models")
    s = sub.add_parser("prefetch"); s.add_argument("name")
    s = sub.add_parser("submit"); s.add_argument("name"); s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("status"); s.add_argument("name"); s.add_argument("--failures", action="store_true")
    s = sub.add_parser("run-element"); s.add_argument("name"); s.add_argument("round", type=int)
    s.add_argument("index", type=int)
    s = sub.add_parser("resources"); s.add_argument("name"); s.add_argument("--sacct", action="store_true")
    a = p.parse_args(argv)
    {"init": cmd_init, "prefetch": cmd_prefetch, "submit": cmd_submit, "status": cmd_status,
     "run-element": cmd_run_element, "resources": cmd_resources}[a.cmd](a)


if __name__ == "__main__":
    main()
