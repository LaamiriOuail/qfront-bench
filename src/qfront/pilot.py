"""Pilot report (protocol section 11): turns a finished pilot campaign into the values needed to freeze v1.0.

  qfront-pilot-report NAME [--cpus-per-task 8] [--datasets-core 26]

1. Seed count. For each (dataset, seed, DR, R): Q = test BA of the validation-best quantum option, C* = test BA of
   the validation-best classical model (ties averaged), Delta = 100 (Q - C*) in points. The seed SD is the SD across
   seeds of the per-seed mean Delta, pooled over datasets; the cell SD is the SD of Delta across (DR, R) cells within
   a seed, pooled. The pre-registered rule (section 7.1) maps the 80 % upper bound of the seed SD to 10, 20 or 30
   seeds; power of the H3 test at that count is recomputed with it. Failed cells are listed.
2. Grid edges and tuning budget. Edges: share of tuned s, C and gamma at a range end (below). Budget: per model
   family, the mean expected-test gain from T to 2T trials (U-form, LR157); above delta/4, T is doubled for all.
   Grid edges. Share of tuned s, C and gamma within 5 % (in log10) of either end of their search range, per
   encoding and model; flagged when above 10 % (decision): the range should then be widened before the freeze.
3. Time and memory per task (from DONE.json, summed over all attempts) and per pipeline step (telemetry): recommended Slurm --time (1.5 x the longest task, capped at 23:50) and
   --mem (1.25 x the largest peak, at least 16G), and the Phase I compute in core-hours for the chosen seed count.
The report is printed and written to campaigns/NAME/pilot_report.md.
"""
from __future__ import annotations

import argparse
import ast
import json
import math

import numpy as np
import pandas as pd
import yaml

from qfront import selection
from qfront.campaign import root
from qfront.power import SEED_SD_10, SEED_SD_20, UNITS, power, sd_upper, seed_rule

EDGE_TOL, EDGE_FLAG = 0.05, 0.10
T_GAIN_FLAG = 0.25       # delta/4: expected-test gain in points from T to 2T trials (section 11) [decision]


def load_results(name) -> pd.DataFrame:
    r = root(name)
    frames = [pd.read_parquet(p) for p in sorted((r / "results").glob("*/R*.parquet"))]
    if not frames:
        raise SystemExit(f"no results under {r/'results'}")
    return pd.concat(frames, ignore_index=True)


def gaps(df: pd.DataFrame, encodings=None) -> pd.DataFrame:
    """Delta per cell, with options tied on validation averaged (qfront.selection)."""
    return selection.gaps(df, encodings)


def spreads(d: pd.DataFrame) -> dict:
    per_seed = d.groupby(["dataset", "seed"]).delta.mean()
    var_seed = per_seed.groupby("dataset").var(ddof=1).dropna()
    var_cell = d.groupby(["dataset", "seed"]).delta.var(ddof=1).dropna()
    df_seed = int((per_seed.groupby("dataset").size() - 1).clip(lower=0).sum())
    return {"sigma_seed": float(np.sqrt(var_seed.mean())) if len(var_seed) else float("nan"), "df_seed": df_seed,
            "sigma_cell": float(np.sqrt(var_cell.mean())) if len(var_cell) else float("nan"),
            "mean_delta": float(d.delta.mean()), "n_cells": int(len(d)),
            "n_seeds": int(d.seed.nunique()), "n_datasets": int(d.dataset.nunique())}


def edge_shares(df: pd.DataFrame, tuning: dict) -> pd.DataFrame:
    q = df[(df.side == "quantum") & df.get("status", "ok").fillna("").eq("ok")].copy()
    if q.empty:
        return pd.DataFrame()
    p = q.params.map(ast.literal_eval)
    ranges = {"s": tuning["bandwidth_s"], "C": tuning["svm_C"], "gamma": tuning["pqk_gamma"]}
    rows = []
    for (enc, model), idx in q.groupby(["encoding", "model"]).groups.items():
        for k, rg in ranges.items():
            vals = np.array([p[i].get(k) for i in idx if p[i].get(k) is not None], float)
            if not len(vals):
                continue
            lo, hi = rg["log10_low"], rg["log10_high"]
            pos = (np.log10(vals) - lo) / (hi - lo)
            share = float(np.mean((pos <= EDGE_TOL) | (pos >= 1 - EDGE_TOL)))
            rows.append({"encoding": enc, "model": model, "param": k, "n": len(vals),
                         "share_at_edge": round(share, 3), "low_edge": round(float(np.mean(pos <= EDGE_TOL)), 3),
                         "flag": share > EDGE_FLAG})
    return pd.DataFrame(rows)


def expected_test(val, test, biased=False, fixed: int | None = None) -> np.ndarray:
    """Expected test score of the validation-best of n random trials, n = 1..B (section 11; LR157).
    U-form: subsets without replacement, weight C(i-1, n-1) / C(B, n) on ascending rank i. V-form (biased): with
    replacement, (i/B)^n - ((i-1)/B)^n. Tied validation scores share their weight (equal mean of their test scores),
    which is the expectation under the random tie-break of the tuners.

    `fixed` is the index of a trial that every run contains (the pre-registered first trial, decision D7): the result
    is then the expected score of the validation-best of that trial plus n - 1 of the others (U-form only)."""
    val, test = np.asarray(val, float), np.asarray(test, float)
    if fixed is not None:
        if biased:
            raise ValueError("the V-form is not defined with a fixed trial")
        return _expected_with_fixed(val, test, fixed)
    d = pd.DataFrame({"v": val, "t": test}).sort_values("v", kind="stable")
    t, B = d.groupby("v").t.transform("mean").to_numpy(), len(d)
    i = np.arange(1, B + 1)
    if biased:
        W = np.array([(i / B) ** n - ((i - 1) / B) ** n for n in range(1, B + 1)])
    else:
        W = np.array([[math.comb(int(k) - 1, n - 1) / math.comb(B, n) for k in i] for n in range(1, B + 1)])
    return W @ t


def _expected_with_fixed(val, test, f) -> np.ndarray:
    vf, tf = val[f], test[f]
    d = pd.DataFrame({"v": np.delete(val, f), "t": np.delete(test, f)}).sort_values("v", kind="stable")
    v, t, M = d.v.to_numpy(), d.groupby("v").t.transform("mean").to_numpy(), len(d)
    below, tied = int((v < vf).sum()), int((v == vf).sum())
    out = np.zeros(M + 1)
    for n in range(1, M + 2):
        total = math.comb(M, n - 1)
        # average over the position the fixed trial takes among the others tied with it
        for m in range(below, below + tied + 1):
            e = tf * math.comb(m, n - 1) / total                         # all n - 1 others rank below the fixed one
            if n >= 2:                                                   # the other at rank i > m is the best
                e += sum(t[i - 1] * math.comb(i - 1, n - 2) / total for i in range(m + 1, M + 1))
            out[n - 1] += e / (tied + 1)
    return out


def trial_gains(name, planned: int = 20, fixed_families: tuple = ()) -> pd.DataFrame:
    """Per model family: mean expected-test gain (points) from n = T to n = 2T trials (section 11 rule, v0.11).
    `fixed_families` names the models whose trial 0 is the pre-registered fixed trial: their U-form is conditional on
    it (decision D7)."""
    files = sorted((root(name) / "results").glob("*/trials/R*.parquet"))
    t = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True) if files else pd.DataFrame()
    if t.empty or "test_ba" not in t:
        return pd.DataFrame()
    t["encoding"] = t.get("encoding", pd.Series(index=t.index, dtype=object))
    t["family"] = np.where(t.side == "quantum", t.model + "/" + t.encoding.fillna("").astype(str), t.model)
    keys = ["dataset", "seed", "dr", "R", "side", "model", "encoding"]
    rows = []
    for (fam, side), g in t.groupby(["family", "side"]):
        u, v = [], []
        for _, run in g.groupby(keys, dropna=False):
            if len(run) < 2 * planned:
                continue
            run = run.sort_values("trial")
            fixed = 0 if run.model.iloc[0] in fixed_families else None
            c = expected_test(run.val_ba, run.test_ba, fixed=fixed)
            u.append(100 * (c[2 * planned - 1] - c[planned - 1]))
            c = expected_test(run.val_ba, run.test_ba, biased=True)
            v.append(100 * (c[2 * planned - 1] - c[planned - 1]))
        if not u:
            continue
        decides = side in ("quantum", "classical")                   # surrogates cannot define Q or C*
        rows.append({"family": fam, "runs": len(u), "decides": decides, "mean_gain_U_pt": round(float(np.mean(u)), 3),
                     "mean_gain_V_pt": round(float(np.mean(v)), 3), "flag": decides and float(np.mean(u)) > T_GAIN_FLAG})
    return pd.DataFrame(rows)


def fixed_families(tuning: dict) -> tuple:
    out = ()
    if tuning["bandwidth_s"].get("include"):
        out += ("fqk", "pqk")
    if tuning["rbf_gamma"].get("include"):
        out += ("rbf_svm",)
    return out


def failures(df: pd.DataFrame) -> pd.DataFrame:
    """Cells that failed, were marked by a failed identity check, or lost a metric (section 11: any unexplained one
    stops the pilot)."""
    status = df["status"].fillna("")
    bad = df[status.str.contains("failed") | df.get("diag_error", pd.Series(index=df.index, dtype=object)).notna()]
    cols = [c for c in ("dataset", "seed", "dr", "R", "side", "model", "encoding", "status", "diag_error") if c in bad]
    return bad[cols]


def timing(name) -> dict:
    s = [json.loads(p.read_text()) for p in (root(name) / "results").glob("*/DONE.json")]
    if not s:
        return {}
    # all attempts of a task count: a task resumed after the wall-time limit costs the sum of its attempts
    sec = np.array([x.get("wall_s_all_attempts", x["seconds_this_attempt"]) for x in s])
    mem = np.array([x.get("peak_rss_gb", np.nan) for x in s])
    return {"tasks": len(s), "median_s": float(np.median(sec)), "max_s": float(sec.max()),
            "median_gb": float(np.nanmedian(mem)), "max_gb": float(np.nanmax(mem))}


def study_factors(cfg: dict) -> dict:
    """The factors of the study the pilot prepares: the full design, with R limited to the confirmatory scope
    (section 0.18)."""
    full = cfg.get("slice", {}).get("full_factors", cfg["factors"])
    scope = cfg.get("analysis", {}).get("confirmatory_R")
    return {**full, "R": scope} if scope else full


# [decision] proxies for the conservative extrapolation of a pilot-slice task to a full task (section 11)
CLOSED_PROXY, SIMULATED_PROXY = "E1", "E5"          # E2, E3 cost like E1 (closed forms); E2p like E5 (simulated,
PER_ENC_STEPS = {"quantum_tune", "identity_check", "kernel_diagnostics"}  # fewer qubits, so E5 is an upper bound)


def full_task_estimate(r, cfg) -> pd.DataFrame:
    """Per pilot task: measured wall seconds and the estimated seconds of the same task over the full factors.

    For each full R, the R-level steps (DR, preservation, classical and surrogate tuning, writes) are taken from the
    smallest measured R >= R (the largest if none), and each full encoding costs its proxy's measured per-encoding
    steps at that R (closed forms -> E1, simulated -> E5, including the Gaussian twin). Steps without R (load, split,
    preprocess) are counted once. Upper bound by construction for R and E2p; DR arms outside the slice are not covered.
    """
    from qfront.kernels import quantum as qk

    full = study_factors(cfg)
    # the pilot runs 2T trials and scores each on test: tuning steps are rescaled to T (an upper bound, section 11)
    scale = cfg["planned_trials"] / cfg["tuning"]["trials"] if "planned_trials" in cfg else 1.0
    rows = []
    for d in sorted((r / "results").glob("*/telemetry")):
        st = pd.concat([pd.read_parquet(p) for p in d.glob("steps_*.parquet")], ignore_index=True)
        st = st[st.step != "task"].copy()
        raw = float(st.wall_s.sum())
        st.loc[st.step.str.endswith("_tune"), "wall_s"] *= scale
        if "R" not in st:
            continue
        once = st[st.R.isna()].wall_s.sum()
        per_r = st[st.R.notna()].copy()
        enc = per_r.get("encoding")
        # per-encoding work carries an encoding; the same step names without one (classical kernels) are R-level work
        per_r["is_enc"] = (per_r.step.isin(PER_ENC_STEPS | {"surrogate_tune"}) & enc.notna()) if enc is not None \
            else False
        measured_R = sorted(int(x) for x in per_r.R.unique())
        if not measured_R:                     # a task with no target dimension (nothing finished): nothing to scale
            continue
        est = once
        for R in full["R"]:
            Rm = next((m for m in measured_R if m >= R), measured_R[-1])
            g = per_r[per_r.R == Rm]
            est += g[~g.is_enc].wall_s.sum()
            for e in full["encoding"]:
                proxy = e if e in set(g.encoding.dropna()) else (CLOSED_PROXY if e in qk.CLOSED_FORM else SIMULATED_PROXY)
                est += g[g.is_enc & (g.encoding == proxy)].wall_s.sum()
        rows.append({"task": d.parent.name, "measured_s": raw, "full_task_estimate_s": float(est)})
    return pd.DataFrame(rows)


def _hms(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:00"


def report(name, cpus=8, k_core=26, n_primary=5, n_dr=None, extra=10, k_units=UNITS) -> str:
    r = root(name)
    cfg = yaml.safe_load(open(r / "config_snapshot" / "phase1.yaml"))
    n_dr = n_dr or len(study_factors(cfg)["dr"])
    df = load_results(name)
    out = [f"# Pilot report: {name}", ""]

    d_all, d_sim = gaps(df), gaps(df, ["E2p", "E5", "E6"])
    sp = spreads(d_all)
    upper = sd_upper(sp["sigma_seed"], sp["df_seed"]) if sp["df_seed"] else float("nan")
    n_core = seed_rule(upper) if not math.isnan(upper) else None
    out += ["## 1. Seed count (pre-registered rule, section 7.1)", "",
            f"- cells: {sp['n_cells']} from {sp['n_datasets']} datasets and {sp['n_seeds']} seeds; "
            f"mean Delta {sp['mean_delta']:+.2f} pt (pilot only: not a result)",
            f"- seed SD of Delta: **{sp['sigma_seed']:.2f} pt** ({sp['df_seed']} degrees of freedom), 80 % upper "
            f"bound **{upper:.2f} pt**; cell SD: {sp['sigma_cell']:.2f} pt",
            f"- rule on the upper bound: <= {SEED_SD_10} pt -> 10 seeds, {SEED_SD_10}-{SEED_SD_20} -> 20, "
            f"> {SEED_SD_20} -> 30 => **n_core = {n_core}**"]
    if d_sim.size:
        out.append(f"- on the simulated encodings only (Delta_sim): seed SD {spreads(d_sim)['sigma_seed']:.2f} pt")
    if n_core:
        full = study_factors(cfg)
        cells = len(full["dr"]) * len(full["R"])
        pw = {sd: power(k_units, n_core, 1.0, sd, upper, sp["sigma_cell"], cells=cells, alpha=0.05 / 3,
                        rule="noninferiority") for sd in (1.0, 2.0)}
        out.append(f"- power of the confirmatory H3 test (mean Delta < +1 pt, at the strictest Holm level 0.05/3; "
                   f"{k_units} effective datasets, n_core = {n_core}, true gap 0, seed SD at its upper bound): "
                   f"{pw[1.0]:.2f} if the gap spread between datasets is 1 pt, {pw[2.0]:.2f} if 2 pt")
        if sp["n_seeds"] < 3:
            out.append("- warning: fewer than 3 seeds; the seed SD is unreliable")
    out.append("")

    e = edge_shares(df, cfg["tuning"])
    out += ["## 2. Tuned values at the edge of their range", ""]
    if e.empty:
        out.append("- no quantum rows")
    else:
        try:
            out.append(e.to_markdown(index=False))
        except ImportError:                              # tabulate not installed
            out.append("```\n" + e.to_string(index=False) + "\n```")
        flagged = e[e.flag]
        out.append("")
        out.append("- **widen these ranges before the freeze:** " + ", ".join(
            f"{a.encoding}/{a.model} {a.param}" for a in flagged.itertuples()) if len(flagged)
                   else f"- no parameter above {EDGE_FLAG:.0%} at an edge")
    out.append("")

    planned = cfg.get("planned_trials", cfg["tuning"]["trials"])
    g = trial_gains(name, planned, fixed_families(cfg["tuning"]))
    out += ["## 2b. Tuning budget T", ""]
    if g.empty:
        out.append("- no trial records")
    else:
        out += ["```", g.to_string(index=False), "```", ""]
        out.append(f"- **double T for every model:** " + ", ".join(g[g.flag].family) if g.flag.any()
                   else f"- T is sufficient: no deciding family gains more than {T_GAIN_FLAG} pt from {planned} to {2 * planned} trials")
    out.append("")

    bad = failures(df)
    out += ["## 2c. Failed cells, identity checks and lost metrics", ""]
    out += ([f"- **{len(bad)} rows need an explanation before the pilot can pass (section 11):**", "", "```",
             bad.head(50).to_string(index=False), "```"] if len(bad) else ["- none"])
    out.append("")

    t = timing(name)
    out += ["## 3. Time and memory per task", ""]
    est = full_task_estimate(r, cfg) if t else pd.DataFrame()
    sliced = bool(cfg.get("slice"))
    if t and sliced and not est.empty:
        # the pilot ran a slice: size the Slurm limits and compute from the full-task estimate
        full_dr = cfg["slice"]["full_factors"]["dr"]
        missing = [x for x in full_dr if x not in cfg["factors"]["dr"]]
        out += [f"- the pilot ran a slice ({cfg['slice']['restricted']}); full-task times below are the conservative "
                f"extrapolation of `full_task_estimate` (median {est.full_task_estimate_s.median()/60:.1f} min, longest "
                f"{est.full_task_estimate_s.max()/3600:.2f} h, against {est.measured_s.median()/60:.1f} min measured)"]
        if missing:
            out.append(f"- **not covered:** the DR arms {missing} were not in the slice; their fit time (the "
                       f"autoencoder's 500 epochs in particular) must be checked before the time limit is fixed")
        t = {**t, "median_s": float(est.full_task_estimate_s.median()), "max_s": float(est.full_task_estimate_s.max())}
    if t:
        tasks = lambda n: k_core * n * n_dr + n_primary * extra * n_dr
        rec_time = min(1.5 * t["max_s"], 23 * 3600 + 50 * 60)
        rec_mem = max(16, math.ceil(1.25 * t["max_gb"]))
        out += [f"- {t['tasks']} finished tasks: median {t['median_s']/60:.1f} min, longest {t['max_s']/3600:.2f} h",
                f"- peak memory: median {t['median_gb']:.2f} GB, largest {t['max_gb']:.2f} GB",
                f"- recommended Slurm: `--time={_hms(rec_time)}`, `--mem={rec_mem}G`"
                + ("  (**longest task exceeds 23:50 on its own: it will need several attempts**)"
                   if t["max_s"] > 23 * 3600 + 50 * 60 else "")]
        if n_core:
            ch = tasks(n_core) * t["median_s"] * cpus / 3600
            out.append(f"- Phase I at n_core = {n_core}: {tasks(n_core)} tasks x median time x {cpus} CPUs "
                       f"= about **{ch:,.0f} core-hours** (pilot datasets may not be typical; compare with the "
                       f"27 000 requested)")
    else:
        out.append("- no finished tasks yet")
    from qfront.campaign import resource_tables
    rt = resource_tables(r)
    if rt:
        out += ["", "### Time and memory per pipeline step", "",
                "```", rt["by_step"].to_string(), "```"]
        if "quantum_by_encoding_R" in rt:
            out += ["", "Quantum tuning, median wall seconds (rows: encoding; columns: R):", "",
                    "```", rt["quantum_by_encoding_R"].to_string(), "```",
                    "", "Quantum tuning, largest step peak memory in GB:", "",
                    "```", rt["quantum_peak_gb_by_encoding_R"].to_string(), "```"]
    text = "\n".join(out) + "\n"
    (r / "pilot_report.md").write_text(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("--cpus-per-task", type=int, default=8)
    p.add_argument("--datasets-core", type=int, default=26)
    a = p.parse_args(argv)
    print(report(a.name, cpus=a.cpus_per_task, k_core=a.datasets_core))


if __name__ == "__main__":
    main()
