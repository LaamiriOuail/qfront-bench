"""Stage-by-stage report (protocol section 6): every recorded metric, by the stage that produced it and the factors that
can change it there.

For each metric and level: the mean over datasets of the per-dataset means (over seeds and the other factors), its 95 %
t-interval over datasets (how far it generalises), and the pooled within-dataset standard deviation between seeds (how
much it moves when only the seed changes). One row per (stage, metric, grouping, level).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from qfront import selection

# stage -> [(rows, grouping factors, metrics)]
STAGES = {
    "L0 data and split": [("all", [], ["n_train", "n_val", "n_test", "duplicate_rows", "conflicting_label_groups",
                                       "missing_share", "positive_share", "train_pos_share", "val_pos_share",
                                       "test_pos_share"])],
    "L1 preprocessing": [("all", [], ["D_after_preprocess", "n_numeric_columns", "n_categorical_columns",
                                      "n_dropped_columns"])],
    "L2 dimensionality reduction": [("all", ["dr", "R"], ["trustworthiness", "continuity", "knn_overlap", "qnx_auc",
                                                          "lcmc_auc", "label_t", "label_c", "recon_error",
                                                          "retained_variance", "dr_seconds", "dr_cpu_s",
                                                          "dr_peak_rss_gb", "dr_n_iter", "dr_converged",
                                                          "dr_epochs_run", "dr_holdout_mse"])],
    "L3 scaling": [("all", ["dr", "R"], ["out_of_range_val", "out_of_range_test"])],
    "L4 encoding": [("quantum", ["encoding", "R"], ["n_qubits", "two_qubit_gates", "logical_depth", "expressibility",
                                                    "expressibility_tv", "expressibility_uniform",
                                                    "expressibility_uniform_tv", "entangling",
                                                    "identity_check_maxdev"])],
    "L5 kernel": [("kernels", ["side", "model", "encoding", "R"],
                   ["var_offdiag", "eff_rank", "kta", "eta_max", "negative_eigen_mass", "shots_needed", "cka_vs_rbf",
                    "g_vs_rbf", "frobenius_vs_rbf", "rbf_at_s_var_offdiag", "rbf_at_s_eta_max",
                    "poly2_at_s_var_offdiag", "poly2_at_s_eta_max", "twin_cka_vs_fqk", "twin_frobenius_vs_fqk",
                    "simulation_seconds"])],
    "L6 tuning": [("all", ["side", "model", "encoding"], ["val_ba", "train_val_gap", "val_test_gap", "n_support",
                                                          "n_iter", "n_tied_trials", "seconds"])],
    "L7 outcome": [("all", ["side", "model"], ["test_balanced_accuracy", "test_macro_f1", "test_roc_auc",
                                               "test_mcc"]),
                   ("all", ["side", "dr", "R"], ["test_balanced_accuracy"]),
                   ("quantum", ["encoding", "R"], ["test_balanced_accuracy"]),
                   ("quantum", ["dr", "encoding"], ["test_balanced_accuracy"])],
}
# per-DR records repeat on every row of a (dataset, seed, DR, R): one row each before averaging
ONCE_PER = {"L0 data and split": ["dataset", "seed"], "L1 preprocessing": ["dataset", "seed"],
            "L2 dimensionality reduction": ["dataset", "seed", "dr", "R"],
            "L3 scaling": ["dataset", "seed", "dr", "R"]}


def _prepare(rows: pd.DataFrame) -> pd.DataFrame:
    g = selection.ok_rows(rows).copy()
    g["encoding"] = g.encoding.fillna("-")
    if "train_balanced_accuracy" in g:
        g["train_val_gap"] = g.train_balanced_accuracy - g.val_ba
    g["val_test_gap"] = g.val_ba - g.test_balanced_accuracy
    return g


def summarise(g: pd.DataFrame, factors: list, metric: str) -> pd.DataFrame:
    v = g[["dataset", "seed"] + factors].assign(v=pd.to_numeric(g[metric], errors="coerce"))
    v = v.replace([np.inf, -np.inf], np.nan).dropna(subset=["v"])
    if v.empty:
        return pd.DataFrame()
    per_seed = v.groupby(factors + ["dataset", "seed"], dropna=False).v.mean().reset_index()
    per_ds = per_seed.groupby(factors + ["dataset"], dropna=False).v.agg(["mean", "var", "count"]).reset_index()
    out = []
    groups = per_ds.groupby(factors, dropna=False) if factors else [((), per_ds)]
    for key, x in groups:
        k, mean = len(x), float(x["mean"].mean())
        half = stats.t.ppf(0.975, k - 1) * x["mean"].std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
        w = x.dropna(subset=["var"])
        seed_sd = float(np.sqrt((w["var"] * (w["count"] - 1)).sum() / (w["count"] - 1).sum())) \
            if (w["count"] - 1).sum() > 0 else np.nan
        key = key if isinstance(key, tuple) else (key,)
        out.append({"level": ", ".join(f"{f}={a}" for f, a in zip(factors, key)) or "all", "mean": mean,
                    "ci_low": mean - half, "ci_high": mean + half, "sd_between_datasets": float(x["mean"].std(ddof=1)) if k > 1 else np.nan,
                    "sd_between_seeds": seed_sd, "n_datasets": k, "n_seeds": int(x["count"].max())})
    return pd.DataFrame(out)


def stage_tables(rows: pd.DataFrame) -> pd.DataFrame:
    g = _prepare(rows)
    out = []
    for stage, blocks in STAGES.items():
        for which, factors, metrics in blocks:
            sub = g
            if which == "quantum":
                sub = g[g.side == "quantum"]
            elif which == "kernels":
                sub = g[(g.side != "classical") | (g.model == "rbf_svm")]
            if stage in ONCE_PER:
                sub = sub.drop_duplicates(ONCE_PER[stage])
            for m in metrics:
                if m not in sub:
                    continue
                t = summarise(sub, factors, m)
                if len(t):
                    out.append(t.assign(stage=stage, metric=m, grouping=" x ".join(factors) or "all"))
    t = pd.concat(out, ignore_index=True)
    return t[["stage", "metric", "grouping"] + [c for c in t.columns if c not in ("stage", "metric", "grouping")]]


def gap_tables(rows: pd.DataFrame) -> pd.DataFrame:
    """The gap Delta by each condition: where it holds and where it does not (descriptive, section 7.3)."""
    g = selection.gaps(rows)
    out = []
    for factors in (["dataset"], ["dr"], ["R"], ["dr", "R"]):
        if factors == ["dataset"]:
            per = g.groupby(["dataset", "seed"]).delta.mean().reset_index()
            for d, x in per.groupby("dataset"):
                k = len(x)
                half = stats.t.ppf(0.975, k - 1) * x.delta.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
                out.append({"grouping": "dataset", "level": d, "mean": x.delta.mean(), "ci_low": x.delta.mean() - half,
                            "ci_high": x.delta.mean() + half, "n_seeds": k, "interval_over": "seeds"})
        else:
            t = summarise(g, factors, "delta")
            if len(t):
                out += t.assign(grouping=" x ".join(factors), interval_over="datasets").to_dict("records")
    return pd.DataFrame(out)[["grouping", "level", "mean", "ci_low", "ci_high", "n_seeds", "interval_over"]]
