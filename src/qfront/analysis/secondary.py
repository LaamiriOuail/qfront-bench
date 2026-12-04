"""Secondary and descriptive analyses (protocol sections 6, 7.3 and 7.6). None of them decides a hypothesis.

Per-cell tests over seeds reuse overlapping test rows (every seed re-splits the same data), so their p-values are
optimistic; they are descriptive.
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from qfront import selection
from qfront.selection import KEYS

# stage-local metrics correlated with the shared outcome (section 7.6, item 3); log g alone has a direction
PRESERVATION_METRICS = ["trustworthiness", "qnx_auc", "recon_error"]
QUANTUM_METRICS = ["log_g_vs_rbf", "expressibility", "entangling", "var_offdiag", "cka_vs_rbf"]
# added 2026-12-04 beside the pre-registered list: the KL expressibility is decided by the top histogram bin from
# 4 qubits on (metrics/expressivity), so the bounded total variation is correlated as well
EXTRA_QUANTUM_METRICS = ["expressibility_tv"]


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    i = np.flatnonzero(~np.isnan(p))
    if not len(i):
        return out
    order = i[np.argsort(p[i])]
    adj = p[order] * len(order) / np.arange(1, len(order) + 1)
    out[order] = np.minimum(np.minimum.accumulate(adj[::-1])[::-1], 1.0)
    return out


def _mean_ci(x: np.ndarray, level=0.95) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    if len(x) < 2:
        return float(x.mean()), np.nan, np.nan
    h = stats.t.ppf(1 - (1 - level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def per_cell_gaps(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, DR, R): mean Delta over seeds with a 95 % CI and a one-sided Wilcoxon test of Q > C*, adjusted
    by BH-FDR over all cells."""
    g = selection.gaps(rows)
    out = []
    for (d, dr, R), x in g.groupby(["dataset", "dr", "R"]):
        v = x.delta.to_numpy()
        mean, lo, hi = _mean_ci(v)
        p = np.nan
        if len(v) > 1 and np.any(v != 0):
            p = float(stats.wilcoxon(v, alternative="greater", zero_method="pratt").pvalue)
        out.append({"dataset": d, "dr": dr, "R": R, "n_seeds": len(v), "mean_delta": mean, "ci_low": lo,
                    "ci_high": hi, "p_wilcoxon_greater": p})
    t = pd.DataFrame(out)
    if len(t):
        t["p_bh"] = bh(t.p_wilcoxon_greater.to_numpy())
    return t


def mcnemar(rows: pd.DataFrame, campaign) -> pd.DataFrame:
    """Per (dataset, seed, DR, R): exact McNemar test on the shared test set between the selected quantum and the
    selected classical model (section 7.3; the first of any tied options, recorded in n_tied)."""
    ok = selection.ok_rows(rows)
    out = []
    for key, g in ok.groupby(KEYS):
        pick = {}
        for side in ("quantum", "classical"):
            s = g[g.side == side]
            if s.empty:
                break
            top = s[s.val_ba >= s.val_ba.max() - selection.TIE_TOL].sort_values(["model", "encoding"])
            r = top.iloc[0]
            name = f"{r.encoding}_{r.model}" if side == "quantum" else r.model
            pick[side] = (name, len(top))
        if len(pick) < 2:
            continue
        d = campaign / "results" / f"{key[0]}__s{key[1]}__{key[2]}"
        p_file, f_file = d / f"R{key[3]}_predictions.npz", d / f"R{key[3]}_features.npz"
        if not (p_file.exists() and f_file.exists()):
            continue
        with np.load(p_file) as P, np.load(f_file) as F:
            y = F["y_test"]
            a, b = P[f"{pick['quantum'][0]}__pred"] == y, P[f"{pick['classical'][0]}__pred"] == y
        n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
        p = float(stats.binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0
        out.append({**dict(zip(KEYS, key)), "quantum": pick["quantum"][0], "classical": pick["classical"][0],
                    "n_tied_quantum": pick["quantum"][1], "n_tied_classical": pick["classical"][1],
                    "only_quantum_right": n10, "only_classical_right": n01, "p_mcnemar": p})
    return pd.DataFrame(out)


def bayesian_signed_rank(z, rope: float, s: float = 0.5, samples: int = 20000, seed: int = 0) -> dict:
    """Bayesian signed-rank test with a region of practical equivalence (Benavoli et al. 2017, LR155, eqs. 9 and 11;
    prior strength s = 0.5 at z0 = 0). z: one difference per dataset. Returns the posterior probability that each of
    the three regions holds the most mass."""
    z = np.r_[0.0, np.asarray(z, float)]
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.r_[s, np.ones(len(z) - 1)], samples)
    pair = z[:, None] + z[None, :]
    left, right = (pair < -2 * rope).astype(float), (pair > 2 * rope).astype(float)
    tl = np.einsum("ni,ij,nj->n", w, left, w, optimize=True)
    tr = np.einsum("ni,ij,nj->n", w, right, w, optimize=True)
    theta = np.stack([tl, 1 - tl - tr, tr], 1)
    share = np.bincount(theta.argmax(1), minlength=3) / samples
    return {"p_classical_better": float(share[0]), "p_equivalent": float(share[1]), "p_quantum_better": float(share[2]),
            "rope": rope, "n_datasets": len(z) - 1}


def cell_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per quantum cell (dataset, DR, R, encoding, model): means over seeds of the test score, of its gap to C* of the
    same (dataset, seed, DR, R), and of the stage metrics."""
    ok = selection.ok_rows(rows)
    c = selection.selected(rows, "classical").test.rename("c_star")
    q = ok[ok.side == "quantum"].join(c, on=KEYS)
    q["delta"] = 100 * (q.test_balanced_accuracy - q.c_star)
    for col in [x for x in q.columns if x.startswith("g_vs_rbf")]:
        q[f"log_{col}"] = np.log(q[col].astype(float).clip(lower=1e-12))
    cols = ["test_balanced_accuracy", "delta"] + [m for m in PRESERVATION_METRICS + QUANTUM_METRICS if m in q] + \
           [m for m in EXTRA_QUANTUM_METRICS if m in q] + \
           [x for x in q.columns if x.startswith("log_g_vs_rbf_ridge")]
    q[cols] = q[cols].apply(pd.to_numeric, errors="coerce")
    return q.groupby(["dataset", "dr", "R", "encoding", "model"])[cols].mean().reset_index()


def _within_slope(x: np.ndarray, y: np.ndarray, group: np.ndarray) -> tuple[float, str]:
    """Slope of outcome ~ metric with a dataset effect: the mixed model when statsmodels is there and the fit
    converges, else the fixed-effect (dataset-demeaned) slope."""
    try:
        import statsmodels.formula.api as smf

        d = pd.DataFrame({"x": x, "y": y, "g": group})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm("y ~ x", d, groups="g").fit(reml=True)
        if fit.converged:
            return float(fit.params["x"]), "mixed model"
    except ImportError:
        pass
    except Exception:                       # a singular fit falls back to the within-dataset slope
        pass
    d = pd.DataFrame({"x": x, "y": y, "g": group})
    d[["x", "y"]] -= d.groupby("g")[["x", "y"]].transform("mean")
    v = float((d.x**2).sum())
    return (float((d.x * d.y).sum() / v) if v > 0 else np.nan), "within-dataset slope"


def stage_to_outcome(rows: pd.DataFrame) -> pd.DataFrame:
    """Section 7.6 item 3 (and the section 7.3 mechanistic prediction): Spearman correlation and slope of each
    stage-local metric against the per-cell mean gap and the per-cell mean score. log g is pre-registered (positive
    with the gap); the others are exploratory and BH-adjusted among themselves."""
    t = cell_table(rows)
    metrics = [m for m in PRESERVATION_METRICS + QUANTUM_METRICS if m in t] + \
              [m for m in EXTRA_QUANTUM_METRICS if m in t] + \
              [m for m in t.columns if m.startswith("log_g_vs_rbf_ridge")]
    out = []
    for m in metrics:
        for outcome in ("delta", "test_balanced_accuracy"):
            x = t[[m, outcome, "dataset"]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(x) < 3 or x[m].nunique() < 2 or x[outcome].nunique() < 2:
                continue
            rho, p = stats.spearmanr(x[m], x[outcome])
            slope, how = _within_slope(x[m].to_numpy(), x[outcome].to_numpy(), x.dataset.to_numpy())
            pre = m == "log_g_vs_rbf" and outcome == "delta"
            out.append({"metric": m, "outcome": outcome, "spearman": float(rho), "p": float(p), "slope": slope,
                        "slope_method": how, "cells": len(x),
                        "status": "pre-registered (section 7.3)" if pre else
                        ("ridge sensitivity" if m.startswith("log_g_vs_rbf_ridge") else
                         ("added 2026-12-04" if m in EXTRA_QUANTUM_METRICS else "exploratory"))})
    t = pd.DataFrame(out)
    if len(t):
        ex = t.status == "exploratory"
        t.loc[ex, "p_bh"] = bh(t.loc[ex, "p"].to_numpy())
    return t


def friedman_nemenyi(rows: pd.DataFrame, factor: str, side: str = "quantum", R=None, alpha: float = 0.05) -> dict:
    """Section 7.6 item 1: levels of `factor` ranked within each dataset by mean test balanced accuracy; Friedman test
    and the Nemenyi critical difference (Demsar 2006, LR154)."""
    g = selection.ok_rows(rows)
    g = g[g.side == side]
    if R is not None:
        g = g[g.R == R]
    col = "model" if factor == "classical" else factor
    m = g.groupby(["dataset", col]).test_balanced_accuracy.mean().unstack(col).dropna()
    N, k = m.shape
    out = {"factor": factor, "side": side, "R": R, "n_datasets": N, "levels": k, "p_friedman": np.nan,
           "critical_difference": np.nan, "ranks": {}}
    if N < 2 or k < 2:
        return out
    ranks = m.rank(axis=1, ascending=False).mean().sort_values()
    out["ranks"] = {str(a): float(b) for a, b in ranks.items()}
    if k >= 3:
        out["p_friedman"] = float(stats.friedmanchisquare(*[m[c] for c in m.columns]).pvalue)
    else:
        out["p_friedman"] = float(stats.wilcoxon(m.iloc[:, 0], m.iloc[:, 1]).pvalue) if (m.iloc[:, 0] != m.iloc[:, 1]).any() else 1.0
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    out["critical_difference"] = float(q * np.sqrt(k * (k + 1) / (6 * N)))
    return out


def rankings(rows: pd.DataFrame) -> pd.DataFrame:
    """All factor rankings of section 7.6 item 1: pooled and at each R."""
    wanted = [(f, "quantum") for f in ("dr", "R", "encoding", "model")] + [("classical", "classical")]
    out = []
    for factor, side in wanted:
        for R in [None] + ([] if factor == "R" else sorted(rows.R.unique())):
            r = friedman_nemenyi(rows, factor, side, R)
            for level, rank in r["ranks"].items():
                best = min(r["ranks"].values())
                out.append({"factor": factor, "R": "all" if R is None else int(R), "level": level, "mean_rank": rank,
                            "separated_from_best": bool(rank - best > r["critical_difference"]),
                            "critical_difference": r["critical_difference"], "p_friedman": r["p_friedman"],
                            "n_datasets": r["n_datasets"]})
    return pd.DataFrame(out)


def _front(cost: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Points not dominated by another (no worse on both, better on one)."""
    keep = np.ones(len(cost), bool)
    for i in range(len(cost)):
        keep[i] = not np.any((cost <= cost[i]) & (score >= score[i]) & ((cost < cost[i]) | (score > score[i])))
    return keep


def pareto(rows: pd.DataFrame) -> pd.DataFrame:
    """Section 7.6 item 2: per cell, mean test balanced accuracy against quantum resources (qubits x logical two-qubit
    gates) and against measured core-hours, per dataset and pooled; non-dominated cells are marked. Core-hours of a
    model: its own fitting time plus its share of the state simulation, times the allocated CPUs."""
    g = selection.ok_rows(rows)
    g = g[g.side.isin(["quantum", "classical"])].copy()
    sim = g.get("simulation_seconds", pd.Series(0.0, index=g.index)).fillna(0.0)
    g["core_hours"] = (g.seconds + sim) * g.allocated_cpus / 3600
    g["resources"] = g.get("n_qubits", 0) * g.get("two_qubit_gates", pd.Series(0, index=g.index)).fillna(0)
    g["encoding"] = g.encoding.fillna("-")
    cell = ["side", "dr", "R", "encoding", "model"]
    per_ds = g.groupby(["dataset"] + cell)[["test_balanced_accuracy", "core_hours", "resources"]].mean().reset_index()
    pooled = per_ds.groupby(cell)[["test_balanced_accuracy", "core_hours", "resources"]].mean().reset_index()
    out = []
    for name, t in [("pooled", pooled)] + [(d, x) for d, x in per_ds.groupby("dataset")]:
        for axis, sub in (("resources", t[t.side == "quantum"]), ("core_hours", t)):
            front = sub[_front(sub[axis].to_numpy(), sub.test_balanced_accuracy.to_numpy())]
            out.append(front.assign(scope=name, cost_axis=axis))
    return pd.concat(out, ignore_index=True)[["scope", "cost_axis"] + cell +
                                             ["test_balanced_accuracy", "core_hours", "resources"]]


def stability(rows: pd.DataFrame) -> pd.DataFrame:
    """Section 6 class St: mean pairwise Kendall tau, between seeds, of each factor's ordering of its levels."""
    q = selection.ok_rows(rows)
    q = q[q.side == "quantum"]
    out = []
    for factor in ("dr", "R", "encoding", "model"):
        for d, g in q.groupby("dataset"):
            m = g.groupby(["seed", factor]).test_balanced_accuracy.mean().unstack(factor).dropna(axis=1)
            if len(m) < 2 or m.shape[1] < 2:
                continue
            taus = [stats.kendalltau(m.iloc[a], m.iloc[b]).statistic for a, b in combinations(range(len(m)), 2)]
            out.append({"factor": factor, "dataset": d, "n_seeds": len(m), "levels": m.shape[1],
                        "mean_kendall_tau": float(np.nanmean(taus)) if np.any(~np.isnan(taus)) else np.nan})
    return pd.DataFrame(out)
