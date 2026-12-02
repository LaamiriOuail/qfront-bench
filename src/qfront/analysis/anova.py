"""Balanced variance decomposition of the core block (protocol sections 7.2 and 7.4).

Y has shape (datasets, seeds, DR, R, encoding, quantum model) and holds test balanced accuracy. Model: the four
design factors with all interactions up to 3-way (the 4-way is pooled into the residual), Dataset, Dataset x each main
effect, Dataset x DR x R (the error term of H4, decision D2) and Seed(Dataset). The design is complete and balanced, so
the sums of squares are orthogonal and computed directly from centred marginal means.

omega squared of a term T (decision D1):
    omega2_within = (SS_T - df_T MS_err) / (SS_within + MS_res)     primary
    omega2_total  = (SS_T - df_T MS_err) / (SS_total + MS_res)      reported beside it
SS_within = SS_total - SS_Dataset - SS_Seed(Dataset): the variation among pipelines inside one (dataset, seed).
MS_err is the mean square of Dataset x T where the model has that term (the four main effects and DR x R), because the
datasets are the units a claim must generalise over; otherwise it is the residual mean square. With the residual in its
place, a factor with more levels gains share from Dataset x factor noise alone.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

FACTORS = ("DR", "R", "Enc", "QModel")


def _name(axes) -> str:
    return " x ".join(axes)


def _ss(M: np.ndarray, axes: tuple, weight: float) -> tuple[float, int]:
    """Sum of squares and df of the interaction of `axes` of the table M of seed means (axis 0 = dataset)."""
    other = tuple(i for i in range(M.ndim) if i not in axes)
    c = M.mean(axis=other, keepdims=True) if other else M
    for i in axes:
        c = c - c.mean(axis=i, keepdims=True)
    n_other = np.prod([M.shape[i] for i in other]) if other else 1
    return float(weight * n_other * (c**2).sum()), int(np.prod([M.shape[i] - 1 for i in axes]))


def model_terms(factors=FACTORS) -> list[tuple]:
    """Fixed terms as tuples of table axes (axis 0 = dataset, 1.. = the design factors)."""
    k = len(factors)
    fixed = [c for r in range(1, min(3, k) + 1) for c in combinations(range(1, k + 1), r)]
    random = [(0,)] + [(0, i) for i in range(1, k + 1)]
    if k >= 2:
        random.append((0, 1, 2))
    return fixed + random


def sums_of_squares(Y: np.ndarray, factors=FACTORS) -> dict:
    """{term: (SS, df)} for the model above, with "Seed(Dataset)", "Residual" and "Total"."""
    Y = np.asarray(Y, float)
    if Y.ndim != len(factors) + 2:
        raise ValueError(f"Y needs axes (dataset, seed, {', '.join(factors)})")
    if np.isnan(Y).any():
        raise ValueError("the design is not complete: Y holds missing cells")
    n_d, n_s = Y.shape[:2]
    labels = ("Dataset",) + tuple(factors)
    M = Y.mean(axis=1)
    rows = {}
    for axes in model_terms(factors):
        rows[_name([labels[i] for i in axes])] = _ss(M, axes, n_s)
    ds = Y.reshape(n_d, n_s, -1).mean(axis=2)                       # (dataset, seed)
    n_cells = Y.size // (n_d * n_s)
    rows["Seed(Dataset)"] = (float(n_cells * ((ds - ds.mean(axis=1, keepdims=True)) ** 2).sum()), n_d * (n_s - 1))
    total = float(((Y - Y.mean()) ** 2).sum())
    df_total = Y.size - 1
    rows["Residual"] = (total - sum(v[0] for v in rows.values()), df_total - sum(v[1] for v in rows.values()))
    rows["Total"] = (total, df_total)
    return rows


def decompose(Y: np.ndarray, factors=FACTORS) -> pd.DataFrame:
    """ANOVA table indexed by term: SS, df, MS, share of SS_total."""
    t = pd.DataFrame.from_dict(sums_of_squares(Y, factors), orient="index", columns=["SS", "df"])
    t["MS"] = t.SS / t.df.where(t.df > 0)
    t["share"] = t.SS / t.SS["Total"] if t.SS["Total"] > 0 else np.nan
    return t


def omega2_terms(ss: dict, terms=None) -> dict:
    """omega squared of the named design terms (default: all) from sums_of_squares()."""
    ms_res = ss["Residual"][0] / ss["Residual"][1]
    total = ss["Total"][0]
    within = total - ss["Dataset"][0] - ss["Seed(Dataset)"][0]
    if terms is None:
        terms = [t for t in ss if t not in ("Residual", "Total", "Seed(Dataset)") and not t.startswith("Dataset")]
    out = {}
    for term in terms:
        SS, df = ss[term]
        err = f"Dataset x {term}" if f"Dataset x {term}" in ss else "Residual"
        ms_err = ss[err][0] / ss[err][1] if ss[err][1] > 0 else ms_res
        out[term] = {"omega2_within": (SS - df * ms_err) / (within + ms_res),
                     "omega2_total": (SS - df * ms_err) / (total + ms_res),
                     "omega2_within_residual_error": (SS - df * ms_res) / (within + ms_res), "error_term": err}
    return out


def omega2(Y: np.ndarray, factors=FACTORS) -> pd.DataFrame:
    """omega squared of every design term (within and total), with the error term described in the module docstring."""
    return pd.DataFrame.from_dict(omega2_terms(sums_of_squares(Y, factors)), orient="index")


def interaction_test(Y: np.ndarray, factors=FACTORS, term=("DR", "R")) -> dict:
    """F test of a two-factor interaction against Dataset x that interaction (decision D2), with the
    Greenhouse-Geisser correction for unequal variances among the contrasts."""
    from scipy import stats

    t = decompose(Y, factors)
    name = _name(term)
    err = f"Dataset x {name}"
    if err not in t.index:
        raise ValueError(f"the model has no {err} term")
    F = t.MS[name] / t.MS[err]
    df1, df2 = int(t.df[name]), int(t.df[err])
    axes = tuple(2 + factors.index(f) for f in term)
    M = np.asarray(Y, float).mean(axis=(1,) + tuple(i for i in range(2, Y.ndim) if i not in axes))
    for i in range(1, M.ndim):
        M = M - M.mean(axis=i, keepdims=True)                       # per dataset: its interaction contrasts
    V = M.reshape(len(M), -1)
    V = V - V.mean(axis=0)
    S = V @ V.T                                                     # same non-zero spectrum as V'V
    eps = float(min(1.0, max(np.trace(S) ** 2 / (df1 * (S * S).sum()), 1 / df1)))
    return {"term": name, "F": float(F), "df1": df1, "df2": df2, "p": float(stats.f.sf(F, df1, df2)),
            "gg_epsilon": eps, "p_gg": float(stats.f.sf(F, eps * df1, eps * df2))}


def resample(Y: np.ndarray, rng, datasets: bool = True) -> np.ndarray:
    """One bootstrap replicate: datasets with replacement (unless `datasets` is False), then seeds within each."""
    n_d, n_s = Y.shape[:2]
    if datasets:
        Y = Y[rng.integers(0, n_d, n_d)]
    pick = rng.integers(0, n_s, (n_d, n_s))
    return np.take_along_axis(Y, pick.reshape((n_d, n_s) + (1,) * (Y.ndim - 2)), axis=1)


def omega2_difference(Y: np.ndarray, factors=FACTORS, a="DR", b="Enc", column="omega2_within") -> float:
    o = omega2_terms(sums_of_squares(Y, factors), (a, b))
    return float(o[a][column] - o[b][column])


def bootstrap(Y: np.ndarray, stat, B: int = 2000, seed: int = 0, datasets: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([stat(resample(Y, rng, datasets)) for _ in range(B)])


def jackknife_p(pseudo: np.ndarray) -> float:
    """One-sided p-value of H0: parameter <= 0 from jackknife pseudo-values."""
    from scipy.stats import t as student

    n = len(pseudo)
    se = max(float(pseudo.std(ddof=1) / np.sqrt(n)), 1e-15)
    return float(student.sf(pseudo.mean() / se, n - 1))


def jackknife(Y: np.ndarray, stat) -> dict:
    """Delete-one-dataset jackknife of a statistic: bias-corrected estimate, 95 % t-interval and one-sided p-value of
    H0: parameter <= 0, with datasets - 1 degrees of freedom."""
    from scipy.stats import t as student

    n = len(Y)
    full = stat(Y)
    pseudo = np.array([n * full - (n - 1) * stat(np.delete(Y, i, axis=0)) for i in range(n)])
    mean, se = float(pseudo.mean()), max(float(pseudo.std(ddof=1) / np.sqrt(n)), 1e-15)
    half = student.ppf(0.975, n - 1) * se
    return {"estimate": float(full), "corrected": mean, "low": mean - half, "high": mean + half,
            "p": jackknife_p(pseudo)}


def interval(estimate: float, reps: np.ndarray, method: str = "percentile", level: float = 0.95) -> dict:
    """Two-sided interval and one-sided p-value of H0: parameter <= 0 from bootstrap replicates.
    percentile   quantiles of the replicates (the interval of protocol v0.11)
    bc           bias-corrected percentile: shifts the quantiles by the replicates' median bias
    basic        reflected quantiles, 2 x estimate - quantiles
    All three are compared in analysis/calibrate.py; none decides a hypothesis."""
    from scipy.stats import norm

    B = len(reps)
    q = np.array([(1 - level) / 2, 1 - (1 - level) / 2])
    if method == "percentile":
        lo, hi = np.quantile(reps, q)
        p = (1 + np.sum(reps <= 0)) / (B + 1)
    elif method == "basic":
        lo, hi = 2 * estimate - np.quantile(reps, q[::-1])
        p = (1 + np.sum(2 * estimate - reps <= 0)) / (B + 1)
    elif method == "bc":
        z0 = norm.ppf((np.sum(reps < estimate) + 0.5) / (B + 1))
        lo, hi = np.quantile(reps, norm.cdf(2 * z0 + norm.ppf(q)))
        at_zero = (np.sum(reps <= 0) + 0.5) / (B + 1)               # H0 boundary mapped through the same correction
        p = norm.cdf(norm.ppf(at_zero) - 2 * z0)
    else:
        raise ValueError(method)
    return {"estimate": float(estimate), "low": float(lo), "high": float(hi), "p": float(min(max(p, 1 / (B + 1)), 1.0))}
