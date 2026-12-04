"""The three confirmatory tests H1, H3 and H4 and their Holm adjustment (protocol sections 7.2-7.5, with the v0.12
rules D1-D5)."""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from qfront import selection
from qfront.analysis import anova

ALPHA = 0.05
DELTA = 1.0                                     # points of balanced accuracy (decision 22)
SENSITIVITY_DELTAS = (0.5, 2.0)
OMEGA2_H4 = 0.01                                # section 1
NEAR_CHANCE = 0.55                              # section 7.3
DEFECT_FAMILY = ("jm1", "kc1", "kc2", "pc1", "pc3", "pc4")
V10_DR = ("pca", "kernel_pca", "fastica", "nca", "umap", "autoencoder")


def holm(p: dict) -> dict:
    """Holm step-down adjusted p-values."""
    order = sorted(p, key=p.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        out[k] = running
    return out


# ---------- H1 ----------
def h1(Y: np.ndarray, factors=anova.FACTORS, B: int = 0, seed: int = 0) -> dict:
    """omega2(DR) - omega2(Enc), tested by the delete-one-dataset jackknife (decision D2): chosen by simulation, where
    the bootstrap rules rejected true null hypotheses in up to 14 % of cases at alpha = 0.05
    (analysis/calibrate.py). `estimate` is the jackknife bias-corrected value, the centre of `low`/`high`; `plug_in`
    is the full-sample value. With B > 0, section 7.2's two bootstraps are reported beside it, for every omega squared
    and for the difference, as percentile intervals: two-stage (datasets, then seeds; generalises) and seeds-only
    (these datasets)."""
    stat = lambda Z: anova.omega2_difference(Z, factors)
    j = anova.jackknife(Y, stat)
    out = {"estimate": j["corrected"], "plug_in": j["estimate"], "low": j["low"], "high": j["high"], "p": j["p"],
           "omega2": anova.omega2(Y, factors), "anova": anova.decompose(Y, factors),
           "n_datasets": Y.shape[0], "n_seeds": Y.shape[1]}
    if B:
        terms = list(out["omega2"].index)

        def every(Z):                                       # omega squared of every term, then the H1 difference
            o = anova.omega2_terms(anova.sums_of_squares(Z, factors), terms)
            return np.array([o[t]["omega2_within"] for t in terms]
                            + [o["DR"]["omega2_within"] - o["Enc"]["omega2_within"]])

        for k, (name, resample_datasets) in enumerate((("two_stage", True), ("seeds_only", False))):
            reps = anova.bootstrap(Y, every, B, seed + k, datasets=resample_datasets)
            out[name] = anova.interval(j["corrected"], reps[:, -1], "percentile")
            low, high = np.quantile(reps[:, :-1], [0.025, 0.975], axis=0)
            out["omega2"][f"{name}_low"], out["omega2"][f"{name}_high"] = low, high
    return out


def fanova_shares(Y: np.ndarray, factors=anova.FACTORS) -> pd.Series:
    """Functional-ANOVA split of the cell-mean table (Hutter et al. 2014 as cited in section 7.2): the share of each
    term in the variance of the mean over datasets and seeds. Pass the table of the primary specification (logit
    scale, software-defect family merged) so that the shares are comparable with the primary ANOVA."""
    M = Y.mean(axis=(0, 1))
    total = ((M - M.mean()) ** 2).sum()
    out = {}
    for r in range(1, M.ndim + 1):
        for axes in combinations(range(M.ndim), r):
            ss, _ = anova._ss(M, axes, 1.0)
            out[" x ".join(factors[i] for i in axes)] = ss / total
    return pd.Series(out, name="share_of_cell_mean_variance")


def h1_sensitivities(Y: np.ndarray, levels: dict, datasets: list) -> pd.DataFrame:
    """Section 7.2 robustness: the same difference under each pre-registered variation, each applied to the primary
    specification (logit scale, software-defect family merged; v0.14), so every row is comparable with the primary
    estimate. `levels` maps factor names to the level lists of Y's axes."""
    factors = anova.FACTORS
    dr, enc = list(levels["DR"]), list(levels["Enc"])
    base, _ = merge_family(Y, datasets)
    base = logit_scale(base)
    variants = {"software-defect family not merged": logit_scale(Y)}          # section 7.3
    sim = [i for i, e in enumerate(enc) if e in selection.SIMULATED_ENCODINGS]
    if 1 < len(sim) < len(enc):
        variants["simulated encodings only"] = base[:, :, :, :, sim]
    no_rp = [i for i, d in enumerate(dr) if d != "random_projection"]
    if 1 < len(no_rp) < len(dr):
        variants["without random projection"] = base[:, :, no_rp]
    v10 = [i for i, d in enumerate(dr) if d in V10_DR]
    if 1 < len(v10) < len(dr):
        variants["the six v0.10 DR arms"] = base[:, :, v10]
    rows = []
    for name, Z in variants.items():
        r = h1(Z, factors)
        rows.append({"variant": name, "estimate": r["estimate"], "low": r["low"], "high": r["high"], "p": r["p"]})
    return pd.DataFrame(rows)


def h1_per_dataset(Y: np.ndarray, datasets: list, factors=anova.FACTORS) -> pd.DataFrame:
    """The decomposition within each dataset, its seeds taking the place of the datasets (section 7.2), on the logit
    scale of the primary H1 decision (v0.14)."""
    rows = []
    for i, d in enumerate(datasets):
        Z = logit_scale(Y[i])[:, None]                              # (seed, 1, factors...)
        o = anova.omega2_terms(anova.sums_of_squares(Z, factors), ("DR", "Enc"))
        rows.append({"dataset": d, "omega2_DR": o["DR"]["omega2_within"], "omega2_Enc": o["Enc"]["omega2_within"]})
    return pd.DataFrame(rows)


# ---------- H3 ----------
def dataset_means(gaps: pd.DataFrame, merge_family: bool = False) -> pd.Series:
    """Mean Delta per dataset: over the seeds' means, which are means over cells."""
    m = gaps.groupby(["dataset", "seed"]).delta.mean().groupby("dataset").mean()
    if merge_family:
        fam = m.index.isin(DEFECT_FAMILY)
        if fam.sum() > 1:
            m = pd.concat([m[~fam], pd.Series({"software-defect family": m[fam].mean()})])
    return m


def tost(means: pd.Series, delta: float = DELTA, level_alpha: float = ALPHA) -> dict:
    """The t-interval over dataset means (section 7.3) with both one-sided tests against +/- delta."""
    k = len(means)
    if k < 2:
        return {"mean": float(means.mean()) if k else np.nan, "n_datasets": k, "p_below_delta": np.nan,
                "p_above_minus_delta": np.nan, "ci90_low": np.nan, "ci90_high": np.nan, "adj_low": np.nan,
                "adj_high": np.nan, "se": np.nan, "df": k - 1}
    mean, se, df = float(means.mean()), float(means.std(ddof=1) / np.sqrt(k)), k - 1
    se = max(se, 1e-12)
    half = stats.t.ppf(0.95, df) * se
    adj = stats.t.ppf(1 - level_alpha, df) * se
    return {"mean": mean, "se": se, "df": df, "n_datasets": k,
            "p_below_delta": float(stats.t.cdf((mean - delta) / se, df)),          # H0: mean >= delta
            "p_above_minus_delta": float(stats.t.sf((mean + delta) / se, df)),     # H0: mean <= -delta
            "ci90_low": mean - half, "ci90_high": mean + half, "adj_low": mean - adj, "adj_high": mean + adj}


def classify(t: dict, delta: float, supported: bool) -> str:
    """Label of an H3 result (decision D3). `supported` is the outcome of the confirmatory test mean < +delta."""
    lo, hi = t["ci90_low"], t["ci90_high"]
    if np.isnan(lo):
        return "not testable"
    if supported:
        if lo > -delta:
            return "equivalent (H3 supported)"
        if hi < -delta:
            return "classical better (H3 supported)"
        return "no quantum gain beyond delta; direction undetermined (H3 supported)"
    if lo > delta:
        return "quantum gain (H3 rejected; run the attribution audit)"
    return "inconclusive"


def merge_family(Y: np.ndarray, datasets: list) -> tuple[np.ndarray, list]:
    """Protocol v0.14 (validated by simulation): the related software-defect datasets are one unit in the primary
    analysis. Their tables are averaged into one extra dataset, named "software-defect family"."""
    fam = [i for i, d in enumerate(datasets) if d in DEFECT_FAMILY]
    if len(fam) < 2:
        return Y, list(datasets)
    rest = [i for i in range(len(datasets)) if i not in fam]
    return (np.concatenate([Y[rest], Y[fam].mean(axis=0, keepdims=True)]),
            [datasets[i] for i in rest] + ["software-defect family"])


def logit_scale(Y: np.ndarray) -> np.ndarray:
    """logit of balanced accuracy, the scale of the H1 decision (protocol v0.14)."""
    Z = np.clip(Y, 1e-3, 1 - 1e-3)
    return np.log(Z / (1 - Z))


def h3(rows: pd.DataFrame, seeds: list, delta: float = DELTA, encodings=None, merge_family: bool = True,
       near_chance: float | None = None) -> dict:
    """rows: quantum and classical rows (complete cells, or imputed)."""
    g = selection.gaps(rows[rows.seed.isin(seeds)], encodings)
    if near_chance is not None and len(g):
        keep = g.groupby(["dataset", "dr", "R"]).c_val.transform("mean") >= near_chance
        g = g[keep]
    means = dataset_means(g, merge_family) if len(g) else pd.Series(dtype=float)
    t = tost(means, delta)
    return {**t, "delta": delta, "p": t["p_below_delta"], "n_cells": len(g), "dataset_means": means,
            "p_tost": np.nanmax([t["p_below_delta"], t["p_above_minus_delta"]]) if len(means) > 1 else np.nan}


def h3_n_train(rows: pd.DataFrame, seeds: list, delta: float = DELTA, reference: int = 1000) -> dict:
    """Section 5: N_train as a covariate. Dataset mean gap regressed on the training-set size; the intercept is the
    gap at N_train = `reference`, with its t-interval (df = datasets - 2).

    The regression uses the datasets themselves, not the merged family unit of the primary test: a merged unit has no
    single training-set size (jm1 trains on 1 000 rows, kc2 on about 300), so the merge does not apply to a covariate
    defined per dataset. `n_train` is averaged over the analysed seeds only."""
    r = h3(rows, seeds, delta, merge_family=False)
    m = r["dataset_means"]
    nan = {**r, "mean": np.nan, "ci90_low": np.nan, "ci90_high": np.nan, "p": np.nan, "p_tost": np.nan,
           "slope_per_1000_rows": np.nan}
    if "n_train" not in rows or len(m) < 3:
        return nan
    n = rows[rows.seed.isin(seeds)].groupby("dataset").n_train.mean().reindex(m.index)
    keep = n.notna() & m.notna()                       # a dataset without a training size cannot enter the regression
    m, n = m[keep], n[keep]
    if len(m) < 3 or n.nunique() < 2:
        return nan
    X = np.column_stack([np.ones(len(m)), (n.to_numpy(float) - reference) / 1000])
    beta = np.linalg.lstsq(X, m.to_numpy(float), rcond=None)[0]
    df = len(m) - 2
    res = m.to_numpy(float) - X @ beta
    se = max(float(np.sqrt((res @ res) / df * np.linalg.inv(X.T @ X)[0, 0])), 1e-12)
    half = stats.t.ppf(0.95, df) * se
    p = float(stats.t.cdf((beta[0] - delta) / se, df))
    return {**r, "mean": float(beta[0]), "se": se, "df": df, "ci90_low": float(beta[0] - half),
            "ci90_high": float(beta[0] + half), "p": p,
            "p_tost": max(p, float(stats.t.sf((beta[0] + delta) / se, df))), "slope_per_1000_rows": float(beta[1])}


def h3_sensitivities(complete: pd.DataFrame, imputed: pd.DataFrame, seeds: list) -> pd.DataFrame:
    sim = selection.SIMULATED_ENCODINGS
    variants = {"primary": (complete, {}),
                "software-defect datasets not merged": (complete, {"merge_family": False}),
                **{f"delta = {d}": (complete, {"delta": d}) for d in SENSITIVITY_DELTAS},
                "Delta_sim (simulated encodings only)": (complete, {"encodings": sim}),
                f"cells with classical validation BA >= {NEAR_CHANCE}": (complete, {"near_chance": NEAR_CHANCE}),
                "failed cells imputed at chance": (imputed, {})}
    results = [(name, h3(rows, seeds, **kw)) for name, (rows, kw) in variants.items()]
    results.append(("N_train as a covariate (gap at 1 000 rows, datasets not merged)", h3_n_train(complete, seeds)))
    out = []
    for name, r in results:
        out.append({"variant": name, **{k: r[k] for k in ("delta", "mean", "ci90_low", "ci90_high", "p", "p_tost",
                                                          "n_datasets", "n_cells")},
                    "label": classify(r, r["delta"], bool(r["p"] <= ALPHA))})
    return pd.DataFrame(out)


def mixed_model(rows: pd.DataFrame, seeds: list) -> dict:
    """Confirmation of section 7.3: Delta ~ 1 + (1 | dataset) + (1 | dataset:seed), by REML. statsmodels has no
    Kenward-Roger degrees of freedom; in this balanced design the intercept's t-test equals the primary interval."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return {"available": False, "reason": "statsmodels is not installed (pip install -e '.[analysis]')"}
    g = selection.gaps(rows[rows.seed.isin(seeds)])
    if g.dataset.nunique() < 2:
        return {"available": False, "reason": "fewer than 2 datasets"}
    try:
        with warnings.catch_warnings():                    # convergence is reported in the result instead
            warnings.simplefilter("ignore")
            # re_formula keeps the dataset intercept, which statsmodels drops when only vc_formula is given
            fit = smf.mixedlm("delta ~ 1", g, groups="dataset", re_formula="1",
                              vc_formula={"seed": "0 + C(seed)"}).fit(reml=True)
    except Exception as e:
        return {"available": False, "reason": f"{type(e).__name__}: {e}"}
    return {"available": True, "converged": bool(fit.converged), "intercept": float(fit.params["Intercept"]),
            "se": float(fit.bse["Intercept"])}


# ---------- H4 ----------
def rank_changes(Y: np.ndarray, datasets: list, dr: list, R: list, level: float = 0.95) -> pd.DataFrame:
    """Per dataset: pairs of R levels whose top DR arm differs by more than the seed-level interval, in both
    directions: arm A beats arm B at the first R and B beats A at the second, each paired-seed 95 % CI above zero."""
    per_seed = Y.mean(axis=(4, 5))                                  # (dataset, seed, DR, R)
    n = per_seed.shape[1]
    rows = []
    for i, d in enumerate(datasets):
        m = per_seed[i]
        top = m.mean(axis=0).argmax(axis=0)

        def clearly_above(r, a, b):
            x = m[:, a, r] - m[:, b, r]
            if n < 2:
                return False
            return x.mean() - stats.t.ppf(1 - (1 - level) / 2, n - 1) * x.std(ddof=1) / np.sqrt(n) > 0

        changes = [(R[r1], dr[top[r1]], R[r2], dr[top[r2]]) for r1, r2 in combinations(range(len(R)), 2)
                   if top[r1] != top[r2] and clearly_above(r1, top[r1], top[r2])
                   and clearly_above(r2, top[r2], top[r1])]
        rows.append({"dataset": d, **{f"best_at_R{r}": dr[top[j]] for j, r in enumerate(R)},
                     "n_clear_changes": len(changes), "changes": "; ".join(f"R{a} {x} -> R{b} {y}"
                                                                          for a, x, b, y in changes)})
    return pd.DataFrame(rows)


def h4(Y: np.ndarray, datasets: list, dr: list, R: list, factors=anova.FACTORS) -> dict:
    test = anova.interaction_test(Y, factors, ("DR", "R"))
    o = anova.omega2_terms(anova.sums_of_squares(Y, factors), ("DR x R",))["DR x R"]
    changes = rank_changes(Y, datasets, dr, R)
    n = int((changes.n_clear_changes > 0).sum())
    return {**test, "omega2": o["omega2_within"], "omega2_total": o["omega2_total"], "datasets_with_change": n,
            "size_met": o["omega2_within"] >= OMEGA2_H4, "rank_met": n >= 2, "rank_changes": changes}


def dr_by_r(Y: np.ndarray, datasets: list, dr: list, R: list) -> pd.DataFrame:
    """Best-arm-by-R curves (section 7.4): per dataset, DR arm and R, the mean over encodings, models and seeds with
    its 95 % interval over seeds."""
    per_seed = Y.mean(axis=(4, 5))
    n = per_seed.shape[1]
    mean = per_seed.mean(axis=1)
    half = (stats.t.ppf(0.975, n - 1) * per_seed.std(axis=1, ddof=1) / np.sqrt(n)) if n > 1 else mean * np.nan
    return pd.DataFrame([{"dataset": d, "dr": a, "R": r, "mean": mean[i, j, k], "ci_low": mean[i, j, k] - half[i, j, k],
                          "ci_high": mean[i, j, k] + half[i, j, k], "n_seeds": n}
                         for i, d in enumerate(datasets) for j, a in enumerate(dr) for k, r in enumerate(R)])


# ---------- together ----------
def confirm(r1: dict, r3: dict, r4: dict) -> pd.DataFrame:
    """Holm over the three confirmatory p-values and the decisions (section 7.5). H4 uses the Greenhouse-Geisser
    corrected p-value."""
    p = {"H1": r1["p"], "H3": r3["p"], "H4": r4["p_gg"]}
    adj = holm({k: (1.0 if np.isnan(v) else v) for k, v in p.items()})
    sig = {k: adj[k] <= ALPHA for k in p}
    h4_ok = bool(sig["H4"] and r4["size_met"] and r4["rank_met"])
    rows = [
        {"hypothesis": "H1", "claim": "the DR method explains more variance than the encoding",
         "estimate": r1["estimate"], "quantity": "omega2(DR) - omega2(Enc)", "ci_low": r1["low"],
         "ci_high": r1["high"], "interval": "95 % jackknife over datasets", "p": p["H1"],
         "p_holm": adj["H1"], "decision": "supported" if sig["H1"] else "not supported"},
        {"hypothesis": "H3", "claim": f"the quantum stage gains no more than {r3['delta']} point over the strong classical models",
         "estimate": r3["mean"], "quantity": "mean Delta = Q - C* (points)", "ci_low": r3["ci90_low"],
         "ci_high": r3["ci90_high"], "interval": "90 % t over dataset means", "p": p["H3"], "p_holm": adj["H3"],
         "decision": classify(r3, r3["delta"], sig["H3"])},
        {"hypothesis": "H4", "claim": "the best DR family changes with R",
         "estimate": r4["omega2"], "quantity": "omega2(DR x R)", "ci_low": np.nan, "ci_high": np.nan,
         "interval": f"F({r4['df1']}, {r4['df2']}) = {r4['F']:.2f}, GG epsilon {r4['gg_epsilon']:.2f}", "p": p["H4"],
         "p_holm": adj["H4"],
         "decision": ("supported" if h4_ok else "not supported") +
                     f" (test {'passed' if sig['H4'] else 'not passed'}; omega2 >= {OMEGA2_H4}: {r4['size_met']}; "
                     f"clear rank changes on {r4['datasets_with_change']} datasets)"},
    ]
    return pd.DataFrame(rows)
