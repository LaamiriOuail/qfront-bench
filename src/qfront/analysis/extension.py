"""Analyses of docs/protocol_extension.md (v1.0): X1, X2, the nested reduction decomposition and the robustness of
the core (section 2, block F). Every function here is extension or exploratory; none changes a core result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from qfront import selection
from qfront.analysis import anova
from qfront.analysis.hypotheses import DEFECT_FAMILY, logit_scale, merge_family

GROUPS = {"supervised": ["nca", "mutual_info"], "null": ["random_projection"],
          "unsupervised": ["pca", "kernel_pca", "fastica", "umap", "autoencoder"]}
HIDDEN_MANIFOLD = {"hidden-manifold-m4-D256", "hidden-manifold-m12-D256"}


def unit_of(dataset: str, merge_hidden: bool = False) -> str:
    if dataset in DEFECT_FAMILY:
        return "software-defect family"
    if merge_hidden and dataset in HIDDEN_MANIFOLD:
        return "hidden-manifold family"
    return dataset


# ---------- nested decomposition of the reduction factor (X1, core re-analysis) ----------
def nested_dr(Y: np.ndarray, dr_levels: list, factors=anova.FACTORS) -> dict:
    """Split SS_DR into a group part (supervised / null / unsupervised) and a within-group part, each with its own
    Dataset x part error term, and give omega squared of each with the H1 estimator's denominator (anova module).
    Y: (units, seeds, DR, R, Enc, QModel), complete and balanced."""
    ss = anova.sums_of_squares(Y, factors)
    ms_res = ss["Residual"][0] / ss["Residual"][1]
    within_total = ss["Total"][0] - ss["Dataset"][0] - ss["Seed(Dataset)"][0]
    n_u, n_s, K = Y.shape[0], Y.shape[1], Y.shape[2]
    rest = int(np.prod(Y.shape[3:]))
    M = Y.mean(axis=(1, 3, 4, 5))                                     # (unit, DR): DR means per unit
    gid = np.array([next(i for i, (g, m) in enumerate(GROUPS.items()) if d in m) for d in dr_levels])
    G = len(GROUPS)

    def group_part(v):                                               # project a DR-indexed vector on the groups
        out = np.empty_like(v)
        for g in range(G):
            out[..., gid == g] = v[..., gid == g].mean(axis=-1, keepdims=True)
        return out

    a = M.mean(axis=0)
    c = a - a.mean()
    cg = group_part(c)
    E = M - M.mean(axis=1, keepdims=True) - c                         # Dataset x DR contrasts
    Eg = group_part(E)
    w_main, w_int = n_s * n_u * rest, n_s * rest
    parts = {"group": (w_main * (cg**2).sum(), G - 1, w_int * (Eg**2).sum(), (n_u - 1) * (G - 1)),
             "within": (w_main * ((c - cg)**2).sum(), K - G, w_int * ((E - Eg)**2).sum(), (n_u - 1) * (K - G))}
    out = {}
    for name, (SS, df, SSe, dfe) in parts.items():
        out[name] = (SS - df * SSe / dfe) / (within_total + ms_res)
    out["DR"] = anova.omega2_terms(ss, ("DR",))["DR"]["omega2_within"]
    return out


def nested_dr_jackknife(Y, dr_levels):
    """Delete-one-unit jackknife of omega2(group), omega2(within) and their difference."""
    res = {}
    for key in ("group", "within", "difference"):
        stat = (lambda Z, k=key: (lambda o: o["group"] - o["within"] if k == "difference" else o[k])(nested_dr(Z, dr_levels)))
        j = anova.jackknife(Y, stat)
        res[key] = {"estimate": j["corrected"], "plug_in": j["estimate"], "low": j["low"], "high": j["high"],
                    "p_one_sided_gt0": j["p"]}
    return res


# ---------- X2 ----------
def x2_cells(rows: pd.DataFrame) -> pd.DataFrame:
    """Per core cell: the gap (points, test), S = validation balanced accuracy of the tuned linear SVM, C* validation
    score, log of the selected quantum bandwidth (mean over tied options), and the unit."""
    g = selection.gaps(rows)
    ok = selection.ok_rows(rows)
    S = ok[(ok.side == "classical") & (ok.model == "linear_svm")].groupby(selection.KEYS).val_ba.mean().rename("S")
    q = ok[ok.side == "quantum"].copy()
    q = q[q.val_ba >= q.groupby(selection.KEYS).val_ba.transform("max") - selection.TIE_TOL]
    q["log_s"] = np.log10(q.params.map(lambda p: eval(p)["s"]))
    ls = q.groupby(selection.KEYS).log_s.mean()
    d = g.merge(S.reset_index(), on=selection.KEYS).merge(ls.reset_index(), on=selection.KEYS)
    d["unit"] = d.dataset.map(unit_of)
    return d


def x2_test(cells: pd.DataFrame, col: str = "S") -> dict:
    r = cells.groupby("unit").apply(lambda u: stats.spearmanr(u[col], u.delta).statistic, include_groups=False)
    r = r.dropna()
    z = np.arctanh(r.clip(-0.999999, 0.999999))
    t = stats.ttest_1samp(z, 0.0, alternative="less")
    lo, hi = stats.t.interval(0.95, len(z) - 1, loc=z.mean(), scale=z.std(ddof=1) / np.sqrt(len(z)))
    return {"n_units": len(r), "mean_rho": float(np.tanh(z.mean())), "low": float(np.tanh(lo)),
            "high": float(np.tanh(hi)), "t": float(t.statistic), "p": float(t.pvalue), "per_unit": r}


def x2_mixed(cells: pd.DataFrame) -> dict:
    import statsmodels.formula.api as smf
    d = cells.assign(S_std=(cells.S - cells.S.mean()) / cells.S.std())
    try:
        m = smf.mixedlm("delta ~ S_std + log_s", d, groups=d["unit"]).fit(reml=True)
        return {"slope_S": float(m.params["S_std"]), "se_S": float(m.bse["S_std"]), "p_S": float(m.pvalues["S_std"]),
                "slope_log_s": float(m.params["log_s"]), "converged": bool(m.converged)}
    except Exception as e:                                           # reported, not hidden
        return {"error": f"{type(e).__name__}: {e}", "converged": False}


# ---------- X1 ----------
def x1(core_rows: pd.DataFrame, sup_rows: pd.DataFrame, datasets: list, seeds: list) -> dict:
    """A(arm, d): mean over seeds and R of C* test balanced accuracy (ties averaged). One-sided paired t over datasets
    of A(nca) - A(nca_perm) > 0, and the descriptive shares."""
    rows = pd.concat([core_rows, sup_rows], ignore_index=True)
    rows = rows[rows.dataset.isin(datasets) & rows.seed.isin(seeds) & rows.R.isin([2, 4, 8])]
    c = selection.selected(rows, "classical").reset_index()
    q = selection.selected(rows, "quantum").reset_index()
    A = c.groupby(["dataset", "dr"]).test.mean().unstack()
    Aq = q.groupby(["dataset", "dr"]).test.mean().unstack()
    diff = 100 * (A["nca"] - A["nca_perm"])
    t = stats.ttest_1samp(diff, 0.0, alternative="greater")
    share = lambda T: (T["nca_perm"] - T["pca"]) / (T["nca"] - T["pca"])
    return {"A": A, "A_quantum": Aq, "diff_points": diff, "mean_diff": float(diff.mean()), "t": float(t.statistic),
            "p": float(t.pvalue), "share_surviving": share(A),
            "share_surviving_pooled": float((A.nca_perm - A.pca).mean() / (A.nca - A.pca).mean()),
            "pls_minus_pca": 100 * (A["pls"] - A["pca"]) if "pls" in A else None}


# ---------- block F: robustness of H1 and H3 ----------
def h3_unit_means(gaps: pd.DataFrame, merge_hidden: bool = False) -> pd.Series:
    g = gaps.assign(unit=gaps.dataset.map(lambda d: unit_of(d, merge_hidden)))
    per_dataset = g.groupby(["unit", "dataset", "seed"]).delta.mean().groupby(["unit", "dataset"]).mean()
    return per_dataset.groupby("unit").mean()


def tost_both(means: pd.Series, delta: float) -> dict:
    n, m, se = len(means), float(means.mean()), float(means.std(ddof=1) / np.sqrt(len(means)))
    t_upper = (m - delta) / se
    t_lower = (m + delta) / se
    lo, hi = stats.t.interval(0.90, n - 1, loc=m, scale=se)
    return {"mean": m, "se": se, "ci90_low": float(lo), "ci90_high": float(hi), "delta": delta,
            "t_upper": float(t_upper), "p_upper": float(stats.t.cdf(t_upper, n - 1)),
            "t_lower": float(t_lower), "p_lower": float(stats.t.sf(t_lower, n - 1))}


def leave_one_out_h3(means: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([{"left_out": u, "mean": float(means.drop(u).mean())} for u in means.index])


def cluster_bootstrap_mean(means: pd.Series, B: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = means.to_numpy()
    reps = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)])
    return tuple(np.quantile(reps, [0.025, 0.975]))


def h1_variants(Y: np.ndarray, datasets: list, dr_levels: list) -> pd.DataFrame:
    """H1 (logit, jackknife) with the hidden-manifold sets merged too, and leaving out each unit's family."""
    from qfront.analysis.hypotheses import h1
    base, units = merge_family(Y, datasets)
    rows = []
    hm = [i for i, u in enumerate(units) if u in HIDDEN_MANIFOLD]
    if len(hm) == 2:
        keep = [i for i in range(len(units)) if i not in hm]
        Z = np.concatenate([base[keep], base[hm].mean(axis=0, keepdims=True)])
        r = h1(logit_scale(Z))
        rows.append({"variant": "hidden-manifold sets merged (20 units)", **{k: r[k] for k in ("estimate", "low", "high", "p")}})
        r = h1(logit_scale(base[keep]))
        rows.append({"variant": "hidden-manifold sets left out", **{k: r[k] for k in ("estimate", "low", "high", "p")}})
    sw = [i for i, u in enumerate(units) if u == "software-defect family"]
    if sw:
        keep = [i for i in range(len(units)) if i not in sw]
        r = h1(logit_scale(base[keep]))
        rows.append({"variant": "software-defect family left out", **{k: r[k] for k in ("estimate", "low", "high", "p")}})
    sup = [i for i, d in enumerate(dr_levels) if d not in GROUPS["supervised"]]
    r = h1(logit_scale(base[:, :, sup]))
    rows.append({"variant": "supervised reductions left out", **{k: r[k] for k in ("estimate", "low", "high", "p")}})
    return pd.DataFrame(rows)


def omega2_per_unit(Y: np.ndarray, units: list) -> pd.DataFrame:
    out = []
    for i, u in enumerate(units):
        Z = logit_scale(Y[i])[:, None]
        o = anova.omega2_terms(anova.sums_of_squares(Z), ("DR", "R", "Enc", "QModel"))
        out.append({"unit": u, **{f"omega2_{k}": v["omega2_within"] for k, v in o.items()}})
    return pd.DataFrame(out)


def rank_intervals(Y: np.ndarray, dr_levels: list, R_levels: list, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Percentile bootstrap (units, then seeds) of each reduction's rank (1 = best mean balanced accuracy) at each R."""
    def ranks(Z):
        m = Z.mean(axis=(0, 1, 4, 5))                                  # (DR, R)
        return (-m).argsort(axis=0).argsort(axis=0) + 1
    full = ranks(Y)
    reps = anova.bootstrap(Y, lambda Z: ranks(Z).ravel(), B, seed)
    lo, hi = np.quantile(reps, [0.025, 0.975], axis=0)
    rows = []
    for i, d in enumerate(dr_levels):
        for j, R in enumerate(R_levels):
            k = i * len(R_levels) + j
            rows.append({"dr": d, "R": R, "rank": int(full[i, j]), "low": float(lo[k]), "high": float(hi[k]),
                         "p_best": float((reps[:, k] == 1).mean())})
    return pd.DataFrame(rows)


def simplified_mixed(gaps: pd.DataFrame) -> list[dict]:
    """Section 7.3's mixed model, simplified: random intercept per unit, then per unit and per dataset-seed."""
    import statsmodels.formula.api as smf
    d = gaps.assign(unit=gaps.dataset.map(unit_of), ds=gaps.dataset + "_" + gaps.seed.astype(str))
    out = []
    specs = [("unit intercept", {}), ("unit + dataset-seed intercepts", {"vc_formula": {"ds": "0 + C(ds)"}})]
    for name, kw in specs:
        try:
            m = smf.mixedlm("delta ~ 1", d, groups=d["unit"], **kw).fit(reml=True)
            ci = m.conf_int().loc["Intercept"]
            out.append({"model": name, "intercept": float(m.params["Intercept"]), "se": float(m.bse["Intercept"]),
                        "low": float(ci[0]), "high": float(ci[1]), "converged": bool(m.converged)})
        except Exception as e:
            out.append({"model": name, "error": f"{type(e).__name__}: {e}", "converged": False})
    return out
