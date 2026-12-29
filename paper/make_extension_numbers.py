"""Numbers, tables and figures of the extension (qfront-bench docs/protocol_extension.md v1.0) -> numbers_ext.tex.

    python make_extension_numbers.py CAMPAIGN [--extension DIR] [--reference DIR] [--mps CSV]

CAMPAIGN is the core campaign folder (results/, tasks.csv, config_snapshot/): X2, the nested decomposition and the
robustness analyses need only it. --extension is the qfront-extension output folder (blocks supervision, baselines,
bloch, orientation, diagnostics, budget; each optional), --reference the qfront-reference output folder (S1 arm),
--mps the CSV of scripts/mps_scaling.py. Missing inputs leave their macros undefined, which the paper prints in red.
Every macro is defined with \\setnum (numbers.tex); never edit numbers_ext.tex by hand.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qfront-bench" / "src"))

from make_numbers import pts, pval, share, tex  # noqa: E402

SUBSET = ["default-of-credit-card-clients", "fashion-mnist-shirt-vs-dress", "Bioresponse",
          "hidden-manifold-m4-D256", "hidden-manifold-m12-D256", "pc1"]
DR_NAME = {"pca": "PCA", "kernel_pca": "kernel PCA", "fastica": "FastICA", "nca": "NCA", "umap": "UMAP",
           "autoencoder": "autoencoder", "random_projection": "random projection", "mutual_info": "mutual information",
           "nca_perm": "NCA, permuted labels", "pls": "PLS"}
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]


def p3(x):
    return rf"\ensuremath{{{x:.3f}}}" if np.isfinite(x) else None


def read_dir(d: Path) -> pd.DataFrame | None:
    fs = sorted(d.glob("*.parquet")) if d.is_dir() else []
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else None


# ---------- from the core alone ----------
def core_part(campaign: Path, n: dict):
    from qfront import selection
    from qfront.analysis import assemble, extension as ax
    from qfront.analysis.hypotheses import logit_scale, merge_family

    data = assemble.load(campaign)
    rows, cfg = assemble.restrict_R(data["rows"], data["cfg"], [2, 4, 8])
    seeds = assemble.balanced_seeds(rows, cfg.get("seeds", {}).get("n_core"))
    rows = rows[rows.seed.isin(seeds)]
    drl = cfg["factors"]["dr"]

    # X2
    cells = ax.x2_cells(rows)
    x = ax.x2_test(cells)
    n.update(xtworho=pts(x["mean_rho"], 3), xtworholo=pts(x["low"], 3), xtworhohi=pts(x["high"], 3),
             xtwop=pval(x["p"]), xtwounits=str(x["n_units"]),
             xtwonneg=str(int((x["per_unit"] < 0).sum())))
    xc = ax.x2_test(cells[cells.c_val <= 0.95])
    n.update(xtworhoceil=pts(xc["mean_rho"], 3), xtwopceil=pval(xc["p"]))
    xs = ax.x2_test(cells, "c_val")
    n.update(xtworhocstar=pts(xs["mean_rho"], 3))
    mm = ax.x2_mixed(cells)
    if "slope_S" in mm:
        n.update(xtwoslope=pts(mm["slope_S"], 2), xtwoslopese=pts(mm["se_S"], 2), xtwoslopep=pval(mm["p_S"]),
                 xtwomixedconv="converged" if mm["converged"] else "did not converge")
    n["xtwocells"] = f"{len(cells):,}".replace(",", r"\,")

    # nested decomposition of the reduction factor
    Y, kept, _ = assemble.core_array(rows, cfg, seeds)
    Ym, units = merge_family(Y, kept)
    L = logit_scale(Ym)
    nj = ax.nested_dr_jackknife(L, drl)
    for k, tag in (("group", "nestgroup"), ("within", "nestwithin"), ("difference", "nestdiff")):
        n[tag], n[tag + "lo"], n[tag + "hi"] = (pts(nj[k][v], 3) for v in ("estimate", "low", "high"))
    n["nestdiffp"] = pval(nj["difference"]["p_one_sided_gt0"])

    # H1 variants
    hv = ax.h1_variants(Y, kept, drl).set_index("variant")
    for key, tag in (("hidden-manifold sets merged (20 units)", "honehm"), ("software-defect family left out", "honenosw")):
        if key in hv.index:
            r = hv.loc[key]
            n[tag], n[tag + "lo"], n[tag + "hi"], n[tag + "p"] = pts(r.estimate, 3), pts(r.low, 3), pts(r.high, 3), pval(r.p)

    # H3 robustness
    g = selection.gaps(rows)
    m = ax.h3_unit_means(g)
    for d, tag in ((1.0, "one"), (0.5, "half")):
        t = ax.tost_both(m, d)
        n[f"tost{tag}tup"], n[f"tost{tag}pup"] = pts(t["t_upper"], 2), pval(t["p_upper"])
        n[f"tost{tag}tlow"], n[f"tost{tag}plow"] = pts(t["t_lower"], 2), pval(t["p_lower"])
    t = ax.tost_both(m, 0.5)
    n["hthreecilothree"], n["hthreecihithree"] = p3(t["ci90_low"]), p3(t["ci90_high"])
    th = ax.tost_both(ax.h3_unit_means(g, merge_hidden=True), 0.5)
    n["hthreehmmean"], n["hthreehmlo"], n["hthreehmhi"] = p3(th["mean"]), p3(th["ci90_low"]), p3(th["ci90_high"])
    loo = ax.leave_one_out_h3(m)
    n["hthreeloomin"], n["hthreeloomax"] = pts(loo["mean"].min(), 2), pts(loo["mean"].max(), 2)
    lo, hi = ax.cluster_bootstrap_mean(m)
    n["hthreecblo"], n["hthreecbhi"] = pts(lo, 2), pts(hi, 2)
    for r, tag in zip(ax.simplified_mixed(g), ("mixa", "mixb")):
        if "intercept" in r:
            n[tag], n[tag + "lo"], n[tag + "hi"] = pts(r["intercept"], 2), pts(r["low"], 2), pts(r["high"], 2)
            n[tag + "conv"] = "converged" if r["converged"] else "did not converge"

    # omega2 per unit
    pu = ax.omega2_per_unit(Ym, units)
    n["omegadrmed"], n["omegaencmed"] = pts(pu.omega2_DR.median(), 2), pts(pu.omega2_Enc.median(), 3)
    n["omegadrgtenc"] = str(int((pu.omega2_DR > pu.omega2_Enc).sum()))
    # ranks
    ri = ax.rank_intervals(Ym, drl, [2, 4, 8], B=2000)
    nca = ri[ri.dr == "nca"]
    n["ncapbestmin"] = share(nca.p_best.min())
    return {"cells": cells, "per_unit_rho": x["per_unit"], "omega_units": pu, "ranks": ri}


# ---------- MPS scaling ----------
def mps_part(csv: Path, n: dict, figs: dict):
    d = pd.read_csv(csv)
    ok = d[d.get("total_s").notna()] if "total_s" in d else d.iloc[0:0]
    mp = ok[ok.method == "mps"]
    n["mpsmaxbondesix"] = str(int(mp[mp.encoding == "E6"].max_bond.max()))
    n["mpsmaxbondefive"] = str(int(mp[mp.encoding == "E5"].max_bond.max()))
    n["mpsmaxbondetwop"] = str(int(mp[mp.encoding == "E2p"].max_bond.max()))
    nmax = int(mp.n_qubits.max())
    n["mpsnmax"] = str(nmax)
    r = mp[(mp.encoding == "E6") & (mp.n_qubits == nmax)]
    if len(r):
        n["mpsesixtime"] = pts(float(r.total_s.iloc[0]), 0)
    sv = ok[ok.method == "statevector"]
    n["svnmax"] = str(int(sv.n_qubits.max())) if len(sv) else None
    figs["mps"] = d


# ---------- extension blocks ----------
def supervision_part(campaign: Path, ext: Path, n: dict, figs: dict):
    from qfront.analysis import assemble, extension as ax
    files = sorted((ext / "supervision").glob("*__s*__*/R*.parquet"))
    if not files:
        return
    sup = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    data = assemble.load(campaign)
    core = data["rows"]
    core = core[core.dataset.isin(SUBSET) & core.dr.isin(["pca", "nca"])]
    x = ax.x1(core, sup, SUBSET, list(range(1, 11)))
    n.update(xonediff=pts(x["mean_diff"], 2), xonet=pts(x["t"], 2), xonep=pval(x["p"]),
             xoneshare=share(x["share_surviving_pooled"]))
    if x["pls_minus_pca"] is not None:
        n["xoneplsminuspca"] = pts(float(x["pls_minus_pca"].mean()), 2)
    figs["x1"] = x


def baselines_part(ext: Path, campaign: Path, n: dict, figs: dict):
    b = read_dir(ext / "baselines")
    if b is None:
        return
    from qfront import selection
    from qfront.analysis import assemble
    chk = b[b.model == "rbf_svm_check"]
    data = assemble.load(campaign)
    rows = data["rows"]
    core_rbf = rows[(rows.side == "classical") & (rows.model == "rbf_svm")][selection.KEYS + ["test_balanced_accuracy"]]
    m = chk.merge(core_rbf, on=selection.KEYS, suffixes=("", "_core"))
    n["rbfreproshare"] = share(float(((m.test_balanced_accuracy - m.test_balanced_accuracy_core).abs() < 1e-9).mean()))
    figs["baselines"] = b


def write(n: dict):
    lines = ["%% Generated by make_extension_numbers.py on " + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
             + "; do not edit."]
    lines += [rf"\setnum{{{k}}}{{{v}}}" for k, v in sorted(n.items()) if v is not None]
    (HERE / "numbers_ext.tex").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("campaign")
    p.add_argument("--extension")
    p.add_argument("--reference")
    p.add_argument("--mps")
    a = p.parse_args()
    n, figs = {}, {}
    figs["core"] = core_part(Path(a.campaign), n)
    if a.mps:
        mps_part(Path(a.mps), n, figs)
    if a.extension:
        supervision_part(Path(a.campaign), Path(a.extension), n, figs)
        baselines_part(Path(a.extension), Path(a.campaign), n, figs)
    write(n)
    pd.to_pickle(figs, HERE / ".ext_figs.pkl")
    print(f"{len(n)} macros")


if __name__ == "__main__":
    main()
