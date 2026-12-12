"""Every number, table and figure of the paper (Setup, Results, Discussion, Conclusion, Abstract and the supplement tables)
from a finished campaign: the results archive of the paper (Zenodo) unpacks into a campaign folder.
The outputs (numbers.tex, tables/, figures/) are written next to this file; they are not tracked.

Original docstring:
Every number, table and figure of the Experimental setup and Results sections, from a finished campaign.

    python make_numbers.py                                  no data: every number prints as a red [R: name]
    python make_numbers.py CAMPAIGN ANALYSIS [--pilot-seed-sd SD SD_UPPER]
    python make_numbers.py CAMPAIGN ANALYSIS --draft        any campaign; output marked "DRAFT - not study data"

CAMPAIGN is a campaign folder, ANALYSIS the output folder of `qfront-analyse CAMPAIGN --R 2 4 8`. Run with the
qfront-bench environment (`qfront-bench/.venv/bin/python`). Without --draft, a campaign whose analysis report is not
"confirmatory" is refused, so preliminary or pilot numbers can never reach the manuscript.

Writes numbers.tex (one \\setnum per quoted number, one \\setoutcome per outcome-dependent passage),
tables/datasets.tex, tables/confirm.tex, figures/fig_gap.pdf and figures/fig_variance.pdf.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent                                 # repository root (this file lives in paper/)
CONFIRMATORY_R = [2, 4, 8]                          # protocol section 0.18
CLOSED, SIMULATED = ["E1", "E2", "E3"], ["E2p", "E5", "E6"]
NAMES = {"pca": "PCA", "kernel_pca": "kernel PCA", "fastica": "FastICA", "nca": "NCA", "umap": "UMAP",
         "autoencoder": "the autoencoder", "random_projection": "random projection",
         "mutual_info": "mutual-information selection", "E1": "angle", "E2": "dense angle",
         "E2p": "entangled dense angle", "E3": "padded amplitude", "E5": "IQP", "E6": "re-uploading",
         "fqk": "fidelity kernel", "pqk": "projected kernel", "linear_svm": "linear SVM", "rbf_svm": "RBF SVM",
         "gbt": "gradient-boosted trees", "Enc": "encoding", "DR": "reduction", "QModel": "kernel", "R": "target dimension"}
EXTRA_DATASETS = [  # the four datasets outside OpenML-CC18 (protocol section 5)
    ("default-of-credit-card-clients", "UCI 350", 30000, 23, "credit-card default"),
    ("fashion-mnist-shirt-vs-dress", "OpenML 40996", 14000, 784, "Fashion-MNIST, shirt vs dress"),
    ("hidden-manifold-m4-D256", "generated", 5000, 256, "hidden manifold, $m = 4$"),
    ("hidden-manifold-m12-D256", "generated", 5000, 256, "hidden manifold, $m = 12$"),
]
FAMILY = {"jm1", "kc1", "kc2", "pc1", "pc3", "pc4"}
# Okabe-Ito palette (colour-blind safe); one colour means one thing in every figure
BLUE, SKY, ORANGE, VERMILION, GREEN, PURPLE, GREY, BLACK = ("#0072B2", "#56B4E9", "#E69F00", "#D55E00", "#009E73",
                                                            "#CC79A7", "#8C8C8C", "#000000")
DR_STYLE = {"nca": (BLUE, "o", "-"), "mutual_info": (SKY, "s", "--"), "pca": (ORANGE, "D", "-"),
            "kernel_pca": (VERMILION, "^", "--"), "fastica": (PURPLE, "v", "-."), "umap": (GREEN, "P", "-"),
            "autoencoder": (BLACK, "X", ":"), "random_projection": (GREY, "*", "--")}


# ---------- formatting ----------
WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def pts(x, d=2):
    return rf"\ensuremath{{{x:.{d}f}}}" if np.isfinite(x) else None


def prob(x):
    """A probability that may round to 0 or 1, written as a bound."""
    if not np.isfinite(x):
        return None
    if x < 0.0005:
        return r"\ensuremath{< 0.001}"
    if x > 0.9995:
        return r"\ensuremath{> 0.999}"
    return rf"\ensuremath{{{x:.3f}}}"


def share(x):
    return rf"\ensuremath{{{100 * x:.1f}\%}}" if np.isfinite(x) else None


def pval(p):
    if not np.isfinite(p):
        return None
    return r"\ensuremath{< 0.001}" if p < 0.001 else rf"\ensuremath{{= {p:.3f}}}"


def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


# ---------- computations ----------
def report_text(analysis: Path) -> str:
    return (analysis / "report.md").read_text()


def _family_label(d):
    return "software-defect family" if d in FAMILY else d


def compute(campaign: Path, analysis: Path, pilot_sd=None) -> tuple[dict, dict, dict]:
    sys.path.insert(0, str(BENCH / "src"))
    from qfront import selection
    from qfront.analysis import assemble, hypotheses as hy

    data = assemble.load(campaign)
    rows, cfg = assemble.restrict_R(data["rows"], data["cfg"], CONFIRMATORY_R)
    tasks = data["tasks"]
    n, out = {}, {}
    seeds = assemble.balanced_seeds(rows, cfg.get("seeds", {}).get("n_core"))
    n["ncore"] = str(len(seeds))
    n["trials"] = str(cfg["tuning"]["trials"])
    if pilot_sd:
        n["pilotseedsd"], n["pilotseedsdupper"] = pts(pilot_sd[0]), pts(pilot_sd[1])

    # completeness
    chk = assemble.check(rows, tasks, cfg)
    is_qc = lambda t: t[t.side != "surrogate"] if len(t) and "side" in t else t
    n["ntasks"] = f"{len(tasks):,}".replace(",", r"\,")
    exp = assemble.expected(tasks, cfg)
    n["ncellsexpected"] = f"{int((exp.side != 'surrogate').sum()):,}".replace(",", r"\,")
    n["ncellsfailed"] = str(len(is_qc(chk["failed"])))
    n["ncellsmissing"] = str(len(is_qc(chk["missing"])))
    Y, kept, dropped = assemble.core_array(rows, cfg, seeds)
    n["ndatasetsdropped"] = str(len(dropped))
    if "identity_check_maxdev" in rows:
        mant, ex = f"{rows.identity_check_maxdev.max():.0e}".split("e")
        n["identitymaxdev"] = rf"\ensuremath{{{mant}\times 10^{{{int(ex)}}}}}"
    steps, steps16 = [], []
    for p in (campaign / "results").glob("*/telemetry/steps_*.parquet"):
        s = pd.read_parquet(p)
        steps.append(s[(s.step != "task") & (s.get("R").isna() | s.get("R").isin(CONFIRMATORY_R))])
        steps16.append(s[(s.step != "task") & (s.get("R") == 16)])
    if steps16:
        c16 = pd.concat(steps16, ignore_index=True).cpu_s.sum() / 3600      # exploratory R = 16 (Table 2, cost row)
        n["cpuhoursrsixteen"] = f"{c16:,.0f}".replace(",", r"\,")
    if steps:
        s = pd.concat(steps, ignore_index=True)
        n["cpuhourstotal"] = f"{s.cpu_s.sum() / 3600:,.0f}".replace(",", r"\,")
        sim = s[(s.step == "quantum_tune") & s.get("encoding", pd.Series(index=s.index)).isin(SIMULATED)].cpu_s.sum()
        n["cpusharesim"] = share(sim / s.cpu_s.sum())

    # confirmatory tests
    f = pd.read_csv(analysis / "findings.csv").set_index("id", drop=False)
    conf = f[f.id.isin(["H1", "H3", "H4"])]
    if "H3" in f.index:
        h = f.loc["H3"] if isinstance(f.loc["H3"], pd.Series) else f.loc["H3"].iloc[0]
        n.update(hthreemean=pts(h.estimate), hthreelo=pts(h.ci_low), hthreehi=pts(h.ci_high), hthreep=pval(h.p),
                 hthreepholm=pval(h.get("p_holm", np.nan)))
        lab = str(h.result)
        out["h3"] = ("equivalent" if lab.startswith("equivalent") else "classical" if lab.startswith("classical")
                     else "undetermined" if "undetermined" in lab else "gain" if lab.startswith("quantum gain")
                     else "inconclusive")
    r3 = hy.h3(assemble.complete_cells(rows, cfg), seeds)
    means = r3["dataset_means"]
    n["nunits"] = str(len(means))
    n["nunitsbelow"], n["nunitswithin"], n["nunitsabove"] = (str(int(x)) for x in
                                                             ((means < -1).sum(), (means.abs() <= 1).sum(), (means > 1).sum()))
    if "H3-bayes" in f.index:
        cl, eq, qu = (float(x) for x in str(f.loc["H3-bayes"].result).split(" / "))
        n.update(bayesclassical=prob(cl), bayesequivalent=prob(eq), bayesquantum=prob(qu))
        top = ["classical", "equivalent", "gain"][int(np.argmax([cl, eq, qu]))]
        h3o = out.get("h3")
        out["bayes"] = ("neutral" if h3o in ("undetermined", "inconclusive")
                        else "agree" if top == h3o else "disagree")
    om = pd.read_csv(analysis / "h1_omega2.csv").set_index("term") if (analysis / "h1_omega2.csv").exists() else None
    if om is not None:
        for key, term in (("omegadr", "DR"), ("omegaenc", "Enc"), ("omegar", "R"), ("omegaqm", "QModel"),
                          ("omegadrxr", "DR x R")):
            n[key] = rf"\ensuremath{{{om.omega2_within[term]:.3f}}}"
        inter = om[om.index.str.contains(" x ") & (om.index != "DR x R")].omega2_within
        t = inter.idxmax()
        n["topinteraction"] = " $\\times$ ".join(NAMES.get(x, x) for x in t.split(" x "))
        n["topinteractionomega"] = rf"$\omega^2 = {inter.max():.3f}$"
    if "H1" in f.index:
        h = f.loc["H1"]
        n.update(honediff=pts(h.estimate, 3), honelo=pts(h.ci_low, 3), honehi=pts(h.ci_high, 3), honep=pval(h.p),
                 honepholm=pval(h.p_holm))
        out["h1"] = "supported" if str(h.result).startswith("supported") else "notsupported"
    if "H4" in f.index:
        h = f.loc["H4"]
        m = re.search(r"F\((\d+), (\d+)\) = ([\d.]+), GG epsilon ([\d.]+)", str(h.test))
        if m:
            n.update(hfourdfone=m[1], hfourdftwo=m[2], hfourF=m[3], hfoureps=m[4])
        n.update(hfourp=pval(h.p), hfourpholm=pval(h.p_holm), hfouromega=rf"\ensuremath{{{h.estimate:.3f}}}")
        out["h4"] = "supported" if str(h.result).startswith("supported") else "notsupported"
        why = []
        if "test not passed" in str(h.result):
            why.append("the interaction test did not pass")
        if "omega2 >= 0.01: False" in str(h.result):
            why.append(r"$\omega^2$ stayed below 0.01")
        n["hfourreason"] = "; ".join(why) or "the rank-change condition was not met"
    rc = analysis / "h4_rank_changes.csv"
    if rc.exists():
        n["hfournchange"] = str(int((pd.read_csv(rc).n_clear_changes > 0).sum()))

    # where the gap arises
    g = selection.gaps(assemble.complete_cells(rows, cfg)[lambda d: d.seed.isin(seeds)])
    n["ncellsgap"] = f"{len(g):,}".replace(",", r"\,")
    n["sharequantumbetter"] = share((g.delta > 1).mean())
    n["sharewithin"] = share((g.delta.abs() <= 1).mean())
    n["shareclassicalbetter"] = share((g.delta < -1).mean())
    by_dr = g.groupby("dr").delta.mean()
    n["gapbestdr"], n["gapbestdrvalue"] = NAMES[by_dr.idxmax()], pts(by_dr.max())
    n["gapworstdr"], n["gapworstdrvalue"] = NAMES[by_dr.idxmin()], pts(by_dr.min())
    by_r = g.groupby("R").delta.mean()
    n["gapRtwo"], n["gapReight"] = pts(by_r.get(2, np.nan)), pts(by_r.get(8, np.nan))
    sens = pd.read_csv(analysis / "h3_sensitivities.csv")
    row = lambda pat: sens[sens.variant.str.contains(pat, regex=False)].iloc[0]
    s = row("Delta_sim")
    n.update(hthreesimmean=pts(s["mean"]), hthreesimlo=pts(s.ci90_low), hthreesimhi=pts(s.ci90_high))
    q = selection.ok_rows(rows)
    q = q[(q.side == "quantum") & q.seed.isin(seeds)]
    top = q[q.val_ba >= q.groupby(selection.KEYS).val_ba.transform("max") - selection.TIE_TOL]
    n["shareclosedselected"] = share(top.assign(c=top.encoding.isin(CLOSED)).groupby(selection.KEYS).c.mean().mean())
    pc = pd.read_csv(analysis / "per_cell_gaps.csv")
    n["nauditcells"] = str(int((pc.mean_delta > 1).sum()))
    n["npercellsig"] = str(int((pc.p_bh <= 0.05).sum())) if "p_bh" in pc else None
    if (pc.mean_delta > 1).sum() == 0:
        n["nauditsurvived"] = "0"
    au = analysis / "audit.csv"                     # qfront-audit (protocol section 7.3)
    if au.exists():
        a_ = pd.read_csv(au)
        n["nauditsurvived"] = str(int(a_.survived.sum()))
        for k in ("rff", "kernels", "twin", "sweep"):
            n[f"npass{k}"] = str(int(a_[f"pass_{k}"].sum()))
        n["nauditclosed"] = str(int((a_.closed_form_share > 0).sum()))
        n["npasstwinsim"] = str(int(a_.pass_twin_sim.sum()))
        n["nauditsurvivedsim"] = str(int(a_.survived_sim.sum()))
        s_ = a_[a_.survived_sim].merge(pc[["dataset", "dr", "R", "ci_low", "p_bh"]], on=["dataset", "dr", "R"])
        n["auditsurvivorsets"] = " and ".join(tex(x) for x in sorted(s_.dataset.unique()))
        n["nsurvivorzero"] = str(int((s_.ci_low <= 0).sum()))
        fa = HERE / "fresh_audit.csv"            # the same cells on seeds 301-310 (qfront-audit --cells --seeds)
        if fa.exists():
            f_ = pd.read_csv(fa)
            rep = f_[f_.survived_sim & (f_.gain_cstar > 1)]
            n["nfreshdatasets"] = str(f_.dataset.nunique())
            n["nfreshorig"] = pts(f_.gain_original.mean())
            n["nfreshmean"] = pts(f_.gain_cstar.mean())
            n["nfreshabove"] = str(int((f_.gain_cstar > 1).sum()))
            n["nfreshrepl"] = str(len(rep))
            n["nfreshreplw"] = WORDS.get(len(rep), str(len(rep)))
            n["nfreshreplname"] = "; ".join(f"{tex(r.dataset)}, {NAMES.get(r.dr, tex(r.dr))}, $R = {r.R}$" for r in rep.itertuples())
            n["nfreshstrict"] = str(int((f_.survived & (f_.gain_cstar > 1)).sum()))

    # stage measurements
    link = pd.read_csv(analysis / "stage_to_outcome.csv")
    lg = link[(link.metric == "log_g_vs_rbf") & (link.outcome == "delta")]
    if len(lg):
        n["rhologg"], n["ploggg"] = pts(lg.spearman.iloc[0], 3), pval(lg.p.iloc[0])
        out["logg"] = "expected" if lg.spearman.iloc[0] > 0 else "unexpected"
    # the protocol's check of the unexpected direction (section 7.3): no large gain at small g, and what large g goes with
    from qfront.analysis import secondary as sec
    from scipy import stats as st
    ct = sec.cell_table(rows)
    qq_ = selection.ok_rows(rows)
    qq_ = qq_[qq_.side == "quantum"].copy()
    qq_["logs"] = np.log10(qq_.params.str.extract(r"'s': ([0-9.e+-]+)")[0].astype(float))
    qq_["gengap"] = 100 * (qq_.train_balanced_accuracy - qq_.test_balanced_accuracy)
    ct = ct.merge(qq_.groupby(["dataset", "dr", "R", "encoding", "model"])[["logs", "gengap"]].mean().reset_index(),
                  on=["dataset", "dr", "R", "encoding", "model"])
    gv = np.exp(ct.log_g_vs_rbf)
    n.update(gmin=pts(gv.min(), 1), gmedian=pts(gv.median(), 1), gmax=f"{gv.max():.0f}",
             gsmallcells=str(int((gv < 1.5).sum())), gsmallgain=str(int(((gv < 1.5) & (ct.delta > 1)).sum())),
             rhogs=pts(st.spearmanr(ct.log_g_vs_rbf, ct.logs)[0], 2))
    qu = pd.qcut(ct.log_g_vs_rbf, 5, labels=False)
    gg = ct.groupby(qu).gengap.mean()
    n.update(gengaplow=pts(gg.iloc[0], 1), gengaphigh=pts(gg.iloc[-1], 1))
    rid = link[link.metric.str.startswith("log_g_vs_rbf_ridge") & (link.outcome == "delta")]
    n["loggridgerange"] = rf"{pts(rid.spearman.min(), 2)} to {pts(rid.spearman.max(), 2)}"
    ex = link[link.status == "exploratory"]
    if len(ex):
        n["nexpl"], n["nexplsig"] = str(len(ex)), str(int((ex.p_bh <= 0.05).sum()))
        t = ex.sort_values("p_bh").iloc[0]
        label = {"trustworthiness": "trustworthiness", "qnx_auc": "neighbourhood preservation ($Q_{NX}$)",
                 "recon_error": "reconstruction error", "expressibility": "expressibility",
                 "entangling": "entangling capability", "var_offdiag": "kernel variance", "cka_vs_rbf": "alignment with the RBF kernel"}
        n["topmetric"] = label.get(t.metric, tex(t.metric))
        n["topoutcome"] = "the gap" if t.outcome == "delta" else "test balanced accuracy"
        n["toprho"], n["toppbh"] = pts(t.spearman, 3), pval(t.p_bh)
    per = q.drop_duplicates(["dataset", "seed", "dr", "R"])
    tr = per[per.R == 2].groupby("dr").trustworthiness.mean()
    if len(tr):
        n.update(trustmin=pts(tr.min(), 3), trustmindr=NAMES[tr.idxmin()], trustmax=pts(tr.max(), 3),
                 trustmaxdr=NAMES[tr.idxmax()])
    qq = selection.selected(rows[rows.seed.isin(seeds)], "quantum").test.reset_index()
    for ds, key in (("hidden-manifold-m4-D256", "hmfour"), ("hidden-manifold-m12-D256", "hmtwelve")):
        by_ = 100 * qq[qq.dataset == ds].groupby("R").test.mean()
        n.update({f"{key}two": pts(by_.get(2, np.nan), 1), f"{key}eight": pts(by_.get(8, np.nan), 1)})
    for arm, key in (("nca", "nca"), ("fastica", "ica")):
        a = data["rows"].drop_duplicates(["dataset", "seed", "dr", "R"])
        a = a[(a.dr == arm) & a.R.isin(CONFIRMATORY_R)]
        if "dr_converged" in a and len(a):
            n[f"{key}unconverged"], n[f"{key}fits"] = str(int((a.dr_converged == False).sum())), str(len(a))  # noqa: E712

    rk = pd.read_csv(analysis / "rankings.csv")                   # Friedman ranks over the 26 datasets (Table S6)
    rk = rk[rk.R.astype(str) == "all"]
    def _rk(factor):
        t = rk[rk.factor == factor].sort_values("mean_rank")
        return t.iloc[0], t.iloc[1] if len(t) > 1 else None, t.iloc[-1]
    a_, b_, z_ = _rk("dr")
    n.update(drfirst=NAMES[a_.level], drfirstrank=pts(a_.mean_rank), drsecond=NAMES[b_.level], drsecondrank=pts(b_.mean_rank),
             drlast=NAMES[z_.level], drlastrank=pts(z_.mean_rank))
    a_, b_, z_ = _rk("encoding")
    n.update(encfirst=NAMES[a_.level], encfirstrank=pts(a_.mean_rank), encsecond=NAMES[b_.level],
             enclast=NAMES[z_.level], enclastrank=pts(z_.mean_rank))
    q_ = rk[rk.factor == "model"]
    n["qmfriedmanp"] = pval(float(q_.p_friedman.iloc[0])) if len(q_) else None
    a_, _, _ = _rk("R")
    n["Rbest"] = str(a_.level)
    # cost
    c = selection.ok_rows(rows)
    c = c[c.side != "surrogate"].copy()
    if "step_cpu_s" in c:
        c["cpu"] = c.step_cpu_s / c.get("step_shared_by", 1).fillna(1)
        med = {k: c[m].cpu.median() for k, m in (("closed", c.encoding.isin(CLOSED)), ("sim", c.encoding.isin(SIMULATED)),
                                                 ("classical", c.side == "classical"))}
        n.update(costclosed=f"{med['closed']:.1f}", costsim=f"{med['sim']:.1f}", costclassical=f"{med['classical']:.1f}",
                 costratio=f"{med['sim'] / med['classical']:.1f}")
    pf = pd.read_csv(analysis / "pareto.csv")
    pf = pf[(pf.scope == "pooled") & (pf.cost_axis == "core_hours")]
    if len(pf):
        n["paretosize"], n["paretoquantum"] = str(len(pf)), str(int((pf.side == "quantum").sum()))
        t = pf.sort_values("test_balanced_accuracy").iloc[-1]
        what = (f"{NAMES[t.encoding]} encoding with the {NAMES[t.model]}" if t.side == "quantum" else NAMES[t.model])
        n["paretotop"] = f"{what} after {NAMES[t.dr]} at $R = {int(t.R)}$"

    # sensitivity
    cat = lambda lab: lab.split(" (")[0]
    prim = cat(sens.iloc[0].label)
    var = sens.iloc[1:]
    pick = lambda pat: tex(cat(row(pat).label))
    n.update(hthreehalf=pick("delta = 0.5"), hthreetwo=pick("delta = 2"), hthreeunmerged=pick("not merged"),
             hthreenearchance=pick("validation BA"), hthreeimputed=pick("imputed"), hthreentrain=pick("N_train"))
    n["nnearchance"] = f"{int(row('validation BA').n_cells):,}".replace(",", r"\,")
    changed = int((var[~var.variant.str.startswith("delta")].label.map(cat) != prim).sum())
    n["hthreesensstable"] = "unchanged" if changed == 0 else f"changed in {changed} of the variations"
    nt = row("N_train")
    n.update(hthreentrainmean=pts(nt["mean"]), hthreentrainlo=pts(nt.ci90_low), hthreentrainhi=pts(nt.ci90_high))
    mm = re.search(r"Mixed-model confirmation: (\{.*\})", report_text(analysis))
    if mm:
        import ast
        d_ = ast.literal_eval(mm[1])
        n.update(mixedconverged="converged" if d_.get("converged") else "did not converge",
                 mixedintercept=pts(d_["intercept"]), mixedse=pts(d_["se"]))
    s1 = analysis / "h1_sensitivities.csv"
    if s1.exists():
        s1 = pd.read_csv(s1)
        g1 = lambda pat: s1[s1.variant.str.contains(pat, regex=False)].iloc[0]
        a, b = g1("without random projection"), g1("simulated encodings")
        n["honenorp"] = rf"{pts(a.estimate, 3)} ($p$\,{pval(a.p)})"
        n["honesim"] = rf"{pts(b.estimate, 3)} ($p$\,{pval(b.p)})"
        same = all(np.sign(x) == np.sign(float(f.loc["H1"].estimate)) for x in (a.estimate, b.estimate)) if "H1" in f.index else None
        n["honesensstable"] = ("both kept the sign of the primary estimate" if same
                               else "the sign changed in at least one of them")
    unit = g.assign(unit=g.dataset.map(_family_label)).groupby(["unit", "seed"]).delta.mean()
    v = unit.groupby("unit").var(ddof=1)
    n["noiseratio"] = f"{v.max() / v.min():.1f}" if len(v) > 1 and v.min() > 0 else None
    from scipy.stats import skew
    n["gapskew"] = pts(float(skew(r3["dataset_means"])))          # the quantity the H3 test uses: unit means
    n["ncellsconfirm"] = f"{int((exp[exp.seed.isin(seeds)].side != 'surrogate').sum()):,}".replace(",", r"\,")
    extra_ = tasks[~tasks.seed.isin(seeds)]
    n["nextraseeds"], n["nextrasets"] = str(extra_.seed.nunique()), str(extra_.dataset.nunique())
    # post hoc (2026-12-07): H1 without the supervised reductions, and also without random projection
    fx = cfg["factors"]
    h1sets = [("all eight reductions", float(f.loc["H1"].estimate), float(f.loc["H1"].ci_low), float(f.loc["H1"].ci_high))]
    for key, drop in (("honenosup", ("nca", "mutual_info")), ("honenosuprp", ("nca", "mutual_info", "random_projection"))):
        drs = [x for x in fx["dr"] if x not in drop]
        Yx, keptx, _ = assemble.core_array(rows[rows.dr.isin(drs)], {**cfg, "factors": {**fx, "dr": drs}}, seeds)
        Ym, _names = hy.merge_family(Yx, keptx)
        r1x = hy.h1(hy.logit_scale(Ym), B=200)
        n.update({key: pts(r1x["estimate"], 3), f"{key}lo": pts(r1x["low"], 3), f"{key}hi": pts(r1x["high"], 3),
                  f"{key}p": pval(r1x["p"])})
        h1sets.append(("without NCA and\nmutual information" if key == "honenosup" else "also without\nrandom projection",
                       float(r1x["estimate"]), float(r1x["low"]), float(r1x["high"])))
    Ymu, units = hy.merge_family(Y, kept)                     # descriptive Figure 4: reduction x R, means over units
    byunit = Ymu.mean(axis=(1, 4, 5))                         # (unit, reduction, R)
    rel = byunit - byunit.mean(axis=1, keepdims=True)         # difference from the mean reduction, per unit and R
    i_nca = fx["dr"].index("nca")
    n["ncalead2"], n["ncalead8"] = pts(100 * rel[:, i_nca, fx["R"].index(2)].mean(), 1), pts(100 * rel[:, i_nca, fx["R"].index(8)].mean(), 1)

    # post-review additions (2026-12-08, descriptive): interval for the H4 effect size, spread of the unit means and
    # an end-to-end comparison in which each side also selects its reduction and R on validation
    from qfront.analysis import anova
    stat4 = lambda Z: anova.omega2_terms(anova.sums_of_squares(Z), ("DR x R",))["DR x R"]["omega2_within"]
    # the interval belongs to the reported estimator: H4's omega2 (balanced accuracy, 21 merged units) equals stat4(Ymu);
    # checked in the deep review of 2026-12-12 (on the 26 unmerged datasets it would be lower)
    print(f"H4 check: omega2(DR x R) on merged units = {float(stat4(Ymu)):.4f} (reported {n.get('hfouromega')}); "
          f"on the 26 datasets = {float(stat4(Y)):.4f}")
    bs4 = anova.bootstrap(Ymu, stat4, B=1000, seed=0)              # two-stage bootstrap over units and seeds
    n["hfourlo"], n["hfourhi"] = pts(float(np.quantile(bs4, 0.025)), 3), pts(float(np.quantile(bs4, 0.975)), 3)
    n["gapunitsd"] = pts(float(r3["dataset_means"].std(ddof=1)))
    ok_ = selection.ok_rows(assemble.complete_cells(rows, cfg))
    ok_ = ok_[ok_.seed.isin(seeds)]

    def _pick(side):
        g_ = ok_[ok_.side == side]
        top_ = g_[g_.val_ba >= g_.groupby(["dataset", "seed"]).val_ba.transform("max") - selection.TIE_TOL]
        return top_.groupby(["dataset", "seed"]).test_balanced_accuracy.mean()
    e2e = (100 * (_pick("quantum") - _pick("classical"))).rename("delta").dropna().reset_index()
    te = hy.tost(hy.dataset_means(e2e, True))
    n.update(etoemean=pts(te["mean"]), etoelo=pts(te["ci90_low"]), etoehi=pts(te["ci90_high"]))
    # matched-options control: the quantum side keeps 3 of its 12 options per cell (random, fixed seeds), so both
    # sides choose among 72 configurations per dataset and seed; mean over 20 draws of the unit means
    q_all, c_all = ok_[ok_.side == "quantum"], ok_[ok_.side == "classical"]
    opts = q_all[["encoding", "model"]].drop_duplicates().reset_index(drop=True)
    c_best = _pick("classical")
    draws = []
    for b in range(20):
        rng_ = np.random.default_rng(1000 + b)
        cells = q_all[selection.KEYS].drop_duplicates()
        keep = cells.loc[cells.index.repeat(3)].reset_index(drop=True)
        keep["k"] = np.concatenate([rng_.choice(len(opts), 3, replace=False) for _ in range(len(cells))])
        keep = keep.join(opts, on="k").drop(columns="k")
        qb = q_all.merge(keep, on=selection.KEYS + ["encoding", "model"])
        top_ = qb[qb.val_ba >= qb.groupby(["dataset", "seed"]).val_ba.transform("max") - selection.TIE_TOL]
        qpick = top_.groupby(["dataset", "seed"]).test_balanced_accuracy.mean()
        d_ = (100 * (qpick - c_best)).rename("delta").dropna().reset_index()
        draws.append(hy.dataset_means(d_, True))
    tm = hy.tost(pd.concat(draws, axis=1).mean(axis=1))
    n.update(matchmean=pts(tm["mean"]), matchlo=pts(tm["ci90_low"]), matchhi=pts(tm["ci90_high"]))

    # Proposition 2(b) applicability and RBF alignment of the selected quantum option (deep review 2026-12-12,
    # descriptive, post hoc): bandwidth of the validation-selected option, share in the small-bandwidth regime
    # (s * 2 sqrt(R) <= 0.5, the largest |s u| on the scaled cube), and the mean gap by its alignment with the tuned RBF
    import ast
    qsel = q_all[q_all.val_ba >= q_all.groupby(selection.KEYS).val_ba.transform("max") - selection.TIE_TOL].copy()
    qsel["s"] = qsel.params.map(lambda p: (p if isinstance(p, dict) else ast.literal_eval(p)).get("s", np.nan))
    sq = qsel.s.quantile([0.25, 0.5, 0.75])
    n.update(selslo=pts(sq[0.25]), selsmed=pts(sq[0.5]), selshi=pts(sq[0.75]),
             sharesmalls=share(float((qsel.s * 2 * np.sqrt(qsel.R) <= 0.5).mean())),
             ckamed=pts(float(qsel.cka_vs_rbf.median())))
    cellk = qsel.groupby(selection.KEYS).cka_vs_rbf.median().rename("cka").reset_index()
    gk = g.merge(cellk, on=selection.KEYS)
    gk["band"] = pd.cut(gk.cka, [0, 0.6, 0.8, 0.95, 1.0001], labels=["a", "b", "c", "d"])
    for b_, grp in gk.groupby("band", observed=True):
        n[f"ckagap{b_}"], n[f"ckan{b_}"] = pts(grp.delta.mean()), f"{len(grp):,}".replace(",", r"\,")

    r16 = analysis.parent / "analysis_R16"
    if (r16 / "h3_sensitivities.csv").exists():                      # exploratory extension (protocol section 0.18)
        e = pd.read_csv(r16 / "h3_sensitivities.csv").iloc[0]
        n.update(rsixteenmean=pts(e["mean"]), rsixteenlo=pts(e.ci90_low), rsixteenhi=pts(e.ci90_high),
                 rsixteenptost=pval(e.p_tost), rsixteenlabel=tex(str(e.label).split(" (")[0]),
                 rsixteencells=f"{int(e.n_cells):,}".replace(",", r"\,"))

    figs = {"gap": g.assign(unit=g.dataset.map(_family_label)), "omega": om, "h3": r3, "h1sets": h1sets,
            "byunit": byunit, "dr": list(fx["dr"]), "R": list(fx["R"])}
    # Fig. 2(b): every estimate of the mean gap already reported, with its 90% interval (descriptive view, no new test)
    sv = pd.read_csv(analysis / "h3_sensitivities.csv").set_index("variant")
    est = [("primary (H3)", sv.loc["primary"], "confirmatory")]
    for key, lab in (("software-defect datasets not merged", "software-defect sets not merged"),
                     ("cells with classical validation BA >= 0.55", "classical model above chance"),
                     ("N_train as a covariate (gap at 1 000 rows, datasets not merged)", "adjusted for training size"),
                     ("Delta_sim (simulated encodings only)", "simulated encodings only")):
        if key in sv.index:
            est.append((lab, sv.loc[key], "sensitivity"))
    est = [(lab, float(r["mean"]), float(r.ci90_low), float(r.ci90_high), grp) for lab, r, grp in est]
    est += [("pipeline chosen end to end", te["mean"], te["ci90_low"], te["ci90_high"], "secondary"),
            ("end to end, equal options", tm["mean"], tm["ci90_low"], tm["ci90_high"], "secondary")]
    if (r16 / "h3_sensitivities.csv").exists():
        est.append(("$R = 16$ (exploratory)", float(e["mean"]), float(e.ci90_low), float(e.ci90_high), "exploratory"))
    figs["estimates"] = est
    rk = analysis / "rankings.csv"
    if rk.exists():
        rk = pd.read_csv(rk)
        figs["dr_rank"] = rk[(rk.factor == "dr") & (rk.R.astype(str) == "all")].set_index("level").mean_rank
    for k in ("nunitsabove", "nauditsurvived", "npercellsig", "gsmallgain"):    # counts in running text, as words
        if n.get(k) is not None:
            n[k + "w"] = WORDS.get(int(n[k]), n[k])
    return {k: v for k, v in n.items() if v is not None}, out, {"figs": figs, "confirm": conf}


# ---------- writers ----------
PREAMBLE = r"""%% Generated by make_numbers.py on {when}; do not edit. Source: {source}.
\makeatletter
\newcommand{\setnum}[2]{\@namedef{qn@#1}{#2}}
\newcommand{\N}[1]{\@ifundefined{qn@#1}{\textcolor{red}{[R:\,#1]}}{\@nameuse{qn@#1}}}
\newcommand{\setoutcome}[2]{\@namedef{qo@#1}{#2}\@namedef{qo@#1@#2}{}}
%% \outcome{test}{label}{text}: printed if this label is the outcome; all labels, marked, while the outcome is unknown
\newcommand{\outcome}[3]{\@ifundefined{qo@#1@#2}{\@ifundefined{qo@#1}{\textcolor{blue}{[if #1 is #2:]~#3}}{}}{#3}}
\makeatother
"""


def write_numbers(n: dict, out: dict, source: str, draft: bool):
    lines = [PREAMBLE.replace("{when}", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")).replace("{source}", source)]
    if draft:
        lines.append(r"\AtBeginDocument{\begin{center}\textcolor{red}{\Large DRAFT --- numbers below are not study data}"
                     r"\end{center}}")
    lines += [rf"\setnum{{{k}}}{{{v}}}" for k, v in sorted(n.items())]
    lines += [rf"\setoutcome{{{k}}}{{{v}}}" for k, v in sorted(out.items())]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n")


def write_datasets_table():
    t = pd.read_csv(BENCH / "configs" / "datasets.csv")
    core = t[t.role.astype(str).str.startswith("core suite")].sort_values("n_features")
    rows = [(tex(r.dataset) + (r"$^{\dagger}$" if r.dataset in FAMILY else ""), f"OpenML {int(r.openml_data_id)}",
             int(r.n_instances), int(r.n_features)) for r in core.itertuples()]
    rows += [(e, b, c, d) for a, b, c, d, e in EXTRA_DATASETS]
    thin = lambda v: f"{v:,}".replace(",", r"\,") if v >= 10000 else str(v)
    body = "\n".join(rf"{r[0] if '$' in r[0] else tex(r[0])} & {r[1]} & {thin(r[2])} & {thin(r[3])} \\" for r in rows)
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / "datasets.tex").write_text(rf"""%% Generated by make_numbers.py from qfront-bench/configs/datasets.csv
\begin{{table}}[!tbp]
\centering\footnotesize
\caption{{The 26 datasets. Rows: instances in the source; features: raw feature count before one-hot encoding. The
six software-defect datasets ($\dagger$) form one statistical unit (21 units). Design per dataset and seed: 8 reductions
$\times$ 3 target dimensions $\times$ 6 encodings $\times$ 2 kernels = 288 quantum cells, and 3 classical models $\times$ 8 reductions $\times$ 3 target dimensions = 72 classical cells; the exploratory extension to $R = 16$ adds 96 and 24.}}
\label{{tab:datasets}}
\begin{{tabular}}{{@{{}}llrr@{{}}}}
\toprule
Dataset & Source & Rows & Features \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def write_confirm_table(conf: pd.DataFrame | None, n: dict):
    get = lambda k: rf"\N{{{k}}}"
    rows = [("H1: reduction explains more variance than encoding", r"$\omega^2_{\mathrm{DR}} - \omega^2_{\mathrm{Enc}}$ (logit of BA)",
             get("honediff"), rf"{get('honelo')} to {get('honehi')}", "jackknife", get("honep"), get("honepholm")),
            ("H3: quantum gains less than 1 point", r"$\bar\Delta$ (points)", get("hthreemean"),
             rf"{get('hthreelo')} to {get('hthreehi')}", r"$t$ vs $+1$", get("hthreep"), get("hthreepholm")),
            ("H4: best reduction changes with $R$", r"$\omega^2_{\mathrm{DR}\times R}$", get("hfouromega"), rf"{get('hfourlo')} to {get('hfourhi')}",
             r"$F$, GG", get("hfourp"), get("hfourpholm"))]
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (HERE / "tables" / "confirm.tex").write_text(rf"""%% Generated by make_numbers.py
\begin{{table}}[!tbp]
\centering\footnotesize
\caption{{The three pre-specified tests. Intervals: 95\% jackknife over units (H1), 90\% $t$ over units (H3) and 95\% two-stage bootstrap over units and seeds, on the balanced-accuracy scale of the H4 estimate (H4, descriptive, added after review).
H1 and H3 are one-sided. $p_{{\mathrm{{Holm}}}}$: adjusted over the three tests at a familywise level of 0.05. The $F$ test of H4 uses the Greenhouse--Geisser (GG) correction; H4 also requires
$\omega^2 \ge 0.01$ and a clear change of the best reduction on at least two datasets (Section~\ref{{sec:stats}}).}}
\label{{tab:confirm}}
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}p{{2.8cm}}p{{2.1cm}}rp{{1.9cm}}lll@{{}}}}
\toprule
Hypothesis & Quantity & Estimate & Interval & Test & $p$ & $p_{{\mathrm{{Holm}}}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def write_figures(figs: dict | None, draft: bool):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    (HERE / "figures").mkdir(exist_ok=True)
    mark = (lambda ax: ax.text(0.5, 0.5, "DRAFT - not study data", transform=ax.transAxes, ha="center",
                               color="red", alpha=0.35, fontsize=20, rotation=20)) if draft else (lambda ax: None)
    empty = lambda ax: ax.text(0.5, 0.5, "awaiting the confirmatory run", transform=ax.transAxes, ha="center", color="grey")

    # Supplementary Fig. S1: gap per unit (was the main-text forest plot)
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    ax.axvspan(-1, 1, color="0.9", zorder=0)
    ax.axvline(0, color="0.5", lw=0.6)
    if figs:
        from scipy import stats
        g = figs["gap"]
        seed = g.groupby(["unit", "seed"]).delta.mean()
        u = seed.groupby("unit").agg(["mean", "std", "count"]).sort_values("mean")
        half = stats.t.ppf(0.975, u["count"] - 1) * u["std"] / np.sqrt(u["count"])
        y = np.arange(len(u))
        ax.errorbar(u["mean"], y, xerr=half, fmt="o", ms=3.5, color=BLUE, ecolor=BLUE, lw=0.9)
        r3 = figs["h3"]
        ax.errorbar([r3["mean"]], [-1.5], xerr=[[r3["mean"] - r3["ci90_low"]], [r3["ci90_high"] - r3["mean"]]],
                    fmt="D", ms=5.5, color=VERMILION, ecolor=VERMILION, lw=1.4)
        ax.set_yticks(list(y) + [-1.5], [s.replace("-", "\u2011") for s in u.index] + ["pooled (90% CI)"])
    else:
        empty(ax)
        ax.set_yticks([])
    ax.set_xlabel("Gap Q \u2212 C* (points of test balanced accuracy)")
    mark(ax)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "fig_gap_units.pdf")
    plt.close(fig)

    # Fig. 2 (headline): (a) matched accuracies per cell, (b) every estimate of the mean gap against the margin.
    # Message: accuracy varies along the diagonal (reduction, dataset); the quantum stage moves it little off it.
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})
    if figs and "estimates" in figs:
        g = figs["gap"]
        sup = g.dr.isin(["nca", "mutual_info"])
        lo_, hi_ = 0.3, 1.0
        ax.fill_between([lo_, hi_], [lo_ - 0.01, hi_ - 0.01], [lo_ + 0.01, hi_ + 0.01], color="0.85", lw=0, zorder=0)
        ax.plot([lo_, hi_], [lo_, hi_], color="0.3", lw=0.7, zorder=1)
        ax.scatter(g.c[~sup], g.q[~sup], s=2, color="0.55", alpha=0.35, lw=0, zorder=2,
                   label="unsupervised reductions")
        ax.scatter(g.c[sup], g.q[sup], s=2, color=BLUE, alpha=0.45, lw=0, zorder=3, label="NCA and mutual information")
        ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_); ax.set_aspect("equal")
        ax.set_xlabel("classical $C^*$ (test balanced accuracy)")
        ax.set_ylabel("quantum $Q$ (test balanced accuracy)")
        ax.annotate("along the diagonal:\ndataset, then reduction", xy=(0.62, 0.62), xytext=(0.64, 0.36), fontsize=6.5,
                    color="0.25", arrowprops=dict(arrowstyle="-|>", color="0.4", lw=0.6))
        ax.annotate("off the diagonal: $\\Delta$\n(quantum stage\nand selection noise)", xy=(0.80, 0.765), xytext=(0.80, 0.50), fontsize=6.5,
                    color="0.25", ha="left", arrowprops=dict(arrowstyle="-|>", color="0.4", lw=0.6))
        ax.legend(loc="upper left", frameon=False, markerscale=4, fontsize=6.5, handletextpad=0.2)
        est = figs["estimates"]
        y = np.arange(len(est))[::-1]
        ax2.axvspan(-1, 1, color="0.9", zorder=0)
        ax2.axvline(0, color="0.5", lw=0.6)
        sty = {"confirmatory": (VERMILION, "D", 5), "sensitivity": (BLUE, "o", 4), "secondary": (ORANGE, "s", 4),
               "exploratory": (GREY, "^", 4.5)}
        for yv, (lab, m_, l_, h_, grp) in zip(y, est):
            col, mk, ms = sty[grp]
            ax2.errorbar([m_], [yv], xerr=[[m_ - l_], [h_ - m_]], fmt=mk, ms=ms, color=col, ecolor=col, lw=1.2, capsize=0)
        ax2.set_yticks(y, [t[0] for t in est])
        ax2.set_xlim(-1.6, 1.6)
        ax2.text(0, len(est) - 0.45, "equivalence margin $\\pm$1 point", ha="center", fontsize=6.5, color="0.35")
        ax2.set_ylim(-0.7, len(est) - 0.05)
        ax2.set_xlabel("mean gap $Q - C^*$ (points; 90% CI over units)")
    else:
        empty(ax); empty(ax2)
    ax.set_title("(a)", loc="left", fontsize=8)
    ax2.set_title("(b)", loc="left", fontsize=8)
    mark(ax)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(HERE / "figures" / "fig_matched.pdf")
    plt.close(fig)

    # Fig. 3: (a) omega squared by term as a dot plot with intervals, (b) the H1 difference for three sets of reductions.
    # Sized for one journal column (89 mm), 7 pt text, horizontal labels.
    plt.rcParams["font.size"] = 7
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.3), gridspec_kw={"height_ratios": [1.8, 1]})
    om = figs["omega"] if figs else None
    if om is not None:
        mains = om.loc[["DR", "R", "Enc", "QModel"]].sort_values("omega2_within", ascending=False)
        inter = om.loc[list(om[om.index.str.contains(" x ")].omega2_within.nlargest(4).index)]
        o = pd.concat([mains, inter])
        y = np.r_[np.arange(len(mains)), np.arange(len(inter)) + len(mains) + 0.8][::-1]
        has = {"two_stage_low", "two_stage_high"} <= set(o.columns)
        for yv, (k, r) in zip(y, o.iterrows()):
            col = BLUE if k in ("DR", "R") else GREY
            ax.plot([0, max(r.omega2_within, 0)], [yv, yv], color=col, lw=0.6, alpha=0.5)
            if has:
                ax.plot([r.two_stage_low, r.two_stage_high], [yv, yv], color=col, lw=1.6, solid_capstyle="butt")
            ax.plot([max(r.omega2_within, 0)], [yv], "o", color=col, ms=4.5)
        ax.set_yticks(y, [" \u00d7 ".join(NAMES.get(t, t) for t in k.split(" x ")) for k in o.index])
        ax.axhline(len(inter) - 0.1, color="0.8", lw=0.5)
        ax.text(ax.get_xlim()[1], len(inter) + len(mains) + 0.2, "main effects", ha="right", va="bottom", fontsize=6.5, color="0.4")
        ax.text(ax.get_xlim()[1], len(inter) - 0.3, "largest interactions", ha="right", va="top", fontsize=6.5, color="0.4")
        ax.set_xlim(left=0)
        sets = figs["h1sets"]
        yy = np.arange(len(sets))[::-1]
        for yv, (lab, est, lo, hi) in zip(yy, sets):
            col = BLUE if lo > 0 else GREY
            ax2.errorbar([est], [yv], xerr=[[est - lo], [hi - est]], fmt="o", color=col, ecolor=col, ms=4.5, lw=1.6)
        ax2.axvline(0, color="0.5", lw=0.6)
        ax2.set_yticks(yy, [t[0] for t in sets])
        ax2.set_ylim(-0.5, len(sets) - 0.5)
    else:
        empty(ax); empty(ax2)
    ax.set_xlabel("$\\omega^2$ within dataset and seed (95% CI)")
    ax.set_title("(a)", loc="left", fontsize=8)
    ax2.set_xlabel("$\\omega^2_{\\mathrm{reduction}} - \\omega^2_{\\mathrm{encoding}}$ (95% CI)")
    ax2.set_title("(b)", loc="left", fontsize=8)
    mark(ax)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "fig_variance.pdf")
    plt.rcParams["font.size"] = 8
    plt.close(fig)

    # Fig. 4: accuracy of each reduction relative to the mean of the eight, at each R (heatmap), and its mean rank.
    plt.rcParams["font.size"] = 7
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(4.6, 2.9), gridspec_kw={"width_ratios": [1.5, 1]}, sharey=True)
    if figs:
        from matplotlib.colors import TwoSlopeNorm
        by, drs, Rs = figs["byunit"], figs["dr"], figs["R"]
        by = by - by.mean(axis=1, keepdims=True)                 # within each unit and R: difference from the mean reduction
        from scipy import stats
        m = 100 * by.mean(axis=0)                                # (dr, R) in points
        half = 100 * stats.t.ppf(0.975, by.shape[0] - 1) * by.std(axis=0, ddof=1) / np.sqrt(by.shape[0])
        order = np.argsort(-m.mean(axis=1))
        M, H = m[order], half[order]
        lim = np.abs(M).max()
        ax.imshow(M, cmap="PuOr_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        for r_ in range(M.shape[0]):
            for c_ in range(M.shape[1]):
                v = M[r_, c_]
                unsure = abs(v) <= H[r_, c_]                   # 95% interval over units includes zero
                ax.text(c_, r_, f"{v:+.1f}", ha="center", va="center", fontsize=7,
                        color="0.45" if unsure else ("white" if abs(v) > 0.55 * lim else "black"),
                        fontstyle="italic" if unsure else "normal")
        labs = [NAMES.get(drs[i], drs[i]).replace("the ", "") for i in order]
        ax.set_yticks(range(len(labs)), labs)
        ax.set_xticks(range(len(Rs)), [f"$R = {r}$" for r in Rs])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("(a) points vs the mean reduction", loc="left", fontsize=7)
        if "dr_rank" in figs:
            rk = figs["dr_rank"]
            v = [rk.get(drs[i], np.nan) for i in order]
            col = [BLUE if drs[i] in ("nca", "mutual_info") else GREY for i in order]
            ax2.hlines(range(len(v)), 1, v, color=col, lw=0.8)
            ax2.scatter(v, range(len(v)), color=col, s=16, zorder=3)
            ax2.set_xlim(1, 8)
            ax2.set_xticks([1, 2, 4, 6, 8])
            ax2.set_xlabel("mean rank over 26 datasets\n(1 = best)")
        ax2.set_title("(b) mean rank", loc="right", fontsize=7)
        ax2.tick_params(axis="y", length=0)
    else:
        empty(ax); empty(ax2)
    mark(ax)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(HERE / "figures" / "fig_reduction.pdf")
    plt.rcParams["font.size"] = 8
    plt.close(fig)


# ---------- supplementary tables (supplement.tex) ----------
def _longtable(name, caption, label, cols, header, body, note=""):
    (HERE / "tables" / f"{name}.tex").write_text(
        f"%% Generated by make_numbers.py; do not edit.\n\\begingroup\\scriptsize\\setlength{{\\tabcolsep}}{{1.8pt}}\n"
        f"\\begin{{longtable}}{{{cols}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{header} \\\\\n\\midrule\n"
        f"\\endfirsthead\n\\toprule\n{header} \\\\\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n"
        + "\n".join(" & ".join(r) + r" \\" for r in body) + f"\n\\end{{longtable}}\n{note}\\endgroup\n")


def _f(x, d=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _p(x):
    return "--" if not np.isfinite(x) else ("$<0.001$" if x < 0.001 else f"{x:.3f}")


def write_supplement_tables(analysis: Path, figs: dict):
    nm = lambda k: tex(NAMES.get(k, k))
    pc = pd.read_csv(analysis / "per_cell_gaps.csv")
    up = pc[pc.mean_delta > 1].sort_values(["dataset", "dr", "R"])
    body = [(tex(r.dataset), nm(r.dr), str(int(r.R)), str(int(r.n_seeds)), _f(r.mean_delta), _f(r.ci_low), _f(r.ci_high),
             _p(r.p_wilcoxon_greater), _p(r.p_bh)) for r in up.itertuples()]
    _longtable("s2_percell", rf"Cells (dataset, reduction, $R$) whose mean gap $\Delta$ over seeds exceeded $+1$ point: "
               rf"{len(up)} of {len(pc)}. Interval: 95\% over seeds. $p$: one-sided Wilcoxon signed-rank over seeds "
               rf"(quantum better); $p_{{\mathrm{{BH}}}}$: Benjamini--Hochberg over all {len(pc)} cells; "
               rf"{int((pc.p_bh <= 0.05).sum())} cells had $p_{{\mathrm{{BH}}}} \le 0.05$. Descriptive: seeds re-split the same data.",
               "tab:s2", "@{}llrrrrrrr@{}", r"Dataset & Reduction & $R$ & Seeds & $\bar\Delta$ & Low & High & $p$ & $p_{\mathrm{BH}}$", body)
    au = analysis / "audit.csv"
    if au.exists():
        a = pd.read_csv(au).sort_values(["dataset", "dr", "R"])
        yes = lambda b: r"\checkmark" if b else "--"
        body = [(tex(r.dataset), nm(r.dr), str(int(r.R)), _f(r.gain_cstar), _f(r.gain_rff), _f(r.gain_kernels),
                 _f(r.gain_twin), _f(r.gain_sweep), f"{r.closed_form_share:.1f}", yes(r.survived), yes(r.survived_sim))
                for r in a.itertuples()]
        _longtable("s3_audit", r"Attribution audit of the cells of Table~\ref{tab:s2}. Columns: mean gain over seeds of the "
                   r"selected quantum option (points) over $C^\ast$, the random-feature control (RFF, $2^{n}$ features), the "
                   r"validation-better of the tuned RBF and polynomial kernels, the Gaussian twin of the circuit (averaged over "
                   r"the seeds that selected a simulated encoding) and the RBF regularisation sweep. A check passes when the "
                   r"gain exceeds 1 point. Closed: share of seeds with a closed-form encoding selected. Strict: all four checks "
                   r"passed, a closed form in any seed failing the twin check; Seed: all four passed with the twin check on the "
                   rf"simulated-encoding seeds only ({int(a.survived.sum())} and {int(a.survived_sim.sum())} of {len(a)}).",
                   "tab:s3", "@{}llrrrrrrrcc@{}",
                   r"Dataset & Reduction & $R$ & $C^\ast$ & RFF & Kernels & Twin & Sweep & Closed & Strict & Seed", body)
    pf = pd.read_csv(analysis / "pareto.csv")
    pf = pf[(pf.scope != "pooled") & (pf.cost_axis == "core_hours")].sort_values(["scope", "core_hours"])
    body = [(tex(r.scope), r.side, nm(r.dr), str(int(r.R)), nm(r.encoding) if r.encoding != "-" else "--", nm(r.model),
             f"{100 * r.test_balanced_accuracy:.2f}", f"{3600 * r.core_hours:.1f}") for r in pf.itertuples()]
    _longtable("s4_pareto", r"Per-dataset fronts of mean test balanced accuracy (points) against CPU time per cell "
               r"(seconds, mean over seeds): configurations not beaten on both axes by another.", "tab:s4",
               "@{}lllrllrr@{}", r"Dataset & Side & Reduction & $R$ & Encoding & Model & BA & CPU s", body)
    if figs:
        from scipy.stats import skew
        g = figs["gap"]
        seed = g.groupby(["unit", "seed"]).delta.mean()
        u = seed.groupby("unit").agg(["count", "mean", "var"]).sort_values("var")
        body = [(tex(k), str(int(r["count"])), _f(r["mean"]), _f(r["var"], 3)) for k, r in u.iterrows()]
        _longtable("s5_units", rf"Spread of the gap by statistical unit: number of seeds, mean of the seed means of $\Delta$ "
                   rf"(points) and their variance. Ratio of the largest to the smallest variance: {u['var'].max() / u['var'].min():.1f}; "
                   rf"skewness of the {len(u)} unit means: {float(skew(u['mean'])):.2f}. Descriptive."
                   "", "tab:s5", "@{}lrrr@{}", r"Unit & Seeds & Mean & Variance", body)
    rk = pd.read_csv(analysis / "rankings.csv")
    body = [(tex(str(r.factor)), str(r.R), nm(str(r.level)), _f(r.mean_rank), "yes" if r.separated_from_best else "no",
             _f(r.critical_difference), _p(r.p_friedman), str(int(r.n_datasets))) for r in rk.itertuples()]
    _longtable("s6_rankings", r"Mean rank of each level within a dataset (1 = best mean test balanced accuracy), Friedman "
               r"test and Nemenyi critical difference (CD) at 0.05 per factor and target dimension~\cite{demsar2006statistical}. "
               r"Separated: the level's mean rank differs from the best by more than the CD.", "tab:s6",
               "@{}llllrrrr@{}", r"Factor & $R$ & Level & Mean rank & Separated & CD & $p$ & Datasets", body)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("campaign", nargs="?")
    p.add_argument("analysis", nargs="?")
    p.add_argument("--draft", action="store_true")
    p.add_argument("--pilot-seed-sd", nargs=2, type=float, metavar=("SD", "UPPER"))
    p.add_argument("--figs-cache", help="pickle the figure data here (to redraw with --figs-only)")
    p.add_argument("--figs-only", help="redraw the figures from a pickle written by --figs-cache; nothing else")
    a = p.parse_args(argv)
    if a.figs_only:
        import pickle
        write_figures(pickle.load(open(a.figs_only, "rb")), False)
        print("figures redrawn")
        return
    write_datasets_table()
    if not a.campaign:
        write_numbers({}, {}, "no campaign (placeholders)", False)
        write_confirm_table(None, {})
        write_figures(None, False)
        print("placeholders written")
        return
    camp, ana = Path(a.campaign), Path(a.analysis)
    report = (ana / "report.md").read_text()
    if "**Status: confirmatory.**" not in report and not a.draft:
        sys.exit(f"{ana / 'report.md'} is not confirmatory; refusing (use --draft only to check the layout)")
    n, out, extra = compute(camp, ana, a.pilot_seed_sd)
    write_numbers(n, out, f"{camp} / {ana}", a.draft)
    write_confirm_table(extra["confirm"], n)
    if a.figs_cache:
        import pickle
        pickle.dump(extra["figs"], open(a.figs_cache, "wb"))
    write_figures(extra["figs"], a.draft)
    write_supplement_tables(ana, extra["figs"])
    used = set(re.findall(r"\\N\{(\w+)\}", "".join(p.read_text() for p in (HERE / "sections").glob("*.tex"))))
    used |= set(re.findall(r"\\N\{(\w+)\}", (HERE / "tables" / "confirm.tex").read_text()))
    missing = sorted(used - set(n))
    print(f"{len(n)} numbers, outcomes {json.dumps(out)}; still placeholders: {missing or 'none'}")


if __name__ == "__main__":
    main()
