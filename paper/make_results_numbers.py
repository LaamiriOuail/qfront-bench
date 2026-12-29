"""Results macros and figures from the files in results/ (written by analysis/extension_analysis.py) -> numbers_res.tex.

    EXT=path/to/extension PYTHONPATH=../../qfront-bench/src ../../qfront-bench/.venv/bin/python make_results_numbers.py

EXT (optional) is the qfront-extension output folder; without it the refit macros stay undefined.
The core figures (Figs. 2 and 6, Fig. S1) are redrawn from results/figs_core.pkl:
    ../../qfront-bench/.venv/bin/python make_numbers.py --figs-only results/figs_core.pkl

Reads results/x1.json, blocks.json, block_e_model.json, s8_summary.json, s8_loss.csv, s8_cells.parquet,
mps_scaling.csv and
core_rows.parquet (refit check and Fig. heatmap). Writes numbers_res.tex and figures/fig_loss.pdf,
fig_supervision.pdf, fig_mps.pdf, fig_heatmap.pdf (style: figstyle.py). Every macro is defined with \\setnum (numbers.tex); never edit numbers_res.tex by hand.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
BLUE, SKY, ORANGE, VERMILION, GREEN, PURPLE, GREY, BLACK = ("#0072B2", "#56B4E9", "#E69F00", "#D55E00", "#009E73",
                                                            "#CC79A7", "#8C8C8C", "#000000")
DR_NAME = {"pca": "PCA", "kernel_pca": "kernel PCA", "fastica": "FastICA", "nca": "NCA", "umap": "UMAP",
           "autoencoder": "autoencoder", "random_projection": "random projection", "mutual_info": "mutual information",
           "nca_perm": "NCA, permuted labels", "pls": "PLS"}
SHORT = {"default-of-credit-card-clients": "credit default", "fashion-mnist-shirt-vs-dress": "Fashion-MNIST",
         "Bioresponse": "Bioresponse", "hidden-manifold-m4-D256": "hidden manifold, m = 4",
         "hidden-manifold-m12-D256": "hidden manifold, m = 12", "pc1": "pc1"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def m(x, d=2):
    s = f"{x:.{d}f}"
    if s.startswith("-0") and float(s) == 0:
        s = s[1:]
    return rf"\ensuremath{{{s}}}"


def pv(p):
    return r"\ensuremath{< 0.001}" if p < 0.001 else rf"\ensuremath{{= {p:.3f}}}"


def pc(x, d=0):
    return rf"\ensuremath{{{100 * x:.{d}f}\%}}"


n: dict[str, str] = {}

# ---- X1, X2 and PLS (block A)
x = json.load(open(RES / "x1.json"))
dp = pd.Series(x["diff_points"])
n["xonemean"] = m(x["mean_diff"])
n["xonet"] = m(x["t"])
n["xonep"] = pv(x["p"])
n["xoneholm"] = pv(x["holm"]["X1"])
n["xtwoholm"] = pv(x["holm"]["X2"])
n["xonenpos"] = str(int((dp > 0).sum()))
n["xonemin"], n["xonemax"] = m(dp.min()), m(dp.max())
n["xoneminset"], n["xonemaxset"] = SHORT[dp.idxmin()], SHORT[dp.idxmax()]
merged = [v for k, v in dp.items() if not k.startswith("hidden")] + [dp.filter(like="hidden").mean()]
tm = stats.ttest_1samp(merged, 0, alternative="greater")
n["xonemergedmean"], n["xonemergedp"], n["xonemergedn"] = m(np.mean(merged)), pv(tm.pvalue), str(len(merged))
n["xoneshare"] = m(x["share_surviving_pooled"])
pls = pd.Series(x["pls_minus_pca"])
n["plsmin"], n["plsmax"], n["plsnpos"] = m(pls.min()), m(pls.max()), str(int((pls > 0).sum()))
A = pd.DataFrame(x["A_classical"])

# ---- reduction loss (reference arm)
s8 = json.load(open(RES / "s8_summary.json"))
L = pd.read_csv(RES / "s8_loss.csv", index_col="dr")
L.columns = [int(c) for c in L.columns]
n["lossmean"], n["lossse"] = m(s8["loss"]["mean"]), m(s8["loss"]["se"])
n["losspos"], n["lossn"] = str(s8["loss"]["n_units_pos"]), str(s8["loss"]["n"])
n["qlossmean"] = m(s8["qloss"]["mean"])
lo, hi = L.stack().idxmin(), L.stack().idxmax()
n["lossmin"], n["lossmindr"], n["lossminR"] = m(L.loc[lo]), DR_NAME[lo[0]], str(lo[1])
n["lossmax"], n["lossmaxdr"], n["lossmaxR"] = m(L.loc[hi]), DR_NAME[hi[0]], str(hi[1])
n["lossmonotone"] = str(int((L[2] > L[4]).mul(L[4] > L[8]).sum()))
n["lossncatwo"], n["lossncaeight"] = m(L.loc["nca", 2]), m(L.loc["nca", 8])
n["losspcatwo"], n["losspcaeight"] = m(L.loc["pca", 2]), m(L.loc["pca", 8])
n["lossumaptwo"], n["lossumapeight"] = m(L.loc["umap", 2]), m(L.loc["umap", 8])
v = s8["valselected"]
pu = pd.Series(v["per_unit"])

# accuracy levels, unit spread and the cases where reducing helped (results/s8_cells.parquet, one row per cell)
S8 = pd.read_parquet(RES / "s8_cells.parquet")
S8["unit"] = S8.dataset.map(lambda d: "software-defect family" if d in {"jm1", "kc1", "kc2", "pc1", "pc3", "pc4"} else d)
uw = lambda df, col: df.groupby(["unit", "dataset"])[col].mean().groupby("unit").mean()    # unit means
full1 = S8.drop_duplicates(["dataset", "seed"])
n["fullba"], n["cstarba"], n["qba"] = (m(uw(df, c).mean(), 3) for df, c in ((full1, "full"), (S8, "c"), (S8, "q")))
UL = uw(S8, "loss")
n["lossunitmin"], n["lossunitminname"] = m(UL.min()), UL.idxmin()
n["lossunitmax"], n["lossunitmaxname"] = m(UL.max()), UL.idxmax()
comb = S8.groupby(["dataset", "dr", "R"]).loss.mean()
n["nlossneg"], n["nlosscombos"] = str(int((comb < 0).sum())), str(len(comb))
n["valselmean"], n["valselse"], n["valselpos"] = m(v["mean"]), m(v["se"]), str(v["n_units_pos"])
n["valselneg"], n["valselnegmax"] = str(int((pu < 0).sum())), m(-pu.min())
n["valselnca"], n["valselmi"] = pc(v["dr_share"]["nca"]), pc(v["dr_share"]["mutual_info"])

# ---- extended baselines and budget (blocks B, F)
b = json.load(open(RES / "blocks.json"))
e, c0 = b["ext_gap"], b["core_gap"]
n["extmean"], n["extlo"], n["exthi"], n["extplowhalf"] = m(e["mean"]), m(e["lo"]), m(e["hi"]), pv(e["p_low05"])
n["cstargain"] = m(b["cstar_gain_points"])
ws = b["ext_winshare"]
n["winrff"], n["wingbt"], n["winrbf"], n["winard"], n["winpoly"] = (pc(ws[k]) for k in
                                                                   ("rff_linear", "gbt", "rbf_svm", "ard_rbf_svm", "poly_svm"))
nc = b["nonconv"]
n["nonconvpoly"], n["nonconvard"], n["nonconvrff"] = pc(nc["poly_svm"]), pc(nc["ard_rbf_svm"]), pc(nc["rff_linear"])
q = b["q_minus_model"]
for k, name in (("knn", "knn"), ("mlp", "mlp"), ("logreg", "logreg"), ("poly_svm", "poly"), ("ard_rbf_svm", "ard"),
                ("rff_linear", "rff")):
    n[f"qminus{name}"] = m(q[k])
for k, name in (("10v10", "ten"), ("20v20", "twenty"), ("40v40", "forty"), ("10v40", "tenforty")):
    d = b["budget"][k]
    n[f"bud{name}"], n[f"bud{name}lo"], n[f"bud{name}hi"] = m(d["mean"]), m(d["lo"]), m(d["hi"])

# ---- Bloch (block C) and orientation (block D)
bl = pd.DataFrame(b["bloch"])
n["blochmaxabs"] = m(bl.loc["blochRBF_minus_PQK"].abs().max())
n["blochlinmin"], n["blochlinmax"] = m(-bl.loc["blochLin_minus_PQK"].max()), m(-bl.loc["blochLin_minus_PQK"].min())
for enc, name in (("E1", "one"), ("E2p", "twop"), ("E5", "five"), ("E6", "six")):
    n[f"pqkrbf{name}"] = m(bl.loc["PQK_minus_RBF", enc])
o = pd.DataFrame(b["orient"], columns=["model", "encoding", "tr", "mean", "meanabs", "sd", "n"])
o[["mean", "meanabs"]] = o[["mean", "meanabs"]].astype(float)
n["orientrbf"] = m(b["orient_rbf_maxabs"])
e1 = o[(o.encoding == "E1")]
n["orientoneperm"] = m(e1[e1.tr != "rot"].meanabs.max())
n["orientonerot"] = m(e1[e1.tr == "rot"].meanabs.mean(), 1)
ent = o[o.encoding.isin(["E5", "E6"])]
n["oriententmin"], n["oriententmax"] = m(ent.meanabs.min(), 1), m(ent.meanabs.max(), 1)
n["oriententshift"] = m(ent["mean"].abs().max())

# ---- diagnostics (block E)
de = json.load(open(RES / "block_e_model.json"))
n["diaglodo"] = m(de["lodo_r2"], 3)
n["diagmixed"] = "converged" if de["mixed_converged"] else "did not converge"
sp = de["spearman_pooled"]
n["diagcka"], n["diaglogg"], n["diagkta"] = m(sp["cka_vs_rbf"]), m(sp["log_g"]), m(sp["kta"])
dg = b["diag"]
n["diagmaxrho"] = m(max(abs(v) for k in ("probe_vs_delta_by_ds", "fisher_vs_delta_by_ds", "E1_fourth_vs_gap_by_ds",
                                         "fourth_moment", "d_eff") for v in dg[k].values()))

# ---- simulability (X3)
s = pd.read_csv(RES / "mps_scaling.csv")
mp = s[s.method == "mps"]
n["mpsmaxn"] = str(int(mp.n_qubits.max()))
bond = mp.groupby("encoding").max_bond.max()
n["bondtwop"], n["bondfive"], n["bondsix"] = (str(int(bond[k])) for k in ("E2p", "E5", "E6"))
r = mp[(mp.encoding == "E6") & (mp.n_qubits == mp.n_qubits.max())].iloc[0]
n["mpssixs"], n["mpssixgb"] = str(int(round(r.total_s))), m(r.peak_rss_mb / 1000)
r = mp[(mp.encoding == "E2p") & (mp.n_qubits == mp.n_qubits.max())].iloc[0]
n["mpstwops"] = m(r.total_s, 1)
sv = s[(s.method == "statevector") & s.skipped.isna()]
r = sv[(sv.encoding == "E2p")].sort_values("n_qubits").iloc[-1]
n["svmaxn"], n["svtwops"], n["svtwopgb"] = str(int(r.n_qubits)), str(int(round(r.total_s))), m(r.peak_rss_mb / 1000, 1)
n["mpsN"] = str(int(s.N.iloc[0]))

# ---- budget-40 refit against the core (needs the extension folder: EXT=.../extension)
import os, glob
if os.environ.get("EXT"):
    u = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{os.environ['EXT']}/budget/*.parquet")], ignore_index=True)
    K = ["dataset", "seed", "dr", "R"]
    key = K + ["model", "encoding"]
    a = u[(u.side == "quantum") & (u.budget == 40)].set_index(key)
    cq = pd.read_parquet(RES / "core_rows.parquet", columns=key + ["side", "val_ba", "test_balanced_accuracy"])
    cq = cq[cq.R.isin([2, 4, 8]) & cq.seed.between(1, 10) & (cq.side == "quantum")].set_index(key)
    j = a[["val_ba", "test_balanced_accuracy", "n_tied"]].join(cq[["val_ba", "test_balanced_accuracy"]], rsuffix="_c",
                                                               how="inner")
    dif = (j.test_balanced_accuracy - j.test_balanced_accuracy_c).abs() > 1e-9
    assert (j.val_ba - j.val_ba_c).abs().max() < 1e-12 and (j[dif].n_tied > 1).all()
    n["refitoptions"] = f"{len(j):,}".replace(",", r"\,")
    n["refitsame"] = pc(1 - dif.mean())
    n["refitmeanabs"] = m(100 * (j.test_balanced_accuracy - j.test_balanced_accuracy_c).abs().mean(), 2)
    n["refitmaxabs"] = m(100 * (j.test_balanced_accuracy - j.test_balanced_accuracy_c).abs().max(), 1)



def write_numbers():
    lines = ["%% generated by make_results_numbers.py; never edit by hand"] + \
            [rf"\setnum{{{k}}}{{{val}}}" for k, val in sorted(n.items())]
    (HERE / "numbers_res.tex").write_text("\n".join(lines) + "\n")


write_numbers()

# ---- Supplementary Tables S7 (loss by reduction and R, classical with 95% interval over units; quantum) and
# S8 (per unit: accuracy on all features, on reduced features, average and validation-selected loss)
QL = pd.read_csv(RES / "s8_qloss.csv", index_col="dr")
QL.columns = [int(c) for c in QL.columns]
UDR = S8.groupby(["dr", "R", "unit", "dataset"]).loss.mean().groupby(["dr", "R", "unit"]).mean()
half = UDR.groupby(["dr", "R"]).agg(lambda x: stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
rows = []
for dr in L.mean(axis=1).sort_values().index:
    rows.append(f"{DR_NAME[dr]} & " + " & ".join(f"{L.loc[dr, r]:.2f} ({half[(dr, r)]:.2f})" for r in (2, 4, 8)) + " & "
                + " & ".join(f"{QL.loc[dr, r]:.2f}" for r in (2, 4, 8)) + r" \\")
fu, cu = uw(full1, "full"), uw(S8, "c")
urows = [f"{k.replace('_', chr(92) + '_')} & {100 * fu[k]:.1f} & {100 * cu[k]:.1f} & ${UL[k]:.2f}$ & ${pu[k]:.2f}$" + r" \\"
         for k in UL.sort_values(ascending=False).index]
tab = r"""%% generated by make_results_numbers.py from results/s8_cells.parquet, s8_loss.csv, s8_qloss.csv, s8_summary.json;
%% never edit by hand
\begin{table}[htbp]
\centering\footnotesize
\caption{Accuracy lost to the reduction, in points of test balanced accuracy: the best classical model tuned on all
features minus the best model on the reduced features, each selected on validation; mean over seeds, then datasets,
then the 21 units. $C^\ast$: classical side, with the half-width of its 95\% $t$-interval over the units in brackets;
$Q$: quantum side, against the same full-feature classical reference. Exploratory (reference arm added after the core
results).}
\label{tab:loss}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{$C^\ast$} & \multicolumn{3}{c}{$Q$} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Reduction & $R=2$ & $R=4$ & $R=8$ & $R=2$ & $R=4$ & $R=8$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering\footnotesize
\caption{The reference comparison per unit. Test balanced accuracy (\%) of the best classical model tuned on all
features ($C^\ast_{\mathrm{full}}$) and on the reduced features ($C^\ast$, mean over the eight reductions and
$R\in\{2,4,8\}$); the average loss $C^\ast_{\mathrm{full}}-C^\ast$ in points; and the loss of the pipeline that also
chose its reduction and $R$ on validation. Mean over seeds (and over datasets for the software-defect family). Sorted
by the average loss. Exploratory.}
\label{tab:lossunit}
\begin{tabular}{@{}lrrrr@{}}
\toprule
Unit & $C^\ast_{\mathrm{full}}$ & $C^\ast$ & Average loss & Validation-selected loss \\
\midrule
""" + "\n".join(urows) + r"""
\midrule
Mean over units & """ + f"{100 * fu.mean():.1f} & {100 * cu.mean():.1f} & {UL.mean():.2f} & {pu.mean():.2f}" + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
(HERE / "tables" / "s7_loss.tex").write_text(tab)

# ---------------- figures (style: figstyle.py) ----------------
import figstyle as fs
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
fs.use()

# ---- Fig. 3: accuracy lost to each reduction, grouped, R = 2/4/8 as open / half / filled markers
pos, spans = fs.group_rows()
fig, ax = plt.subplots(figsize=(fs.COLUMN, 2.55))
for dr, y in pos.items():
    col = fs.GROUP_OF[dr][1]
    v = L.loc[dr, [2, 4, 8]].values
    ax.plot([v.min(), v.max()], [y, y], color=col, lw=1.0, alpha=0.55, solid_capstyle="round", zorder=1)
    for r_, fc in ((2, "white"), (4, col + "80"), (8, col)):
        ax.plot([L.loc[dr, r_]], [y], "o", ms=4.6, mfc=fc, mec=col, mew=0.9, zorder=3)
ax.set_yticks(list(pos.values()), [fs.DR_LABEL[d] for d in pos])
ax.tick_params(axis="y", length=0, pad=6)
ax.spines["left"].set_visible(False)
ax.set_ylim(max(pos.values()) + 0.6, -1.15)
ax.set_xlim(0, 22.5)
ax.set_xlabel("accuracy lost to the reduction (points)")
fs.draw_groups(ax, spans, x_bar=-0.015, x_text=-0.015)
key = [Line2D([], [], ls="", marker="o", ms=4.6, mfc=fc, mec=fs.INK, mew=0.9, label=lab)
       for fc, lab in (("white", "$R = 2$"), (fs.INK + "80", "$R = 4$"), (fs.INK, "$R = 8$"))]
fig.legend(handles=key, loc="outside upper center", ncol=3, columnspacing=1.2, handletextpad=0.2)
fs.save(fig, FIG / "fig_loss.pdf")

# ---- Fig. 4: supervision, one row per dataset, the four reductions on one accuracy axis
arms = [("pca", fs.VERMILION, "o", fs.VERMILION), ("nca_perm", fs.GREY, "D", "white"),
        ("nca", fs.BLUE, "o", fs.BLUE), ("pls", fs.BLUE, "s", "white")]
order_ds = A["nca"].sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(fs.COLUMN, 2.15))
for y, ds in enumerate(order_ds):
    v = A.loc[ds, [a for a, *_ in arms]].values
    ax.plot([v.min(), v.max()], [y, y], color=fs.RULE, lw=0.8, zorder=1)
    for a, col, mk, fc in arms:
        ax.plot([A.loc[ds, a]], [y], mk, ms=4.4 if mk != "D" else 3.8, mec=col, mfc=fc, mew=0.9, zorder=3)
ax.set_yticks(range(len(order_ds)), [SHORT[d] for d in order_ds])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_ylim(len(order_ds) - 0.5, -0.6)
ax.set_xlabel("best classical test balanced accuracy (%)")
key = [Line2D([], [], ls="", marker=mk, ms=4.4 if mk != "D" else 3.8, mec=col, mfc=fc, mew=0.9, label=lab)
       for (a, col, mk, fc), lab in zip(arms, ["PCA", "NCA, permuted labels", "NCA", "PLS"])]
fig.legend(handles=key, loc="outside upper center", ncol=4, columnspacing=0.9, handletextpad=0.1)
fs.save(fig, FIG / "fig_supervision.pdf")

# ---- Fig. 6: MPS against statevector; colour = encoding, solid = MPS, dashed = statevector
fig, axs = plt.subplots(1, 2, figsize=(fs.TEXTWIDTH, 2.05))
for a, col_, yl in zip(axs, ("total_s", "peak_rss_mb"), ("wall time (s)", "peak memory (GB)")):
    for enc, d in s.groupby("encoding"):
        c = fs.ENC_COLOUR[enc]
        for meth, ls, mk, fc in (("mps", "-", "o", c), ("statevector", (0, (3, 1.5)), "s", "white")):
            dd = d[(d.method == meth) & d.skipped.isna()].sort_values("n_qubits")
            yv = dd[col_] / (1000 if col_ == "peak_rss_mb" else 1)
            a.plot(dd.n_qubits, yv, ls=ls, marker=mk, color=c, mfc=fc, mec=c, ms=3.2, mew=0.8, lw=1.0)
    a.set_yscale("log")
    a.set_xlabel("qubits $n$")
    a.set_ylabel(yl)
    a.set_xticks([4, 8, 12, 16, 20, 24, 28, 32])
    a.set_xlim(2.5, 37.5)
    a.axvline(8, color=fs.RULE, lw=0.6, zorder=0)
    a.text(8.4, 1.0, "core design", transform=a.get_xaxis_transform(), fontsize=8, color=fs.MUTED, va="top")
    mp_ = s[(s.method == "mps") & (s.n_qubits == s.n_qubits.max())].set_index("encoding")[col_]
    mp_ = mp_ / (1000 if col_ == "peak_rss_mb" else 1)
    a.text(32.8, mp_["E6"], "E6", color=fs.INK, fontsize=8, va="center")
    a.text(32.8, mp_[["E2p", "E5"]].mean(), r"E2$'$, E5", color=fs.INK, fontsize=8, va="center")
key = [Line2D([], [], color=fs.INK, marker="o", ms=3.2, label="matrix product state"),
       Line2D([], [], color=fs.INK, ls=(0, (3, 1.5)), marker="s", mfc="white", ms=3.2, label="statevector")]
key += [Line2D([], [], color=fs.ENC_COLOUR[e], lw=2.2, label=fs.ENC_LABEL[e]) for e in ("E2p", "E5", "E6")]
fig.legend(handles=key, loc="outside upper center", ncol=5, columnspacing=1.2)
fs.panel(axs[0], "a", y=1.03, fig=fig); fs.panel(axs[1], "b", x=-0.14, y=1.03)
fs.save(fig, FIG / "fig_mps.pdf")

# ---- Fig. 3 (new, H1): quantum accuracy by reduction x encoding, and C*, relative to the mean quantum option
from qfront import selection
cr = pd.read_parquet(RES / "core_rows.parquet", columns=selection.KEYS + ["side", "model", "encoding", "status",
                                                                            "val_ba", "test_balanced_accuracy"])
cr = cr[cr.R.isin([2, 4, 8]) & (cr.seed <= 10)]
ENC = ["E1", "E2", "E2p", "E3", "E5", "E6"]
qe = pd.concat([selection.selected(cr, "quantum", [e]).test.rename(e) for e in ENC], axis=1)
qe["C*"] = selection.selected(cr, "classical").test
qe = qe.dropna()
ref = qe[ENC].stack().groupby(["dataset", "seed", "R"]).mean()          # mean over 8 reductions x 6 encodings
rel = 100 * qe.sub(ref.reindex(qe.index.droplevel("dr")).values, axis=0)
rel = rel.reset_index()
rel["unit"] = rel.dataset.map(lambda d: "software-defect family" if d in {"jm1", "kc1", "kc2", "pc1", "pc3", "pc4"} else d)
cols = ENC + ["C*"]
H = rel.groupby(["R", "dr", "unit", "dataset"])[cols].mean().groupby(["R", "dr", "unit"]).mean().groupby(["R", "dr"]).mean()
# spread between reductions (SD of the eight row means) and between encodings (SD of the six column means), per R
n["heatrowsd"] = m(H[ENC].mean(axis=1).groupby("R").std().mean(), 1)
n["heatcolsd"] = m(H[ENC].groupby("R").mean().std(axis=1).mean(), 1)
n["heatncamax"] = m(H.loc[(slice(None), "nca"), ENC].values.max(), 1)
n["heatrpmin"] = m(H.loc[(slice(None), "random_projection"), ENC].values.min(), 1)
lim = float(np.ceil(np.abs(H.values).max()))
from matplotlib.colors import TwoSlopeNorm
cmap, norm = plt.get_cmap("RdBu"), TwoSlopeNorm(0, -lim, lim)
pos, spans = fs.group_rows()
xpos = {c: (i if c != "C*" else i + 0.35) for i, c in enumerate(cols)}
fig, axs = plt.subplots(1, 3, figsize=(fs.TEXTWIDTH, 3.3), sharey=True)
for a, R in zip(axs, (2, 4, 8)):
    for dr, y in pos.items():
        for c in cols:
            v = H.loc[(R, dr), c]
            a.add_patch(Rectangle((xpos[c] - 0.46, y - 0.46), 0.92, 0.92, color=cmap(norm(v)), lw=0))
            a.text(xpos[c], y, f"${0 if round(v) == 0 else round(v):d}$", ha="center", va="center", fontsize=8,
                   color="white" if abs(v) > 0.55 * lim else fs.INK)
    a.set_xlim(-0.55, xpos["C*"] + 0.55)
    a.set_ylim(max(pos.values()) + 0.55, -1.0)
    a.set_xticks([xpos[c] for c in cols], [fs.ENC_LABEL.get(c, "$C^*$") for c in cols])
    a.xaxis.tick_top()
    a.tick_params(length=0, pad=2)
    a.tick_params(axis="y", pad=7)
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title(f"$R = {R}$", pad=12, fontsize=8)
axs[0].set_yticks(list(pos.values()), [fs.DR_LABEL[d] for d in pos])
fs.draw_groups(axs[0], spans, x_bar=-0.02, x_text=-0.02, fontsize=8)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=list(axs), orientation="horizontal", location="bottom", fraction=0.05, aspect=60, pad=0.02,
                  shrink=0.6)
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=8, length=2)
cb.set_ticks([t for t in range(-12, 13, 4) if abs(t) <= lim])
cb.set_label("accuracy relative to the mean quantum option of the same dataset, seed and $R$ (points)", fontsize=8)
fs.save(fig, FIG / "fig_heatmap.pdf")

write_numbers()                      # again, with the numbers computed for the figures
print(f"{len(n)} macros; figures written")
