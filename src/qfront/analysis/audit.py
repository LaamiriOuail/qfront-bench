"""Attribution audit (protocol section 7.3, after Gillani et al. 2026, LR148 section 4.3).

Every (dataset, DR, R) cell whose mean gap over seeds exceeds delta = 1 point is audited. In each of its (dataset, seed)
units, the selected quantum option Q (the validation-best one, ties averaged as in `selection`) is compared with four
classical controls on the same reduced features; a check is passed when the mean over seeds of Q minus the control
exceeds delta. A gain counts as quantum-attributable only if it passes all four:

1. parameter-matched control: a linear SVM on random Fourier features of an RBF kernel (scikit-learn RBFSampler) with
   as many features as the quantum state has amplitudes, 2^n_qubits, tuned with the same budget and ranges as the RBF
   SVM [decision 2026-12-07; LR148 pairs each QSVM with "an RBF-SVM and a random-feature kernel approximation"];
2. the tuned RBF SVM and the tuned degree-2 polynomial kernel already in the results; in each seed the one with the
   better VALIDATION score (ties averaged). (Corrected 2026-12-07: the first run took the better TEST score, which
   used the test set to choose the control.)
3. the circuit's Gaussian twin already in the results (simulated encodings). A closed-form encoding (E1, E2, E3) is
   classical by construction. Reported two ways, because the protocol does not say how seeds that select a closed form
   count (corrected 2026-12-07): strict, where a closed form in any seed fails the cell (`pass_twin`, `survived`), and
   per seed, where the gain over the twin is averaged over the seeds that selected a simulated encoding
   (`pass_twin_sim`, `survived_sim`);
4. regularisation sweep: an RBF SVM over a fixed grid of C x gamma one decade wider than the tuning ranges on each side,
   chosen on validation and scored once on test [decision 2026-12-07; LR148 varies "SVM bandwidth"].

Checks 1 and 4 need the reduced features (results/<task>/R<R>_features.npz), so `qfront-audit` runs where the campaign is.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC, LinearSVC

from qfront import selection
from qfront.models import _class_weight, _logu

DELTA = 1.0
CLOSED = ("E1", "E2", "E3")
CELL = ["dataset", "dr", "R"]


def cells_to_audit(per_cell: pd.DataFrame, delta: float = DELTA) -> pd.DataFrame:
    return per_cell.loc[per_cell.mean_delta > delta, CELL + ["mean_delta"]].reset_index(drop=True)


def _rng(seed, R, *keys):
    import zlib
    return np.random.default_rng([int(seed), int(R)] + [zlib.crc32(str(k).encode()) for k in keys])


def rff_control(Z, y, n_features, tune, seed, R, dataset, dr):
    """Check 1: random search (tune["trials"]) over C and gamma of a linear SVM on n_features random Fourier features."""
    (Ztr, Zva, Zte), (ytr, yva, yte) = Z, y
    rng, cw, best = _rng(seed, R, dataset, dr, "audit_rff"), _class_weight(tune), (-1.0, None)
    for trial in range(tune["trials"]):
        C = _logu(rng, tune["svm_C"]["log10_low"], tune["svm_C"]["log10_high"])
        g = _logu(rng, tune["rbf_gamma"]["log10_low"], tune["rbf_gamma"]["log10_high"])
        f = RBFSampler(gamma=g, n_components=int(n_features), random_state=int(rng.integers(2**31))).fit(Ztr)
        clf = LinearSVC(C=C, class_weight=cw, max_iter=20000, random_state=int(seed)).fit(f.transform(Ztr), ytr)
        ba = balanced_accuracy_score(yva, clf.predict(f.transform(Zva)))
        if ba > best[0]:
            best = (ba, balanced_accuracy_score(yte, clf.predict(f.transform(Zte))))
    return best[1]


def sweep_grid(tune) -> tuple[np.ndarray, np.ndarray]:
    c, g = tune["svm_C"], tune["rbf_gamma"]
    Cs = 10.0 ** np.arange(c["log10_low"] - 1, c["log10_high"] + 1 + 1e-9)
    gs = 10.0 ** np.arange(g["log10_low"] - 1, g["log10_high"] + 1 + 1e-9)
    return Cs, gs


def sweep_control(Z, y, tune):
    """Check 4: RBF SVM over the fixed grid, validation-best, scored once on test."""
    (Ztr, Zva, Zte), (ytr, yva, yte) = Z, y
    cw, best = _class_weight(tune), (-1.0, None)
    Cs, gs = sweep_grid(tune)
    for C in Cs:
        for g in gs:
            clf = SVC(kernel="rbf", C=C, gamma=g, class_weight=cw).fit(Ztr, ytr)
            ba = balanced_accuracy_score(yva, clf.predict(Zva))
            if ba > best[0]:
                best = (ba, balanced_accuracy_score(yte, clf.predict(Zte)))
    return best[1]


def _selected_q(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, seed, DR, R): Q (tied options averaged), the tied options' encodings and largest qubit count."""
    g = selection.ok_rows(rows)
    g = g[g.side == "quantum"]
    top = g[g.val_ba >= g.groupby(selection.KEYS).val_ba.transform("max") - selection.TIE_TOL]
    return top.groupby(selection.KEYS).agg(q=("test_balanced_accuracy", "mean"),
                                           encodings=("encoding", lambda e: tuple(sorted(set(e)))),
                                           n_qubits=("n_qubits", "max"))


def _val_best(g: pd.DataFrame) -> pd.Series:
    """Per (dataset, seed, DR, R): mean test score of the rows of `g` that share the best validation score."""
    top = g[g.val_ba >= g.groupby(selection.KEYS).val_ba.transform("max") - selection.TIE_TOL]
    return top.groupby(selection.KEYS).test_balanced_accuracy.mean()


def unit_table(rows: pd.DataFrame, cells: pd.DataFrame, seeds) -> pd.DataFrame:
    """Checks 2 and 3 for every (cell, seed): everything that the results already contain."""
    ok = selection.ok_rows(rows)
    ok = ok.merge(cells[CELL], on=CELL)
    ok = ok[ok.seed.isin(seeds)]
    q = _selected_q(ok)
    c = selection.selected(ok, "classical").test.rename("c_star")
    by = lambda side, model: ok[(ok.side == side) & (ok.model == model)].set_index(selection.KEYS).test_balanced_accuracy
    rbf, poly = by("classical", "rbf_svm"), by("surrogate", "poly2")
    both = ok[((ok.side == "classical") & (ok.model == "rbf_svm")) | ((ok.side == "surrogate") & (ok.model == "poly2"))]
    tw = ok[(ok.side == "surrogate") & (ok.model == "twin")]
    t = q.join(c).join(rbf.rename("rbf")).join(poly.rename("poly2")).join(_val_best(both).rename("kernels")).reset_index()

    def twin(r):
        if any(e in CLOSED for e in r.encodings):
            return np.nan                       # classical by construction: the check fails
        m = tw[(tw.dataset == r.dataset) & (tw.seed == r.seed) & (tw.dr == r.dr) & (tw.R == r.R)
               & tw.encoding.isin(r.encodings)]
        return m.loc[m.val_ba >= m.val_ba.max() - selection.TIE_TOL, "test_balanced_accuracy"].mean() if len(m) else np.nan

    t["twin"] = t.apply(twin, axis=1)
    t["closed_form"] = t.encodings.map(lambda e: any(x in CLOSED for x in e))
    return t


def summarise(units: pd.DataFrame, delta: float = DELTA) -> pd.DataFrame:
    """Per cell: mean gain over each control, and whether each check and all four pass."""
    u = units.copy()
    u["gain_kernels"] = 100 * (u.q - u.kernels)
    u["gain_twin"] = 100 * (u.q - u.twin)
    for k in ("rff", "sweep"):
        u[f"gain_{k}"] = 100 * (u.q - u[k]) if k in u else np.nan
    u["gain_cstar"] = 100 * (u.q - u.c_star)
    g = u.groupby(CELL).agg(n_seeds=("seed", "nunique"), gain_cstar=("gain_cstar", "mean"),
                            gain_rff=("gain_rff", "mean"), gain_kernels=("gain_kernels", "mean"),
                            gain_twin=("gain_twin", "mean"), gain_sweep=("gain_sweep", "mean"),
                            closed_form_share=("closed_form", "mean"))
    g = g.join(u.assign(m=u.twin.isna()).groupby(CELL).m.any().rename("twin_missing"))
    for k in ("rff", "kernels", "twin", "sweep"):
        g[f"pass_{k}"] = g[f"gain_{k}"] > delta
    g["pass_twin_sim"] = g.gain_twin > delta               # mean over the seeds that selected a simulated encoding
    g.loc[g.twin_missing, "pass_twin"] = False            # strict: a closed form in any seed fails the cell
    g["survived"] = g[["pass_rff", "pass_kernels", "pass_twin", "pass_sweep"]].all(axis=1)
    g["survived_sim"] = g[["pass_rff", "pass_kernels", "pass_twin_sim", "pass_sweep"]].all(axis=1)
    return g.reset_index()


def run(campaign, analysis, out=None, delta: float = DELTA, cells_file=None, seeds=None) -> pd.DataFrame:
    from qfront.analysis import assemble
    from qfront.campaign import task_key

    data = assemble.load(campaign)
    rows, cfg = data["rows"], data["cfg"]
    rows = rows[rows.R.isin(cfg["analysis"]["confirmatory_R"])]
    tune = cfg["tuning"]
    analysis = Path(analysis)
    if cells_file:          # replication: the cells chosen on the original seeds, audited on this campaign's seeds
        cells = cells_to_audit(pd.read_csv(cells_file), delta)
        seeds = list(seeds) if seeds else sorted(rows.seed.unique())
    else:
        cells = cells_to_audit(pd.read_csv(analysis / "per_cell_gaps.csv"), delta)
        seeds = list(seeds) if seeds else assemble.balanced_seeds(rows, cfg.get("seeds", {}).get("n_core") or 10)
    units = unit_table(rows, cells, seeds)
    rff, sweep = [], []
    for r in units.itertuples():
        t = pd.Series({"dataset": r.dataset, "seed": r.seed, "dr": r.dr})
        f = np.load(Path(campaign) / "results" / task_key(t) / f"R{int(r.R)}_features.npz")
        Z, y = (f["Ztr"], f["Zva"], f["Zte"]), (f["y_train"], f["y_val"], f["y_test"])
        rff.append(rff_control(Z, y, 2 ** int(r.n_qubits), tune, r.seed, r.R, r.dataset, r.dr))
        sweep.append(sweep_control(Z, y, tune))
    units["rff"], units["sweep"] = rff, sweep
    res = summarise(units, delta)
    if cells_file:
        res = res.merge(cells.rename(columns={"mean_delta": "gain_original"}), on=CELL, how="left")
    out = Path(out) if out else analysis
    out.mkdir(parents=True, exist_ok=True)
    units.assign(encodings=units.encodings.map(" ".join)).to_csv(out / "audit_units.csv", index=False)
    res.to_csv(out / "audit.csv", index=False)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("campaign")
    p.add_argument("--analysis", required=True, help="the confirmatory analysis folder (has per_cell_gaps.csv)")
    p.add_argument("--out")
    p.add_argument("--cells", help="per_cell_gaps.csv of the ORIGINAL analysis: audit those cells on the seeds of this "
                                   "campaign (replication on fresh seeds)")
    p.add_argument("--seeds", help="seeds to use, e.g. 301-310 (default: the balanced seeds of the campaign)")
    a = p.parse_args(argv)
    from qfront.campaign import _seeds
    res = run(a.campaign, a.analysis, a.out, cells_file=a.cells, seeds=_seeds(a.seeds) if a.seeds else None)
    if a.cells:
        print(f"replication: {int((res.gain_cstar > DELTA).sum())} of {len(res)} cells again have a mean gain above "
              f"{DELTA} point; mean gain {res.gain_original.mean():.2f} on the original seeds, {res.gain_cstar.mean():.2f} on these")
    print(f"{len(res)} cells audited; gains surviving all four checks: {int(res.survived.sum())} (strict twin rule), "
          f"{int(res.survived_sim.sum())} (twin rule per seed)")
    print(res[["dataset", "dr", "R", "gain_cstar", "gain_rff", "gain_kernels", "gain_twin", "gain_sweep",
               "survived", "survived_sim"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
