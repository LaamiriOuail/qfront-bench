"""Replication of Mancilla & Pere 2022 (LR051) on the UCI credit-card data: the pilot's anchor (protocol section 11).

Stated in the paper (followed exactly):
    data            UCI / Kaggle "Default of Credit Card Clients", used as is (no over- or undersampling)   section 2.1
    subsample       1 000 rows ("800 ... training ... 200 ... test")                                       section 6
    error bars      10-fold cross-validation                                                               section 6
    reduction       PCA to 2 components; LDA "on a split dataset. Each half part was reduced with one
                    component by LDA" -> 2 features                                                       section 5.5
    QSVC            Qiskit ZZFeatureMap, reps = 2, feature dimension 2, not tuned; SVC defaults           section 7
                    (here: encodings.states.e5 with s = 1 on the reduced features, i.e. the same circuit,
                    verified gate by gate and against PennyLane; for 2 qubits linear = full entanglement)
    classical       scikit-learn defaults, logistic regression max_iter = 1000, KNN k = 7, no class weights section 7

Not stated, so run as a pre-registered grid (fixed 2026-11-19, before any replication result was seen):
    normalisation   standard (z-score) | minmax ([0, 1])
    ID column       dropped | kept (the Kaggle file has ID + 23 features + target = "25 features")
    DR fitting      inside each training fold | on the whole 1 000-row subsample
Other decisions: LDA halves = the columns in file order, split at floor(d/2); the subsample is a uniform random draw
of 1 000 rows, repeated for 5 subsample seeds; 10-fold stratified CV on the subsample; scores are balanced accuracy.

Added after the first run (protocol section 0.17, 2026-12-03, a logged post-hoc amendment): LR051 does not say how the
reduced features enter the feature map. On the raw features, the QSVC on the LDA halves (range about -9 to 7) predicted
one class in all 8 variants. The grid is therefore crossed with the scaling of the reduced features before the quantum
feature map: raw | min-max to [-1, 1] | [0, 1] | [0, pi], fitted where the reduction is fitted. All 32 variants are
reported. The classical models always see the raw reduced features.

Pass rule (pre-registered): a variant reproduces LR051 if every target below lies within 2 of LR051's reported SDs
of the variant's mean over subsample seeds. The replication passes if at least one variant reproduces. All variants
are reported, whichever pass.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from qfront.encodings.states import e5
from qfront.kernels.quantum import fqk

# LR051 Tables 3, A2, A4: balanced accuracy in %, mean (SD) over 10 folds
TARGETS = {
    ("qsvc", "pca"): (49.93, 1.30),
    ("qsvc", "lda_halves"): (64.60, 5.08),
    ("naive_bayes", "lda_halves"): (66.25, 5.07),
    ("knn", "lda_halves"): (62.99, 6.60),
    ("cart", "pca"): (54.87, 4.31),
    ("knn", "pca"): (54.49, 3.98),
}
QSVC_SCALINGS = {"raw": None, "[-1,1]": (-1, 1), "[0,1]": (0, 1), "[0,pi]": (0, np.pi)}      # section 0.17
VARIANTS = list(itertools.product(["standard", "minmax"], ["dropped", "kept"], ["fold", "all"], QSVC_SCALINGS))


class LDAHalves:
    """One LDA component from each half of the columns (file order), giving 2 features."""

    def fit(self, X, y):
        self.cut = X.shape[1] // 2
        self.a = LinearDiscriminantAnalysis(n_components=1).fit(X[:, :self.cut], y)
        self.b = LinearDiscriminantAnalysis(n_components=1).fit(X[:, self.cut:], y)
        return self

    def transform(self, X):
        return np.hstack([self.a.transform(X[:, :self.cut]), self.b.transform(X[:, self.cut:])])


def _scaler(norm):
    return StandardScaler() if norm == "standard" else MinMaxScaler()


def _reducer(name):
    return PCA(n_components=2) if name == "pca" else LDAHalves()


def _models(seed=0):
    """LR051's classical models at default parameters, then the same ones with balanced class weights (protocol
    section 11; uniform priors for naive Bayes [decision]; k-nearest neighbours has no class weights)."""
    return {"logistic_regression": LogisticRegression(max_iter=1000), "knn": KNeighborsClassifier(n_neighbors=7),
            "cart": DecisionTreeClassifier(random_state=seed), "naive_bayes": GaussianNB(), "svm": SVC(),
            "logistic_regression_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "cart_balanced": DecisionTreeClassifier(random_state=seed, class_weight="balanced"),
            "naive_bayes_balanced": GaussianNB(priors=[0.5, 0.5]), "svm_balanced": SVC(class_weight="balanced")}


def _qsvc_scores(Ztr, ytr, Zte, yte):
    Str, Ste = e5(Ztr, 1.0), e5(Zte, 1.0)              # ZZFeatureMap(reps=2) on the raw reduced features
    clf = SVC(kernel="precomputed").fit(fqk(Str, Str), ytr)
    return balanced_accuracy_score(yte, clf.predict(fqk(Ste, Str)))


def run_variant(X: np.ndarray, y: np.ndarray, norm: str, dr_fit: str, sub_seed: int) -> list[dict]:
    """Rows for one pre-registered setting, once per feature scaling of the quantum model (`qsvc_scaling`)."""
    rng = np.random.default_rng(sub_seed)
    idx = rng.choice(len(y), size=1000, replace=False)
    Xs, ys = X[idx].astype(float), y[idx]
    rows = []
    for red in ("pca", "lda_halves"):
        if dr_fit == "all":                            # whole-subsample fitting, as a notebook commonly does
            sc_all = _scaler(norm).fit(Xs)
            Zall = _reducer(red).fit(sc_all.transform(Xs), ys).transform(sc_all.transform(Xs))
        folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=sub_seed).split(Xs, ys)
        for k, (tr, te) in enumerate(folds):
            if dr_fit == "all":
                Ztr, Zte = Zall[tr], Zall[te]
            else:
                sc = _scaler(norm).fit(Xs[tr])
                r = _reducer(red).fit(sc.transform(Xs[tr]), ys[tr])
                Ztr, Zte = r.transform(sc.transform(Xs[tr])), r.transform(sc.transform(Xs[te]))
            classical = {}
            for name, m in _models(sub_seed).items():
                m.fit(Ztr, ys[tr])
                classical[name] = 100 * balanced_accuracy_score(ys[te], m.predict(Zte))
            for label, bounds in QSVC_SCALINGS.items():
                A, B = Ztr, Zte
                if bounds is not None:
                    s2 = MinMaxScaler(feature_range=bounds).fit(Zall if dr_fit == "all" else Ztr)
                    A, B = s2.transform(Ztr), s2.transform(Zte)
                scores = {"qsvc": 100 * _qsvc_scores(A, ys[tr], B, ys[te]), **classical}
                rows += [{"qsvc_scaling": label, "reduction": red, "fold": k, "model": name, "ba": v}
                         for name, v in scores.items()]
    return rows


def run(X_dropped, X_kept, y, sub_seeds=range(5)) -> pd.DataFrame:
    out = []
    for norm, idcol, fit in dict.fromkeys(v[:3] for v in VARIANTS):
        X = X_kept if idcol == "kept" else X_dropped
        for ss in sub_seeds:
            for r in run_variant(X, y, norm, fit, ss):
                out.append({"normalisation": norm, "id_column": idcol, "dr_fit": fit, "subsample_seed": ss, **r})
    return pd.DataFrame(out)


def judge(df: pd.DataFrame) -> pd.DataFrame:
    """Per variant: mean over subsample seeds of the 10-fold mean, against each LR051 target (pre-registered rule)."""
    keys = ["normalisation", "id_column", "dr_fit", "qsvc_scaling"]
    per_seed = df.groupby(keys + ["subsample_seed", "model", "reduction"]).ba.mean()
    mean = per_seed.groupby(keys + ["model", "reduction"]).mean()
    rows = []
    for key, g in mean.groupby(level=[0, 1, 2, 3]):
        rec = dict(zip(keys, key))
        ok = True
        for (model, red), (tgt, sd) in TARGETS.items():
            v = float(g.xs((model, red), level=["model", "reduction"]).iloc[0])
            within = abs(v - tgt) <= 2 * sd
            rec[f"{model}/{red}"] = round(v, 2)
            ok &= within
        rec["reproduces"] = ok
        rows.append(rec)
    return pd.DataFrame(rows)


def main(argv=None):
    from qfront.data.loaders import load_credit_card

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/replication_lr051")
    p.add_argument("--subsample-seeds", type=int, default=5)
    a = p.parse_args(argv)
    Xd, y = load_credit_card(keep_id=False)
    Xk, _ = load_credit_card(keep_id=True)
    df = run(Xd.to_numpy(), Xk.to_numpy(), y, range(a.subsample_seeds))
    verdict = judge(df)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "folds.parquet")
    verdict.to_csv(out / "verdict.csv", index=False)
    targets = ", ".join(f"{m}/{r} {t} ({s})" for (m, r), (t, s) in TARGETS.items())
    print(f"LR051 targets, balanced accuracy %: {targets}\n")
    print(verdict.to_string(index=False))
    print(f"\nreplication {'PASSES' if verdict.reproduces.any() else 'DOES NOT PASS'}: "
          f"{int(verdict.reproduces.sum())} of {len(verdict)} pre-registered variants reproduce all targets")


if __name__ == "__main__":
    main()
