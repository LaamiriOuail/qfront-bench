"""L6 classifiers and matched random-search tuning (protocol section 3, rule 6; section 4.4).

Every model gets the same number T of random-search trials, fitted on the training subsample and scored on the
validation split by balanced accuracy; the validation-best setting is scored once on test. Class weights are balanced.
Quantum kernels: SVC(kernel="precomputed"). States are cached per bandwidth s and shared by FQK and PQK.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC, LinearSVC

from c1bench.encodings.states import encode
from c1bench.kernels import quantum as qk
from c1bench.kernels.surrogates import rbf

PI4 = np.pi / 4


def _logu(rng, lo, hi):
    return float(10 ** rng.uniform(lo, hi))


# ---------- quantum kernels ----------
class KernelCache:
    """Statevectors (or, for closed forms, the scaled inputs) per bandwidth s, for train/val/test."""

    def __init__(self, encoding, Ztr, Zva, Zte):
        self.enc, self.Z = encoding, {"tr": Ztr, "va": Zva, "te": Zte}
        self._states = {}

    def states(self, s, part):
        key = (round(s, 12), part)
        if key not in self._states:
            self._states[key] = encode(self.enc, self.Z[part], s)
        return self._states[key]

    def gram(self, model, s, a, b, gamma=None):
        if model == "fqk" and self.enc in qk.CLOSED_FORM:
            return qk.fqk_closed(self.enc, self.Z[a], self.Z[b], s)
        if model == "pqk" and self.enc in ("E1", "E2"):
            return qk.pqk_closed(self.enc, self.Z[a], self.Z[b], s, gamma)
        A, B = self.states(s, a), self.states(s, b)
        return qk.fqk(A, B) if model == "fqk" else qk.pqk(A, B, gamma)


def tune_quantum(cache, model, ytr, yva, cfg, rng):
    t0, best = time.perf_counter(), None
    for trial in range(cfg["trials"]):
        s = PI4 if trial == 0 else _logu(rng, cfg["bandwidth_s"]["log10_low"], cfg["bandwidth_s"]["log10_high"])
        C = _logu(rng, cfg["svm_C"]["log10_low"], cfg["svm_C"]["log10_high"])
        g = _logu(rng, cfg["pqk_gamma"]["log10_low"], cfg["pqk_gamma"]["log10_high"]) if model == "pqk" else None
        Ktr = cache.gram(model, s, "tr", "tr", g)
        clf = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
        ba = balanced_accuracy_score(yva, clf.predict(cache.gram(model, s, "va", "tr", g)))
        if best is None or ba > best["val_ba"]:
            best = {"val_ba": ba, "s": s, "C": C, "gamma": g, "clf": clf, "Ktr": Ktr}
    Kte = cache.gram(model, best["s"], "te", "tr", best["gamma"])
    best["pred"], best["score"] = best["clf"].predict(Kte), best["clf"].decision_function(Kte)
    best["seconds"] = time.perf_counter() - t0
    return best


# ---------- classical comparators on the same reduced features ----------
def tune_classical(name, Ztr, ytr, Zva, yva, Zte, cfg, rng, seed):
    t0, best = time.perf_counter(), None
    for _ in range(cfg["trials"]):
        C = _logu(rng, cfg["svm_C"]["log10_low"], cfg["svm_C"]["log10_high"])
        if name == "linear_svm":
            p = {"C": C}
            clf = LinearSVC(C=C, class_weight="balanced", max_iter=20000, random_state=seed)
        elif name == "rbf_svm":
            p = {"C": C, "gamma": _logu(rng, cfg["rbf_gamma"]["log10_low"], cfg["rbf_gamma"]["log10_high"])}
            clf = SVC(kernel="rbf", class_weight="balanced", **p)
        elif name == "gbt":
            p = {"learning_rate": _logu(rng, -2.5, -0.5), "max_depth": int(rng.integers(2, 9)),
                 "max_iter": int(rng.integers(50, 501)), "l2_regularization": _logu(rng, -4, 1)}
            clf = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True,
                                                 validation_fraction=0.1, random_state=seed, **p)
        else:
            raise ValueError(name)
        clf.fit(Ztr, ytr)
        ba = balanced_accuracy_score(yva, clf.predict(Zva))
        if best is None or ba > best["val_ba"]:
            best = {"val_ba": ba, "params": p, "clf": clf}
    clf = best["clf"]
    best["pred"] = clf.predict(Zte)
    best["score"] = clf.decision_function(Zte) if hasattr(clf, "decision_function") else clf.predict_proba(Zte)[:, 1]
    if name == "rbf_svm":
        best["Ktr"] = rbf(Ztr, Ztr, best["params"]["gamma"])
    best["seconds"] = time.perf_counter() - t0
    return best
