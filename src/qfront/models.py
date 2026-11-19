"""L6 classifiers and matched random-search tuning (protocol section 3, rule 6; sections 4.3-4.4).

Every model gets the same number T of random-search trials, fitted on the training subsample and scored on the
validation split by balanced accuracy; the validation-best setting is scored once on test. Class weights are balanced.

Quantum kernels (SVC with kernel="precomputed"):
  * FQK and PQK share each bandwidth s: at trial t both kernels are built from the same states, so one simulation
    serves both (the compute plan of protocol section 10 assumes this). C and gamma are drawn independently per model.
  * Memory is bounded for 16-qubit encodings: training states are kept (N_train x 2^n), validation and test rows are
    encoded in batches and turned into kernel rows and RDM features at once, and only one bandwidth is cached.
Comparators for the simulated encodings (protocol section 4.3): degree-2 polynomial kernel (LR120) and the
Gaussian twin exp(-s^2 u^T G u) (LR151), each with T trials.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import SVC, LinearSVC

from qfront.encodings.states import encode, iter_encode
from qfront.kernels import quantum as qk
from qfront.kernels.surrogates import poly2, rbf, twin_metric

PI4 = np.pi / 4
BATCH = 256


def _logu(rng, lo, hi):
    return float(10 ** rng.uniform(lo, hi))


def _rdm_feats(states):
    return qk._rdm_features(qk.rdm1(states))


# ---------- quantum kernels, built with bounded memory ----------
class KernelBuilder:
    """FQK Gram blocks and PQK features (one-qubit RDMs) for one encoding, one bandwidth at a time.

    PQK uses features F with |F_i - F_j|^2 = sum_q ||rho_q(x_i) - rho_q(x_j)||_F^2, so any gamma is cheap.
    E1/E2: closed forms (product states; F = Bloch vectors / sqrt 2). E3, E2p, E5: from statevectors."""

    def __init__(self, encoding, Ztr, Zva, Zte, batch=BATCH):
        self.enc, self.batch = encoding, batch
        self.Z = {"tr": Ztr, "va": Zva, "te": Zte}
        self._s, self._Str, self._K, self._F = None, None, {}, {}
        self.seconds = 0.0          # time spent building states, FQK blocks and RDM features (shared by all models)

    def _reset(self, s):
        self._s, self._Str, self._K, self._F = s, None, {}, {}

    def _closed_pqk_feats(self, Z, s):
        b = qk._bloch_e1(Z, s) if self.enc == "E1" else qk._bloch_e2(Z, s)
        return b.reshape(len(Z), -1) / np.sqrt(2.0)

    def compute(self, s, part):
        """Return (FQK block part x train, PQK features of `part`, PQK features of train)."""
        if s != self._s:
            self._reset(s)
        if part not in self._K:
            t0 = time.perf_counter()
            Zp, Zt = self.Z[part], self.Z["tr"]
            if self.enc in ("E1", "E2"):
                self._K[part] = qk.fqk_closed(self.enc, Zp, Zt, s)
                self._F[part] = self._closed_pqk_feats(Zp, s)
                self._F.setdefault("tr", self._closed_pqk_feats(Zt, s))
            else:
                if self._Str is None:
                    self._Str = encode(self.enc, Zt, s, batch=self.batch)
                    self._F["tr"] = _rdm_feats(self._Str)
                if self.enc == "E3":                      # closed form for FQK; PQK from the O(R)-sized state
                    self._K[part] = qk.fqk_closed("E3", Zp, Zt, s)
                    self._F[part] = self._F["tr"] if part == "tr" else _rdm_feats(encode("E3", Zp, s))
                elif part == "tr":
                    self._K["tr"] = qk.fqk(self._Str, self._Str)
                else:
                    K = np.empty((len(Zp), len(Zt)))
                    F = []
                    for sl, S in iter_encode(self.enc, Zp, s, self.batch):
                        K[sl] = qk.fqk(S, self._Str)
                        F.append(_rdm_feats(S))
                    self._K[part], self._F[part] = K, np.vstack(F)
            self.seconds += time.perf_counter() - t0
        return self._K[part], self._F[part], self._F["tr"]

    def gram(self, model, s, part, gamma=None):
        K, Fp, Ft = self.compute(s, part)
        return K if model == "fqk" else np.exp(-gamma * qk.sq_dists(Fp, Ft))


def tune_quantum(builder, models, ytr, yva, cfg, rng_s, rngs):
    """Random search over (s, C[, gamma]); the s sequence is shared by all `models`, C and gamma are per model.

    The first trials use the pre-registered bandwidths in cfg["bandwidth_s"]["include"] (pi/4 = LR130's range), the
    rest are drawn log-uniformly. `seconds` is each model's own fitting and scoring time; the shared simulation time
    is returned separately as `simulation_seconds` (builder.seconds), so it is not double-counted."""
    best = {m: None for m in models}
    own = {m: 0.0 for m in models}
    trials = []
    include = list(cfg["bandwidth_s"].get("include", []))
    for trial in range(cfg["trials"]):
        if trial < len(include):
            s = float(include[trial])
        else:
            s = _logu(rng_s, cfg["bandwidth_s"]["log10_low"], cfg["bandwidth_s"]["log10_high"])
        for m in models:
            C = _logu(rngs[m], cfg["svm_C"]["log10_low"], cfg["svm_C"]["log10_high"])
            g = _logu(rngs[m], cfg["pqk_gamma"]["log10_low"], cfg["pqk_gamma"]["log10_high"]) if m == "pqk" else None
            b0 = builder.seconds
            Ktr, Kva = builder.gram(m, s, "tr", g), builder.gram(m, s, "va", g)
            t0 = time.perf_counter()
            clf = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
            ba = balanced_accuracy_score(yva, clf.predict(Kva))
            fit_s = time.perf_counter() - t0
            own[m] += fit_s
            trials.append({"trial": trial, "model": m, "s": s, "C": C, "gamma": g, "val_ba": ba,
                           "kernel_build_s": builder.seconds - b0, "fit_s": fit_s})
            if best[m] is None or ba > best[m]["val_ba"]:
                best[m] = {"val_ba": ba, "s": s, "C": C, "gamma": g, "clf": clf, "Ktr": Ktr}
    for m in models:
        b = best[m]
        Kte = builder.gram(m, b["s"], "te", b["gamma"])
        t0 = time.perf_counter()
        b["pred"], b["score"] = b["clf"].predict(Kte), b["clf"].decision_function(Kte)
        b["seconds"] = own[m] + time.perf_counter() - t0
        b["simulation_seconds"] = builder.seconds
        b["trials"] = [t for t in trials if t["model"] == m]
    return best


# ---------- comparators for the simulated encodings ----------
def _psd_sqrt(G):
    w, V = np.linalg.eigh((G + G.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def tune_precomputed(make_gram, Ztr, ytr, Zva, yva, Zte, cfg, rng, sample):
    """Random search for an SVC on a classical kernel; make_gram(A, B, params) -> Gram; sample(rng) -> params."""
    t0, best, trials = time.perf_counter(), None, []
    for trial in range(cfg["trials"]):
        p = sample(rng)
        p["C"] = _logu(rng, cfg["svm_C"]["log10_low"], cfg["svm_C"]["log10_high"])
        t1 = time.perf_counter()
        clf = SVC(kernel="precomputed", C=p["C"], class_weight="balanced").fit(make_gram(Ztr, Ztr, p), ytr)
        ba = balanced_accuracy_score(yva, clf.predict(make_gram(Zva, Ztr, p)))
        trials.append({"trial": trial, **p, "val_ba": ba, "fit_s": time.perf_counter() - t1})
        if best is None or ba > best["val_ba"]:
            best = {"val_ba": ba, "params": p, "clf": clf}
    best["trials"] = trials
    Kte = make_gram(Zte, Ztr, best["params"])
    best["pred"], best["score"] = best["clf"].predict(Kte), best["clf"].decision_function(Kte)
    best["seconds"] = time.perf_counter() - t0
    return best


def tune_poly2(Ztr, ytr, Zva, yva, Zte, cfg, rng):
    """Degree-2 Taylor truncation of the RBF (LR120), scale tuned on the same grid as the RBF bandwidth."""
    lo, hi = cfg["rbf_gamma"]["log10_low"], cfg["rbf_gamma"]["log10_high"]
    return tune_precomputed(lambda A, B, p: poly2(A, B, np.sqrt(p["gamma"])), Ztr, ytr, Zva, yva, Zte, cfg, rng,
                            lambda r: {"gamma": _logu(r, lo, hi)})


def tune_twin(encoding, R, s, Ztr, ytr, Zva, yva, Zte, cfg, rng):
    """Gaussian twin of a simulated encoding (LR151, Prop. 3) at the bandwidth s of the tuned FQK; C tuned."""
    G = twin_metric(encoding, R)
    Gh = _psd_sqrt(G)

    def gram(A, B, p):
        return np.exp(-(s**2) * qk.sq_dists(A @ Gh, B @ Gh))

    b = tune_precomputed(gram, Ztr, ytr, Zva, yva, Zte, cfg, rng, lambda r: {})
    b["params"]["s"] = s
    return b


# ---------- classical comparators on the same reduced features ----------
def tune_classical(name, Ztr, ytr, Zva, yva, Zte, cfg, rng, seed):
    t0, best, trials = time.perf_counter(), None, []
    for trial in range(cfg["trials"]):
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
        t1 = time.perf_counter()
        clf.fit(Ztr, ytr)
        ba = balanced_accuracy_score(yva, clf.predict(Zva))
        trials.append({"trial": trial, **p, "val_ba": ba, "fit_s": time.perf_counter() - t1})
        if best is None or ba > best["val_ba"]:
            best = {"val_ba": ba, "params": p, "clf": clf}
    best["trials"] = trials
    clf = best["clf"]
    best["pred"] = clf.predict(Zte)
    best["score"] = clf.decision_function(Zte) if hasattr(clf, "decision_function") else clf.predict_proba(Zte)[:, 1]
    if name == "rbf_svm":
        best["Ktr"] = rbf(Ztr, Ztr, best["params"]["gamma"])
    best["seconds"] = time.perf_counter() - t0
    return best
