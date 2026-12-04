"""L6 classifiers and matched random-search tuning (protocol section 3, rule 6; sections 4.3-4.4).

Every model gets the same number T of random-search trials, fitted on the training subsample and scored on the
validation split by balanced accuracy; the validation-best setting is scored once on test. Class weights come from
`tuning.class_weight` of the design profile (protocol section 3, rule 8: balanced).
Trials tied for the best validation score are chosen between at random, with a generator of their own, so that the
choice does not follow trial order (decision D4). Where tuning.<range>.include lists values, the first trials use them:
s = pi/4 for the quantum kernels and, matched to it, gamma = (pi/4)^2 for the RBF-SVM (decision D7).

Recorded per trial (protocol section 6): training and validation balanced accuracy, fit time, support vectors, solver
iterations and, for kernel models, the off-diagonal variance and largest eigenvalue of the training Gram matrix. The
selected model keeps its predictions and scores on train, validation and test.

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
from qfront.metrics import kernel_diag as kd

BATCH = 256
TIE_TOL = 1e-12


def _logu(rng, lo, hi):
    return float(10 ** rng.uniform(lo, hi))


def _class_weight(cfg) -> str | None:
    """Class weights of every classifier (protocol section 3, rule 8): `tuning.class_weight` of the design profile."""
    return cfg.get("class_weight", "balanced")


def _rdm_feats(states):
    return qk._rdm_features(qk.rdm1(states))


class Best:
    """Running validation-best of a random search. offer(v) says whether the current trial becomes the selected one;
    among tied trials each is kept with equal probability (reservoir sampling)."""

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.val, self.n_tied, self.item = -np.inf, 0, None

    def offer(self, val) -> bool:
        if val > self.val + TIE_TOL:
            self.val, self.n_tied = val, 1
            return True
        if val >= self.val - TIE_TOL:
            self.n_tied += 1
            return bool(self.rng.random() < 1 / self.n_tied)
        return False


def _fit_info(clf) -> dict:
    """Model complexity and solver effort: support vectors (SVC only) and iterations."""
    sv = getattr(clf, "n_support_", None)
    it = getattr(clf, "n_iter_", None)
    return {"n_support": None if sv is None else int(np.sum(sv)),
            "n_iter": None if it is None else int(np.max(it))}


def _kernel_trial_stats(K) -> dict:
    try:
        return {"var_offdiag": kd.var_offdiag(K), "eta_max": kd.eta_max(K)}
    except Exception:                     # a metric never stops a tuning run; the empty value shows in the trial table
        return {"var_offdiag": np.nan, "eta_max": np.nan}


def _predictions(clf, parts: dict) -> dict:
    """{"": test, "_val": ..., "_train": ...} inputs -> pred*, score* entries."""
    out = {}
    for suffix, X in parts.items():
        out[f"pred{suffix}"] = clf.predict(X)
        out[f"score{suffix}"] = (clf.decision_function(X) if hasattr(clf, "decision_function")
                                 else clf.predict_proba(X)[:, 1])
    return out


# ---------- quantum kernels, built with bounded memory ----------
class KernelBuilder:
    """FQK Gram blocks and PQK features (one-qubit RDMs) for one encoding, one bandwidth at a time.

    PQK uses features F with |F_i - F_j|^2 = sum_q ||rho_q(x_i) - rho_q(x_j)||_F^2, so any gamma is cheap.
    E1/E2: closed forms (product states; F = Bloch vectors / sqrt 2). E3, E2p, E5: from statevectors."""

    def __init__(self, encoding, Ztr, Zva, Zte, batch=BATCH, device="numpy"):
        self.enc, self.batch, self.device = encoding, batch, device       # device: "numpy", or torch "cpu" / "cuda"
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
            if self.device != "numpy" and self.enc in qk.SIMULATED:
                self._compute_torch(s, part, Zp, Zt)
            elif self.enc in ("E1", "E2"):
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

    def _compute_torch(self, s, part, Zp, Zt):
        from qfront.kernels import torch_backend as tb

        if self._Str is None:
            self._Str = tb.encode_all(self.enc, Zt, s, self.device, self.batch)
            self._F["tr"] = np.vstack([tb.rdm_features(self._Str[i:i + self.batch]).cpu().numpy()
                                       for i in range(0, len(Zt), self.batch)])
        if part == "tr":
            self._K["tr"] = tb.fqk(self._Str, self._Str).cpu().numpy()
            return
        K, F = [], []
        for i in range(0, len(Zp), self.batch):
            S = tb.encode(self.enc, Zp[i:i + self.batch], s, self.device)
            K.append(tb.fqk(S, self._Str).cpu().numpy())
            F.append(tb.rdm_features(S).cpu().numpy())
        self._K[part], self._F[part] = np.vstack(K), np.vstack(F)

    def gram(self, model, s, part, gamma=None):
        K, Fp, Ft = self.compute(s, part)
        return K if model == "fqk" else np.exp(-gamma * qk.sq_dists(Fp, Ft))


def tune_quantum(builder, models, ytr, yva, cfg, rng_s, rngs, yte=None, ties=None):
    """Random search over (s, C[, gamma]); the s sequence is shared by all `models`, C and gamma are per model.

    The first trials use the pre-registered bandwidths in cfg["bandwidth_s"]["include"] (pi/4 = LR130's range), the
    rest are drawn log-uniformly. `seconds` is each model's own fitting and scoring time. Simulation time is split so
    that it adds up over the models: `simulation_shared_s` (building states during tuning, shared by FQK and PQK),
    `simulation_final_s` (this model's own test block) and `simulation_seconds` = shared / len(models) + final.
    `yte` is passed in the pilot only (section 11): every trial is then also scored on the test set.
    `ties` is a dict of per-model generators for the random tie-break."""
    ties = ties or {}
    chosen = {m: Best(ties.get(m)) for m in models}
    own = {m: 0.0 for m in models}
    trials = []
    include = list(cfg["bandwidth_s"].get("include", []))
    cw = _class_weight(cfg)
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
            clf = SVC(kernel="precomputed", C=C, class_weight=cw).fit(Ktr, ytr)
            ba = balanced_accuracy_score(yva, clf.predict(Kva))
            fit_s = time.perf_counter() - t0
            own[m] += fit_s
            t1 = time.perf_counter()
            rec = {"trial": trial, "model": m, "s": s, "C": C, "gamma": g, "val_ba": ba,
                   "train_ba": balanced_accuracy_score(ytr, clf.predict(Ktr)), **_fit_info(clf),
                   **_kernel_trial_stats(Ktr), "kernel_build_s": builder.seconds - b0, "fit_s": fit_s}
            rec["trial_metrics_s"] = time.perf_counter() - t1
            if yte is not None:
                rec["test_ba"] = balanced_accuracy_score(yte, clf.predict(builder.gram(m, s, "te", g)))
            trials.append(rec)
            if chosen[m].offer(ba):
                Kfid, _, Ft = builder.compute(s, "tr")
                chosen[m].item = {"val_ba": ba, "s": s, "C": C, "gamma": g, "clf": clf, "Ktr": Ktr, "Kva": Kva,
                                  "Kfid": Kfid, "Ftr": Ft}
    shared = builder.seconds
    best = {}
    for m in models:
        b = best[m] = chosen[m].item
        before = builder.seconds
        Kte = builder.gram(m, b["s"], "te", b["gamma"])
        final = builder.seconds - before
        t0 = time.perf_counter()
        b["Kte"] = Kte
        b.update(_predictions(b["clf"], {"": Kte, "_val": b.pop("Kva"), "_train": b["Ktr"]}))
        b.update(_fit_info(b["clf"]), n_tied_trials=chosen[m].n_tied)
        b["seconds"] = own[m] + time.perf_counter() - t0
        b.update(simulation_shared_s=shared, simulation_final_s=final,
                 simulation_seconds=shared / len(models) + final)
        b["trials"] = [t for t in trials if t["model"] == m]
    return best


# ---------- comparators for the simulated encodings ----------
def _psd_sqrt(G):
    w, V = np.linalg.eigh((G + G.T) / 2)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def tune_precomputed(make_gram, Ztr, ytr, Zva, yva, Zte, cfg, rng, sample, yte=None, tie=None):
    """Random search for an SVC on a classical kernel; make_gram(A, B, params) -> Gram; sample(rng) -> params."""
    t0, chosen, trials = time.perf_counter(), Best(tie), []
    cw = _class_weight(cfg)
    for trial in range(cfg["trials"]):
        p = sample(rng)
        p["C"] = _logu(rng, cfg["svm_C"]["log10_low"], cfg["svm_C"]["log10_high"])
        t1 = time.perf_counter()
        Ktr, Kva = make_gram(Ztr, Ztr, p), make_gram(Zva, Ztr, p)
        clf = SVC(kernel="precomputed", C=p["C"], class_weight=cw).fit(Ktr, ytr)
        ba = balanced_accuracy_score(yva, clf.predict(Kva))
        fit_s = time.perf_counter() - t1
        rec = {"trial": trial, **p, "val_ba": ba, "train_ba": balanced_accuracy_score(ytr, clf.predict(Ktr)),
               **_fit_info(clf), **_kernel_trial_stats(Ktr), "fit_s": fit_s}
        if yte is not None:
            rec["test_ba"] = balanced_accuracy_score(yte, clf.predict(make_gram(Zte, Ztr, p)))
        trials.append(rec)
        if chosen.offer(ba):
            chosen.item = {"val_ba": ba, "params": p, "clf": clf, "Ktr": Ktr, "Kva": Kva}
    best = chosen.item
    best["trials"] = trials
    Kte = make_gram(Zte, Ztr, best["params"])
    best.update(_predictions(best["clf"], {"": Kte, "_val": best.pop("Kva"), "_train": best["Ktr"]}))
    best.update(_fit_info(best["clf"]), n_tied_trials=chosen.n_tied)
    best["seconds"] = time.perf_counter() - t0
    return best


def tune_poly2(Ztr, ytr, Zva, yva, Zte, cfg, rng, yte=None, tie=None):
    """Degree-2 Taylor truncation of the RBF (LR120), scale tuned on the same grid as the RBF bandwidth. The
    truncation is not positive semi-definite at large scales; its negative eigenvalue mass is recorded."""
    lo, hi = cfg["rbf_gamma"]["log10_low"], cfg["rbf_gamma"]["log10_high"]
    return tune_precomputed(lambda A, B, p: poly2(A, B, np.sqrt(p["gamma"])), Ztr, ytr, Zva, yva, Zte, cfg, rng,
                            lambda r: {"gamma": _logu(r, lo, hi)}, yte, tie)


def tune_twin(encoding, R, s, Ztr, ytr, Zva, yva, Zte, cfg, rng, yte=None, tie=None):
    """Gaussian twin of a simulated encoding (LR151, Prop. 3) at the bandwidth s of the tuned FQK; C tuned."""
    G = twin_metric(encoding, R)
    Gh = _psd_sqrt(G)

    def gram(A, B, p):
        return np.exp(-(s**2) * qk.sq_dists(A @ Gh, B @ Gh))

    b = tune_precomputed(gram, Ztr, ytr, Zva, yva, Zte, cfg, rng, lambda r: {}, yte, tie)
    b["params"]["s"] = s
    return b


# ---------- classical comparators on the same reduced features ----------
def tune_classical(name, Ztr, ytr, Zva, yva, Zte, cfg, rng, seed, yte=None, tie=None):
    t0, chosen, trials = time.perf_counter(), Best(tie), []
    include = list(cfg["rbf_gamma"].get("include", [])) if name == "rbf_svm" else []
    cw = _class_weight(cfg)
    for trial in range(cfg["trials"]):
        C = _logu(rng, cfg["svm_C"]["log10_low"], cfg["svm_C"]["log10_high"])
        if name == "linear_svm":
            p = {"C": C}
            clf = LinearSVC(C=C, class_weight=cw, max_iter=20000, random_state=seed)
        elif name == "rbf_svm":
            gamma = (float(include[trial]) if trial < len(include)
                     else _logu(rng, cfg["rbf_gamma"]["log10_low"], cfg["rbf_gamma"]["log10_high"]))
            p = {"C": C, "gamma": gamma}
            clf = SVC(kernel="rbf", class_weight=cw, **p)
        elif name == "gbt":
            p = {"learning_rate": _logu(rng, -2.5, -0.5), "max_depth": int(rng.integers(2, 9)),
                 "max_iter": int(rng.integers(50, 501)), "l2_regularization": _logu(rng, -4, 1)}
            clf = HistGradientBoostingClassifier(class_weight=cw, early_stopping=True,
                                                 validation_fraction=0.1, random_state=seed, **p)
        else:
            raise ValueError(name)
        t1 = time.perf_counter()
        clf.fit(Ztr, ytr)
        ba = balanced_accuracy_score(yva, clf.predict(Zva))
        fit_s = time.perf_counter() - t1
        rec = {"trial": trial, **p, "val_ba": ba, "train_ba": balanced_accuracy_score(ytr, clf.predict(Ztr)),
               **_fit_info(clf), "fit_s": fit_s}
        if name == "rbf_svm":
            rec.update(_kernel_trial_stats(rbf(Ztr, Ztr, p["gamma"])))
        if yte is not None:
            rec["test_ba"] = balanced_accuracy_score(yte, clf.predict(Zte))
        trials.append(rec)
        if chosen.offer(ba):
            chosen.item = {"val_ba": ba, "params": p, "clf": clf}
    best = chosen.item
    best["trials"] = trials
    best.update(_predictions(best["clf"], {"": Zte, "_val": Zva, "_train": Ztr}))
    best.update(_fit_info(best["clf"]), n_tied_trials=chosen.n_tied)
    if name == "rbf_svm":
        best["Ktr"] = rbf(Ztr, Ztr, best["params"]["gamma"])
    best["seconds"] = time.perf_counter() - t0
    return best
