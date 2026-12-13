"""Extension runs of docs/protocol_extension.md (v1.0, frozen 2026-12-13 before any of these runs).

    qfront-extension OUT --block {supervision,baselines,bloch,orientation,diagnostics,budget}
                         --core CORE_RESULTS [--datasets ...] [--seeds 1-10] [--jobs N]

CORE_RESULTS is the core campaign's results/ folder (<dataset>__s<seed>__<reduction>/R<R>.parquet and
R<R>_features.npz). Blocks B-E read the saved reduced features, so their features are bit-identical to the core's;
block A (supervision) runs the full core design (`pipeline.run_task`) on the new arms nca_perm and pls.

Output: OUT/<block>/<dataset>__s<seed>.parquet (one row per fitted model; blocks B-E) or
OUT/supervision/<dataset>__s<seed>__<arm>/R<R>.parquet (block A, the core's format). Existing files are skipped.
Every row carries the git commit it was produced with.
"""
from __future__ import annotations

import argparse
import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC

from qfront.data.loaders import CONFIGS
from qfront.encodings.states import encode, n_qubits
from qfront.kernels import quantum as qk
from qfront.metrics.scores import predictive
from qfront.models import Best, KernelBuilder, _class_weight, _logu, _predictions, tune_classical, tune_quantum
from qfront.pipeline import _git, _rng

CORE_DR = ["pca", "kernel_pca", "fastica", "nca", "umap", "autoencoder", "random_projection", "mutual_info"]
SUBSET = ["default-of-credit-card-clients", "fashion-mnist-shirt-vs-dress", "Bioresponse",
          "hidden-manifold-m4-D256", "hidden-manifold-m12-D256", "pc1"]          # extension protocol section 3
R_VALUES = [2, 4, 8]
BASELINES = ["poly_svm", "ard_rbf_svm", "knn", "logreg", "rff_linear", "mlp"]
SVC_MAX_ITER = 10**5        # decision (extension deviation log, 2026-12-13): bounds libsvm on ill-conditioned kernels;
                            # non-converged trials are counted in every row


# ---------- core data ----------
def core_cell(core: Path, dataset: str, seed: int, dr: str, R: int):
    """(features npz as dict, core result rows) of one core cell, or (None, None) if the cell has no features."""
    d = core / f"{dataset}__s{seed}__{dr}"
    f = d / f"R{R}_features.npz"
    if not f.exists():
        return None, None
    z = dict(np.load(f))
    rows = pd.read_parquet(d / f"R{R}.parquet") if (d / f"R{R}.parquet").exists() else None
    return z, rows


def _params(rows: pd.DataFrame, side: str, model: str, encoding=None) -> dict | None:
    m = (rows.side == side) & (rows.model == model)
    if encoding is not None:
        m &= rows.encoding == encoding
    r = rows[m]
    if r.empty or not isinstance(r.params.iloc[0], str):
        return None
    return ast.literal_eval(r.params.iloc[0])


# ---------- a generic random search (same budget, selection and tie rule as models.tune_classical) ----------
def tune_generic(sample, Ztr, ytr, Zva, yva, Zte, cfg, rng, tie):
    """sample(rng) -> (params, unfitted estimator, transform or None). Validation-best of cfg["trials"] trials."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    chosen, n_trials, t0, nonconv = Best(tie), 0, time.process_time(), 0
    for _ in range(cfg["trials"]):
        p, clf, tf = sample(rng)
        A, B = (tf(Ztr), tf(Zva)) if tf else (Ztr, Zva)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(A, ytr)
        nonconv += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        ba = balanced_accuracy_score(yva, clf.predict(B))
        n_trials += 1
        if chosen.offer(ba):
            chosen.item = {"val_ba": ba, "params": p, "clf": clf, "tf": tf}
    b = chosen.item
    tf = b["tf"] or (lambda Z: Z)
    b.update(_predictions(b["clf"], {"": tf(Zte), "_val": tf(Zva), "_train": tf(Ztr)}))
    b.update(n_tied_trials=chosen.n_tied, cpu_s=time.process_time() - t0, trials=n_trials, nonconverged_trials=nonconv)
    return b


def baseline_sampler(name: str, R: int, cfg: dict, seed: int):
    """Search spaces of extension protocol section 2, block B."""
    cw = _class_weight(cfg)
    C_rng, G_rng = cfg["svm_C"], cfg["rbf_gamma"]

    def C(rng):
        return _logu(rng, C_rng["log10_low"], C_rng["log10_high"])

    def g(rng):
        return _logu(rng, G_rng["log10_low"], G_rng["log10_high"])

    if name == "poly_svm":
        def s(rng):
            p = {"degree": int(rng.integers(2, 5)), "gamma": g(rng), "coef0": float(rng.uniform(0, 1)), "C": C(rng)}
            return p, SVC(kernel="poly", class_weight=cw, max_iter=SVC_MAX_ITER, **p), None
    elif name == "ard_rbf_svm":
        def s(rng):
            gj = np.array([g(rng) for _ in range(R)])
            p = {"gamma_j": gj.round(8).tolist(), "C": C(rng)}
            w = np.sqrt(gj)
            return p, SVC(kernel="rbf", gamma=1.0, C=p["C"], class_weight=cw, max_iter=SVC_MAX_ITER), \
                (lambda Z, w=w: Z * w)
    elif name == "knn":
        def s(rng):
            p = {"n_neighbors": int(round(10 ** rng.uniform(0, 2))), "weights": str(rng.choice(["uniform", "distance"])),
                 "p": int(rng.choice([1, 2]))}
            return p, KNeighborsClassifier(**p), None
    elif name == "logreg":
        def s(rng):
            p = {"C": C(rng)}
            return p, LogisticRegression(C=p["C"], class_weight=cw, max_iter=10000), None
    elif name == "rff_linear":
        def s(rng):
            p = {"gamma": g(rng), "C": C(rng), "n_components": 512, "rff_seed": int(rng.integers(2**31))}
            f = RBFSampler(gamma=p["gamma"], n_components=512, random_state=p["rff_seed"])
            return p, LinearSVC(C=p["C"], dual=False, class_weight=cw, max_iter=5000, random_state=seed), \
                (lambda Z, f=f: f.fit(Z[:1]).transform(Z))
    elif name == "mlp":
        def s(rng):
            layers = tuple(int(rng.integers(16, 129)) for _ in range(int(rng.integers(1, 3))))
            p = {"hidden_layer_sizes": layers, "alpha": _logu(rng, -5, -1), "learning_rate_init": _logu(rng, -4, -2)}
            return p, MLPClassifier(early_stopping=True, validation_fraction=0.1, max_iter=500, random_state=seed,
                                    **p), None
    else:
        raise ValueError(name)
    return s


def _row(base: dict, b: dict, ytr, yva, yte, **extra) -> dict:
    row = {**base, **extra, "params": repr(b["params"]), "val_ba": b["val_ba"], "n_tied_trials": b.get("n_tied_trials"),
           "cpu_s": b.get("cpu_s"), "nonconverged_trials": b.get("nonconverged_trials")}
    for prefix, yy, suffix in (("test", yte, ""), ("val", yva, "_val"), ("train", ytr, "_train")):
        m = predictive(yy, b[f"pred{suffix}"], b[f"score{suffix}"])
        row.update({f"{prefix}_{k}": v for k, v in m.items()})
    return row


def _base(dataset, seed, dr, R, block, z):
    commit, dirty = _git()
    return {"dataset": dataset, "seed": seed, "dr": dr, "R": R, "block": block, "n_train": len(z["Ztr"]),
            "git_commit": commit, "git_dirty": dirty, "extension_protocol": "1.0"}


# ---------- block B: extended classical baselines ----------
def block_baselines(core, dataset, seed, cfg, drs=CORE_DR, R_values=R_VALUES):
    tune, rows = cfg["tuning"], []
    for dr in drs:
        for R in R_values:
            z, core_rows = core_cell(core, dataset, seed, dr, R)
            if z is None:
                continue
            Ztr, Zva, Zte, ytr, yva, yte = (z[k] for k in ("Ztr", "Zva", "Zte", "y_train", "y_val", "y_test"))
            base = _base(dataset, seed, dr, R, "baselines", z)
            rng = lambda *k: _rng(seed, R, dataset, dr, *k)
            t0 = time.process_time()            # check: the core's RBF SVM, same streams, same features
            b = tune_classical("rbf_svm", Ztr, ytr, Zva, yva, Zte, tune, rng("rbf_svm"), seed, None,
                               rng("rbf_svm", "tie"))
            b["cpu_s"] = time.process_time() - t0
            rows.append(_row(base, b, ytr, yva, yte, model="rbf_svm_check"))
            for name in BASELINES:
                b = tune_generic(baseline_sampler(name, R, tune, seed), Ztr, ytr, Zva, yva, Zte, tune,
                                 rng("ext", name), rng("ext", name, "tie"))
                rows.append(_row(base, b, ytr, yva, yte, model=name))
    return pd.DataFrame(rows)


# ---------- block C: the projected kernel as a Gaussian on Bloch features ----------
BLOCH_ENC = ["E1", "E2p", "E5", "E6"]


def bloch_features(enc: str, Z: np.ndarray, s: float) -> np.ndarray:
    """F with |F - F'|^2 = sum_q ||rho_q - rho'_q||_F^2 = |b - b'|^2 / 2 (b the stacked Bloch vectors); F is an affine
    image of b, so a linear model on F is a linear model on b."""
    from qfront.models import _rdm_feats
    if enc == "E1":
        return qk._bloch_e1(Z, s).reshape(len(Z), -1) / np.sqrt(2.0)
    return _rdm_feats(encode(enc, Z, s, batch=256))


def block_bloch(core, dataset, seed, cfg, drs=CORE_DR, R_values=R_VALUES):
    tune, rows, cw = cfg["tuning"], [], _class_weight(cfg["tuning"])
    for dr in drs:
        for R in R_values:
            z, core_rows = core_cell(core, dataset, seed, dr, R)
            if z is None or core_rows is None:
                continue
            Ztr, Zva, Zte, ytr, yva, yte = (z[k] for k in ("Ztr", "Zva", "Zte", "y_train", "y_val", "y_test"))
            base = _base(dataset, seed, dr, R, "bloch", z)
            rng = lambda *k: _rng(seed, R, dataset, dr, *k)
            for enc in BLOCH_ENC:
                p = _params(core_rows, "quantum", "pqk", enc)
                if p is None:
                    continue
                s = p["s"]
                F = [bloch_features(enc, A, s) for A in (Ztr, Zva, Zte)]
                for name in ("linear_svm", "rbf_svm"):
                    t0 = time.process_time()
                    b = tune_classical(name, F[0], ytr, F[1], yva, F[2], tune, rng("bloch", enc, name), seed, None,
                                       rng("bloch", enc, name, "tie"))
                    b["cpu_s"] = time.process_time() - t0
                    rows.append(_row(base, b, ytr, yva, yte, model=f"bloch_{name}", encoding=enc, s=s,
                                     n_features=F[0].shape[1]))
                n_comp = 3 * n_qubits(enc, R)            # matched to the 3n Bloch coordinates

                def sample(r, n_comp=n_comp):
                    p_ = {"rff_gamma": _logu(r, -4, 2), "gamma": _logu(r, tune["rbf_gamma"]["log10_low"],
                                                                       tune["rbf_gamma"]["log10_high"]),
                          "C": _logu(r, tune["svm_C"]["log10_low"], tune["svm_C"]["log10_high"]),
                          "rff_seed": int(r.integers(2**31))}
                    f = RBFSampler(gamma=p_["rff_gamma"], n_components=n_comp, random_state=p_["rff_seed"])
                    return p_, SVC(kernel="rbf", gamma=p_["gamma"], C=p_["C"], class_weight=cw,
                                   max_iter=SVC_MAX_ITER), (lambda Z, f=f: f.fit(Z[:1]).transform(Z))
                b = tune_generic(sample, Ztr, ytr, Zva, yva, Zte, tune, rng("bloch", enc, "rff"),
                                 rng("bloch", enc, "rff", "tie"))
                rows.append(_row(base, b, ytr, yva, yte, model="rff3n_rbf_svm", encoding=enc, n_features=n_comp))
    return pd.DataFrame(rows)


# ---------- block D: orientation of the reduced coordinates ----------
ORIENT_DR = ["pca", "nca", "umap", "random_projection"]
ORIENT_ENC = ["E1", "E5", "E6"]


def orientation_matrix(kind: str, R: int, rng) -> np.ndarray:
    if kind == "perm":
        return np.eye(R)[:, rng.permutation(R)]
    if kind == "sign":
        return np.diag(rng.choice([-1.0, 1.0], R))
    if kind == "rot":
        Q, Rm = np.linalg.qr(rng.standard_normal((R, R)))
        return Q * np.sign(np.diag(Rm))
    raise ValueError(kind)


def block_orientation(core, dataset, seed, cfg, drs=ORIENT_DR, R_values=(4, 8), kinds=("perm", "sign", "rot")):
    tune, rows = cfg["tuning"], []
    for dr in drs:
        for R in R_values:
            z, _ = core_cell(core, dataset, seed, dr, R)
            if z is None:
                continue
            ytr, yva, yte = z["y_train"], z["y_val"], z["y_test"]
            base = _base(dataset, seed, dr, R, "orientation", z)
            rng = lambda *k: _rng(seed, R, dataset, dr, *k)          # the core's streams, so only the input changes
            for kind in kinds:
                M = orientation_matrix(kind, R, rng("orient", kind))
                Ztr, Zva, Zte = (z[k] @ M for k in ("Ztr", "Zva", "Zte"))
                t0 = time.process_time()
                b = tune_classical("rbf_svm", Ztr, ytr, Zva, yva, Zte, tune, rng("rbf_svm"), seed, None,
                                   rng("rbf_svm", "tie"))
                b["cpu_s"] = time.process_time() - t0
                rows.append(_row(base, b, ytr, yva, yte, model="rbf_svm", transform=kind))
                for enc in ORIENT_ENC:
                    t0 = time.process_time()
                    best = tune_quantum(KernelBuilder(enc, Ztr, Zva, Zte), ["fqk", "pqk"], ytr, yva, tune,
                                        rng(enc, "s"), {m: rng(enc, m) for m in ("fqk", "pqk")}, None,
                                        ties={m: rng(enc, m, "tie") for m in ("fqk", "pqk")})
                    for m, b in best.items():
                        b["params"] = {"s": b["s"], "C": b["C"], "gamma": b["gamma"]}
                        b["cpu_s"] = (time.process_time() - t0) / 2
                        rows.append(_row(base, b, ytr, yva, yte, model=m, encoding=enc, transform=kind))
    return pd.DataFrame(rows)


# ---------- block E: kernel diagnostics at the selected hyper-parameters ----------
def separability(Ztr, ytr) -> dict:
    from sklearn.svm import LinearSVC as _L
    clf = _L(C=1.0, class_weight="balanced", max_iter=20000, random_state=0).fit(Ztr, ytr)
    d = Ztr[ytr == 1].mean(0) - Ztr[ytr == 0].mean(0)
    Sw = np.cov(Ztr[ytr == 1].T, bias=True).reshape(len(d), -1) + np.cov(Ztr[ytr == 0].T, bias=True).reshape(len(d), -1)
    return {"linear_probe_train_ba": balanced_accuracy_score(ytr, clf.predict(Ztr)),
            "fisher_ratio": float(d @ np.linalg.pinv(Sw) @ d)}


def fourth_moment(Ztr: np.ndarray, s: float, max_rows: int = 1000) -> float:
    """s^4 x mean over training pairs of sum_j (z_j - z'_j)^4: the size of the first neglected term of Prop. 2(b)."""
    Z = Ztr[:max_rows]
    D = Z[:, None, :] - Z[None, :, :]
    return float(s**4 * (D**4).sum(-1)[np.triu_indices(len(Z), 1)].mean())


def effective_dimension(K: np.ndarray, lam: float) -> float:
    w = np.clip(np.linalg.eigvalsh((K + K.T) / 2), 0, None)
    return float((w / (w + lam)).sum())


def block_diagnostics(core, dataset, seed, cfg, drs=CORE_DR, R_values=R_VALUES):
    rows = []
    for dr in drs:
        for R in R_values:
            z, core_rows = core_cell(core, dataset, seed, dr, R)
            if z is None or core_rows is None:
                continue
            Ztr, ytr = z["Ztr"], z["y_train"]
            base = {**_base(dataset, seed, dr, R, "diagnostics", z), **separability(Ztr, ytr)}
            for enc in ["E1", "E2", "E2p", "E3", "E5", "E6"]:
                builder = KernelBuilder(enc, Ztr, z["Zva"], z["Zte"])
                for m in ("fqk", "pqk"):
                    p = _params(core_rows, "quantum", m, enc)
                    if p is None:
                        continue
                    K = builder.gram(m, p["s"], "tr", p["gamma"])
                    rows.append({**base, "encoding": enc, "model": m, "s": p["s"], "C": p["C"], "gamma": p["gamma"],
                                 "fourth_moment": fourth_moment(Ztr, p["s"]),
                                 "d_eff": effective_dimension(K, 1.0 / p["C"])})
    return pd.DataFrame(rows)


# ---------- block F (budget): the gap at 10 and 20 trials per model, from the core's saved trials ----------
BUDGETS = (10, 20, 40)          # 40 refitted too, so that all budgets share the tie rule (averaged)
MAX_TIED_REFITS = 5


def _refit_test(side, model, enc, p, z, seed, cfg, builder=None):
    """Test balanced accuracy of one setting refitted on the saved training features (as the core fitted it)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    cw = _class_weight(cfg)
    Ztr, Zte, ytr, yte = z["Ztr"], z["Zte"], z["y_train"], z["y_test"]
    if side == "classical":
        if model == "linear_svm":
            clf = LinearSVC(C=p["C"], class_weight=cw, max_iter=20000, random_state=seed)
        elif model == "rbf_svm":
            clf = SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], class_weight=cw)
        else:
            clf = HistGradientBoostingClassifier(class_weight=cw, early_stopping=True, validation_fraction=0.1,
                                                 random_state=seed, learning_rate=p["learning_rate"],
                                                 max_depth=int(p["max_depth"]), max_iter=int(p["max_iter"]),
                                                 l2_regularization=p["l2_regularization"])
        return balanced_accuracy_score(yte, clf.fit(Ztr, ytr).predict(Zte))
    g = None if model == "fqk" else p["gamma"]
    Ktr, Kte = builder.gram(model, p["s"], "tr", g), builder.gram(model, p["s"], "te", g)
    clf = SVC(kernel="precomputed", C=p["C"], class_weight=cw).fit(Ktr, ytr)
    return balanced_accuracy_score(yte, clf.predict(Kte))


def block_budget(core, dataset, seed, cfg, drs=CORE_DR, R_values=R_VALUES, budgets=BUDGETS):
    """For each model and budget k: the validation-best of the first k trials (as the random search would have chosen
    with k trials; the trial sequence is the core's), refitted and scored on test; tied settings averaged (at most
    MAX_TIED_REFITS). Budget 40 is refitted as well: the core drew one of tied settings at random, this block averages
    them, and every budget here uses the same rule."""
    tune, rows = cfg["tuning"], []
    for dr in drs:
        for R in R_values:
            z, _ = core_cell(core, dataset, seed, dr, R)
            tf = core / f"{dataset}__s{seed}__{dr}" / "trials" / f"R{R}.parquet"
            if z is None or not tf.exists():
                continue
            T = pd.read_parquet(tf)
            T = T[T.side.isin(["classical", "quantum"])]
            base = _base(dataset, seed, dr, R, "budget", z)
            builders = {}
            for (side, model, enc), g in T.groupby(["side", "model", "encoding"], dropna=False):
                enc = None if pd.isna(enc) else enc
                if side == "quantum" and enc not in builders:
                    builders[enc] = KernelBuilder(enc, z["Ztr"], z["Zva"], z["Zte"])
                for k in budgets:
                    sub = g[g.trial < k]
                    top = sub[sub.val_ba >= sub.val_ba.max() - 1e-12].head(MAX_TIED_REFITS)
                    tests = [_refit_test(side, model, enc, r._asdict(), z, seed, tune, builders.get(enc))
                             for r in top.itertuples(index=False)]
                    rows.append({**base, "side": side, "model": model, "encoding": enc, "budget": k,
                                 "val_ba": float(sub.val_ba.max()), "test_balanced_accuracy": float(np.mean(tests)),
                                 "n_tied": int((sub.val_ba >= sub.val_ba.max() - 1e-12).sum())})
    return pd.DataFrame(rows)


# ---------- block A: supervision arms through the core pipeline ----------
SUPERVISION_ARMS = ["nca_perm", "pls"]


def block_supervision(out: Path, dataset, seed, cfg, X=None, y=None):
    from qfront.data.loaders import dataset_registry
    from qfront.pipeline import run_task
    cfg = {**cfg, "save_kernels_seeds": []}
    msgs = []
    for arm in SUPERVISION_ARMS:
        d = out / f"{dataset}__s{seed}__{arm}"
        if all((d / f"R{R}.parquet").exists() for R in R_VALUES):
            msgs.append(f"{d.name}: exists")
            continue
        if X is None:
            X, y = dataset_registry()[dataset]()
        run_task(dataset, X, y, seed, arm, cfg, R_values=R_VALUES, checkpoint_dir=d)
        msgs.append(f"{d.name}: done")
    return "; ".join(msgs)


BLOCKS = {"baselines": block_baselines, "bloch": block_bloch, "orientation": block_orientation,
          "diagnostics": block_diagnostics, "budget": block_budget}


def _one(block, out: Path, core: Path, dataset: str, seed: int, cfg: dict) -> str:
    if block == "supervision":
        return block_supervision(out / "supervision", dataset, seed, cfg)
    f = out / block / f"{dataset}__s{seed}.parquet"
    if f.exists():
        return f"{f.name}: exists"
    f.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = BLOCKS[block](core, dataset, seed, cfg)
    df.to_parquet(f)
    return f"{f.name}: {len(df)} rows, {time.time() - t0:.0f} s"


def main(argv=None):
    from qfront.campaign import _seeds

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--block", required=True, choices=["supervision", *BLOCKS])
    p.add_argument("--core", help="core campaign results/ folder (blocks B-E)")
    p.add_argument("--datasets", nargs="*", help="default: the 6-dataset subset (all 26 for baselines and budget)")
    p.add_argument("--seeds", default=None, help="default 1-10 (1-5 for orientation, extension protocol section 2)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--config", default=str(CONFIGS / "phase1.yaml"))
    a = p.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    out, core = Path(a.out), Path(a.core) if a.core else None
    if a.block != "supervision" and (core is None or not core.is_dir()):
        p.error("--core must name the core campaign's results/ folder")
    if a.datasets:
        datasets = a.datasets
    elif a.block in ("baselines", "budget"):
        from qfront.data.loaders import dataset_registry
        datasets = list(dataset_registry())
    else:
        datasets = SUBSET
    seeds = _seeds(a.seeds or ("1-5" if a.block == "orientation" else "1-10"))
    tasks = [(d, s) for d in datasets for s in seeds]
    if a.jobs > 1:
        from joblib import Parallel, delayed
        msgs = Parallel(n_jobs=a.jobs)(delayed(_one)(a.block, out, core, d, s, cfg) for d, s in tasks)
    else:
        msgs = [_one(a.block, out, core, d, s, cfg) for d, s in tasks]
    print("\n".join(msgs))
    print(f"{len(tasks)} tasks; results in {out}")


if __name__ == "__main__":
    main()
