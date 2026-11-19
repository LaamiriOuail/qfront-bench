"""One Phase I task = one (dataset, seed, DR arm): layers L0-L7 for all R, encodings and models (protocol section 10).

Output: one row per (R, side, model[, encoding]) with the validation-best settings, test metrics, kernel diagnostics,
timings, the SHA-256 of the reduced features (rule 5: identical features for all models) and software versions.

Rules implemented here:
  * every cell has its own random stream, derived from (seed, R, DR, encoding, model), so adding or removing a model
    never changes another model's hyperparameter draws;
  * a cell that fails is recorded with status "failed: ..." and the task continues (section 7.5: every cell is released);
  * for the closed-form encodings (E1, E2, E3) the closed form is checked against simulation on 50 training points
    once per (task, R) (section 4.3); the largest deviation is stored in every row of that R.
"""
from __future__ import annotations

import hashlib
import time
import traceback
import zlib
from importlib import metadata

import numpy as np
import pandas as pd

from qfront.data.splits import duplicate_groups, duplicate_stats, make_split
from qfront.dr.arms import make_arm
from qfront.encodings.states import encode, n_qubits
from qfront.kernels import quantum as qk
from qfront.metrics import kernel_diag as kd
from qfront.metrics.scores import predictive
from qfront.models import KernelBuilder, tune_classical, tune_poly2, tune_quantum, tune_twin
from qfront.preprocess import RangeScaler, make_preprocessor

IDENTITY_TOL = 1e-8
IDENTITY_N = 50


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def _rng(seed, R, *keys):
    return np.random.default_rng([seed, R] + [zlib.crc32(str(k).encode()) for k in keys])


def _versions() -> dict:
    out = {}
    for pkg in ("qfront", "numpy", "scipy", "scikit-learn", "torch", "umap-learn"):
        try:
            out[f"v_{pkg}"] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[f"v_{pkg}"] = None
    return out


def _failed(row, exc):
    return {**row, "status": f"failed: {type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=-4)}


def identity_check(enc, Z, s=np.pi / 4) -> float:
    """Largest |production kernel - simulation| for FQK and PQK on up to IDENTITY_N rows. The production values
    come from KernelBuilder, the same code path the runs use (closed forms for E1, E2 and E3)."""
    Zs = Z[:IDENTITY_N]
    S = encode(enc, Zs, s)
    b = KernelBuilder(enc, Zs, Zs, Zs)
    dev = np.abs(b.gram("fqk", s, "tr") - qk.fqk(S, S)).max()
    dev = max(dev, np.abs(b.gram("pqk", s, "tr", 1.0) - qk.pqk(S, S, 1.0)).max())
    return float(dev)


def _score_row(row, b, yte):
    return {**row, "val_ba": b["val_ba"], "seconds": b["seconds"],
            **{f"test_{k}": v for k, v in predictive(yte, b["pred"], b["score"]).items()}}


def run_task(dataset: str, X: pd.DataFrame, y: np.ndarray, seed: int, dr: str, cfg: dict,
             R_values=None, encodings=None, quantum_models=None, classical_models=None) -> pd.DataFrame:
    f = cfg["factors"]
    R_values = R_values or f["R"]
    encodings = encodings or f["encoding"]
    quantum_models = quantum_models or f["quantum_model"]
    classical_models = classical_models or f["classical_model"]
    sp, tune = cfg["splits"], cfg["tuning"]

    X = X.reset_index(drop=True)
    groups = duplicate_groups(X)                  # identical rows never cross partitions; no row is deleted
    split = make_split(y, seed, sp["val_frac"], sp["test_frac"], sp["val_test_cap"], sp["n_train"], groups=groups)
    pre = make_preprocessor(X).fit(X.iloc[split.train])
    Ptr, Pva, Pte = (pre.transform(X.iloc[i]) for i in (split.train, split.val, split.test))
    ytr, yva, yte = y[split.train], y[split.val], y[split.test]
    D = Ptr.shape[1]
    rows = []
    base = dict(dataset=dataset, seed=seed, dr=dr, n_train=len(split.train), n_val=len(split.val),
                n_test=len(split.test), D_after_preprocess=D, **duplicate_stats(groups, y),
                protocol_version=cfg["protocol_version"], **_versions())

    for R in R_values:
        if R >= D:
            rows.append({**base, "R": R, "status": f"skipped: R >= D ({D})"})
            continue
        try:
            t0 = time.perf_counter()
            arm = make_arm(dr, R, seed).fit(Ptr, ytr)
            dr_seconds = time.perf_counter() - t0
            sc = RangeScaler().fit(arm.transform(Ptr))
            Ztr, Zva, Zte = (sc.transform(arm.transform(P)) for P in (Ptr, Pva, Pte))
        except Exception as e:                       # the DR fit itself failed: record it for every R row
            rows.append(_failed({**base, "R": R, "side": "dr"}, e))
            continue
        rbase = {**base, "R": R, "dr_seconds": dr_seconds, "feature_sha256": _sha(Ztr, Zva, Zte),
                 "out_of_range_val_test": RangeScaler.out_of_range_share(np.vstack([Zva, Zte])), "status": "ok"}

        K_rbf = None
        for name in classical_models:
            row = {**rbase, "side": "classical", "model": name, "encoding": None, "n_qubits": 0}
            try:
                b = tune_classical(name, Ztr, ytr, Zva, yva, Zte, tune, _rng(seed, R, dr, name), seed)
                K_rbf = b.get("Ktr", K_rbf)
                rows.append(_score_row({**row, "params": repr(b["params"])}, b, yte))
            except Exception as e:
                rows.append(_failed(row, e))
        row = {**rbase, "side": "surrogate", "model": "poly2", "encoding": None, "n_qubits": 0}
        try:
            b = tune_poly2(Ztr, ytr, Zva, yva, Zte, tune, _rng(seed, R, dr, "poly2"))
            rows.append(_score_row({**row, "params": repr(b["params"])}, b, yte))
        except Exception as e:
            rows.append(_failed(row, e))

        for enc in encodings:
            ebase = {**rbase, "encoding": enc, "n_qubits": n_qubits(enc, R)}
            if enc in qk.CLOSED_FORM:
                try:
                    dev = identity_check(enc, Ztr)
                    ebase["identity_check_maxdev"] = dev
                    if dev > IDENTITY_TOL:
                        ebase["status"] = f"identity check failed: {dev:.2e}"
                except Exception as e:
                    rows.append(_failed({**ebase, "side": "identity_check"}, e))
            try:
                builder = KernelBuilder(enc, Ztr, Zva, Zte)
                best = tune_quantum(builder, quantum_models, ytr, yva, tune, _rng(seed, R, dr, enc, "s"),
                                    {m: _rng(seed, R, dr, enc, m) for m in quantum_models})
            except Exception as e:
                rows.append(_failed({**ebase, "side": "quantum"}, e))
                continue
            for m in quantum_models:
                b, K = best[m], best[m]["Ktr"]
                row = {**ebase, "side": "quantum", "model": m, "simulation_seconds": b["simulation_seconds"],
                       "params": repr({"s": b["s"], "C": b["C"], "gamma": b["gamma"]})}
                try:
                    diag = {"var_offdiag": kd.var_offdiag(K), "shots_needed": kd.shots_needed(K),
                            "eff_rank": kd.eff_rank(K), "kta": kd.kta(K, ytr)}
                    if K_rbf is not None:
                        diag.update(cka_vs_rbf=kd.cka(K, K_rbf), g_vs_rbf=kd.geometric_difference(K_rbf, K))
                    rows.append(_score_row({**row, **diag}, b, yte))
                except Exception as e:
                    rows.append(_failed(row, e))
            if enc in qk.SIMULATED and "fqk" in best:
                row = {**ebase, "side": "surrogate", "model": "twin"}
                try:
                    b = tune_twin(enc, R, best["fqk"]["s"], Ztr, ytr, Zva, yva, Zte, tune,
                                  _rng(seed, R, dr, enc, "twin"))
                    rows.append(_score_row({**row, "params": repr(b["params"])}, b, yte))
                except Exception as e:
                    rows.append(_failed(row, e))
    return pd.DataFrame(rows)
