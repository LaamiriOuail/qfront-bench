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
import os
import resource
import time
import traceback
import zlib
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from qfront.data.splits import duplicate_groups, duplicate_stats, make_split
from qfront.dr.arms import make_arm
from qfront.encodings.resources import resources
from qfront.encodings.states import encode, n_qubits
from qfront.kernels import quantum as qk
from qfront.metrics import kernel_diag as kd
from qfront.metrics.preservation import preservation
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


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # Linux reports kB


def _atomic_write(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp)
    os.replace(tmp, path)


def _score_row(row, b, yte):
    return {**row, "val_ba": b["val_ba"], "seconds": b["seconds"],
            **{f"test_{k}": v for k, v in predictive(yte, b["pred"], b["score"]).items()}}


def run_task(dataset: str, X: pd.DataFrame, y: np.ndarray, seed: int, dr: str, cfg: dict,
             R_values=None, encodings=None, quantum_models=None, classical_models=None,
             checkpoint_dir: str | Path | None = None) -> pd.DataFrame:
    """With checkpoint_dir, each R is written to R<R>.parquet (plus the reduced features to R<R>_features.npz) as
    soon as it finishes, and an R whose file exists is loaded instead of recomputed: a job stopped by the wall-time
    limit resumes at the first unfinished R."""
    ck = Path(checkpoint_dir) if checkpoint_dir else None
    if ck:
        ck.mkdir(parents=True, exist_ok=True)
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

    done_frames = []
    for R in R_values:
        if ck and (ck / f"R{R}.parquet").exists():
            done_frames.append(pd.read_parquet(ck / f"R{R}.parquet"))
            continue
        r_start = len(rows)
        if R >= D:
            rows.append({**base, "R": R, "status": f"skipped: R >= D ({D})"})
            if ck:
                _atomic_write(pd.DataFrame(rows[r_start:]), ck / f"R{R}.parquet")
            continue
        try:
            t0 = time.perf_counter()
            arm = make_arm(dr, R, seed).fit(Ptr, ytr)
            dr_seconds = time.perf_counter() - t0
            sc = RangeScaler().fit(arm.transform(Ptr))
            Ztr, Zva, Zte = (sc.transform(arm.transform(P)) for P in (Ptr, Pva, Pte))
        except Exception as e:                       # the DR fit itself failed: record it for every R row
            rows.append(_failed({**base, "R": R, "side": "dr"}, e))
            if ck:
                _atomic_write(pd.DataFrame(rows[r_start:]), ck / f"R{R}.parquet")
            continue
        try:
            pres = preservation(Pte[:2000], Zte[:2000])
        except Exception as e:
            pres = {"preservation_error": f"{type(e).__name__}: {e}"}
        rbase = {**base, "R": R, "dr_seconds": dr_seconds, "feature_sha256": _sha(Ztr, Zva, Zte),
                 "out_of_range_val_test": RangeScaler.out_of_range_share(np.vstack([Zva, Zte])), "status": "ok",
                 **pres}
        if ck:      # reduced features for post-hoc metrics (e.g. Label-T&C, LR129) and audits
            tmp = ck / f"R{R}_features.tmp.npz"
            np.savez_compressed(tmp, Ztr=Ztr, Zva=Zva, Zte=Zte, train=split.train, val=split.val, test=split.test)
            os.replace(tmp, ck / f"R{R}_features.npz")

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
            ebase = {**rbase, "encoding": enc, **resources(enc, R)}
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
                    diag["eta_max"] = kd.eta_max(K)
                    # RBF at gamma = s^2 (the E1 small-bandwidth equivalent): reference for the bandwidth regime (LR120)
                    from qfront.kernels.surrogates import rbf as _rbf
                    K_s = _rbf(Ztr, Ztr, b["s"] ** 2)
                    diag.update(rbf_at_s_var_offdiag=kd.var_offdiag(K_s), rbf_at_s_eta_max=kd.eta_max(K_s))
                    if K_rbf is not None:
                        diag.update(cka_vs_rbf=kd.cka(K, K_rbf), g_vs_rbf=kd.geometric_difference(K_rbf, K),
                                    frobenius_vs_rbf=kd.frobenius_rel(K_rbf, K))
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
        for r in rows[r_start:]:
            r["peak_rss_gb"] = _peak_rss_gb()
        if ck:
            _atomic_write(pd.DataFrame(rows[r_start:]), ck / f"R{R}.parquet")
    frames = done_frames + ([pd.DataFrame(rows)] if rows else [])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
