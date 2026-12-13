"""One Phase I task = one (dataset, seed, DR arm): layers L0-L7 for all R, encodings and models (protocol section 10).

Output: one row per cell (R, side, model[, encoding]) with the validation-best settings, train / validation / test
metrics, the records of every stage before it (data, preprocessing, DR, scaling, encoding, kernel, tuning), timings,
and provenance (feature, data and configuration hashes, git commit, software versions).

Rules implemented here:
  * every cell has its own random stream, derived from (seed, R, dataset, DR, encoding, model), so adding or removing
    a model never changes another model's hyper-parameter draws, and no two datasets try the same settings;
  * every cell of the design gets exactly one row, also when it fails or is skipped: status "failed: ..." and the task
    continues (section 7.5: every cell is released). A metric that fails is named in `diag_error` and loses only itself;
  * for the closed-form encodings (E1, E2, E3) the closed form is checked against simulation on 50 training points
    once per (task, R) (section 4.3); the largest deviation is stored in every row of that R, and rows of a failed
    check are marked "identity check failed".
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
import time
import traceback
import warnings
import zlib
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from qfront.data.loaders import dataset_source
from qfront.data.splits import duplicate_groups, duplicate_stats, make_split
from qfront.dr.arms import make_arm
from qfront.encodings.resources import resources
from qfront.encodings.states import E6_LAYERS, encode, n_qubits
from qfront.kernels import quantum as qk
from qfront.kernels.surrogates import poly2, rbf
from qfront.metrics import kernel_diag as kd
from qfront.metrics.expressivity import entangling, expressibility_both
from qfront.metrics.preservation import coranking, label_tc, preservation, recon_error
from qfront.metrics.scores import predictive
from qfront.models import KernelBuilder, tune_classical, tune_poly2, tune_quantum, tune_twin
from qfront.preprocess import RangeScaler, make_preprocessor
from qfront.telemetry import Telemetry

IDENTITY_TOL = 1e-8
IDENTITY_N = 50
LAYERS = {"E1": 1, "E2": 1, "E2p": 2, "E3": 1, "E5": 2, "E6": E6_LAYERS}     # section 4.2
PREDICTION_PARTS = ("pred", "score", "pred_val", "score_val", "pred_train", "score_train")


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def _data_sha(X: pd.DataFrame, y) -> str:
    h = hashlib.sha256(repr(list(X.columns)).encode())
    h.update(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    h.update(np.asarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def config_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


@functools.lru_cache(maxsize=1)
def _git() -> tuple:
    """(commit, dirty) of the source tree this package runs from; (None, None) outside a git checkout."""
    here = str(Path(__file__).resolve().parent)
    try:
        run = lambda *a: subprocess.run(["git", "-C", here, *a], capture_output=True, text=True, check=True).stdout
        return run("rev-parse", "HEAD").strip(), bool(run("status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _rng(seed, R, *keys):
    return np.random.default_rng([seed, R] + [zlib.crc32(str(k).encode()) for k in keys])


def _versions() -> dict:
    out = {}
    for pkg in ("qfront", "numpy", "scipy", "scikit-learn", "torch", "umap-learn", "pennylane"):
        try:
            out[f"v_{pkg}"] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[f"v_{pkg}"] = None
    return out


def _failed(row, exc):
    return {**row, "status": f"failed: {type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=-4)}


def _cells(encodings, quantum_models, classical_models) -> list[tuple]:
    """(side, model, encoding) of every row one R must produce."""
    out = [("classical", m, None) for m in classical_models] + [("surrogate", "poly2", None)]
    for e in encodings:
        out += [("quantum", m, e) for m in quantum_models]
        if e in qk.SIMULATED and "fqk" in quantum_models:
            out.append(("surrogate", "twin", e))
    return out


def _encoding_info(enc, R, cfg) -> dict:
    n = n_qubits(enc, R)
    return {**resources(enc, R), "encoding_layers": LAYERS[enc], "single_qubit": n == 1,
            "phase_convention": cfg["encodings"]["E5"]["phase_convention"] if enc == "E5" else None,
            # section 4.3: closed forms; E2p on one qubit is trivially classical (section 4.2)
            "classical_by_construction": enc in qk.CLOSED_FORM or (enc == "E2p" and n == 1)}


def identity_check(enc, Z, s=np.pi / 4) -> float:
    """Largest |production kernel - simulation| for FQK and PQK on up to IDENTITY_N rows. The production values
    come from KernelBuilder, the same code path the runs use (closed forms for E1, E2 and E3)."""
    Zs = Z[:IDENTITY_N]
    S = encode(enc, Zs, s)
    b = KernelBuilder(enc, Zs, Zs, Zs)
    dev = np.abs(b.gram("fqk", s, "tr") - qk.fqk(S, S)).max()
    dev = max(dev, np.abs(b.gram("pqk", s, "tr", 1.0) - qk.pqk(S, S, 1.0)).max())
    return float(dev)


def _atomic_write(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp)
    os.replace(tmp, path)


def _score_row(row, b, ytr, yva, yte):
    out = {**row, "val_ba": b["val_ba"], "seconds": b["seconds"], "n_tied_trials": b["n_tied_trials"],
           "n_support": b["n_support"], "n_iter": b["n_iter"]}
    for prefix, y, suffix in (("test", yte, ""), ("val", yva, "_val"), ("train", ytr, "_train")):
        m = predictive(y, b[f"pred{suffix}"], b[f"score{suffix}"])
        out.update({f"{prefix}_{k}": v for k, v in m.items()})
    return out


def _step_cols(rec: dict, shared_by: int = 1) -> dict:
    """The resource columns of a telemetry step, attached to the result rows that step produced. A step shared by
    `shared_by` rows must be counted once when summed."""
    return {"step_wall_s": rec.get("wall_s"), "step_cpu_s": rec.get("cpu_s"),
            "step_cpu_efficiency": rec.get("cpu_efficiency"), "step_peak_rss_gb": rec.get("step_peak_rss_gb"),
            "step_shared_by": shared_by}


def _measure(out: dict, metrics: dict) -> dict:
    """Run each metric on its own: a failure is named in diag_error and loses only that metric, never the cell."""
    for name, f in metrics.items():
        try:
            out.update(f())
        except Exception as e:
            msg = f"{name}: {type(e).__name__}: {e}"
            out["diag_error"] = "; ".join(filter(None, [out.get("diag_error"), msg]))
    return out


def _kernel_metrics(K, y) -> dict:
    """Class K metrics of one training Gram matrix, quantum, classical or surrogate alike (section 6)."""
    return {"var_offdiag": lambda: {"var_offdiag": kd.var_offdiag(K)},
            "eff_rank": lambda: {"eff_rank": kd.eff_rank(K)},
            "kta": lambda: {"kta": kd.kta(K, y)},
            "eta_max": lambda: {"eta_max": kd.eta_max(K)},
            "negative_eigen_mass": lambda: {"negative_eigen_mass": kd.negative_eigen_mass(K)}}


def _spectrum(K) -> np.ndarray:
    return np.linalg.eigvalsh((K + K.T) / 2).astype(np.float32)


def _device() -> str:
    """Where the simulated encodings are built: QFRONT_DEVICE = numpy (default, reference) | cpu | cuda (torch)."""
    d = os.environ.get("QFRONT_DEVICE", "numpy")
    if d.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("QFRONT_DEVICE=cuda but no GPU is visible")
    return d


def _save_npz(path: Path, arrays: dict):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _classical_diag(arm, P, Z, y, pres: dict):
    """Section 6 class S beyond T&C. A metric that fails is recorded and never stops the task."""
    for name, f in (("coranking", lambda: coranking(P, Z)), ("label_tc", lambda: label_tc(P, Z, y)),
                    ("recon_error", lambda: {"recon_error": recon_error(arm, P)}),
                    ("retained", lambda: {"retained_variance": getattr(arm, "retained_variance", np.nan)})):
        try:
            pres.update(f())
        except Exception as e:
            pres[f"{name}_error"] = f"{type(e).__name__}: {e}"
    return pres


def _arm_record(arm, caught) -> tuple[dict, dict]:
    """(row columns, arrays) from the fitted arm: its own report and the warnings its fit raised."""
    cols, arrays = {}, {}
    try:
        info = arm.info()
    except Exception as e:
        info = {"info_error": f"{type(e).__name__}: {e}"}
    scalars = {}
    for k, v in info.items():
        if np.ndim(v) == 0:
            scalars[k] = v.item() if hasattr(v, "item") else v
        else:
            arrays[f"dr_{k}"] = np.asarray(v)
    cols.update({f"dr_{k}": v for k, v in scalars.items()})
    cols["dr_info"] = json.dumps(scalars)
    cols["dr_warnings"] = "; ".join(sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught}))
    return cols, arrays


def run_task(dataset: str, X: pd.DataFrame, y: np.ndarray, seed: int, dr: str, cfg: dict,
             R_values=None, encodings=None, quantum_models=None, classical_models=None,
             checkpoint_dir: str | Path | None = None, telemetry: Telemetry | None = None) -> pd.DataFrame:
    """With checkpoint_dir, each R is written to R<R>.parquet (with its reduced features, diagnostics, predictions and,
    where configured, kernels in R<R>_*.npz, every tuning trial in trials/R<R>.parquet and telemetry in telemetry/)
    as soon as it finishes, and an R whose file exists is loaded instead of recomputed: a job stopped by the wall-time
    limit resumes at the first unfinished R.

    Every step runs inside telemetry.step(...), which records wall time, CPU time, CPU efficiency and the step's own
    peak memory; each result row carries the columns of the step that produced it (step_*)."""
    ck = Path(checkpoint_dir) if checkpoint_dir else None
    if ck:
        ck.mkdir(parents=True, exist_ok=True)
    own_tel = telemetry is None
    tel = telemetry or Telemetry(ck)
    f = cfg["factors"]
    device = _device()
    pilot_scores = bool(cfg.get("pilot_test_scores", False))     # section 11: pilot only; the core scores test once
    keep_kernels = seed in cfg.get("save_kernels_seeds", []) and dataset in cfg["seeds"]["primary_datasets"]
    R_values = R_values or f["R"]
    encodings = encodings or f["encoding"]
    quantum_models = quantum_models or f["quantum_model"]
    classical_models = classical_models or f["classical_model"]
    sp, tune = cfg["splits"], cfg["tuning"]
    ctx = {"dataset": dataset, "seed": seed, "dr": dr}
    rng = lambda R, *keys: _rng(seed, R, dataset, dr, *keys)

    X = X.reset_index(drop=True)
    with tel.step("split", **ctx):
        groups = duplicate_groups(X)              # identical rows never cross partitions; no row is deleted
        split = make_split(y, seed, sp["val_frac"], sp["test_frac"], sp["val_test_cap"], sp["n_train"], groups=groups)
        data_sha = _data_sha(X, y)
    with tel.step("preprocess", **ctx):
        pre = make_preprocessor(X).fit(X.iloc[split.train])
        Ptr, Pva, Pte = (pre.transform(X.iloc[i]) for i in (split.train, split.val, split.test))
    ytr, yva, yte = y[split.train], y[split.val], y[split.test]
    D = Ptr.shape[1]
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    dropped = int(X.iloc[split.train].isna().all().sum())          # no value in training: the imputer drops it
    commit, dirty = _git()
    rows = []
    base = dict(dataset=dataset, seed=seed, dr=dr, n_train=len(split.train), n_val=len(split.val),
                n_test=len(split.test), D_after_preprocess=D, **duplicate_stats(groups, y),
                protocol_version=cfg["protocol_version"], tier=cfg.get("tier", "core"), allocated_cpus=tel.ncpu,
                host=tel.hardware["host"], device=device, missing_share=float(X.isna().to_numpy().mean()),
                positive_share=float(np.mean(y)), train_pos_share=float(ytr.mean()), val_pos_share=float(yva.mean()),
                test_pos_share=float(yte.mean()), **dataset_source(dataset), data_sha256=data_sha,
                preprocessed_sha256=_sha(Ptr, Pva, Pte), n_numeric_columns=len(numeric),
                n_categorical_columns=X.shape[1] - len(numeric), n_dropped_columns=dropped,
                config_sha256=config_sha(cfg), git_commit=commit, git_dirty=dirty, **_versions())

    done_frames = []
    try:
        for R in R_values:
            if ck and (ck / f"R{R}.parquet").exists():
                done_frames.append(pd.read_parquet(ck / f"R{R}.parquet"))
                continue
            r_start, trials, first_step = len(rows), [], len(tel.steps)
            art, preds, kernels = {}, {}, {}             # spectra and histograms; predictions; selected kernels
            rc = {**ctx, "R": R}
            if device.startswith("cuda"):
                import torch
                torch.cuda.reset_peak_memory_stats()
            cells = _cells(encodings, quantum_models, classical_models)
            blank = lambda extra: [{**extra, "R": R, "side": s_, "model": m_, "encoding": e_}
                                   for s_, m_, e_ in cells]
            if R >= D:
                rows += [{**r_, "status": f"skipped: R >= D ({D})"} for r_ in blank(base)]
                _finish_R(ck, R, rows[r_start:], tel, trials)
                continue
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with tel.step("dr_fit", **rc) as st_fit:
                        arm = make_arm(dr, R, seed)
                        if hasattr(arm, "dataset"):          # extension arms whose random stream names the dataset
                            arm.dataset = dataset
                        arm = arm.fit(Ptr, ytr)
                    with tel.step("dr_transform_scale", **rc) as st_tr:
                        sc = RangeScaler().fit(arm.transform(Ptr))
                        Ztr, Zva, Zte = (sc.transform(arm.transform(P)) for P in (Ptr, Pva, Pte))
            except Exception as e:                   # the DR fit itself failed: every cell of this R failed
                rows += [_failed(r_, e) for r_ in blank(base)]
                _finish_R(ck, R, rows[r_start:], tel, trials)
                continue
            dr_cols, dr_arrays = _arm_record(arm, caught)
            art.update(dr_arrays)
            with tel.step("preservation", **rc) as st_pr:
                try:
                    pres = preservation(Pte[:2000], Zte[:2000])
                except Exception as e:
                    pres = {"preservation_error": f"{type(e).__name__}: {e}"}
                pres = _classical_diag(arm, Pte[:2000], Zte[:2000], yte[:2000], pres)
                art["qnx_curve"] = np.array(pres.pop("qnx_curve", []))
            rbase = {**base, "R": R, "dr_seconds": st_fit["wall_s"], "dr_cpu_s": st_fit["cpu_s"],
                     "dr_peak_rss_gb": st_fit["step_peak_rss_gb"], "dr_transform_s": st_tr["wall_s"],
                     "preservation_s": st_pr["wall_s"], "feature_sha256": _sha(Ztr, Zva, Zte),
                     "out_of_range_val_test": RangeScaler.out_of_range_share(np.vstack([Zva, Zte])),
                     "out_of_range_val": RangeScaler.out_of_range_share(Zva),
                     "out_of_range_test": RangeScaler.out_of_range_share(Zte), "status": "ok", **dr_cols, **pres}
            if ck:      # reduced features for post-hoc metrics and audits
                with tel.step("features_write", **rc):
                    _save_npz(ck / f"R{R}_features.npz",
                              dict(Ztr=Ztr, Zva=Zva, Zte=Zte, train=split.train, val=split.val, test=split.test,
                                   y_train=ytr, y_val=yva, y_test=yte, scaler_min=sc._s.data_min_,
                                   scaler_max=sc._s.data_max_))

            K_rbf = None
            for name in classical_models:
                row = {**rbase, "side": "classical", "model": name, "encoding": None, "n_qubits": 0}
                try:
                    with tel.step("classical_tune", **rc, model=name) as st:
                        b = tune_classical(name, Ztr, ytr, Zva, yva, Zte, tune, rng(R, name), seed,
                                           yte if pilot_scores else None, rng(R, name, "tie"))
                    preds[name] = b
                    trials += [{**rc, "side": "classical", "model": name, **t} for t in b["trials"]]
                    diag = {}
                    if "Ktr" in b:
                        K_rbf = b["Ktr"]
                        with tel.step("kernel_diagnostics", **rc, model=name):
                            _measure(diag, _kernel_metrics(K_rbf, ytr))
                            art[f"{name}_spectrum"] = _spectrum(K_rbf)
                    rows.append(_score_row({**row, "params": repr(b["params"]), **diag, **_step_cols(st)}, b,
                                           ytr, yva, yte))
                except Exception as e:
                    rows.append(_failed(row, e))
            row = {**rbase, "side": "surrogate", "model": "poly2", "encoding": None, "n_qubits": 0}
            try:
                with tel.step("surrogate_tune", **rc, model="poly2") as st:
                    b = tune_poly2(Ztr, ytr, Zva, yva, Zte, tune, rng(R, "poly2"), yte if pilot_scores else None,
                                   rng(R, "poly2", "tie"))
                preds["poly2"] = b
                trials += [{**rc, "side": "surrogate", "model": "poly2", **t} for t in b["trials"]]
                with tel.step("kernel_diagnostics", **rc, model="poly2"):
                    diag = _measure({}, _kernel_metrics(b["Ktr"], ytr))
                    art["poly2_spectrum"] = _spectrum(b["Ktr"])
                rows.append(_score_row({**row, "params": repr(b["params"]), **diag, **_step_cols(st)}, b,
                                       ytr, yva, yte))
            except Exception as e:
                rows.append(_failed(row, e))

            for enc in encodings:
                ebase = {**rbase, "encoding": enc, **_encoding_info(enc, R, cfg)}
                if enc in qk.CLOSED_FORM:
                    try:
                        with tel.step("identity_check", **rc, encoding=enc) as st:
                            dev = identity_check(enc, Ztr)
                        ebase.update(identity_check_maxdev=dev, identity_check_s=st["wall_s"])
                        if dev > IDENTITY_TOL:
                            ebase["status"] = f"identity check failed: {dev:.2e}"
                    except Exception as e:
                        ebase["status"] = f"identity check failed: {type(e).__name__}: {e}"
                twin_row = {**ebase, "side": "surrogate", "model": "twin"}
                has_twin = enc in qk.SIMULATED and "fqk" in quantum_models
                try:
                    with tel.step("quantum_tune", **rc, encoding=enc) as st_q:
                        builder = KernelBuilder(enc, Ztr, Zva, Zte, device=device)
                        best = tune_quantum(builder, quantum_models, ytr, yva, tune, rng(R, enc, "s"),
                                            {m: rng(R, enc, m) for m in quantum_models},
                                            yte if pilot_scores else None,
                                            ties={m: rng(R, enc, m, "tie") for m in quantum_models})
                except Exception as e:
                    rows += [_failed({**ebase, "side": "quantum", "model": m}, e) for m in quantum_models]
                    if has_twin:
                        rows.append(_failed(twin_row, e))
                    continue
                for m in quantum_models:
                    b, K = best[m], best[m]["Ktr"]
                    preds[f"{enc}_{m}"] = b
                    if keep_kernels:
                        kernels[f"{enc}_{m}_train"] = K.astype(np.float32)
                        kernels[f"{enc}_{m}_test"] = b["Kte"].astype(np.float32)
                    trials += [{**rc, "side": "quantum", "encoding": enc, **t} for t in b["trials"]]
                    row = {**ebase, "side": "quantum", "model": m,
                           **{k: b[k] for k in ("simulation_seconds", "simulation_shared_s", "simulation_final_s")},
                           "params": repr({"s": b["s"], "C": b["C"], "gamma": b["gamma"]}),
                           **_step_cols(st_q, len(quantum_models))}
                    try:
                        with tel.step("kernel_diagnostics", **rc, encoding=enc, model=m) as st_d:
                            diag = _measure({}, _quantum_metrics(enc, R, m, b, Ztr, ytr, K_rbf, art, rng, device,
                                                                 ebase["n_qubits"]))
                        diag["diagnostics_s"] = st_d["wall_s"]
                        rows.append(_score_row({**row, **diag}, b, ytr, yva, yte))
                    except Exception as e:
                        rows.append(_failed(row, e))
                if has_twin:
                    try:
                        with tel.step("surrogate_tune", **rc, model="twin", encoding=enc) as st:
                            b = tune_twin(enc, R, best["fqk"]["s"], Ztr, ytr, Zva, yva, Zte, tune,
                                          rng(R, enc, "twin"), yte if pilot_scores else None,
                                          rng(R, enc, "twin", "tie"))
                        preds[f"{enc}_twin"] = b
                        trials += [{**rc, "side": "surrogate", "model": "twin", "encoding": enc, **t}
                                   for t in b["trials"]]
                        K_t, K_q = b["Ktr"], best["fqk"]["Ktr"]
                        with tel.step("kernel_diagnostics", **rc, encoding=enc, model="twin"):
                            diag = _measure({}, {**_kernel_metrics(K_t, ytr), "twin_vs_fqk": lambda: {
                                "twin_cka_vs_fqk": kd.cka(K_q, K_t),
                                "twin_frobenius_vs_fqk": kd.frobenius_rel(K_t, K_q)}})
                            art[f"{enc}_twin_spectrum"] = _spectrum(K_t)
                        rows.append(_score_row({**twin_row, "params": repr(b["params"]), **diag, **_step_cols(st)},
                                               b, ytr, yva, yte))
                    except Exception as e:
                        rows.append(_failed(twin_row, e))
            peak = max((s_["step_peak_rss_gb"] for s_ in tel.steps[first_step:]), default=np.nan)
            gpu_gb = 0.0
            if device.startswith("cuda"):
                from qfront.kernels.torch_backend import peak_gb
                gpu_gb = peak_gb(device)
            for r_ in rows[r_start:]:
                r_["peak_rss_gb"], r_["gpu_peak_gb"] = peak, gpu_gb       # of this (task, R)
            if ck:          # artefacts first: R<R>.parquet marks the R as finished
                _save_npz(ck / f"R{R}_diagnostics.npz", art)
                _save_npz(ck / f"R{R}_predictions.npz",
                          {f"{k}__{part}": np.asarray(b[part]) for k, b in preds.items() for part in PREDICTION_PARTS})
                if kernels:
                    _save_npz(ck / f"R{R}_kernels.npz", kernels)
            _finish_R(ck, R, rows[r_start:], tel, trials)
    finally:
        if own_tel:
            tel.close()
    frames = done_frames + ([pd.DataFrame(rows)] if rows else [])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _quantum_metrics(enc, R, m, b, Ztr, ytr, K_rbf, art, rng, device, nq) -> dict:
    """Section 6 classes E and K for one selected quantum model, computed on its training Gram matrix."""
    K, s = b["Ktr"], b["s"]

    def references():          # section 4.3 item 4: the RBF and polynomial kernels at the same s (LR120)
        out = {}
        for name, K_ref in (("rbf", rbf(Ztr, Ztr, s**2)), ("poly2", poly2(Ztr, Ztr, s))):
            out.update({f"{name}_at_s_var_offdiag": kd.var_offdiag(K_ref), f"{name}_at_s_eta_max": kd.eta_max(K_ref)})
        return out

    def expr():
        # one sample of pairs: the pre-registered KL and the bounded total variation beside it (metrics/expressivity)
        e = expressibility_both(b["Kfid"], nq, rng(R, enc, m, "expr"))
        art[f"{enc}_{m}_fidelity_hist"] = e["hist"]
        return {"expressibility": e["expressibility"], "expressibility_tv": e["expressibility_tv"]}

    def expr_uniform():
        U = rng(R, enc, m, "uniform").uniform(-1, 1, (min(1000, len(Ztr)), R))
        Ku = KernelBuilder(enc, U, U[:1], U[:1], device=device).gram("fqk", s, "tr")
        e = expressibility_both(Ku, nq, rng(R, enc, m, "expr_u"))
        return {"expressibility_uniform": e["expressibility"], "expressibility_uniform_tv": e["expressibility_tv"]}

    def spectrum():
        art[f"{enc}_{m}_spectrum"] = _spectrum(K)
        return {}

    def against_rbf():
        if K_rbf is None:
            raise RuntimeError("no tuned RBF kernel for this R")
        g = kd.geometric_differences(K_rbf, K)
        return {"cka_vs_rbf": kd.cka(K, K_rbf), "frobenius_vs_rbf": kd.frobenius_rel(K_rbf, K),
                "g_vs_rbf": g[kd.RIDGE], **{f"g_vs_rbf_ridge_{r:.0e}": v for r, v in g.items()}}

    return {**_kernel_metrics(K, ytr), "shots_needed": lambda: {"shots_needed": kd.shots_needed(K)},
            "references": references, "expressibility": expr, "expressibility_uniform": expr_uniform,
            "spectrum": spectrum, "entangling": lambda: {
                "entangling": 0.0 if enc in ("E1", "E2") else entangling(b["Ftr"], nq)},
            "against_rbf": against_rbf}


def _finish_R(ck, R, rows, tel, trials):
    """Write one R: its tuning trials to trials/R<R>.parquet, then its results to R<R>.parquet (last: its presence
    marks R as finished), then flush the telemetry."""
    if not ck:
        return
    with tel.step("checkpoint_write", R=R):
        if trials:
            (ck / "trials").mkdir(exist_ok=True)
            _atomic_write(pd.DataFrame(trials), ck / "trials" / f"R{R}.parquet")
        _atomic_write(pd.DataFrame(rows), ck / f"R{R}.parquet")
    tel.flush()
