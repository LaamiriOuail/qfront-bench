"""One Phase I task = one (dataset, seed, DR arm): layers L0-L7 for all R, encodings and models (protocol section 10).

Output: one row per (R, model[, encoding]) with the validation-best settings, test metrics, kernel diagnostics,
resource counts, timings and the SHA-256 of the reduced feature matrices (rule 5: identical features for all models).
"""
from __future__ import annotations

import hashlib
import time
import zlib

import numpy as np
import pandas as pd

from c1bench.data.splits import drop_duplicates, make_split
from c1bench.dr.arms import make_arm
from c1bench.encodings.states import n_qubits
from c1bench.metrics import kernel_diag as kd
from c1bench.metrics.scores import predictive
from c1bench.models import KernelCache, tune_classical, tune_quantum
from c1bench.preprocess import RangeScaler, make_preprocessor


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def run_task(dataset: str, X: pd.DataFrame, y: np.ndarray, seed: int, dr: str, cfg: dict,
             R_values=None, encodings=None, quantum_models=None, classical_models=None) -> pd.DataFrame:
    f = cfg["factors"]
    R_values = R_values or f["R"]
    encodings = encodings or f["encoding"]
    quantum_models = quantum_models or f["quantum_model"]
    classical_models = classical_models or f["classical_model"]
    sp = cfg["splits"]

    X, y, n_dup = drop_duplicates(X, y)
    split = make_split(y, seed, sp["val_frac"], sp["test_frac"], sp["val_test_cap"], sp["n_train"])
    pre = make_preprocessor(X).fit(X.iloc[split.train])
    Ptr, Pva, Pte = (pre.transform(X.iloc[i]) for i in (split.train, split.val, split.test))
    ytr, yva, yte = y[split.train], y[split.val], y[split.test]
    D = Ptr.shape[1]
    rows, base = [], dict(dataset=dataset, seed=seed, dr=dr, n_train=len(split.train), n_val=len(split.val),
                          n_test=len(split.test), D_after_preprocess=D, duplicates_removed=n_dup,
                          protocol_version=cfg["protocol_version"])

    for R in R_values:
        if R >= D:
            rows.append({**base, "R": R, "status": f"skipped: R >= D ({D})"})
            continue
        rng = np.random.default_rng([seed, R, zlib.crc32(dr.encode())])   # stable across processes
        t0 = time.perf_counter()
        arm = make_arm(dr, R, seed).fit(Ptr, ytr)
        dr_seconds = time.perf_counter() - t0
        sc = RangeScaler().fit(arm.transform(Ptr))
        Ztr, Zva, Zte = (sc.transform(arm.transform(P)) for P in (Ptr, Pva, Pte))
        rbase = {**base, "R": R, "dr_seconds": dr_seconds, "feature_sha256": _sha(Ztr, Zva, Zte),
                 "out_of_range_val_test": RangeScaler.out_of_range_share(np.vstack([Zva, Zte])), "status": "ok"}

        K_rbf = None
        for name in classical_models:
            b = tune_classical(name, Ztr, ytr, Zva, yva, Zte, cfg["tuning"], rng, seed)
            K_rbf = b.get("Ktr", K_rbf)
            rows.append({**rbase, "side": "classical", "model": name, "encoding": None, "n_qubits": 0,
                         "val_ba": b["val_ba"], "params": repr(b["params"]), "seconds": b["seconds"],
                         **{f"test_{k}": v for k, v in predictive(yte, b["pred"], b["score"]).items()}})

        for enc in encodings:
            cache = KernelCache(enc, Ztr, Zva, Zte)
            for model in quantum_models:
                b = tune_quantum(cache, model, ytr, yva, cfg["tuning"], rng)
                K = b["Ktr"]
                diag = {"var_offdiag": kd.var_offdiag(K), "shots_needed": kd.shots_needed(K),
                        "eff_rank": kd.eff_rank(K), "kta": kd.kta(K, ytr)}
                if K_rbf is not None:
                    diag.update(cka_vs_rbf=kd.cka(K, K_rbf), g_vs_rbf=kd.geometric_difference(K_rbf, K))
                rows.append({**rbase, "side": "quantum", "model": model, "encoding": enc,
                             "n_qubits": n_qubits(enc, R), "val_ba": b["val_ba"],
                             "params": repr({"s": b["s"], "C": b["C"], "gamma": b["gamma"]}), "seconds": b["seconds"],
                             **{f"test_{k}": v for k, v in predictive(yte, b["pred"], b["score"]).items()}, **diag})
    return pd.DataFrame(rows)
