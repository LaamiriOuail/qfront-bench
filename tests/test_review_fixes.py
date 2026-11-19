"""Regression tests for the code-review fixes of 2026-11-19."""
import numpy as np
import pandas as pd
import yaml

import qfront.models as mdl
from qfront.data.loaders import CONFIGS
from qfront.encodings import states as st
from qfront.kernels import quantum as qk
from qfront.pipeline import identity_check, run_task

rng = np.random.default_rng(7)


def _Z(n, R):
    return rng.uniform(-1, 1, (n, R))


def test_batched_encoding_equals_unbatched():
    Z = _Z(23, 8)
    for enc in ["E2p", "E5", "E3"]:
        assert np.allclose(st.encode(enc, Z, 0.7, batch=5), st.encode(enc, Z, 0.7))


def test_streamed_kernels_equal_direct():
    """Fix 1: validation/test FQK rows and PQK features computed in batches match the direct computation."""
    Ztr, Zva, Zte = _Z(9, 8), _Z(11, 8), _Z(4, 8)          # R a power of two, as in the protocol (E3 needs it)
    for enc in ["E2p", "E5", "E3", "E1", "E2"]:
        b = mdl.KernelBuilder(enc, Ztr, Zva, Zte, batch=3)
        Str, Sva = st.encode(enc, Ztr, 0.6), st.encode(enc, Zva, 0.6)
        assert np.allclose(b.gram("fqk", 0.6, "va"), qk.fqk(Sva, Str), atol=1e-10)
        assert np.allclose(b.gram("pqk", 0.6, "va", 0.8), qk.pqk(Sva, Str, 0.8), atol=1e-10)
        assert np.allclose(b.gram("fqk", 0.6, "tr"), qk.fqk(Str, Str), atol=1e-10)


def test_fqk_and_pqk_share_each_bandwidth(monkeypatch):
    """Fix 2: one training-state simulation per bandwidth serves both kernels."""
    calls = []
    real = mdl.encode
    monkeypatch.setattr(mdl, "encode", lambda enc, Z, s, batch=None: calls.append(s) or real(enc, Z, s, batch))
    Ztr, Zva, Zte = _Z(20, 4), _Z(10, 4), _Z(10, 4)
    y = np.r_[np.zeros(10, int), np.ones(10, int)]
    yv = np.r_[np.zeros(5, int), np.ones(5, int)]
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))["tuning"] | {"trials": 4}
    b = mdl.KernelBuilder("E5", Ztr, Zva, Zte)
    mdl.tune_quantum(b, ["fqk", "pqk"], y, yv, cfg, np.random.default_rng(0),
                     {"fqk": np.random.default_rng(1), "pqk": np.random.default_rng(2)})
    assert len(calls) <= 4 + 2          # 4 trial bandwidths + at most one rebuild per model for the test block


def _data(n=400, D=10):
    r = np.random.default_rng(0)
    Xn = r.normal(size=(n, D))
    y = (Xn[:, 0] + 0.5 * Xn[:, 1] ** 2 > 0.5).astype(int)
    return pd.DataFrame(Xn, columns=[f"f{i}" for i in range(D)]), y


def _cfg(trials=3):
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["tuning"]["trials"] = trials
    return cfg


def test_cell_streams_are_independent_of_other_models():
    """Fix 3: adding a classical model does not change any quantum cell's hyperparameters."""
    X, y = _data()
    kw = dict(seed=2, dr="pca", cfg=_cfg(), R_values=[4], encodings=["E5"])
    a = run_task("t", X, y, classical_models=["linear_svm"], **kw)
    b = run_task("t", X, y, classical_models=["linear_svm", "gbt"], **kw)
    qa = a[a.side == "quantum"].set_index("model").params
    qb = b[b.side == "quantum"].set_index("model").params
    assert (qa == qb).all()


def test_failed_cell_is_recorded_and_task_continues():
    """Fix 4: a failing model yields a 'failed' row; the other cells still run."""
    X, y = _data()
    df = run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(), R_values=[2], encodings=["E1"],
                  classical_models=["linear_svm", "not_a_model"])
    assert df.status.str.startswith("failed").sum() == 1
    assert (df[df.side == "quantum"].status == "ok").all()


def test_identity_check_and_surrogates_present():
    """Fixes 5-6: identity deviation recorded for closed forms; poly2 and twin rows for simulated encodings."""
    X, y = _data()
    df = run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(), R_values=[4], encodings=["E1", "E5"])
    assert (df[df.encoding == "E1"].identity_check_maxdev < 1e-8).all()
    assert {"poly2", "twin"} <= set(df[df.side == "surrogate"].model)
    assert "v_numpy" in df.columns and df.v_numpy.notna().all()
    assert identity_check("E3", _Z(10, 8)) < 1e-8


# ---------- second review round (2026-11-19) ----------
def test_twin_metric_matches_dense_projector_formula():
    """Finding 1: the projector-free metric equals Re[J^H (I - |psi0><psi0|) J]."""
    from qfront.kernels import surrogates as sg

    R, h = 4, 1e-5
    psi0 = st.encode("E5", np.zeros((1, R)), 1.0)[0]
    J = np.empty((psi0.size, R), complex)
    for i in range(R):
        e = np.zeros((2, R)); e[0, i], e[1, i] = h, -h
        pp, pm = st.encode("E5", e, 1.0)
        J[:, i] = (pp - pm) / (2 * h)
    dense = np.real(J.conj().T @ (np.eye(psi0.size) - np.outer(psi0, psi0.conj())) @ J)
    assert np.allclose(sg.twin_metric("E5", R), dense, atol=1e-8)


def test_preregistered_bandwidths_come_from_config(monkeypatch):
    """Finding 9: the first trials use tuning.bandwidth_s.include, not a hard-coded value."""
    Ztr, Zva, Zte = _Z(12, 4), _Z(8, 4), _Z(4, 4)
    y, yv = np.r_[np.zeros(6, int), np.ones(6, int)], np.r_[np.zeros(4, int), np.ones(4, int)]
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))["tuning"] | {"trials": 2}
    cfg["bandwidth_s"] = cfg["bandwidth_s"] | {"include": [0.3, 1.7]}
    seen = []
    b = mdl.KernelBuilder("E5", Ztr, Zva, Zte)
    real = b.compute
    monkeypatch.setattr(b, "compute", lambda s, part: seen.append(s) or real(s, part))
    mdl.tune_quantum(b, ["fqk"], y, yv, cfg, np.random.default_rng(0), {"fqk": np.random.default_rng(1)})
    assert {0.3, 1.7} <= set(seen)


def test_autoencoder_reports_nonfinite_loss():
    """Finding 7: a loss that is never finite raises a clear error instead of a TypeError."""
    import pytest
    from qfront.dr.arms import AutoencoderArm

    Z = np.full((40, 6), np.nan)
    with pytest.raises(RuntimeError, match="never finite"):
        AutoencoderArm(2, 0, max_epochs=3, patience=2).fit(Z)


def test_quantum_rows_record_own_and_simulation_time():
    """Finding 6: per-model time excludes the shared simulation, which is reported separately."""
    X, y = _data()
    df = run_task("t", X, y, seed=1, dr="pca", cfg=_cfg(), R_values=[4], encodings=["E5"])
    q = df[df.side == "quantum"]
    assert q.simulation_seconds.notna().all() and (q.seconds >= 0).all()
