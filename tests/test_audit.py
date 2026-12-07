import numpy as np
import pandas as pd

from qfront.analysis import audit

TUNE = {"trials": 4, "svm_C": {"log10_low": -2.0, "log10_high": 4.0},
        "rbf_gamma": {"log10_low": -4.0, "log10_high": 2.0}, "class_weight": "balanced"}


def _units(q, rbf, poly2, twin, rff, sweep, closed=False, seeds=10):
    return pd.DataFrame({"dataset": "d", "dr": "pca", "R": 2, "seed": range(1, seeds + 1), "q": q, "c_star": q - 0.02,
                         "rbf": rbf, "poly2": poly2, "twin": np.nan if closed else twin, "rff": rff, "sweep": sweep,
                         "closed_form": closed, "encodings": [("E1",) if closed else ("E5",)] * seeds,
                         "n_qubits": 2})


def test_gain_survives_only_when_every_control_is_beaten():
    r = audit.summarise(_units(0.80, 0.75, 0.74, 0.76, 0.70, 0.75))
    assert bool(r.survived.iloc[0])
    r = audit.summarise(_units(0.80, 0.80, 0.74, 0.76, 0.70, 0.75))       # the tuned RBF matches Q
    assert not r.pass_kernels.iloc[0] and not r.survived.iloc[0]
    r = audit.summarise(_units(0.80, 0.75, 0.74, 0.76, 0.70, 0.795))      # the sweep closes the gap
    assert not r.pass_sweep.iloc[0] and not r.survived.iloc[0]


def test_closed_form_encodings_fail_the_twin_check():
    r = audit.summarise(_units(0.80, 0.70, 0.70, 0.0, 0.70, 0.70, closed=True))
    assert not r.pass_twin.iloc[0] and not r.survived.iloc[0] and r.closed_form_share.iloc[0] == 1.0


def test_cells_to_audit_uses_the_margin():
    pc = pd.DataFrame({"dataset": ["a", "b"], "dr": ["pca", "pca"], "R": [2, 2], "mean_delta": [1.5, 0.9]})
    assert audit.cells_to_audit(pc).dataset.tolist() == ["a"]


def test_controls_run_and_sweep_is_one_decade_wider():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    Z, Y = (X[:90], X[90:120], X[120:]), (y[:90], y[90:120], y[120:])
    for v in (audit.rff_control(Z, Y, 2 ** 2, TUNE, 1, 2, "d", "pca"), audit.sweep_control(Z, Y, TUNE)):
        assert 0.0 <= v <= 1.0
    Cs, gs = audit.sweep_grid(TUNE)
    assert np.isclose(Cs[0], 1e-3) and np.isclose(Cs[-1], 1e5) and np.isclose(gs[0], 1e-5) and np.isclose(gs[-1], 1e3)
