"""Reference arm without reduction (protocol block S1): same split and selection rule as the core tasks."""
import numpy as np
import pandas as pd
import yaml

from qfront.data.loaders import CONFIGS
from qfront.data.splits import duplicate_groups, make_split
from qfront.reference import best_full, run_reference


def _data(n=400, d=12, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, d)), columns=[f"f{i}" for i in range(d)])
    y = (X.f0 + 0.5 * X.f1 + rng.normal(scale=0.5, size=n) > 0).to_numpy().astype(int)
    return X, y


def test_reference_rows_and_split_match_core():
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["tuning"]["trials"] = 3
    X, y = _data()
    df = run_reference("toy", X, y, seed=1, cfg=cfg)
    assert list(df.model) == cfg["factors"]["classical_model"]
    assert (df.D == 12).all() and (df.R == 0).all()
    sp = cfg["splits"]
    split = make_split(y, 1, sp["val_frac"], sp["test_frac"], sp["val_test_cap"], sp["n_train"],
                       groups=duplicate_groups(X))
    assert (df.n_train == len(split.train)).all() and (df.n_test == len(split.test)).all()
    assert df.test_balanced_accuracy.between(0, 1).all()
    c = best_full(df)
    assert len(c) == 1 and 0.5 < float(c.iloc[0]) <= 1.0      # an easy linear problem


def test_best_full_averages_ties():
    df = pd.DataFrame({"dataset": "a", "seed": 1, "model": ["m1", "m2", "m3"], "val_ba": [0.8, 0.8, 0.7],
                       "test_balanced_accuracy": [0.6, 0.7, 0.9]})
    assert abs(float(best_full(df).iloc[0]) - 0.65) < 1e-12
