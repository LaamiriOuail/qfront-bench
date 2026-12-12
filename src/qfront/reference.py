"""Reference arm without reduction (protocol block S1, "no reduction: classical models on the full D features").

For each dataset and seed, the three classical models of the design are tuned and scored on the full preprocessed
features, with the split, training subsample, preprocessing, tuning budget and selection rule of the core tasks
(`qfront.pipeline.run_task`), so that C*_full is paired with the core cells of the same dataset and seed. The full
features are min-max scaled to [-1, 1] on the training subsample, as the reduced features are [decision: parity with
the reduced arms; the RBF width range of configs/phase1.yaml then applies to the same box]. Run after the core results
(deviation log, 2026-12-12) to measure the loss of each reduction: C*_full - C*_reduced.

    qfront-reference OUT [--datasets ...] [--seeds 1-10] [--jobs N]

writes OUT/<dataset>__s<seed>.parquet (one row per classical model) and skips files that exist.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qfront.data.loaders import CONFIGS
from qfront.data.splits import duplicate_groups, make_split
from qfront.metrics.scores import predictive
from qfront.models import tune_classical
from qfront.pipeline import _rng
from qfront.preprocess import RangeScaler, make_preprocessor

DR_NAME = "none"         # the key of this arm in the random streams; R = 0 marks "no reduction"


def run_reference(dataset: str, X: pd.DataFrame, y: np.ndarray, seed: int, cfg: dict) -> pd.DataFrame:
    """One row per classical model: validation and test balanced accuracy on the full features, tuned as in the core."""
    sp, tune = cfg["splits"], cfg["tuning"]
    X = X.reset_index(drop=True)
    groups = duplicate_groups(X)
    split = make_split(y, seed, sp["val_frac"], sp["test_frac"], sp["val_test_cap"], sp["n_train"], groups=groups)
    pre = make_preprocessor(X).fit(X.iloc[split.train])
    Ptr, Pva, Pte = (pre.transform(X.iloc[i]) for i in (split.train, split.val, split.test))
    sc = RangeScaler().fit(Ptr)
    Ztr, Zva, Zte = sc.transform(Ptr), sc.transform(Pva), sc.transform(Pte)
    ytr, yva, yte = y[split.train], y[split.val], y[split.test]
    rows = []
    for name in cfg["factors"]["classical_model"]:
        t0 = time.process_time()
        b = tune_classical(name, Ztr, ytr, Zva, yva, Zte, tune, _rng(seed, 0, dataset, DR_NAME, name), seed, None,
                           _rng(seed, 0, dataset, DR_NAME, name, "tie"))
        row = {"dataset": dataset, "seed": seed, "dr": DR_NAME, "R": 0, "D": Ztr.shape[1], "side": "classical",
               "model": name, "params": repr(b["params"]), "val_ba": b["val_ba"], "cpu_s": time.process_time() - t0,
               "n_train": len(split.train), "n_val": len(split.val), "n_test": len(split.test)}
        for prefix, yy, suffix in (("test", yte, ""), ("val", yva, "_val"), ("train", ytr, "_train")):
            m = predictive(yy, b[f"pred{suffix}"], b[f"score{suffix}"])
            row.update({f"{prefix}_{k}": v for k, v in m.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def best_full(df: pd.DataFrame, tol: float = 1e-12) -> pd.Series:
    """C*_full per (dataset, seed): test balanced accuracy of the validation-best classical model, ties averaged
    (the selection rule of qfront.selection)."""
    def one(g):
        return g.loc[g.val_ba >= g.val_ba.max() - tol, "test_balanced_accuracy"].mean()
    return df.groupby(["dataset", "seed"]).apply(one, include_groups=False).rename("c_full")


def _one(out: Path, dataset: str, seed: int, cfg: dict) -> str:
    from qfront.data.loaders import dataset_registry

    f = out / f"{dataset}__s{seed}.parquet"
    if f.exists():
        return f"{f.name}: exists"
    X, y = dataset_registry()[dataset]()
    run_reference(dataset, X, y, seed, cfg).to_parquet(f)
    return f"{f.name}: done"


def main(argv=None):
    from qfront.campaign import _seeds
    from qfront.data.loaders import dataset_registry

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--seeds", default="1-10")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--config", default=str(CONFIGS / "phase1.yaml"))
    a = p.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(d, s) for d in (a.datasets or list(dataset_registry())) for s in _seeds(a.seeds)]
    if a.jobs > 1:
        from joblib import Parallel, delayed
        msgs = Parallel(n_jobs=a.jobs)(delayed(_one)(out, d, s, cfg) for d, s in tasks)
    else:
        msgs = [_one(out, d, s, cfg) for d, s in tasks]
    print("\n".join(msgs))
    print(f"{len(tasks)} tasks; results in {out}")


if __name__ == "__main__":
    main()
