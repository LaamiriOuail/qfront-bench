"""L0 splits with duplicate-aware grouping (protocol section 3, rules 2 and 7).

No duplicate may sit in two partitions (after Hashmi et al. 2026, LR122). Rows with identical features form a group,
and a whole group goes to one partition. Every row is kept, so the datasets stay as published (decision of
2026-11-19, confirmed by the supervisor: deleting duplicates would have removed 7-48 % of the rows of 10 of the 22
OpenML-CC18 tasks). Groups whose copies disagree on the label stay in, as genuine label noise, and are counted.

For each (dataset, seed): test and validation each take about min(frac * n, cap) rows, filled group by group within
each class stratum (a group's stratum is its majority label); the rest is the training pool; the training subsample
is a stratified row-level draw of min(n_train, pool) rows from the pool, shared by every model and by the DR fit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Split:
    train: np.ndarray   # indices of the training subsample (N_train rows)
    pool: np.ndarray    # the full training partition (for block S1: DR fitted on the pool)
    val: np.ndarray
    test: np.ndarray


def duplicate_groups(X: pd.DataFrame) -> np.ndarray:
    """Integer group id per row; identical feature rows share an id."""
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    return pd.factorize(h)[0]


def duplicate_stats(groups: np.ndarray, y: np.ndarray) -> dict:
    df = pd.DataFrame({"g": groups, "y": y})
    size = df.groupby("g").y.transform("size")
    conflicts = df.groupby("g").y.nunique()
    return {"duplicate_rows": int((size > 1).sum()), "conflicting_label_groups": int((conflicts > 1).sum())}


def _take_groups(order, gsize, quota):
    """Take groups in `order` while they fit in the remaining `quota` rows; groups too large to fit are left for the
    training pool, so a single large duplicate group cannot overshoot a held-out set or distort its class balance."""
    taken, rest, total = [], [], 0
    for g in order:
        if total + gsize[g] <= quota:
            taken.append(g)
            total += gsize[g]
        else:
            rest.append(g)
    return np.array(taken, int), np.array(rest, int)


def make_split(y: np.ndarray, seed: int, val_frac=0.2, test_frac=0.2, cap=2000, n_train=1000,
               groups: np.ndarray | None = None) -> Split:
    y = np.asarray(y)
    n = len(y)
    groups = np.arange(n) if groups is None else np.asarray(groups)
    gdf = pd.DataFrame({"g": groups, "y": y})
    gsize = gdf.groupby("g").size().to_dict()
    glabel = gdf.groupby("g").y.agg(lambda s: int(s.value_counts().idxmax())).to_dict()
    n_test = min(int(round(test_frac * n)), cap)
    n_val = min(int(round(val_frac * n)), cap)
    rng = np.random.default_rng(seed)
    test_g, val_g, pool_g = [], [], []
    classes, counts = np.unique(y, return_counts=True)
    for c, cnt in zip(classes, counts):
        order = np.array([g for g in gsize if glabel[g] == c], int)
        order = order[rng.permutation(len(order))]
        t, order = _take_groups(order, gsize, round(n_test * cnt / n))
        v, order = _take_groups(order, gsize, round(n_val * cnt / n))
        test_g.append(t); val_g.append(v); pool_g.append(order)
    member = lambda gs: np.flatnonzero(np.isin(groups, np.concatenate(gs)))
    test, val, pool = member(test_g), member(val_g), member(pool_g)
    if len(pool) > n_train:
        train, _ = train_test_split(pool, train_size=n_train, stratify=y[pool], random_state=seed + 2)
    else:
        train = pool
    return Split(np.sort(train), np.sort(pool), np.sort(val), np.sort(test))
