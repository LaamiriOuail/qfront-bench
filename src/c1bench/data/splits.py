"""L0 splits and the duplicate audit (protocol section 3).

For each (dataset, seed): validation and test are stratified and each hold min(val_frac * n, cap) rows; the rest is
the training pool; the training subsample is a stratified draw of min(n_train, pool) rows from the pool, shared by
every model and by the DR fit.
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


def drop_duplicates(X: pd.DataFrame, y: np.ndarray):
    """Exact duplicate feature rows are removed, keeping the first, so no row can sit in two partitions (LR122)."""
    keep = ~X.duplicated(keep="first").to_numpy()
    return X.loc[keep].reset_index(drop=True), y[keep], int((~keep).sum())


def make_split(y: np.ndarray, seed: int, val_frac=0.2, test_frac=0.2, cap=2000, n_train=1000) -> Split:
    n = len(y)
    idx = np.arange(n)
    n_test = min(int(round(test_frac * n)), cap)
    n_val = min(int(round(val_frac * n)), cap)
    rest, test = train_test_split(idx, test_size=n_test, stratify=y, random_state=seed)
    pool, val = train_test_split(rest, test_size=n_val, stratify=y[rest], random_state=seed + 1)
    if len(pool) > n_train:
        train, _ = train_test_split(pool, train_size=n_train, stratify=y[pool], random_state=seed + 2)
    else:
        train = pool
    return Split(np.sort(train), np.sort(pool), np.sort(val), np.sort(test))
