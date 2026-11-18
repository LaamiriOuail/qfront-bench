"""L1 preprocessing and L3 scaling (protocol section 3, rule 3).

L1: median imputation; one-hot encoding of categorical columns (left as 0/1); standardisation of numeric columns
    only. Standardising sparse one-hot columns lets them dominate PCA (Gillani et al. 2026, LR148, section 4.2).
L3: min-max to [-1, 1] fitted on the training subsample; out-of-range validation/test values are kept, not clipped,
    and their share is reported. The bandwidth s is applied inside the encoding, not here.
Both are fitted on the training subsample only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    parts = []
    if num:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(parts, sparse_threshold=0.0)


class RangeScaler:
    """Min-max to [-1, 1], fitted on the training subsample."""

    def fit(self, Z):
        self._s = MinMaxScaler(feature_range=(-1, 1)).fit(Z)
        return self

    def transform(self, Z):
        return self._s.transform(Z)

    @staticmethod
    def out_of_range_share(Z) -> float:
        return float(np.mean(np.abs(Z) > 1.0))
