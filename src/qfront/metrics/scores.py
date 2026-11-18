"""L7 predictive metrics (protocol section 6). Test balanced accuracy is the only metric that decides a hypothesis."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def predictive(y_true, y_pred, score=None) -> dict:
    out = {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    out["roc_auc"] = roc_auc_score(y_true, score) if score is not None and len(np.unique(y_true)) == 2 else np.nan
    return out
