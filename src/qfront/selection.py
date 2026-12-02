"""Q, C* and the gap Delta = Q - C* (protocol section 7.3), shared by the pilot report and the analysis.

Q and C* are the test scores of the options with the best validation score in a (dataset, seed, DR, R) cell. Options
tied on validation are averaged (decision D4), so row order never picks the winner.
"""
from __future__ import annotations

import pandas as pd

KEYS = ["dataset", "seed", "dr", "R"]
SIMULATED_ENCODINGS = ["E2p", "E5", "E6"]       # section 7.3: Delta_sim
TIE_TOL = 1e-12


def ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    status = df["status"].fillna("") if "status" in df else pd.Series("ok", index=df.index)
    return df[status.eq("ok") & df.test_balanced_accuracy.notna()]


def best_option_score(g: pd.DataFrame, val: str = "val_ba", test: str = "test_balanced_accuracy") -> float:
    """Mean test score of the rows of `g` that share the best validation score."""
    return float(g.loc[g[val] >= g[val].max() - TIE_TOL, test].mean())


def selected(df: pd.DataFrame, side: str, encodings=None) -> pd.DataFrame:
    """Per cell: test score, validation score and number of tied options of the selected model of one side."""
    g = ok_rows(df)
    g = g[g.side == side]
    if encodings is not None:
        g = g[g.encoding.isin(encodings)]
    top = g[g.val_ba >= g.groupby(KEYS).val_ba.transform("max") - TIE_TOL]
    return top.groupby(KEYS).agg(test=("test_balanced_accuracy", "mean"), val=("val_ba", "max"),
                                 n_tied=("val_ba", "size"))


def gaps(df: pd.DataFrame, encodings=None) -> pd.DataFrame:
    """One row per cell with both sides: q, c (balanced accuracy), delta in points, and c_val for sensitivities."""
    q, c = selected(df, "quantum", encodings), selected(df, "classical")
    d = pd.DataFrame({"q": q.test, "c": c.test, "c_val": c.val, "q_tied": q.n_tied, "c_tied": c.n_tied}).dropna()
    d["delta"] = 100 * (d.q - d.c)
    return d.reset_index()
