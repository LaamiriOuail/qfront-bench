"""Power of the pooled H3 test (protocol section 7.1; used by analysis/power_h3.py and the pilot report).

Delta[d, s, c] = a[d] + b[d, s] + e[d, s, c], with a ~ N(0, sigma_dataset), b ~ N(0, sigma_seed),
e ~ N(0, sigma_cell). Both rules use the t-interval of the mean over k dataset means (df = k - 1):
  equivalence      the (1 - 2 alpha) interval lies inside (-delta, +delta)     (TOST; v0.11)
  noninferiority   the mean is below +delta by a one-sided t-test at alpha      (v0.12 confirmatory test, decision D3)
Power = probability of that decision when the true mean gap is `mean_gap` (default 0).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

CELLS = 32          # DR x R cells of the full design (8 x 4)
UNITS = 21          # effective datasets of the pooled tests: the six software-defect datasets are one unit (section 0.16)
SEED_SD_10, SEED_SD_20 = 3.3, 4.7       # seed-rule thresholds in points (section 7.1, v0.15)


def power(k, n, delta, s_dataset, s_seed, s_cell, cells=CELLS, reps=4000, rng=None, alpha=0.05,
          rule="equivalence", mean_gap=0.0) -> float:
    rng = rng or np.random.default_rng(1)
    a = rng.normal(0, s_dataset, (reps, k, 1))
    b = rng.normal(0, s_seed, (reps, k, n))
    e = rng.normal(0, s_cell / np.sqrt(cells), (reps, k, n))
    per_dataset = mean_gap + (a + b + e).mean(axis=2)
    mean = per_dataset.mean(axis=1)
    half = stats.t.ppf(1 - alpha, k - 1) * per_dataset.std(axis=1, ddof=1) / np.sqrt(k)
    ok = mean + half < delta
    if rule == "equivalence":
        ok &= mean - half > -delta
    elif rule != "noninferiority":
        raise ValueError(rule)
    return float(np.mean(ok))


def sd_upper(s: float, df: int, level: float = 0.8) -> float:
    """One-sided upper confidence bound of a standard deviation estimated with df degrees of freedom (decision D6)."""
    return float(s * np.sqrt(df / stats.chi2.ppf(1 - level, df)))


def seed_rule(sigma_seed: float) -> int:
    """Pre-registered rule (section 7.1): the smallest n_core in {10, 20, 30} with power >= 0.8. From v0.12 it is
    applied to the 80 % upper bound of the pilot's seed SD (decision D6). v0.15: thresholds recomputed for the 21
    effective datasets of the family merge: SD <= 3.3 pt -> 10 seeds, 3.3-4.7 -> 20, > 4.7 -> 30 (above 5.75 pt
    even 30 seeds give power below 0.8)."""
    return 10 if sigma_seed <= SEED_SD_10 else (20 if sigma_seed <= SEED_SD_20 else 30)
