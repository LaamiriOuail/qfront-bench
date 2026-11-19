"""Power of the pooled H3 equivalence test (protocol section 7.1; used by analysis/power_h3.py and the pilot report).

Delta[d, s, c] = a[d] + b[d, s] + e[d, s, c], with a ~ N(0, sigma_dataset), b ~ N(0, sigma_seed),
e ~ N(0, sigma_cell); decision: the 90 % t-interval of the mean over k dataset means (df = k - 1) lies inside
(-delta, +delta). Power = probability of that decision when the true mean gap is 0.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def power(k, n, delta, s_dataset, s_seed, s_cell, cells=24, reps=4000, rng=None) -> float:
    rng = rng or np.random.default_rng(1)
    a = rng.normal(0, s_dataset, (reps, k, 1))
    b = rng.normal(0, s_seed, (reps, k, n))
    e = rng.normal(0, s_cell / np.sqrt(cells), (reps, k, n))
    per_dataset = (a + b + e).mean(axis=2)
    mean = per_dataset.mean(axis=1)
    half = stats.t.ppf(0.95, k - 1) * per_dataset.std(axis=1, ddof=1) / np.sqrt(k)
    return float(np.mean((mean - half > -delta) & (mean + half < delta)))


def seed_rule(sigma_seed: float) -> int:
    """Pre-registered rule (section 7.1): seed SD of Delta <= 4 pt -> 10 seeds, 4-5.5 -> 20, > 5.5 -> 30."""
    return 10 if sigma_seed <= 4 else (20 if sigma_seed <= 5.5 else 30)
