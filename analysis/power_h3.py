"""Power of the pooled equivalence (TOST) test for H3 in the C1 protocol.

Protocol: research_notes/Quantum DR literature review/12_C1_protocol.md, sections 7.1, 7.3 and 12.

Model of the paired gap Delta = Q - C* (percentage points of balanced accuracy) under H3 true (mean 0):
    Delta[d, s, c] = a[d] + b[d, s] + e[d, s, c]
    a ~ N(0, sigma_dataset)   between-dataset spread of the gap
    b ~ N(0, sigma_seed)      seed-to-seed spread within a dataset
    e ~ N(0, sigma_cell)      cell-to-cell spread within a (dataset, seed)
Decision: the 90 % t-interval of the mean over datasets (df = k - 1) lies inside (-delta, +delta).

Planning values (replace with pilot estimates):
    sigma_seed = sigma_cell = 3 pp, from the fold SDs of 1.30-5.08 pp in Mancilla & Pere 2022 (LR051, Table 3).
    sigma_dataset = 1 or 2 pp: unknown; the pilot cannot estimate it from one dataset.

Usage: python power_h3.py [--sigma-seed 3] [--sigma-cell 3]
"""
import argparse

import numpy as np
from scipy import stats


def power(k, n, delta, s_dataset, s_seed, s_cell, cells=24, reps=4000, rng=None):
    rng = rng or np.random.default_rng(1)
    a = rng.normal(0, s_dataset, (reps, k, 1))
    b = rng.normal(0, s_seed, (reps, k, n))
    e = rng.normal(0, s_cell / np.sqrt(cells), (reps, k, n))  # mean over cells
    per_dataset = (a + b + e).mean(axis=2)
    mean = per_dataset.mean(axis=1)
    half = stats.t.ppf(0.95, k - 1) * per_dataset.std(axis=1, ddof=1) / np.sqrt(k)
    return float(np.mean((mean - half > -delta) & (mean + half < delta)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sigma-seed", type=float, default=3.0)
    p.add_argument("--sigma-cell", type=float, default=3.0)
    args = p.parse_args()
    rng = np.random.default_rng(1)
    for s_dataset in (1.0, 2.0):
        for delta in (0.5, 1.0, 2.0):
            print(f"\nsigma_dataset={s_dataset} pp, delta={delta} pp  (rows: datasets k; cols: seeds 5, 10, 20)")
            for k in (4, 8, 16, 24, 32, 40):
                vals = [power(k, n, delta, s_dataset, args.sigma_seed, args.sigma_cell, rng=rng) for n in (5, 10, 20)]
                print(f"  k={k:>2}: " + "  ".join(f"{v:.2f}" for v in vals))


if __name__ == "__main__":
    main()
