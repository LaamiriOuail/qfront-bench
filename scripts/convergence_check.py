"""How many iterations do NCA and FastICA need? Fits the DR step only, on the training subsample only: no validation
or test row is transformed or scored, so the setting is not chosen by accuracy (protocol section 4.4; [decision]).

Each case is fitted once with a high cap. The optimisation path does not depend on the cap, so `n_iter` tells for any
smaller cap whether that cap would have been enough (converged iff n_iter < cap, as dr/arms.py records it).

    PYTHONPATH=src python scripts/convergence_check.py OUT.csv --datasets A B --seeds 201-210 --R 2 4 8 16 --jobs 5
"""
import argparse
import itertools
import os
import time
import warnings
from multiprocessing import get_context

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"

import pandas as pd

CAPS = {"nca": 2000, "fastica": 10000}


def one(case):
    from qfront.cli import _cfg
    from qfront.data.loaders import dataset_registry
    from qfront.data.splits import duplicate_groups, make_split
    from qfront.dr.arms import make_arm
    from qfront.preprocess import make_preprocessor

    dataset, seed, R, dr = case
    rec = {"dataset": dataset, "seed": seed, "R": R, "dr": dr, "cap": CAPS[dr]}
    try:
        sp = _cfg(None)["splits"]
        X, y = dataset_registry()[dataset]()
        X = X.reset_index(drop=True)
        split = make_split(y, seed, sp["val_frac"], sp["test_frac"], sp["val_test_cap"], sp["n_train"],
                           groups=duplicate_groups(X))
        P = make_preprocessor(X).fit(X.iloc[split.train]).transform(X.iloc[split.train])
        rec["D"] = P.shape[1]
        if R >= P.shape[1]:
            return {**rec, "status": "skipped: R >= D"}
        arm = make_arm(dr, R, seed)
        arm.est.set_params(max_iter=CAPS[dr])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.process_time()
            arm.fit(P, y[split.train])
            rec["cpu_s"] = round(time.process_time() - t0, 2)
        return {**rec, **arm.info(), "status": "ok"}
    except Exception as e:
        return {**rec, "status": f"failed: {type(e).__name__}: {e}"[:200]}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("--datasets", nargs="+", required=True)
    a.add_argument("--seeds", default="201-210")
    a.add_argument("--R", nargs="+", type=int, default=[2, 4, 8, 16])
    a.add_argument("--jobs", type=int, default=1)
    x = a.parse_args()
    lo, hi = map(int, x.seeds.split("-"))
    done = pd.read_csv(x.out) if os.path.exists(x.out) else pd.DataFrame(columns=["dataset", "seed", "R", "dr"])
    seen = set(zip(done.dataset, done.seed, done.R, done.dr))
    cases = [c for c in itertools.product(x.datasets, range(lo, hi + 1), x.R, CAPS) if c not in seen]
    rows = done.to_dict("records")
    with get_context("spawn").Pool(x.jobs) as pool:
        for i, r in enumerate(pool.imap_unordered(one, cases), 1):
            rows.append(r)
            pd.DataFrame(rows).to_csv(x.out, index=False)
            print(f"[{i}/{len(cases)}] {r['dataset']} s{r['seed']} R{r['R']} {r['dr']}: "
                  f"n_iter {r.get('n_iter')} {r['status']}", flush=True)


if __name__ == "__main__":
    main()
