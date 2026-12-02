"""False-positive rate and power of the confirmatory tests, by simulation on balanced result tables (protocol section
7; the choice of the H1 interval and of the H4 correction rests on these numbers).

    python analysis/calibrate.py h1 [--reps 400] [--bootstrap 300] [--jobs 4]     bootstrap rules and jackknife
    python analysis/calibrate.py h1-jackknife [--reps 4000] [--jobs 4]            the adopted H1 rule, many replicates
    python analysis/calibrate.py h4 [--reps 1000]

Simulated test balanced accuracy: datasets x seeds x DR(8) x R(4) x encoding(6) x model(2) = a dataset level
(SD 10 points) + a seed level (1) + fixed factor effects + dataset x factor interactions + noise (2 points). The H1
null is ENC >= DR in the share of variance explained by the factor's effect across datasets.
"""
import argparse
import time

import numpy as np

from qfront.analysis import anova as an

SHAPE = (8, 4, 6, 2)


def _level(rng, k, sd):
    """Fixed level effects with standard deviation exactly sd."""
    if sd == 0:
        return np.zeros(k)
    v = rng.normal(size=k)
    v -= v.mean()
    return v / np.sqrt((v**2).mean()) * sd


def tables(rng, nd=26, ns=3, dr=0.0, enc=0.0, sd_dr=0.02, sd_enc=0.02, shape=SHAPE):
    a, b, c, d = shape
    Y = 0.75 + rng.normal(0, 0.1, (nd, 1, 1, 1, 1, 1)) + rng.normal(0, 0.01, (nd, ns, 1, 1, 1, 1))
    Y = Y + _level(rng, a, dr)[None, None, :, None, None, None] + _level(rng, c, enc)[None, None, None, None, :, None]
    Y = Y + rng.normal(0, sd_dr, (nd, 1, a, 1, 1, 1)) + rng.normal(0, sd_enc, (nd, 1, 1, 1, c, 1))
    return Y + rng.normal(0, 0.02, (nd, ns, a, b, c, d))


H1_SCENARIOS = {
    "null: no effects": dict(),
    "null: equal effects": dict(dr=0.02, enc=0.02),
    "null: no effects, dataset x DR noise 3x": dict(sd_dr=0.045, sd_enc=0.015),
    "null: equal effects, dataset x DR noise 3x": dict(dr=0.02, enc=0.02, sd_dr=0.045, sd_enc=0.015),
    "null: equal effects, dataset x Enc noise 3x": dict(dr=0.02, enc=0.02, sd_dr=0.015, sd_enc=0.045),
    "power: DR 2 pt, Enc 1 pt": dict(dr=0.02, enc=0.01),
}


def h1_jackknife_replicate(i, kw):
    """The v0.12 decision rule alone (cheap), for many replicates."""
    Y = tables(np.random.default_rng(10_000 + i), **kw)
    return an.jackknife(Y, lambda Z: an.omega2_difference(Z))["p"]


def h1_jackknife(reps, jobs):
    from joblib import Parallel, delayed

    print(f"H1, jackknife over datasets: share of replicates with one-sided p <= alpha ({reps} replicates)")
    for name, kw in H1_SCENARIOS.items():
        p = np.array(Parallel(n_jobs=jobs)(delayed(h1_jackknife_replicate)(i, kw) for i in range(reps)))
        print(f"  {name:46s} " + "  ".join(f"alpha {a:.4f}: {np.mean(p <= a):.4f}" for a in (0.05, 0.025, 0.05 / 3)),
              flush=True)


def h1_replicate(i, kw, B):
    Y = tables(np.random.default_rng(1000 + i), **kw)
    columns = {"dataset error": "omega2_within", "residual error": "omega2_within_residual_error"}

    def both(Z):
        o = an.omega2_terms(an.sums_of_squares(Z), ("DR", "Enc"))
        return np.array([o["DR"][c] - o["Enc"][c] for c in columns.values()])

    est, reps = both(Y), an.bootstrap(Y, both, B, seed=i)
    pseudo = np.array([len(Y) * est - (len(Y) - 1) * both(np.delete(Y, k, axis=0)) for k in range(len(Y))])
    out = {}
    for j, label in enumerate(columns):
        for m in ("percentile", "bc", "basic"):
            out[f"{label} | {m}"] = an.interval(est[j], reps[:, j], m)["p"]
        out[f"{label} | jackknife"] = an.jackknife_p(pseudo[:, j])
    return out


def h1(reps, B, jobs):
    from joblib import Parallel, delayed

    print(f"H1: share of replicates with one-sided p <= alpha ({reps} replicates, B = {B})")
    for name, kw in H1_SCENARIOS.items():
        t = time.time()
        res = Parallel(n_jobs=jobs)(delayed(h1_replicate)(i, kw, B) for i in range(reps))
        print(f"\n{name}  ({time.time() - t:.0f} s)")
        for k in res[0]:
            p = np.array([r[k] for r in res])
            print(f"  {k:32s} " + "  ".join(f"alpha {a:.4f}: {np.mean(p <= a):.3f}" for a in (0.05, 0.025, 0.05 / 3)),
                  flush=True)


H4_SCENARIOS = {"null: equal dataset x DR x R noise": 1.0, "null: noise 4x in one DR arm": 4.0,
                "null: noise 10x in one DR arm": 10.0}


def h4(reps):
    print(f"H4: share of replicates with p <= 0.05 / 0.0167 under no DR x R effect ({reps} replicates)")
    for name, k in H4_SCENARIOS.items():
        rng = np.random.default_rng(0)
        p = []
        for _ in range(reps):
            Y = tables(rng, ns=2, shape=(8, 4, 2, 2))
            noise = rng.normal(0, 0.01, (26, 1, 8, 4, 1, 1))
            noise[:, :, 0] *= k
            r = an.interaction_test(Y + noise)
            p.append((r["p"], r["p_gg"]))
        p = np.array(p)
        print(f"  {name:38s} F: {np.mean(p[:, 0] <= 0.05):.3f} / {np.mean(p[:, 0] <= 0.05 / 3):.3f}   "
              f"Greenhouse-Geisser: {np.mean(p[:, 1] <= 0.05):.3f} / {np.mean(p[:, 1] <= 0.05 / 3):.3f}", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("which", choices=["h1", "h1-jackknife", "h4"])
    a.add_argument("--reps", type=int)
    a.add_argument("--bootstrap", type=int, default=400)
    a.add_argument("--jobs", type=int, default=4)
    x = a.parse_args()
    if x.which == "h1":
        h1(x.reps or 400, x.bootstrap, x.jobs)
    elif x.which == "h1-jackknife":
        h1_jackknife(x.reps or 4000, x.jobs)
    else:
        h4(x.reps or 2000)
