"""Validation of the statistical rules D1-D7 and of the Holm adjustment by simulation (protocol section 7).

    python analysis/validate_rules.py CHECK --out DIR [--reps N] [--jobs K]
    CHECK: h3 | h1 | h4 | h4rule | holm | d4 | d5 | d6 | d7 | all

The acceptance criteria were written down before the first run (16_statistical_validation.md):
    a test with level alpha   pass if rate <= alpha + 2 Monte-Carlo SE; liberal if <= 1.5 alpha; otherwise fail
    an estimator              |bias| < 0.1 point of balanced accuracy (delta / 10)
    D6's 80 % upper bound     coverage >= 0.78 (the shortfall allowed for a 95 % interval) [decision]
Each check writes DIR/<check>.csv. Replicate i of a scenario always uses the same random stream.
Fallback tests (sign-flip, bootstrap-t) are computed beside the primary ones; they matter only where a rule fails.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

from qfront import power as pw
from qfront.analysis import anova as an, hypotheses as hy
from qfront.pilot import expected_test

ALPHAS = (0.05, 0.05 / 3)


def rng_for(*key) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(str(k).encode()) for k in key])


def verdict(rate: float, alpha: float, reps: int) -> str:
    if rate <= alpha + 2 * np.sqrt(alpha * (1 - alpha) / reps):
        return "pass"
    return "liberal" if rate <= 1.5 * alpha else "fail"


def rates(p: np.ndarray, **labels) -> list[dict]:
    return [{**labels, "alpha": round(a, 4), "rate": float(np.mean(p <= a)), "reps": len(p),
             "verdict": verdict(float(np.mean(p <= a)), a, len(p))} for a in ALPHAS]


def draw(rng, kind: str, size, sd: float) -> np.ndarray:
    """Mean-zero noise with standard deviation sd."""
    if kind == "normal":
        v = rng.standard_normal(size)
    elif kind == "t3":
        v = rng.standard_t(3, size) / np.sqrt(3)
    elif kind == "skew-right":
        v = rng.exponential(1.0, size) - 1
    elif kind == "skew-left":
        v = 1 - rng.exponential(1.0, size)
    else:
        raise ValueError(kind)
    return sd * v


# ---------- H3: false positives at the margin ----------
def signflip_p(x: np.ndarray, rng, B: int = 1999) -> float:
    """One-sided p-value of H0: mean >= 0, by flipping the signs of x."""
    flips = rng.choice([-1.0, 1.0], (B, len(x)))
    return float((1 + np.sum((flips * x).mean(axis=1) <= x.mean())) / (B + 1))


def bootstrap_t_p(x: np.ndarray, rng, B: int = 1999) -> float:
    """One-sided p-value of H0: mean >= 0, by the studentised bootstrap."""
    n = len(x)
    t0 = x.mean() / (x.std(ddof=1) / np.sqrt(n))
    s = x[rng.integers(0, n, (B, n))]
    t = (s.mean(axis=1) - x.mean()) / np.maximum(s.std(axis=1, ddof=1) / np.sqrt(n), 1e-12)
    return float((1 + np.sum(t <= t0)) / (B + 1))


H3_SCENARIOS = ([dict(kind=k, sd=s) for k in ("normal", "t3", "skew-right", "skew-left") for s in (0.1, 1.0, 2.0, 3.0)]
                + [dict(kind="normal", sd=s, rho=r) for s in (1.0, 2.0) for r in (0.5, 0.9)]
                + [dict(kind="normal", sd=1.0, k=23), dict(kind="skew-left", sd=2.0, k=23)])


def h3_means(rng, k=26, kind="normal", sd=1.0, rho=0.0, seeds=10, s_seed=3.0, s_cell=3.0, mean=1.0):
    """Dataset means of Delta with true mean `mean`. With rho > 0 the first six datasets share an effect."""
    a = draw(rng, kind, k, sd)
    if rho:
        a[:6] = np.sqrt(rho) * draw(rng, kind, 1, sd) + np.sqrt(1 - rho) * a[:6]
    noise = rng.normal(0, np.sqrt((s_seed**2 + s_cell**2 / 32) / seeds), k)
    return mean + a + noise


def _h3_one(job):
    i, kw = job
    rng = rng_for("h3", sorted(kw.items()), i)
    x = h3_means(rng, **kw)
    out = {"t": hy.tost(pd.Series(x))["p_below_delta"], "sign-flip": signflip_p(x - 1.0, rng),
           "bootstrap-t": bootstrap_t_p(x - 1.0, rng)}
    if kw.get("rho"):                                            # the pre-registered family-merged sensitivity
        out["t, family merged"] = hy.tost(pd.Series(np.r_[x[:6].mean(), x[6:]]))["p_below_delta"]
    return out


def check_h3(pool, reps):
    rows = []
    for kw in H3_SCENARIOS:
        res = pd.DataFrame(pool.map(_h3_one, [(i, kw) for i in range(reps)], chunksize=50))
        for m in res:
            rows += rates(res[m].to_numpy(), check="H3 at mean = +delta", scenario=str(kw), test=m)
        print(rows[-1]["scenario"], flush=True)
    return rows


# ---------- H1 and H4: simulated result tables ----------
N_R = int(os.environ.get("VALIDATE_N_R", "4"))   # levels of R in the simulated tables (section 0.18: 3)
SHAPE = (8, N_R, 6, 2)


def _levels(rng, k, sd):
    if sd == 0:
        return np.zeros(k)
    v = rng.standard_normal(k)
    v -= v.mean()
    return v / np.sqrt((v**2).mean()) * sd


def tables(rng, nd=26, ns=10, dr=0.02, enc=0.02, sd_dr=0.02, sd_enc=0.02, kind="normal", hetero=0.0, family=0,
           ceiling=False, drr=0.0, sd_drr=0.01, noisy_arm=1.0, shape=SHAPE):
    """Test balanced accuracy, datasets x seeds x DR x R x encoding x model. `dr`, `enc`, `drr` are the SDs of fixed
    effects; sd_* are SDs of the dataset-specific interactions; hetero scales each dataset's interactions by a
    log-normal factor; the first `family` datasets share their interactions; ceiling maps a logit scale to accuracy."""
    a, b, c, d = shape
    inter = [draw(rng, kind, (nd, 1, a, 1, 1, 1), sd_dr), draw(rng, kind, (nd, 1, 1, 1, c, 1), sd_enc),
             draw(rng, kind, (nd, 1, a, b, 1, 1), sd_drr)]
    inter[2][:, :, 0] *= noisy_arm
    if family:
        for x in inter:
            x[:family] = x[0:1] + 0.3 * (x[:family] - x[0:1])
    scale = np.exp(hetero * rng.standard_normal((nd, 1, 1, 1, 1, 1))) if hetero else 1.0
    fixed = (_levels(rng, a, dr)[None, None, :, None, None, None] + _levels(rng, c, enc)[None, None, None, None, :, None]
             + _levels(rng, a * b, drr).reshape(1, 1, a, b, 1, 1))
    Y = fixed + scale * (inter[0] + inter[1] + inter[2]) + rng.normal(0, 0.01, (nd, ns, 1, 1, 1, 1)) \
        + rng.normal(0, 0.02, (nd, ns, a, b, c, d))
    base = rng.normal(0, 1, (nd, 1, 1, 1, 1, 1))
    if ceiling:                                                  # accuracies between 0.5 and 1, many near 1
        z = 2.0 + 1.5 * base + Y / 0.05
        return 0.5 + 0.5 / (1 + np.exp(-z))
    return 0.75 + 0.1 * base + Y


H1_SCENARIOS = {
    "equal effects": {},
    "no effects": dict(dr=0.0, enc=0.0),
    "t3 interactions": dict(kind="t3"),
    "skewed interactions": dict(kind="skew-right"),
    "unequal dataset noise": dict(hetero=1.0),
    "family of 6": dict(family=6),
    "near the ceiling": dict(ceiling=True),
    "22 datasets": dict(nd=22),
    "dataset x DR noise 3x": dict(sd_dr=0.045, sd_enc=0.015),
    "dataset x Enc noise 3x": dict(sd_dr=0.015, sd_enc=0.045),
    "t3, unequal noise, DR noise 3x": dict(kind="t3", hetero=1.0, sd_dr=0.045, sd_enc=0.015),
    "power: DR 2 pt, Enc 1 pt": dict(enc=0.01),
    "power: DR 2 pt, Enc 1 pt, t3": dict(enc=0.01, kind="t3"),
}


def prepare(rng, kw, shape=SHAPE):
    """Simulated table, then the pre-registered treatments: `merge` averages the first datasets into one family unit
    (protocol 7.3, software-defect family); `logit` analyses logit(balanced accuracy) (protocol 7.2)."""
    kw = dict(kw)
    merge, logit = kw.pop("merge", 0), kw.pop("logit", False)
    Y = tables(rng, shape=shape, **kw)
    if merge:
        Y = np.concatenate([Y[:merge].mean(axis=0, keepdims=True), Y[merge:]])
    if logit:
        Y = np.log(np.clip(Y, 1e-3, 1 - 1e-3) / (1 - np.clip(Y, 1e-3, 1 - 1e-3)))
    return Y


H1_SCENARIOS.update({"family of 6, merged": dict(family=6, merge=6), "near the ceiling, logit scale": dict(ceiling=True, logit=True),
                     "unequal dataset noise, logit scale": dict(hetero=1.0, logit=True)})


def _h1_one(job):
    i, name = job
    rng = rng_for("h1", name, i)
    Y = prepare(rng, H1_SCENARIOS[name])
    stat = lambda Z: an.omega2_difference(Z)
    n, full = len(Y), stat(Y)
    pseudo = np.array([n * full - (n - 1) * stat(np.delete(Y, k, axis=0)) for k in range(n)])
    return {"jackknife": an.jackknife_p(pseudo), "sign-flip": signflip_p(-pseudo, rng)}


def check_h1(pool, reps):
    rows = []
    for name in (only_h1 or H1_SCENARIOS):
        t0 = time.time()
        res = pd.DataFrame(pool.map(_h1_one, [(i, name) for i in range(reps)], chunksize=10))
        for m in res:
            r = rates(res[m].to_numpy(), check="H1", scenario=name, test=m)
            if name.startswith("power"):
                r = [{**x, "verdict": "power"} for x in r]
            rows += r
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    return rows


H4_NULL = {
    "equal noise": {}, "one DR arm 4x noisier": dict(noisy_arm=4.0), "one DR arm 10x noisier": dict(noisy_arm=10.0),
    "t3 interactions": dict(kind="t3"), "skewed interactions": dict(kind="skew-right"),
    "unequal dataset noise": dict(hetero=1.0), "family of 6": dict(family=6), "near the ceiling": dict(ceiling=True),
    "22 datasets": dict(nd=22), "t3, unequal noise, arm 4x": dict(kind="t3", hetero=1.0, noisy_arm=4.0),
}
H4_NULL["family of 6, merged"] = dict(family=6, merge=6)
H4_SHAPE = (8, N_R, 2, 2)                 # fewer encodings: the DR x R test averages over them


def _h4_one(job):
    i, name, kw = job
    Y = prepare(rng_for("h4", name, i), kw, shape=H4_SHAPE)
    r = an.interaction_test(Y)
    return {"F": r["p"], "F with Greenhouse-Geisser": r["p_gg"]}


def check_h4(pool, reps):
    rows = []
    for name, kw in H4_NULL.items():
        res = pd.DataFrame(pool.map(_h4_one, [(i, name, kw) for i in range(reps)], chunksize=10))
        for m in res:
            rows += rates(res[m].to_numpy(), check="H4 null", scenario=name, test=m)
        print(name, flush=True)
    return rows


H4_RULE = {f"true DR x R SD {s * 100:g} pt{lab}": dict(drr=s, **kw)
           for s in (0.0, 0.005, 0.01, 0.015, 0.02) for lab, kw in (("", {}), (", arm 4x noisier", dict(noisy_arm=4.0)))}


def _h4rule_one(job):
    i, name = job
    Y = tables(rng_for("h4rule", name, i), shape=H4_SHAPE, **H4_RULE[name])
    r = hy.h4(Y, [f"d{k}" for k in range(len(Y))], [f"a{k}" for k in range(8)], [2, 4, 8, 16][:N_R])
    test = r["p_gg"] <= 0.05 / 3
    return {"test": test, "size": r["size_met"], "ranks": r["rank_met"], "all three": test and r["size_met"] and r["rank_met"]}


def check_h4rule(pool, reps):
    rows = []
    for name in H4_RULE:
        res = pd.DataFrame(pool.map(_h4rule_one, [(i, name) for i in range(reps)], chunksize=5))
        rows.append({"check": "H4 full rule (test at 0.0167)", "scenario": name, "reps": reps,
                     **{f"share {k}": float(res[k].mean()) for k in res}})
        print(rows[-1], flush=True)
    return rows


HOLM_SCENARIOS = {"normal": {}, "t3, unequal noise": dict(kind="t3", hetero=1.0), "family of 6": dict(family=6),
                  "family of 6, merged": dict(family=6, merge=6)}


def _holm_one(job):
    i, name = job
    kw = HOLM_SCENARIOS[name]
    rng = rng_for("holm", name, i)
    Y = prepare(rng, kw)
    p1 = an.jackknife(Y, an.omega2_difference)["p"]
    p4 = an.interaction_test(Y)["p_gg"]
    x = h3_means(rng, kind=kw.get("kind", "normal"), rho=0.5 if kw.get("family") else 0.0)
    if kw.get("merge"):
        x = np.r_[x[:kw["merge"]].mean(), x[kw["merge"]:]]
    p3 = hy.tost(pd.Series(x))["p_below_delta"]
    adj = hy.holm({"H1": p1, "H3": p3, "H4": p4})
    return {"any": min(adj.values()), **{k: v for k, v in adj.items()}}


def check_holm(pool, reps):
    rows = []
    for name in HOLM_SCENARIOS:
        res = pd.DataFrame(pool.map(_holm_one, [(i, name) for i in range(reps)], chunksize=10))
        rate = float((res["any"] <= 0.05).mean())
        rows.append({"check": "familywise error, all three nulls true", "scenario": name, "test": "Holm", "alpha": 0.05,
                     "rate": rate, "reps": reps, "verdict": verdict(rate, 0.05, reps)})
        print(rows[-1], flush=True)
    return rows


# ---------- D4: ties ----------
def _observe(rng, skill, n):
    """Balanced accuracy observed on n rows (two classes of n / 2)."""
    h = n // 2
    return (rng.binomial(h, skill) + rng.binomial(h, skill)) / (2 * h)


def check_d4(pool, reps):
    rows = []
    for n_val in (108, 200, 1000, 2000):
        for label, trend, spread in (("equal skills", 0.0, 0.0), ("unequal skills", 0.0, 0.01),
                                     ("later options better", 0.002, 0.005)):
            rng = rng_for("d4", n_val, label)
            R = reps * 25
            sel = {}
            for side, k in (("Q", 12), ("C", 3)):
                skill = 0.75 + trend * (np.arange(k) - (k - 1) / 2) + rng.normal(0, spread, (R, k))
                val, test = _observe(rng, skill, n_val), _observe(rng, skill, n_val)
                top = val >= val.max(axis=1, keepdims=True) - 1e-12
                avg = (test * top).sum(1) / top.sum(1)
                first = test[np.arange(R), top.argmax(1)]
                rand = test[np.arange(R), (top * rng.random((R, k))).argmax(1)]
                sel[side] = dict(average=avg, first=first, random=rand, tied=(top.sum(1) > 1))
            for rule in ("average", "first", "random"):
                gap = 100 * (sel["Q"][rule] - sel["C"][rule])
                ref = 100 * (sel["Q"]["random"] - sel["C"]["random"])
                rows.append({"check": "D4 ties", "scenario": f"{label}, n = {n_val}", "rule": rule, "reps": R,
                             "mean_gap_points": gap.mean(), "difference_from_random_points": gap.mean() - ref.mean(),
                             "sd_points": gap.std(), "share_Q_tied": sel["Q"]["tied"].mean()})
    return rows


# ---------- D5: failed cells ----------
def check_d5(pool, reps):
    rows = []
    mechanisms = ("random 1 %", "random 5 %", "one quantum option fails on hard datasets",
                  "quantum options fail where their score is low", "the best quantum option fails 5 %")
    for mech in mechanisms:
        bias = {"complete case": [], "imputed at chance": []}
        for i in range(reps // 4):
            rng = rng_for("d5", mech, i)
            level = rng.uniform(0.55, 0.95, (26, 1, 1))
            opt = level + rng.normal(0, 0.02, (26, 32, 15)) + rng.normal(0, 0.01, (26, 1, 15))
            val = opt + rng.normal(0, 0.01, opt.shape)
            test = opt + rng.normal(0, 0.01, opt.shape)
            fail = np.zeros(opt.shape, bool)
            if mech.startswith("random"):
                fail = rng.random(opt.shape) < float(mech.split()[1]) / 100
            elif mech.startswith("one quantum"):
                fail[:, :, 0] = (level[:, :, 0] < 0.65) & (rng.random((26, 32)) < 0.5)
            elif mech.startswith("quantum options"):
                low = test[:, :, :12] < np.quantile(test[:, :, :12], 0.1)
                fail[:, :, :12] = low & (rng.random(low.shape) < 0.5)
            else:
                best = val[:, :, :12].argmax(2)
                hit = rng.random((26, 32)) < 0.05
                d, c = np.nonzero(hit)
                fail[d, c, best[d, c]] = True

            def gap(v, t, keep):
                q = np.take_along_axis(t[:, :, :12], v[:, :, :12].argmax(2)[..., None], 2)[..., 0]
                c = np.take_along_axis(t[:, :, 12:], v[:, :, 12:].argmax(2)[..., None], 2)[..., 0]
                g = np.where(keep, 100 * (q - c), np.nan)
                return np.nanmean(np.nanmean(g, axis=1))

            full = gap(val, test, np.ones((26, 32), bool))
            bias["complete case"].append(gap(val, test, ~fail.any(2)) - full)
            bias["imputed at chance"].append(gap(np.where(fail, 0.5, val), np.where(fail, 0.5, test),
                                                 np.ones((26, 32), bool)) - full)
        for rule, b in bias.items():
            b = np.array(b)
            rows.append({"check": "D5 failed cells", "scenario": mech, "rule": rule, "reps": len(b),
                         "bias_points": b.mean(), "sd_points": b.std(),
                         "verdict": "pass" if abs(b.mean()) < 0.1 else "fail"})
        print(mech, flush=True)
    return rows


# ---------- D6: the seed rule ----------
def check_d6(pool, reps):
    sigmas = (2.0, 3.0, 3.3, 4.0, 4.7, 5.5, 6.0)
    table = {(s, n): pw.power(pw.UNITS, n, 1.0, 1.0, s, 3.0, cells=8 * N_R, reps=20000, rng=rng_for("d6power", s, n),
                              alpha=0.05 / 3, rule="noninferiority") for s in sigmas for n in (10, 20, 30)}
    rows = []
    R = reps * 25
    for s in sigmas:
        for label, kind, ratio in (("normal", "normal", 1.0), ("t3", "t3", 1.0), ("skewed", "skew-right", 1.0),
                                   ("two datasets, SDs 1 : 2", "normal", 2.0)):
            rng = rng_for("d6", s, label)
            f = np.array([1.0, ratio]) * s / np.sqrt((1 + ratio**2) / 2)      # pooled variance stays s^2
            x = draw(rng, kind, (R, 2, 8), 1.0) * f[None, :, None]
            sd = np.sqrt(x.var(axis=2, ddof=1).mean(axis=1))                  # pooled, 14 degrees of freedom
            upper = sd * pw.sd_upper(1.0, 14)
            n = np.where(upper <= pw.SEED_SD_10, 10, np.where(upper <= pw.SEED_SD_20, 20, 30))
            reached = np.array([table[(s, k)] >= 0.8 for k in n])
            cover = float(np.mean(upper >= s))
            rows.append({"check": "D6 seed rule", "scenario": f"seed SD {s}, {label}", "reps": R,
                         "coverage_of_upper_bound": cover, "share_n10": float((n == 10).mean()),
                         "share_n20": float((n == 20).mean()), "share_n30": float((n == 30).mean()),
                         "share_reaching_power_0.8": float(reached.mean()),
                         "power_at_n30": table[(s, 30)], "verdict": "pass" if cover >= 0.78 else "fail"})
    return rows


# ---------- D7: the budget estimator with a fixed first trial ----------
def check_d7(pool, reps):
    rows = []
    for label, n_val in (("n = 200", 200), ("n = 1000", 1000)):
        rng = rng_for("d7", label)

        def trials(m):
            skill = 0.6 + 0.2 * rng.beta(2, 2, m)
            return _observe(rng, skill, n_val), _observe(rng, skill, n_val)

        fskill = 0.74
        est = []
        fixed = []
        for _ in range(reps // 4):
            v, t = trials(40)
            v[0], t[0] = _observe(rng, np.array(fskill), n_val), _observe(rng, np.array(fskill), n_val)
            fixed.append((v[0], t[0]))
            est.append(expected_test(v, t, fixed=0))
        se = np.std(est, axis=0, ddof=1) * 100 / np.sqrt(len(est))
        est = np.mean(est, axis=0)
        for n in (1, 5, 20, 40):
            M = 200_000
            v, t = trials((M, n))
            v[:, 0] = _observe(rng, np.full(M, fskill), n_val)
            t[:, 0] = _observe(rng, np.full(M, fskill), n_val)
            top = v >= v.max(1, keepdims=True) - 1e-12
            truth = ((t * top).sum(1) / top.sum(1)).mean()
            b = 100 * (est[n - 1] - truth)
            rows.append({"check": "D7 budget estimator", "scenario": f"{label}, budget {n}", "reps": reps // 4,
                         "bias_points": b, "se_points": se[n - 1],
                         "verdict": "pass" if abs(b) < 0.1 or abs(b) < 2 * se[n - 1] else "fail"})
        print(label, flush=True)
    return rows


only_h1 = [x for x in os.environ.get('VALIDATE_H1_ONLY', '').split(';') if x] or None
CHECKS = {"h3": check_h3, "h1": check_h1, "h4": check_h4, "h4rule": check_h4rule, "holm": check_holm, "d4": check_d4,
          "d5": check_d5, "d6": check_d6, "d7": check_d7}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("check", choices=[*CHECKS, "all"])
    a.add_argument("--out", required=True)
    a.add_argument("--reps", type=int, default=4000)
    a.add_argument("--jobs", type=int, default=4)
    x = a.parse_args(argv)
    out = Path(x.out)
    out.mkdir(parents=True, exist_ok=True)
    names = list(CHECKS) if x.check == "all" else [x.check]
    with get_context("spawn").Pool(x.jobs) as pool:
        for name in names:
            t0 = time.time()
            reps = x.reps if name != "h4rule" else max(x.reps // 4, 1)
            pd.DataFrame(CHECKS[name](pool, reps)).to_csv(out / f"{name}.csv", index=False)
            print(f"== {name} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
