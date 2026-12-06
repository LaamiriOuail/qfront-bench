"""qfront-analyse <campaign folder>: every pre-registered analysis of a campaign, with a findings table.

  qfront-analyse campaigns/core [--out DIR] [--bootstrap 2000] [--n-core N] [--R 2 4 8]

Writes to <campaign>/analysis/ (or --out):
  report.md        design check, the three confirmatory tests (or why they are not confirmatory), the findings table
  findings.csv     one claim per line: estimate, interval, test, p, status (confirmatory / sensitivity / exploratory)
                   and the conditions it holds under
  stages.csv       every stage metric by factor level, with between-dataset and between-seed spread
  gaps.csv, h1_*.csv, h3_sensitivities.csv, h4_rank_changes.csv, per_cell_gaps.csv, mcnemar.csv, rankings.csv,
  pareto.csv, stage_to_outcome.csv, stability.csv, completeness/*.csv

The tests are confirmatory only for a complete core campaign (section 7.5); otherwise every number is labelled
exploratory and the reasons are printed at the top of the report.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from qfront.analysis import assemble, hypotheses as hy, secondary as sec, stages


def _md(t: pd.DataFrame, n: int | None = None) -> str:
    if t is None or not len(t):
        return "_nothing to report_"
    t = t.head(n) if n else t
    fmt = lambda v: "" if isinstance(v, float) and np.isnan(v) else (f"{v:.4g}" if isinstance(v, float) else str(v))
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns)
    return head + "\n" + "\n".join("| " + " | ".join(fmt(v) for v in r).replace("\n", " ") + " |"
                                   for r in t.itertuples(index=False, name=None))


def analyse(campaign, out=None, B: int = 2000, n_core: int | None = None, R: list[int] | None = None,
            accept_commits: tuple = ()) -> str:
    data = assemble.load(campaign)
    rows, cfg, tasks = data["rows"], data["cfg"], data["tasks"]
    if R:                                       # protocol section 0.18: analyse a set of target dimensions
        rows, cfg = assemble.restrict_R(rows, cfg, R)
    out = Path(out) if out else data["dir"] / "analysis"
    (out / "completeness").mkdir(parents=True, exist_ok=True)
    save = lambda name, t: t.to_csv(out / name, index=False)

    # 1. completeness and consistency
    chk = assemble.check(rows, tasks, cfg, tuple(accept_commits))
    for k, v in chk.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(out / "completeness" / f"{k}.csv", index=False)
    why = assemble.blockers(chk, rows, cfg)
    status = "exploratory" if why else "confirmatory"
    accepted = [f"Code commits accepted as equivalent by the deviation log (section 14): {', '.join(accept_commits)}.", ""] \
        if accept_commits else []
    n_core = n_core or cfg.get("seeds", {}).get("n_core")
    seeds = assemble.balanced_seeds(rows, n_core)
    if not why and not n_core:
        why, status = ["seeds.n_core is not set: pass --n-core (the pilot fixes it, section 7.1)"], "exploratory"

    f = cfg["factors"]
    complete = assemble.complete_cells(rows, cfg)
    imputed = assemble.impute(rows, tasks, cfg)
    Y, kept, dropped = assemble.core_array(rows, cfg, seeds) if seeds else (np.empty(0), [], [])
    findings, parts = [], []
    levels = {"DR": f["dr"], "R": f["R"], "Enc": f["encoding"], "QModel": f["quantum_model"]}
    conditions = (f"{len(kept)} datasets, seeds {seeds[0]}-{seeds[-1]}, R {f['R']}, encodings {f['encoding']}"
                  if seeds else "no seed is shared by all datasets")
    anova_ok = len(kept) >= 2 and len(seeds) >= 2 and all(len(v) >= 2 for v in levels.values())

    # 2. confirmatory tests
    r3 = hy.h3(complete, seeds)
    if anova_ok:
        Ym, merged = hy.merge_family(Y, kept)                  # v0.14: related datasets are one unit
        r1 = hy.h1(hy.logit_scale(Ym), B=max(B, 1))             # v0.14: H1 is decided on the logit scale
        r4 = hy.h4(Ym, merged, f["dr"], f["R"])
        table = hy.confirm(r1, r3, r4)
        save("h1_omega2.csv", r1["omega2"].reset_index(names="term"))
        save("h1_anova.csv", r1["anova"].reset_index(names="term"))
        sens1 = hy.h1_sensitivities(Y, levels, kept)
        sens1 = pd.concat([pd.DataFrame([
            {"variant": "two-stage bootstrap, percentile interval (v0.11)",
             **{k: r1["two_stage"][k] for k in ("estimate", "low", "high", "p")}},
            {"variant": "seeds-only bootstrap (these datasets)",
             **{k: r1["seeds_only"][k] for k in ("estimate", "low", "high", "p")}}]), sens1], ignore_index=True)
        save("h1_sensitivities.csv", sens1)
        per = []                                    # each dataset on all of its own seeds (primary datasets have more)
        for d in kept:
            own = sorted(rows[rows.dataset == d].seed.unique())
            Yd, ok, _ = assemble.core_array(rows, cfg, own, [d])
            if not ok:                              # an extra seed is incomplete: use the balanced ones
                own, (Yd, ok, _) = seeds, assemble.core_array(rows, cfg, seeds, [d])
            per.append(hy.h1_per_dataset(Yd, ok).assign(n_seeds=len(own)))
        save("h1_per_dataset.csv", pd.concat(per, ignore_index=True))
        save("h4_curves.csv", hy.dr_by_r(Y, kept, f["dr"], f["R"]))
        save("h1_fanova.csv", hy.fanova_shares(hy.logit_scale(Ym)).rename_axis("term").reset_index())
        save("h4_rank_changes.csv", r4["rank_changes"])
        for _, h in table.iterrows():
            findings.append({"id": h.hypothesis, "claim": h.claim, "quantity": h.quantity, "estimate": h.estimate,
                             "ci_low": h.ci_low, "ci_high": h.ci_high, "test": h.interval, "p": h.p,
                             "p_holm": h.p_holm, "result": h.decision, "status": status, "conditions": conditions})
        for _, s in sens1.iterrows():
            findings.append({"id": "H1-sens", "claim": f"H1 under: {s.variant}", "quantity": "omega2(DR) - omega2(Enc)",
                             "estimate": s.estimate, "ci_low": s.low, "ci_high": s.high,
                             "test": "bootstrap" if "bootstrap" in s.variant else "jackknife over datasets",
                             "p": s.p, "result": "same sign and above 0" if s.low > 0 else "interval includes 0 or below",
                             "status": "sensitivity" if not why else "exploratory", "conditions": conditions})
        parts += ["## 2. Confirmatory tests" if not why else "## 2. The three tests (exploratory here)", "",
                  _md(table[["hypothesis", "quantity", "estimate", "ci_low", "ci_high", "p", "p_holm", "decision"]]), "",
                  "### H1: omega squared by term", "", _md(r1["omega2"].reset_index(names="term")), "",
                  "### H1 under the pre-registered variations", "", _md(sens1), "",
                  "### H4: best DR arm per R", "", _md(r4["rank_changes"]), ""]
    else:
        parts += ["## 2. H1 and H4: not testable", "",
                  f"The core array needs 2 or more datasets and seeds with every cell present; kept {len(kept)} "
                  f"datasets and {len(seeds)} seeds, dropped for missing or failed cells: {dropped or 'none'}.", ""]
        findings.append({"id": "H3", "claim": "the quantum stage gains no more than 1 point over the strong classical models",
                         "quantity": "mean Delta (points)", "estimate": r3["mean"], "ci_low": r3["ci90_low"],
                         "ci_high": r3["ci90_high"], "test": "90 % t over dataset means", "p": r3["p"],
                         "result": hy.classify(r3, 1.0, bool(r3["p"] <= hy.ALPHA)), "status": "exploratory",
                         "conditions": conditions})

    # 3. H3 detail
    sens3 = hy.h3_sensitivities(complete, imputed, seeds)
    save("h3_sensitivities.csv", sens3)
    for _, s in sens3.iloc[1:].iterrows():
        findings.append({"id": "H3-sens", "claim": f"H3 under: {s.variant}", "quantity": "mean Delta (points)",
                         "estimate": s["mean"], "ci_low": s.ci90_low, "ci_high": s.ci90_high,
                         "test": "90 % t over dataset means", "p": s.p, "result": s.label,
                         "status": "sensitivity" if not why else "exploratory",
                         "conditions": f"{s.n_datasets} datasets, {s.n_cells} cells"})
    mm = hy.mixed_model(complete, seeds)
    parts += ["## 3. H3: quantum against matched classical", "", _md(sens3), "",
              f"Mixed-model confirmation: {mm}", ""]
    if len(r3["dataset_means"]) >= 2:
        b = sec.bayesian_signed_rank(r3["dataset_means"], r3["delta"])
        findings.append({"id": "H3-bayes", "claim": "Bayesian signed-rank on dataset means, rope +/- 1 point",
                         "quantity": "P(classical better) / P(equivalent) / P(quantum better)",
                         "estimate": b["p_equivalent"], "test": "Benavoli et al. 2017",
                         "result": f"{b['p_classical_better']:.3f} / {b['p_equivalent']:.3f} / {b['p_quantum_better']:.3f}",
                         "status": "secondary" if not why else "exploratory", "conditions": conditions})
        parts += [f"Bayesian signed-rank test (rope ±{r3['delta']} point): classical better "
                  f"{b['p_classical_better']:.3f}, equivalent {b['p_equivalent']:.3f}, quantum better "
                  f"{b['p_quantum_better']:.3f}.", ""]
    cells = sec.per_cell_gaps(complete)
    save("per_cell_gaps.csv", cells)
    mc = sec.mcnemar(complete, data["dir"])
    save("mcnemar.csv", mc)
    gaps = stages.gap_tables(complete)
    save("gaps.csv", gaps)
    parts += ["### The gap by condition (descriptive)", "", _md(gaps[gaps.grouping.isin(["dataset", "dr", "R"])]), ""]
    gain = cells[cells.mean_delta > hy.DELTA] if len(cells) else cells
    parts += [f"Cells with a mean gap above +{hy.DELTA} point, each of which goes to the attribution audit (section 7.3; "
              f"not yet automated): {len(gain)} of {len(cells)}.", "", _md(gain, 40), ""]

    # 4. stage by stage
    st = stages.stage_tables(rows)
    save("stages.csv", st)
    parts += ["## 4. Stage by stage", "",
              "Means over datasets with their 95 % interval, and the spread between datasets and between seeds. The "
              "full tables, with every factor level, are in `stages.csv`.", ""]
    for stage, g in st.groupby("stage", sort=False):
        first = g.grouping.iloc[0].split(" x ")[0]
        view = g[g.grouping.isin(["all", first])] if (g.grouping == "all").any() else None
        if view is None:
            # one factor at a time: average the cell means over the other factors
            view = g.assign(by=g.level.str.split(", ").str[0]).groupby(["metric", "by"], sort=False)[
                ["mean", "sd_between_seeds"]].mean().reset_index().rename(columns={"by": "level"})
        else:
            view = view[["metric", "level", "mean", "ci_low", "ci_high", "sd_between_seeds"]]
        parts += [f"### {stage}", "", _md(view, 60), ""]

    # 5. secondary analyses
    link = sec.stage_to_outcome(rows)
    ranks = sec.rankings(rows)
    front = sec.pareto(rows)
    tau = sec.stability(rows)
    for name, t in (("stage_to_outcome.csv", link), ("rankings.csv", ranks), ("pareto.csv", front),
                    ("stability.csv", tau)):
        save(name, t)
    for _, s in (link.iterrows() if len(link) else []):
        findings.append({"id": "link", "claim": f"{s.metric} is associated with {s.outcome}", "quantity": "Spearman rho",
                         "estimate": s.spearman, "test": "Spearman over quantum cells", "p": s.p,
                         "p_holm": np.nan, "p_bh": s.get("p_bh", np.nan), "result": f"slope {s.slope:.4g} ({s.slope_method})",
                         "status": ("secondary" if s.status.startswith("pre") and not why else "exploratory"),
                         "conditions": f"{s.cells} cells"})
    parts += ["## 5. Secondary analyses (descriptive)", "", "### From stage metrics to the outcome", "", _md(link), "",
              "### Rankings per factor (Friedman, Nemenyi)", "", _md(ranks[ranks.R.astype(str) == "all"] if len(ranks) else ranks), "",
              "### Accuracy against cost: pooled Pareto fronts", "",
              _md(front[front.scope == "pooled"], 60), "", "### Stability between seeds (Kendall tau)", "",
              _md(tau.groupby("factor").mean_kendall_tau.mean().reset_index() if len(tau) else tau), ""]

    findings = pd.DataFrame(findings)
    save("findings.csv", findings)
    counts = {k: (v if isinstance(v, int) else len(v)) for k, v in chk.items()}
    head = [f"# Analysis of {data['dir'].name}", "",
            f"**Status: {status}.**" + ("" if not why else " Reasons:"), *[f"- {w}" for w in why], "", *accepted,
            "## 1. Design check", "", _md(pd.DataFrame([counts])), "",
            _md(chk["inconsistent"]), "",
            f"Balanced seeds: {seeds}. Datasets in the core array: {len(kept)}; dropped: {dropped or 'none'}.",
            *(["**Warning: the core array keeps fewer datasets than the campaign has (decision D5, complete case): "
               f"{len(dropped)} dropped for a missing or failed cell, so H1 and H4 are computed on the remaining "
               f"{len(kept)}.**"] if dropped else []), "",
            "## Findings", "",
            _md(findings[findings.id.isin(["H1", "H3", "H4", "H3-bayes"])][
                [c for c in ("id", "claim", "estimate", "ci_low", "ci_high", "p_holm", "result", "status")
                 if c in findings]]) if len(findings) else "_none_",
            "", "Every finding, with its test and conditions, is in `findings.csv`. Only H1, H3 and H4 are "
            "confirmatory.", ""]
    text = "\n".join(head + parts) + "\n"
    (out / "report.md").write_text(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("campaign", help="campaign folder (e.g. campaigns/core)")
    p.add_argument("--out")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--n-core", type=int, help="seeds 1..N of the balanced analyses (default: seeds.n_core)")
    p.add_argument("--R", nargs="+", type=int, help="analyse only these target dimensions; confirmatory only for "
                                                    "the pre-registered scope analysis.confirmatory_R (section 0.18)")
    p.add_argument("--accept-commits", nargs="+", default=[], metavar="SHA",
                   help="code commits that the deviation log (section 14) declares equivalent; the one-commit check "
                        "passes when the rows carry only these")
    a = p.parse_args(argv)
    analyse(a.campaign, a.out, a.bootstrap, a.n_core, a.R, a.accept_commits)
    print(f"written to {Path(a.out) if a.out else Path(a.campaign) / 'analysis'}")


if __name__ == "__main__":
    main()
