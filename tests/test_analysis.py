"""The analysis of protocol sections 6-7: checked against independent computations and planted effects."""
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from qfront import campaign as cp
from qfront.analysis import anova, assemble, hypotheses as hy, run, secondary as sec, stages
from qfront.data.loaders import CONFIGS
from qfront.pipeline import _cells

DR, R, ENC, QM = ["pca", "nca", "random_projection"], [2, 4], ["E1", "E5"], ["fqk", "pqk"]
CL = ["linear_svm", "rbf_svm", "gbt"]


# ---------- ANOVA against least squares ----------
def _lstsq_rss(Y, terms):
    """Residual SS of a dummy-coded least-squares fit of the given terms (tuples of axes of Y)."""
    idx = np.indices(Y.shape).reshape(Y.ndim, -1)
    cols = [np.ones(Y.size)]
    for t in terms:
        code = np.ravel_multi_index(tuple(idx[a] for a in t), tuple(Y.shape[a] for a in t))
        cols += [(code == k).astype(float) for k in range(code.max() + 1)]
    X = np.stack(cols, 1)
    beta = np.linalg.lstsq(X, Y.ravel(), rcond=None)[0]
    return float(((Y.ravel() - X @ beta) ** 2).sum())


def test_anova_matches_least_squares():
    Y = np.random.default_rng(0).normal(size=(3, 2, 3, 2, 2, 2))
    t = anova.decompose(Y)
    # model terms in Y's axes: 0 dataset, 1 seed, 2.. factors
    to_y = lambda axes: tuple(0 if a == 0 else a + 1 for a in axes)
    terms = [to_y(a) for a in anova.model_terms()] + [(0, 1)]
    assert np.isclose(t.SS["Residual"], _lstsq_rss(Y, terms))
    # each term's SS is what removing it adds to the residual (orthogonality of the balanced design)
    for name, axes in (("DR x R", (2, 3)), ("Dataset x Enc", (0, 4)), ("Seed(Dataset)", (0, 1))):
        reduced = [x for x in terms if x != axes]
        if name == "DR x R":          # keep marginality: drop only the highest-order terms that contain it
            reduced = [x for x in terms if not {2, 3} <= set(x)]
            extra = t.SS[[n for n in t.index if n.startswith(("DR x R", "Dataset x DR x R"))]].sum()
        else:
            extra = t.SS[name]
        assert np.isclose(_lstsq_rss(Y, reduced) - t.SS["Residual"], extra), name
    assert np.isclose(t.SS.drop("Total").sum(), t.SS["Total"]) and t.df.drop("Total").sum() == Y.size - 1


def test_omega2_uses_the_dataset_interaction_as_error_term():
    Y = np.random.default_rng(1).normal(size=(5, 3, 4, 2, 3, 2))
    t, o = anova.decompose(Y), anova.omega2(Y)
    within = t.SS["Total"] - t.SS["Dataset"] - t.SS["Seed(Dataset)"]
    want = (t.SS["DR"] - t.df["DR"] * t.MS["Dataset x DR"]) / (within + t.MS["Residual"])
    assert np.isclose(o.omega2_within["DR"], want) and o.error_term["DR"] == "Dataset x DR"
    assert o.error_term["Enc x QModel"] == "Residual"


def test_incomplete_design_is_refused():
    Y = np.zeros((2, 2, 2, 2, 2, 2))
    Y[0, 0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not complete"):
        anova.decompose(Y)


# ---------- the tests ----------
def test_holm():
    assert hy.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_h3_p_values_match_scipy_and_labels():
    m = pd.Series(np.random.default_rng(2).normal(-0.4, 1.0, 26))
    t = hy.tost(m, 1.0)
    assert np.isclose(t["p_below_delta"], stats.ttest_1samp(m, 1.0, alternative="less").pvalue)
    assert np.isclose(t["p_above_minus_delta"], stats.ttest_1samp(m, -1.0, alternative="greater").pvalue)
    for shift, label in ((-3.0, "classical better"), (0.0, "equivalent"), (3.0, "quantum gain")):
        m = pd.Series(shift + np.random.default_rng(3).normal(0, 0.3, 26))
        t = hy.tost(m)
        assert label in hy.classify(t, 1.0, bool(t["p_below_delta"] <= 0.05))
    wide = hy.tost(pd.Series(np.random.default_rng(4).normal(0, 12, 26)))
    assert hy.classify(wide, 1.0, False) == "inconclusive"


def test_mixed_model_intercept_equals_the_primary_interval():
    pytest.importorskip("statsmodels")
    r = np.random.default_rng(0)
    rows = []
    for d, shift in enumerate(r.normal(-0.5, 1.5, 12)):
        for s in range(1, 6):
            seed_shift = r.normal()
            for dr in "abc":
                q = 0.7 + (shift + seed_shift + 0.8 * r.normal()) / 100
                rows += [dict(dataset=f"d{d}", seed=s, dr=dr, R=2, side=side, status="ok", val_ba=v,
                              test_balanced_accuracy=v) for side, v in (("quantum", q), ("classical", 0.7))]
    rows = pd.DataFrame(rows)
    m, t = hy.mixed_model(rows, [1, 2, 3, 4, 5]), hy.h3(rows, [1, 2, 3, 4, 5])
    assert m["available"] and np.isclose(m["intercept"], t["mean"], atol=1e-6)
    assert np.isclose(m["se"], t["se"], rtol=0.01)


def test_h3_type_one_error_at_the_margin():
    r = np.random.default_rng(5)
    p = [hy.tost(pd.Series(1.0 + r.normal(0, 1.5, 26)))["p_below_delta"] for _ in range(2000)]
    assert 0.035 < np.mean(np.array(p) <= 0.05) < 0.065


def _planted(dr_sd, enc_sd, seed=0, nd=12, ns=4):
    r = np.random.default_rng(seed)
    Y = 0.7 + r.normal(0, 0.08, (nd, 1, 1, 1, 1, 1)) + r.normal(0, 0.01, (nd, ns, 4, 2, 3, 2))
    a = np.array([-1.5, -0.5, 0.5, 1.5]) / np.sqrt(1.25)
    b = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2 / 3)
    return Y + (dr_sd * a)[None, None, :, None, None, None] + (enc_sd * b)[None, None, None, None, :, None]


def test_h1_recovers_a_planted_difference():
    yes = hy.h1(_planted(0.03, 0.005), B=100)
    no = hy.h1(_planted(0.005, 0.03))
    assert yes["low"] > 0 and yes["p"] < 0.05 and no["estimate"] < 0 and no["p"] > 0.5
    assert yes["two_stage"]["low"] > 0 and "two_stage" not in no
    o = yes["omega2"]
    assert (o.two_stage_low <= o.two_stage_high).all() and o.loc["DR", "two_stage_low"] > o.loc["Enc", "two_stage_high"]


def test_n_train_covariate_recovers_the_gap_at_1000_rows():
    r = np.random.default_rng(0)
    rows = pd.DataFrame([dict(dataset=f"d{d}", seed=s, dr="pca", R=2, side=side, status="ok", n_train=n, val_ba=v,
                              test_balanced_accuracy=v)
                         for d, n in enumerate([200, 400, 600, 800, 1000, 1000, 1000, 1000])
                         for s in (1, 2) for side, v in
                         (("classical", 0.7), ("quantum", 0.7 + (-2.0 + 3.0 * (n - 1000) / 1000) / 100
                                               + r.normal(0, 1e-4)))])
    a = hy.h3_n_train(rows, [1, 2])
    assert np.isclose(a["mean"], -2.0, atol=0.05) and np.isclose(a["slope_per_1000_rows"], 3.0, atol=0.1)


def test_h4_detects_a_planted_rank_change():
    Y = _planted(0.0, 0.0, nd=8)
    Y[:, :, 0, 0] += 0.05          # arm 0 best at the first R ...
    Y[:, :, 1, 1] += 0.05          # ... arm 1 best at the second
    names = [f"d{i}" for i in range(8)]
    r = hy.h4(Y, names, list("abcd"), [2, 4])
    assert r["p_gg"] < 1e-4 and r["rank_met"] and r["size_met"] and r["datasets_with_change"] == 8
    r0 = hy.h4(_planted(0.03, 0.0, nd=8), names, list("abcd"), [2, 4])
    assert not r0["rank_met"] and not r0["size_met"]


# ---------- secondary ----------
def test_bayesian_signed_rank_directions():
    assert sec.bayesian_signed_rank(np.full(26, -5.0), 1.0)["p_classical_better"] > 0.99
    assert sec.bayesian_signed_rank(np.random.default_rng(0).normal(0, 0.2, 26), 1.0)["p_equivalent"] > 0.99
    assert sec.bayesian_signed_rank(np.full(26, 5.0), 1.0)["p_quantum_better"] > 0.99


def test_bh_matches_scipy():
    p = np.random.default_rng(0).uniform(size=30) ** 2
    assert np.allclose(sec.bh(p), stats.false_discovery_control(p, method="bh"))


def test_nemenyi_critical_difference_matches_demsar_table():
    rows = pd.DataFrame([{"dataset": f"d{d}", "seed": 1, "dr": a, "R": 2, "side": "quantum", "model": "fqk",
                          "encoding": "E1", "status": "ok", "test_balanced_accuracy": 0.5 + 0.1 * i + 0.001 * d}
                         for d in range(10) for i, a in enumerate("abc")])
    r = sec.friedman_nemenyi(rows, "dr")
    assert np.isclose(r["critical_difference"], 2.343 * np.sqrt(3 * 4 / (6 * 10)), atol=1e-3)
    assert list(r["ranks"]) == ["c", "b", "a"] and r["p_friedman"] < 0.01


def test_pareto_front_keeps_only_non_dominated():
    assert sec._front(np.array([1.0, 2, 3, 2]), np.array([0.5, 0.7, 0.6, 0.4])).tolist() == [True, True, False, False]


def test_stage_summary_separates_seed_and_dataset_spread():
    r = np.random.default_rng(0)
    g = pd.DataFrame([{"dataset": d, "seed": s, "dr": "pca", "m": d_i + 0.01 * r.normal()}
                      for d_i, d in enumerate("abcd") for s in range(5)])
    t = stages.summarise(g, ["dr"], "m").iloc[0]
    assert np.isclose(t["mean"], 1.5, atol=0.02) and t.sd_between_datasets > 1 and t.sd_between_seeds < 0.03


# ---------- a whole synthetic campaign ----------
def _campaign(tmp_path, gap=-0.03, seeds=(1, 2, 3), datasets=("a", "b", "c", "d")):
    d = tmp_path / "camp"
    (d / "config_snapshot").mkdir(parents=True)
    cfg = yaml.safe_load(open(CONFIGS / "phase1.yaml"))
    cfg["factors"] = {"dr": DR, "R": R, "encoding": ENC, "quantum_model": QM, "classical_model": CL}
    cfg["analysis"] = {"confirmatory_R": R}                     # the synthetic design's own scope (section 0.18)
    (d / "config_snapshot" / "phase1.yaml").write_text(yaml.safe_dump(cfg))
    tasks = pd.DataFrame(list(product(datasets, seeds, DR)), columns=["dataset", "seed", "dr"])
    tasks.to_csv(d / "tasks.csv", index_label="task")
    r = np.random.default_rng(0)
    for t in tasks.itertuples():
        out = d / "results" / f"{t.dataset}__s{t.seed}__{t.dr}"
        out.mkdir(parents=True)
        for Rv in R:
            base = 0.7 + 0.04 * DR.index(t.dr) + 0.02 * datasets.index(t.dataset)
            rows, preds = [], {}
            y = r.integers(0, 2, 50)
            for side, m, e in _cells(ENC, QM, CL):
                ba = base + r.normal(0, 0.004) + (gap if side == "quantum" else 0.0)
                rows.append(dict(dataset=t.dataset, seed=t.seed, dr=t.dr, R=Rv, side=side, model=m, encoding=e,
                                 status="ok", val_ba=ba, test_balanced_accuracy=ba, test_macro_f1=ba,
                                 test_roc_auc=ba, test_mcc=ba, seconds=1.0, simulation_seconds=1.0,
                                 allocated_cpus=4, n_qubits=Rv, two_qubit_gates=0 if e == "E1" else Rv,
                                 g_vs_rbf=float(r.uniform(1, 3)), trustworthiness=float(r.uniform()),
                                 feature_sha256=f"{t.dataset}{t.seed}{t.dr}{Rv}", data_sha256=t.dataset,
                                 config_sha256="c", git_commit="g", v_numpy="1"))
                key = f"{e}_{m}" if e else m
                preds[f"{key}__pred"] = np.where(r.uniform(size=50) < ba, y, 1 - y)
            pd.DataFrame(rows).to_parquet(out / f"R{Rv}.parquet")
            np.savez(out / f"R{Rv}_predictions.npz", **preds)
            np.savez(out / f"R{Rv}_features.npz", y_test=y)
    return d


def test_completeness_check_and_failed_cell_rules(tmp_path):
    d = _campaign(tmp_path)
    p = d / "results" / "a__s1__pca" / "R2.parquet"
    t = pd.read_parquet(p)
    t.loc[(t.side == "quantum") & (t.encoding == "E5") & (t.model == "fqk"), ["status", "val_ba",
          "test_balanced_accuracy"]] = ["failed: boom", np.nan, np.nan]
    t = t[~((t.side == "classical") & (t.model == "gbt"))]
    t.to_parquet(p)
    data = assemble.load(d)
    chk = assemble.check(data["rows"], data["tasks"], data["cfg"])
    assert len(chk["failed"]) == 1 and len(chk["missing"]) == 1 and not len(chk["inconsistent"])
    assert any("missing" in w for w in assemble.blockers(chk, data["rows"], data["cfg"]))
    Y, kept, dropped = assemble.core_array(data["rows"], data["cfg"], [1, 2, 3])
    assert dropped == ["a"] and Y.shape == (3, 3, 3, 2, 2, 2)
    assert len(assemble.complete_cells(data["rows"], data["cfg"])) == (4 * 3 * 3 * 2 - 1) * (4 + 3)
    imp = assemble.impute(data["rows"], data["tasks"], data["cfg"])
    assert len(imp) == 4 * 3 * 3 * 2 * 7 and (imp.test_balanced_accuracy == 0.5).sum() == 2


def test_inconsistent_features_block_confirmation(tmp_path):
    d = _campaign(tmp_path)
    p = d / "results" / "a__s1__pca" / "R2.parquet"
    t = pd.read_parquet(p); t.loc[0, "feature_sha256"] = "other"; t.to_parquet(p)
    data = assemble.load(d)
    chk = assemble.check(data["rows"], data["tasks"], data["cfg"])
    assert "identical reduced features" in chk["inconsistent"]["check"].iloc[0]


def test_only_a_complete_traceable_core_is_confirmatory(tmp_path):
    names = [f"d{i:02d}" for i in range(26)]
    d = _campaign(tmp_path, seeds=tuple(range(1, 11)), datasets=tuple(names))
    data = assemble.load(d)
    chk = assemble.check(data["rows"], data["tasks"], data["cfg"])
    assert assemble.blockers(chk, data["rows"], data["cfg"]) == []
    unknown = data["rows"].assign(git_commit=None)
    assert "commit" in assemble.blockers(chk, unknown, data["cfg"])[0]
    assert "uncommitted" in assemble.blockers(chk, data["rows"].assign(git_dirty=True), data["cfg"])[0]
    assert "pilot" in assemble.blockers(chk, data["rows"], {**data["cfg"], "pilot_test_scores": True})[0]
    text = run.analyse(d, B=50, n_core=10)
    assert "**Status: confirmatory.**" in text
    f = pd.read_csv(d / "analysis" / "findings.csv")
    assert f[f.id.isin(["H1", "H3", "H4"])].status.eq("confirmatory").all()
    assert f[f.id == "H1-sens"].status.eq("sensitivity").all() and f[f.id == "link"].status.isin(
        ["secondary", "exploratory"]).all()


def test_analyse_writes_findings_and_labels_a_small_campaign_exploratory(tmp_path):
    d = _campaign(tmp_path, gap=-0.03)
    text = run.analyse(d, B=200)
    assert "**Status: exploratory.**" in text and "4 datasets, the protocol fixes 26" in text
    f = pd.read_csv(d / "analysis" / "findings.csv")
    assert {"H1", "H3", "H4", "H1-sens", "H3-sens", "H3-bayes", "link"} <= set(f.id)
    assert f.status.isin(["exploratory"]).all()
    h3 = f[f.id == "H3"].iloc[0]
    assert -3.6 < h3.estimate < -2.4 and "classical better" in h3.result
    assert f[f.id == "H1"].estimate.iloc[0] > 0                    # planted DR effect, no encoding effect
    assert len(pd.read_csv(d / "analysis" / "h4_curves.csv")) == 4 * 3 * 2
    assert pd.read_csv(d / "analysis" / "h1_per_dataset.csv").n_seeds.eq(3).all()
    for name in ("stages.csv", "gaps.csv", "mcnemar.csv", "rankings.csv", "pareto.csv", "h4_rank_changes.csv",
                 "per_cell_gaps.csv", "stability.csv", "stage_to_outcome.csv"):
        assert len(pd.read_csv(d / "analysis" / name)), name


def test_analyse_reads_real_pipeline_output(tmp_path, monkeypatch):
    """End to end: campaign init, tasks run by the pipeline, analysis."""
    import qfront.data.loaders as ld

    def make(k):
        r = np.random.default_rng(k)
        X = r.normal(size=(220, 6))
        return lambda: (pd.DataFrame(X, columns=list("abcdef")), (X[:, 0] + 0.5 * r.normal(size=220) > 0).astype(int))

    monkeypatch.setattr(ld, "dataset_registry", lambda: {"kc2": make(0), "credit-g": make(1)})
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path))
    cp.main(["init", "e", "--seeds", "1-2", "--datasets", "kc2", "credit-g", "--dr", "pca", "random_projection",
             "--R", "2", "4", "--encodings", "E1", "E5"])
    p = tmp_path / "e" / "config_snapshot" / "phase1.yaml"
    snap = yaml.safe_load(p.read_text()); snap["tuning"]["trials"] = 2
    p.write_text(yaml.safe_dump(snap))
    tasks = cp.load("e")[2]
    for i in tasks.index:
        cp._run_one(tmp_path / "e", tasks.loc[i])
    text = run.analyse(tmp_path / "e", B=100)
    assert "**Status: exploratory.**" in text
    data = assemble.load(tmp_path / "e")
    chk = assemble.check(data["rows"], data["tasks"], data["cfg"])
    assert all(len(chk[k]) == 0 for k in ("missing", "failed", "lost_metrics", "duplicated", "unexpected",
                                           "inconsistent")), chk
    st = pd.read_csv(tmp_path / "e" / "analysis" / "stages.csv")
    assert {s.split()[0] for s in st.stage} == {f"L{i}" for i in range(8)}
    assert {"twin_cka_vs_fqk", "expressibility", "recon_error", "train_val_gap"} <= set(st.metric)
    f = pd.read_csv(tmp_path / "e" / "analysis" / "findings.csv")
    assert {"H1", "H3", "H4"} <= set(f.id)
    assert len(pd.read_csv(tmp_path / "e" / "analysis" / "mcnemar.csv")) == 2 * 2 * 2 * 2

    cp.main(["retry", "e"])                                        # nothing failed: nothing moved
    assert len(list((tmp_path / "e" / "results").glob("*/DONE.json"))) == 8


def test_retry_moves_failed_R_aside(tmp_path, monkeypatch):
    monkeypatch.setenv("QFRONT_CAMPAIGNS", str(tmp_path))
    d = _campaign(tmp_path)
    out = d / "results" / "a__s1__pca"
    t = pd.read_parquet(out / "R4.parquet"); t.loc[0, "status"] = "failed: boom"; t.to_parquet(out / "R4.parquet")
    (out / "DONE.json").write_text("{}")
    (d / "state").mkdir()
    (d / "campaign.yaml").write_text(yaml.safe_dump(cp.CAMPAIGN_DEFAULTS))
    cp.main(["retry", "camp"])
    assert not (out / "R4.parquet").exists() and (out / "R2.parquet").exists() and not (out / "DONE.json").exists()
    assert (out / "failed_attempts" / "0" / "R4.parquet").exists()
    assert (out / "failed_attempts" / "0" / "R4_predictions.npz").exists()


def test_accepted_commits_pass_the_one_commit_check(tmp_path):
    d = _campaign(tmp_path)
    p = d / "results" / "a__s1__pca" / "R2.parquet"
    t = pd.read_parquet(p)
    t["git_commit"] = "98e64fd"
    t.loc[t.index[: len(t) // 2], "git_commit"] = "3a280f4"
    t.to_parquet(p)
    for q in (d / "results").glob("*/R*.parquet"):
        if q != p:
            u = pd.read_parquet(q)
            u["git_commit"] = "98e64fd"
            u.to_parquet(q)
    data = assemble.load(d)
    args = (data["rows"], data["tasks"], data["cfg"])
    assert (assemble.check(*args)["inconsistent"].check == "one code commit").any()
    assert not len(assemble.check(*args, accept_commits=("98e64fd", "3a280f4"))["inconsistent"])
    assert (assemble.check(*args, accept_commits=("98e64fd",))["inconsistent"].check == "one code commit").any()
