"""The helpers of analysis/validate_rules.py (protocol section 7): known nulls, planted effects, and code that must
match the protocol."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from qfront import models
from qfront.analysis import hypotheses as hy

spec = importlib.util.spec_from_file_location("validate_rules",
                                              Path(__file__).parents[1] / "analysis" / "validate_rules.py")
vr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vr)


def test_h3_p_value_is_the_one_sided_t_test_against_the_margin():
    x = vr.h3_means(np.random.default_rng(3))
    assert np.isclose(hy.tost(pd.Series(x))["p_below_delta"], stats.ttest_1samp(x, 1.0, alternative="less").pvalue)


def test_resampling_tests_reject_a_clear_effect_and_keep_a_null():
    rng = np.random.default_rng(0)
    clear = rng.normal(-3, 1, 26)
    for f in (vr.signflip_p, vr.bootstrap_t_p):
        assert f(clear, rng) < 0.01
        assert f(-clear, rng) > 0.99


def test_noise_kinds_have_mean_zero_and_the_asked_sd():
    for kind in ("normal", "t3", "skew-right", "skew-left"):
        v = vr.draw(np.random.default_rng(1), kind, 2_000_000, 2.0)
        assert abs(v.mean()) < 0.01
        assert abs(v.std() - 2.0) < (0.15 if kind == "t3" else 0.02)


def test_verdict_bands():
    assert vr.verdict(0.056, 0.05, 4000) == "pass"
    assert vr.verdict(0.070, 0.05, 4000) == "liberal"
    assert vr.verdict(0.080, 0.05, 4000) == "fail"


def test_tables_stay_in_range_near_the_ceiling():
    Y = vr.tables(np.random.default_rng(0), nd=5, ns=2, ceiling=True)
    assert Y.shape == (5, 2, 8, 4, 6, 2) and Y.min() >= 0.5 and Y.max() <= 1.0


def test_gbt_settings_are_those_of_protocol_section_4_4(monkeypatch):
    """D8: learning rate, depth, number of trees and L2 are tuned; early stopping is inside the training subsample."""
    seen = []
    real = models.HistGradientBoostingClassifier
    monkeypatch.setattr(models, "HistGradientBoostingClassifier",
                        lambda **kw: seen.append(kw) or real(**kw))
    rng = np.random.default_rng(0)
    Z, y = rng.normal(size=(60, 3)), np.arange(60) % 2
    cfg = {"trials": 2, "svm_C": {"log10_low": -2, "log10_high": 3}, "rbf_gamma": {"log10_low": -4, "log10_high": 2}}
    models.tune_classical("gbt", Z, y, Z, y, Z, cfg, np.random.default_rng(1), 1)
    for kw in seen:
        assert {"learning_rate", "max_depth", "max_iter", "l2_regularization"} <= set(kw)
        assert kw["early_stopping"] is True and kw["validation_fraction"] == 0.1
        assert kw["class_weight"] == "balanced" and "subsample" not in kw


def test_family_is_merged_into_one_unit_and_logit_inverts():
    Y = np.random.default_rng(0).uniform(0.5, 0.9, (8, 2, 2, 2, 2, 2))
    names = ["jm1", "kc1", "a", "pc1", "b", "c", "d", "e"]
    Ym, merged = hy.merge_family(Y, names)
    assert Ym.shape[0] == 6 and merged[-1] == "software-defect family"
    assert np.allclose(Ym[-1], Y[[0, 1, 3]].mean(axis=0))
    assert np.allclose(1 / (1 + np.exp(-hy.logit_scale(Y))), Y)
    Y2, n2 = hy.merge_family(Y[:4], ["a", "b", "c", "jm1"])            # one family member: nothing to merge
    assert Y2.shape == Y[:4].shape and n2 == ["a", "b", "c", "jm1"]
