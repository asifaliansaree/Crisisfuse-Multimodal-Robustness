import inspect

import numpy as np
import pytest
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from crisisfuse import models
from crisisfuse.evaluation import bootstrap_macro_f1, compare, holm, metrics

rng = np.random.default_rng(1)
y = rng.integers(0, 2, 300)
a, b = np.clip(y * .4 + rng.random(300) * .6, 0, 1), rng.random(300)


def test_metrics_match_sklearn_and_reject_nan():
    m = metrics(y, a)
    assert np.isclose(m["macro_f1"], f1_score(y, a >= .5, average="macro"))
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 300
    with pytest.raises(ValueError):
        metrics(y, np.where(np.arange(300) == 0, np.nan, a))


def test_bootstrap_is_paired_clustered_and_reproducible():
    g = np.arange(300) // 2
    r = bootstrap_macro_f1(y, {"a": a, "a2": a, "b": b}, g, 200, 0)
    assert np.array_equal(r["a"], r["a2"]) and len(r["b"]) == 200
    assert np.array_equal(r["a"], bootstrap_macro_f1(y, {"a": a}, g, 200, 0)["a"])
    w = np.bincount(np.random.default_rng(0).integers(0, 150, 150), minlength=150)[g]
    assert np.isclose(r["a"][0], f1_score(y, a >= .5, average="macro", sample_weight=w))


def test_mcnemar_and_holm_match_statsmodels():
    r = bootstrap_macro_f1(y, {"a": a, "b": b}, np.arange(300), 100, 0)
    c = compare(y, a, b, r["a"], r["b"])
    ref = mcnemar([[0, c["only_a_correct"]], [c["only_b_correct"], 0]], exact=True).pvalue
    assert np.isclose(c["p_mcnemar"], ref)
    p = [.01, .04, .03]
    assert np.allclose(holm(p), multipletests(p, method="holm")[1])


def test_tuning_function_cannot_see_test_data():
    assert list(inspect.signature(models.tune_lr).parameters)[:4] == ["Xtr", "ytr", "Xdev", "ydev"]


def test_scaler_is_fitted_on_training_data_only():
    X = rng.normal(3, 2, (300, 4))
    m = models.tune_lr(X, y, X + 100, y)["model"]
    assert np.allclose(m[0].mean_, X.mean(0))
