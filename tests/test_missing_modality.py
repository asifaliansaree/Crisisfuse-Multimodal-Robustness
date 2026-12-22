import numpy as np
import pytest

from crisisfuse.fusion import (cascade, concat, late, late_with_fallback, mean_fill, missing_masks, shuffled_partner,
                               tune_late_weight)
from crisisfuse.models import DropoutFusion

rng = np.random.default_rng(0)


def test_masks_have_exact_rate_are_nested_and_reproducible():
    a, b = missing_masks(200, [0, .25, .5, 1], 3), missing_masks(200, [0, .25, .5, 1], 3)
    for (r, s), m in a.items():
        assert m.sum() == round(200 * r) and np.array_equal(m, b[r, s])
    assert (a[.25, 0] <= a[.5, 0]).all() and not np.array_equal(a[.5, 0], a[.5, 1])


def test_fallback_uses_only_the_surviving_modality():
    pt, pi = rng.random(10), rng.random(10)
    no, yes = np.zeros(10, bool), np.ones(10, bool)
    assert np.array_equal(late_with_fallback(pt, pi, .7, yes, no), pi)
    assert np.array_equal(late_with_fallback(pt, pi, .7, no, yes), pt)
    np.testing.assert_allclose(late_with_fallback(pt, pi, .7, no, no), late(pt, pi, .7))


def test_mean_fill_touches_only_missing_rows():
    X = rng.random((4, 3))
    out = mean_fill(X, [True, False, False, True], X.mean(0))
    assert np.array_equal(out[1:3], X[1:3]) and np.allclose(out[0], X.mean(0))


def test_dropout_model_ignores_the_missing_block():
    Xt, Xi = rng.normal(size=(200, 5)), rng.normal(size=(200, 5))
    y = (Xt[:, 0] + Xi[:, 0] > 0).astype(int)
    m = DropoutFusion(1.0, None, .2, 0).fit(Xt, Xi, y)
    gone = np.ones(200, bool)
    assert np.allclose(m.predict(Xt, Xi, None, gone), m.predict(Xt, rng.normal(size=Xi.shape), None, gone))
    assert np.array_equal(m.predict(Xt, Xi), DropoutFusion(1.0, None, .2, 0).fit(Xt, Xi, y).predict(Xt, Xi))
    Z = DropoutFusion.augment(Xt, Xi, .3, 3, 0)
    assert Z.shape == (800, 12) and not ((Z[:, -1] == 1) & (Z[:, -2] == 1)).any()


def test_shuffle_never_keeps_a_tweets_own_image():
    g = np.repeat(np.arange(100), 3)
    p = shuffled_partner(g, 0)
    assert (g[p] != g).all() and np.array_equal(np.sort(p), np.arange(300))
    y = np.arange(300) % 2
    q = shuffled_partner(g, 0, labels=y)
    assert (y[q] == y).all() and (g[q] != g).all()


def test_concat_dimension_and_alignment_check():
    assert concat(np.zeros((2, 768)), np.zeros((2, 768))).shape == (2, 1536)
    with pytest.raises(ValueError):
        concat(np.zeros((2, 3)), np.zeros((3, 3)))


def test_cascade_and_weight_tuning():
    pt, pi = np.array([.99, .55]), np.array([.1, .1])
    p, ask = cascade(pt, pi, .5, .9)
    assert ask.tolist() == [False, True] and p[0] == .99 and np.isclose(p[1], .325)
    y = np.array([0, 1] * 20)
    assert tune_late_weight(y, y.astype(float), np.full(40, .5))[1] == 1.0
