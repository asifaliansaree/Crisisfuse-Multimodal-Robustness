"""Early fusion, late fusion, missing-input handling, shuffling control and cascade."""
import numpy as np

from .data import CFG
from .evaluation import macro_f1


def concat(Xt, Xi):
    """Early fusion input: 768 text + 768 image = 1536. Scaling happens in the classifier pipeline."""
    if len(Xt) != len(Xi):
        raise ValueError("text and image rows are not aligned")
    return np.hstack([Xt, Xi])


def late(pt, pi, w=0.5):
    """w is the weight on the text model."""
    return w * pt + (1 - w) * pi


def tune_late_weight(ydev, pt, pi):
    """Best dev weight. Ties go to the weight closest to a simple average."""
    grid = np.round(np.arange(0, 1 + 1e-9, CFG["fusion_weight_step"]), 4)
    scores = [macro_f1(ydev, late(pt, pi, w)) for w in grid]
    i = max(range(len(grid)), key=lambda j: (round(scores[j], 12), -abs(grid[j] - 0.5)))
    return float(grid[i]), scores[i]


def late_with_fallback(pt, pi, w, miss_t, miss_i):
    """Use only the surviving modality when one is missing."""
    return np.where(miss_t, pi, np.where(miss_i, pt, late(pt, pi, w)))


def mean_fill(X, missing, train_mean):
    """Replace missing rows by the training mean, which is zero after standardising.

    This is ordinary early fusion's naive behaviour, not a robustness method.
    """
    return np.where(np.asarray(missing)[:, None], train_mean, X)


def missing_masks(n, rates, seeds):
    """Shared masks {(rate, seed): bool[n]}. For one seed, higher rates contain lower ones."""
    out = {}
    for s in range(seeds):
        order = np.random.default_rng(1000 + s).permutation(n)
        for r in rates:
            m = np.zeros(n, bool)
            m[order[:int(round(r * n))]] = True
            out[r, s] = m
    return out


def shuffled_partner(groups, seed, labels=None):
    """Index of another tweet's image for every row; never one from the same tweet.

    With `labels`, partners come from the same class (diagnostic only: it uses the answer).
    """
    groups, rng = np.asarray(groups), np.random.default_rng(seed)
    idx = np.empty(len(groups), int)
    strata = [np.arange(len(groups))] if labels is None else [np.flatnonzero(labels == c) for c in np.unique(labels)]
    for rows in strata:
        p = rng.permutation(rows)
        for _ in range(1000):
            clash = np.flatnonzero(groups[p] == groups[rows])
            if not len(clash):
                break
            for c in clash:
                j = rng.integers(len(rows))
                p[c], p[j] = p[j], p[c]
        else:
            raise RuntimeError("could not separate all pairs")
        idx[rows] = p
    return idx


def cascade(pt, pi, w, tau):
    """Keep the text answer when max(p, 1-p) >= tau, otherwise use late fusion."""
    ask = np.maximum(pt, 1 - pt) < tau
    return np.where(ask, late(pt, pi, w), pt), ask


def tune_cascade(ydev, pt, pi, w):
    """Lowest image use whose dev macro-F1 is within the tolerance of full late fusion."""
    target = macro_f1(ydev, late(pt, pi, w)) - CFG["cascade_tolerance"]
    for tau in np.round(np.arange(0.5, 1.0001, 0.01), 2):
        p, ask = cascade(pt, pi, w, tau)
        if macro_f1(ydev, p) >= target:
            return float(tau), float(ask.mean())
    return 1.01, 1.0
