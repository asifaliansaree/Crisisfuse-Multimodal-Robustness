"""Metrics and paired statistical tests."""
import numpy as np
from scipy.stats import binom
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)


def macro_f1(y, p):
    return f1_score(y, np.asarray(p) >= 0.5, average="macro")


def metrics(y, p):
    """All metrics from the probability of `informative`, thresholded at 0.5."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or len(y) != len(p):
        raise ValueError("predictions must be finite and aligned with labels")
    h = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, h, labels=[0, 1], average=None, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    return {"macro_f1": f1.mean(), "accuracy": accuracy_score(y, h),
            "balanced_accuracy": balanced_accuracy_score(y, h),
            "weighted_f1": f1_score(y, h, average="weighted"),
            "roc_auc": roc_auc_score(y, p) if np.ptp(p) > 0 else float("nan"), "brier": brier_score_loss(y, p),
            "precision_inf": pr[1], "recall_inf": rc[1], "f1_inf": f1[1],
            "precision_not": pr[0], "recall_not": rc[0], "f1_not": f1[0],
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _weights(groups, n_boot, seed):
    """Bootstrap weights: whole tweets are drawn with replacement."""
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    k = g.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, k, k), minlength=k)[g].astype(np.float64)


def bootstrap_macro_f1(y, preds, groups, n_boot=2000, seed=42):
    """Macro-F1 of every model on the same resamples. Returns {name: array(n_boot)}."""
    y = np.asarray(y).astype(int)
    hard = {k: (np.asarray(p) >= 0.5).astype(int) for k, p in preds.items()}
    out = {k: np.empty(n_boot) for k in preds}
    for b, w in enumerate(_weights(groups, n_boot, seed)):
        for k, h in hard.items():
            tn, fp, fn, tp = np.bincount(2 * y + h, weights=w, minlength=4)
            out[k][b] = (2 * tp / max(2 * tp + fp + fn, 1e-9) + 2 * tn / max(2 * tn + fp + fn, 1e-9)) / 2
    return out


def compare(y, a, b, boot_a, boot_b):
    """Paired comparison a - b: macro-F1 difference, 95% CI, bootstrap p and exact McNemar p."""
    y = np.asarray(y).astype(int)
    d = boot_a - boot_b
    n = len(d)
    p_boot = min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (n + 1))
    ok_a, ok_b = (np.asarray(a) >= .5) == y, (np.asarray(b) >= .5) == y
    n10, n01 = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p_mc = min(1.0, 2 * binom.cdf(min(n10, n01), n10 + n01, 0.5)) if n10 + n01 else 1.0
    return {"diff": macro_f1(y, a) - macro_f1(y, b), "ci_low": np.percentile(d, 2.5),
            "ci_high": np.percentile(d, 97.5), "p_bootstrap": p_boot,
            "only_a_correct": n10, "only_b_correct": n01, "p_mcnemar": p_mc}


def holm(pvals):
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, float)
    order, m = np.argsort(p), len(p)
    adj, run = np.empty(m), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj
