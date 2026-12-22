"""Classifiers. Every configuration gets the same family and the same tuning budget."""
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CFG
from .evaluation import macro_f1

# scikit-learn 1.10 announces a rename of `C`; the version is pinned in requirements.txt.
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


def make_lr(C, class_weight, scale=True, pca=None):
    steps = [StandardScaler()] if scale else []
    if pca:
        steps.append(PCA(pca, random_state=CFG["seed"]))
    return make_pipeline(*steps, LogisticRegression(C=C, class_weight=class_weight, max_iter=3000))


def tune_lr(Xtr, ytr, Xdev, ydev, scale=True, pca=None):
    """Fit the grid on train and keep the model with the best dev macro-F1."""
    best = None
    for C in CFG["C_grid"]:
        for cw in CFG["class_weights"]:
            m = make_lr(C, cw, scale, pca).fit(Xtr, ytr)
            s = macro_f1(ydev, proba(m, Xdev))
            if best is None or s > best[0] + 1e-12:
                best = (s, m, {"C": C, "class_weight": cw})
    return {"dev_macro_f1": best[0], "model": best[1], "params": best[2]}


def proba(model, X):
    return model.predict_proba(X)[:, 1]


class DropoutFusion:
    """Early fusion trained on copies of the data with one modality randomly removed.

    A removed block becomes zero after scaling (the training mean) and two extra 0/1
    inputs tell the classifier which modality is missing: 768 + 768 + 2 = 1538 inputs.
    """

    def __init__(self, C, class_weight, rate, seed):
        self.clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=3000)
        self.rate, self.seed = rate, seed

    @staticmethod
    def augment(Zt, Zi, rate, copies, seed):
        rng = np.random.default_rng(seed)
        parts = [DropoutFusion.stack(Zt, Zi, None, None)]
        for _ in range(copies):
            u = rng.random(len(Zt))
            parts.append(DropoutFusion.stack(Zt, Zi, u < rate, (u >= rate) & (u < 2 * rate)))
        return np.vstack(parts)

    @staticmethod
    def stack(Zt, Zi, miss_t, miss_i):
        n = len(Zt)
        mt = np.zeros(n, bool) if miss_t is None else np.asarray(miss_t, bool)
        mi = np.zeros(n, bool) if miss_i is None else np.asarray(miss_i, bool)
        return np.hstack([np.where(mt[:, None], 0, Zt), np.where(mi[:, None], 0, Zi),
                          mt[:, None], mi[:, None]]).astype(np.float32)

    def fit(self, Xt, Xi, y):
        self.st, self.si = StandardScaler().fit(Xt), StandardScaler().fit(Xi)
        k = CFG["dropout_copies"]
        X = self.augment(self.st.transform(Xt), self.si.transform(Xi), self.rate, k, self.seed)
        self.clf.fit(X, np.tile(y, k + 1))
        return self

    def predict(self, Xt, Xi, miss_t=None, miss_i=None):
        X = self.stack(self.st.transform(Xt), self.si.transform(Xi), miss_t, miss_i)
        return self.clf.predict_proba(X)[:, 1]
