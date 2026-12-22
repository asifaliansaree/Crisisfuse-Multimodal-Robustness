"""Supporting experiments. None of these changes a model choice in run_experiments.py.

Run one part with: run_extensions.py cv | loeo | or_target | nonlinear
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import CFG, RESULTS  # noqa: E402
from crisisfuse.evaluation import bootstrap_macro_f1, compare, macro_f1  # noqa: E402
from crisisfuse.features import Split, duplicate_groups, load_table  # noqa: E402
from crisisfuse.fusion import concat, late, tune_late_weight  # noqa: E402
from crisisfuse.models import make_lr, proba, tune_lr  # noqa: E402

N_BOOT, SEED = CFG["bootstrap_samples"], CFG["seed"]


def view(s, k):
    return {"T1": s.T, "I1": s.I}.get(k) if k != "E1" else concat(s.T, s.I)


def trio(tr, dev, te):
    """Tune T1, I1, E1 and L1 on dev, return test probabilities."""
    r = {k: tune_lr(view(tr, k), tr.y, view(dev, k), dev.y) for k in ("T1", "I1", "E1")}
    w, _ = tune_late_weight(dev.y, *(proba(r[k]["model"], view(dev, k)) for k in ("T1", "I1")))
    p = {k: proba(r[k]["model"], view(te, k)) for k in r}
    p["L1"] = late(p["T1"], p["I1"], w)
    return p, w


def diffs(y, p, groups):
    b = bootstrap_macro_f1(y, p, groups, N_BOOT, SEED)
    return pd.DataFrame([{"a": a, "b": c, "f1_a": macro_f1(y, p[a]), "f1_b": macro_f1(y, p[c]), **compare(y, p[a], p[c], b[a], b[c])}
                         for a, c in (("E1", "T1"), ("E1", "I1"), ("L1", "T1"), ("L1", "I1"), ("E1", "L1"), ("I1", "T1"))])


def cv(d):
    """Tweet- and near-duplicate-grouped 5-fold CV inside the official training partition, with dev-chosen settings."""
    s = Split(d[d.agreed & (d.split == "train")])
    s.groups = duplicate_groups(s.d)  # stricter than tweet_id: near-duplicate images stay in one fold
    print("groups", len(set(s.groups)), "largest", np.bincount(s.groups).max(), "tweets", s.d.tweet_id.nunique())
    info = pd.read_csv(RESULTS / "tables/main_results.csv").set_index("id").params.map(json.loads)
    w, oof, fold = info["L1"]["w_text"], {k: np.zeros(len(s)) for k in ("T1", "I1", "E1")}, np.zeros(len(s), int)
    for f, (a, b) in enumerate(StratifiedGroupKFold(CFG["cv_folds"], shuffle=True, random_state=SEED).split(s.T, s.y, s.groups)):
        assert not set(s.groups[a]) & set(s.groups[b])
        fold[b] = f
        for k in oof:
            oof[k][b] = proba(make_lr(**info[k]).fit(view(s, k)[a], s.y[a]), view(s, k)[b])
    oof["L1"] = late(oof["T1"], oof["I1"], w)
    pd.DataFrame([{"fold": f, **{k: macro_f1(s.y[fold == f], p[fold == f]) for k, p in oof.items()}} for f in range(CFG["cv_folds"])]).to_csv(
        RESULTS / "tables/cv_folds.csv", index=False)
    return diffs(s.y, oof, s.groups)


def loeo(d):
    """Leave one event out: the held-out event is absent from training and tuning."""
    d, rows = d[d.agreed], []
    for ev in sorted(d.event.unique()):
        o = d[d.event != ev]
        te = Split(d[d.event == ev])
        p, w = trio(Split(o[o.split == "train"]), Split(o[o.split == "dev"]), te)
        b = bootstrap_macro_f1(te.y, p, te.groups, N_BOOT, SEED)
        bu = max(("T1", "I1"), key=lambda k: macro_f1(te.y, p[k]))
        for f in ("E1", "L1"):
            c = compare(te.y, p[f], p[bu], b[f], b[bu])
            rows.append({"event": ev, "n": len(te), "informative_rate": te.y.mean(), **{k: macro_f1(te.y, v) for k, v in p.items()},
                         "fusion": f, "best_unimodal_on_event": bu, "gain": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"]})
    return pd.DataFrame(rows)


def or_target(d):
    """All rows; positive when the text OR the image was labelled informative."""
    tr, dev, te = (Split(d[d.split == s], "y_or") for s in ("train", "dev", "test"))
    p, _ = trio(tr, dev, te)
    r = diffs(te.y, p, te.groups)
    dis = ~te.d.agreed.to_numpy()
    print("test rows", len(te), "disagreement rows", dis.sum(), "positive rate", te.y.mean())
    return r


def nonlinear(d):
    """Can a small network find interactions that the linear model cannot?"""
    d = d[d.agreed]
    tr, dev, te = (Split(d[d.split == s]) for s in ("train", "dev", "test"))
    rows = []
    for k in ("T1", "I1", "E1"):
        best = None
        for hidden in (64, 256):
            for alpha in (1.0, 10.0):
                ms = [make_pipeline(StandardScaler(), MLPClassifier((hidden,), alpha=alpha, learning_rate_init=1e-3, batch_size=256,
                                                                   max_iter=12, random_state=s)).fit(view(tr, k), tr.y) for s in range(3)]
                sc = np.mean([macro_f1(dev.y, proba(m, view(dev, k))) for m in ms])
                if best is None or sc > best[0]:
                    best = (sc, hidden, alpha, ms)
        t = [macro_f1(te.y, proba(m, view(te, k))) for m in best[3]]
        rows.append({"input": k, "hidden": best[1], "alpha": best[2], "dev_macro_f1": best[0], "test_macro_f1_mean": np.mean(t),
                     "test_macro_f1_sd": np.std(t, ddof=1), "seeds": 3})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", message=".*Maximum iterations.*")
    part = sys.argv[1]
    out = {"cv": cv, "loeo": loeo, "or_target": or_target, "nonlinear": nonlinear}[part](load_table())
    out.to_csv(RESULTS / f"tables/{part}.csv", index=False)
    print(part, "\n", out.round(4).to_string())
