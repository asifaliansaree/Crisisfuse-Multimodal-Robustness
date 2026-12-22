"""Train and evaluate every configuration on the agreed-label official split.

Models are selected on dev. Test is scored once, after all choices are fixed.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import CACHE, CFG, RESULTS  # noqa: E402
from crisisfuse.evaluation import bootstrap_macro_f1, compare, holm, macro_f1, metrics  # noqa: E402
from crisisfuse.features import Split, load_table  # noqa: E402
from crisisfuse.fusion import (cascade, concat, late, late_with_fallback, mean_fill, missing_masks,  # noqa: E402
                               shuffled_partner, tune_cascade, tune_late_weight)
from crisisfuse.models import DropoutFusion, make_lr, proba, tune_lr  # noqa: E402

d = load_table()
d = d[d.agreed]
tr, dev, te = (Split(d[d.split == s]) for s in ("train", "dev", "test"))
print("rows", len(tr), len(dev), len(te), flush=True)
P, DEV, INFO, MODELS = {}, {}, {}, {}


def add(name, method, dim, dev_p, test_p, params=None, train_s=None):
    DEV[name], P[name] = dev_p, test_p
    INFO[name] = {"method": method, "dim": dim, "dev_macro_f1": macro_f1(dev.y, dev_p),
                  "params": json.dumps(params or {}), "tuning_seconds": train_s}
    print(f"{name:10s} dev={INFO[name]['dev_macro_f1']:.4f} {params} {train_s or 0:.0f}s", flush=True)


def fit(name, method, Xtr, Xdev, Xte, scale=True, pca=None, dim=None):
    t = time.perf_counter()
    r = tune_lr(Xtr, tr.y, Xdev, dev.y, scale, pca)
    MODELS[name] = r["model"]
    add(name, method, dim or pca or Xtr.shape[1], proba(r["model"], Xdev), proba(r["model"], Xte), r["params"],
        time.perf_counter() - t)
    return r


# Baselines
maj = float(tr.y.mean() >= .5)
add("B0", "Majority class", 0, np.full(len(dev), maj), np.full(len(te), maj))
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True, stop_words="english")
A = vec.fit_transform(tr.text)
fit("T0", "TF-IDF + LR", A, vec.transform(dev.text), vec.transform(te.text), scale=False)
MODELS["tfidf"] = vec
fit("I0", "HSV histogram + LR", tr.H, dev.H, te.H)

# Unimodal and fusion
fit("T1", "MPNet + LR", tr.T, dev.T, te.T)
fit("I1", "DINOv2 + LR", tr.I, dev.I, te.I)
e1 = fit("E1", "Early fusion + LR", concat(tr.T, tr.I), concat(dev.T, dev.I), concat(te.T, te.I))
add("L0", "Late fusion, simple average", 1536, late(DEV["T1"], DEV["I1"]), late(P["T1"], P["I1"]), {"w_text": .5})
w, _ = tune_late_weight(dev.y, DEV["T1"], DEV["I1"])
add("L1", "Late fusion, dev-weighted", 1536, late(DEV["T1"], DEV["I1"], w), late(P["T1"], P["I1"], w), {"w_text": w})
for k in CFG["pca_dims"]:
    fit(f"P{k}", f"Early fusion + PCA-{k} + LR", concat(tr.T, tr.I), concat(dev.T, dev.I), concat(te.T, te.I), pca=k)

# Modality dropout, selected on the mean of three dev conditions
t, best = time.perf_counter(), None
no, yes = np.zeros(len(dev), bool), np.ones(len(dev), bool)
for rate in CFG["dropout_rates"]:
    for C in CFG["C_grid"][:4]:
        for cw in CFG["class_weights"]:
            m = DropoutFusion(C, cw, rate, 0).fit(tr.T, tr.I, tr.y)
            s = np.mean([macro_f1(dev.y, m.predict(dev.T, dev.I, a, b)) for a, b in ((no, no), (yes, no), (no, yes))])
            if best is None or s > best[0]:
                best = (s, C, cw, rate)
_, C, cw, rate = best
drop = [DropoutFusion(C, cw, rate, s).fit(tr.T, tr.I, tr.y) for s in CFG["dropout_seeds"]]
MODELS["D1"] = drop[0]
add("D1", "Early fusion + modality dropout", 1538, drop[0].predict(dev.T, dev.I), drop[0].predict(te.T, te.I),
    {"C": C, "class_weight": cw, "rate": rate}, time.perf_counter() - t)

# Cascade
tau, share = tune_cascade(dev.y, DEV["T1"], DEV["I1"], w)
cd, _ = cascade(DEV["T1"], DEV["I1"], w, tau)
ct, ask = cascade(P["T1"], P["I1"], w, tau)
add("K1", "Cascade: text, then late fusion if unsure", 1536, cd, ct,
    {"tau": tau, "dev_image_calls": share, "test_image_calls": float(ask.mean())})

# Shuffled controls: C and class weight fixed to E1's choice
sh = {"retrained": [], "test_only": [], "test_only_same_class": []}
par = e1["params"]
for s in range(CFG["shuffle_seeds"]):
    a, b = shuffled_partner(tr.groups, s), shuffled_partner(te.groups, 100 + s)
    sh["retrained"].append(proba(make_lr(**par).fit(concat(tr.T, tr.I[a]), tr.y), concat(te.T, te.I[b])))
    sh["test_only"].append(proba(e1["model"], concat(te.T, te.I[b])))
    c = shuffled_partner(te.groups, 200 + s, labels=te.y)
    sh["test_only_same_class"].append(proba(e1["model"], concat(te.T, te.I[c])))
P["N1"] = sh["retrained"][0]
INFO["N1"] = {"method": "Early fusion, shuffled images (retrained)", "dim": 1536, "dev_macro_f1": np.nan,
              "params": json.dumps(par), "tuning_seconds": None}
shuffle = {k: {"macro_f1_mean": float(np.mean([macro_f1(te.y, p) for p in v])),
               "macro_f1_sd": float(np.std([macro_f1(te.y, p) for p in v], ddof=1)), "seeds": len(v)} for k, v in sh.items()}
print("shuffle", shuffle, flush=True)

# Test metrics with shared tweet-level resamples
B = bootstrap_macro_f1(te.y, P, te.groups, CFG["bootstrap_samples"], CFG["seed"])
rows = []
for k in P:
    lo, hi = np.percentile(B[k], [2.5, 97.5])
    rows.append({"id": k, **INFO[k], **metrics(te.y, P[k]), "ci_low": lo, "ci_high": hi})
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "tables/main_results.csv", index=False)

best_uni = max(("T1", "I1"), key=lambda k: INFO[k]["dev_macro_f1"])
cand = max(("E1", "L1"), key=lambda k: INFO[k]["dev_macro_f1"])
pairs = [("RQ1 fusion vs best unimodal", cand, best_uni), ("RQ3 early vs late", "E1", "L1"),
         ("Gate 2 real vs shuffled images", "E1", "N1")]
extra = [("image vs text", "I1", "T1"), ("early vs text", "E1", "T1"), ("early vs image", "E1", "I1"),
         ("late vs text", "L1", "T1"), ("late vs image", "L1", "I1"), ("weighted vs simple late", "L1", "L0"),
         ("dropout vs early", "D1", "E1"), ("cascade vs late", "K1", "L1"), ("cascade vs text", "K1", "T1"),
         ("PCA-128 vs early", "P128", "E1"), ("dropout vs best unimodal", "D1", best_uni)]
cmp = pd.DataFrame([{"comparison": n, "a": a, "b": b, "confirmatory": i < len(pairs),
                     **compare(te.y, P[a], P[b], B[a], B[b])} for i, (n, a, b) in enumerate(pairs + extra)])
for c in ("bootstrap", "mcnemar"):
    cmp.loc[cmp.confirmatory, f"p_{c}_holm"] = holm(cmp[cmp.confirmatory][f"p_{c}"])
cmp.to_csv(RESULTS / "tables/comparisons.csv", index=False)

# Missing modality: the same masks for every method
n, out = len(te), []
masks = missing_masks(n, CFG["missing_rates"], CFG["mask_seeds"])
mT, mI, nil = tr.T.mean(0), tr.I.mean(0), np.zeros(n, bool)
for which in ("text", "image"):
    for (r, s), m in masks.items():
        a, b = (m, nil) if which == "text" else (nil, m)
        Tm, Im = mean_fill(te.T, a, mT), mean_fill(te.I, b, mI)
        lone = "I1" if which == "text" else "T1"
        preds = {"E1 mean-fill": proba(e1["model"], concat(Tm, Im)),
                 "E1 + routing": np.where(m, P[lone], P["E1"]),
                 "L1 fallback": late_with_fallback(P["T1"], P["I1"], w, a, b),
                 "D1 dropout": drop[0].predict(te.T, te.I, a, b),
                 "Surviving modality only": P[lone],
                 "Lost modality only": np.where(m, maj, P["T1" if which == "text" else "I1"])}
        out += [{"missing": which, "rate": r, "seed": s, "method": k, "macro_f1": macro_f1(te.y, p),
                 "recall_inf": float((p[te.y == 1] >= .5).mean()), "recall_not": float((p[te.y == 0] < .5).mean())}
                for k, p in preds.items()]
mm = pd.DataFrame(out)
mm.to_csv(RESULTS / "tables/missing_modality_raw.csv", index=False)
full = mm[mm.rate == 0].groupby(["missing", "method"]).macro_f1.mean()
g = mm.groupby(["missing", "method", "rate"]).agg(macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"),
                                                 recall_inf=("recall_inf", "mean"), recall_not=("recall_not", "mean")).reset_index()
g["degradation"] = [full[a, b] - v for a, b, v in zip(g.missing, g.method, g.macro_f1)]
ref = {"text": macro_f1(te.y, P["I1"]), "image": macro_f1(te.y, P["T1"])}
g["regret"] = g.missing.map(ref) - g.macro_f1
g.to_csv(RESULTS / "tables/missing_modality.csv", index=False)

# Regret at 100% missing, with paired intervals
allm, reg = np.ones(n, bool), []
for which, lone in (("text", "I1"), ("image", "T1")):
    a, b = (allm, nil) if which == "text" else (nil, allm)
    q = {"E1 mean-fill": proba(e1["model"], concat(mean_fill(te.T, a, mT), mean_fill(te.I, b, mI))),
         "L1 fallback": late_with_fallback(P["T1"], P["I1"], w, a, b), "lone": P[lone]}
    q |= {f"D1 dropout s{i}": m.predict(te.T, te.I, a, b) for i, m in enumerate(drop)}
    bb = bootstrap_macro_f1(te.y, q, te.groups, CFG["bootstrap_samples"], CFG["seed"])
    for k in q:
        if k != "lone":
            c = compare(te.y, q["lone"], q[k], bb["lone"], bb[k])
            reg.append({"missing": which, "method": k, "regret": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"]})
pd.DataFrame(reg).to_csv(RESULTS / "tables/regret_100.csv", index=False)

# Is performance inflated by images whose near-duplicate is in train?
keep = ~te.d.image_dup_in_train.to_numpy()
nodup = {k: macro_f1(te.y[keep], P[k][keep]) for k in ("T1", "I1", "E1", "L1")}

(RESULTS / "metrics/summary.json").write_text(json.dumps({
    "rows": {"train": len(tr), "dev": len(dev), "test": len(te)}, "fusion_candidate": cand, "best_unimodal": best_uni,
    "late_weight_text": w, "cascade_tau": tau, "cascade_test_image_calls": float(ask.mean()), "shuffle": shuffle,
    "dropout_full_input_macro_f1_by_seed": [macro_f1(te.y, m.predict(te.T, te.I)) for m in drop],
    "test_without_near_duplicate_images": {"rows": int(keep.sum()), **nodup}}, indent=2))
pd.DataFrame({"tweet_id": te.groups, "image_id": te.d.image_id, "event": te.d.event, "y": te.y, **P}).to_csv(
    RESULTS / "tables/test_predictions.csv", index=False, float_format="%.6f")
with open(CACHE / "models.pkl", "wb") as f:
    pickle.dump({"models": MODELS, "w": w, "tau": tau, "best_params": {k: v["params"] for k, v in INFO.items()}}, f)
print(res[["id", "dim", "dev_macro_f1", "macro_f1", "ci_low", "ci_high", "accuracy", "roc_auc", "recall_inf", "recall_not"]].round(4).to_string())
print(cmp.round(4).to_string())
print(pd.DataFrame(reg).round(4).to_string())
