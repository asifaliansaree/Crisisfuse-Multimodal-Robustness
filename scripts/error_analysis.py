"""Where fusion goes wrong: the held-out wildfire failure and errors by event on the test set."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import RESULTS  # noqa: E402
from crisisfuse.evaluation import macro_f1, metrics  # noqa: E402
from crisisfuse.features import Split, load_table  # noqa: E402
from crisisfuse.models import proba, tune_lr  # noqa: E402

d = load_table()
d = d[d.agreed]
EV = "california_wildfires"
o = d[d.event != EV]
tr, dev, te = Split(o[o.split == "train"]), Split(o[o.split == "dev"]), Split(d[d.event == EV])
out = {"event": EV}
for k in ("T", "I"):
    r = tune_lr(getattr(tr, k), tr.y, getattr(dev, k), dev.y)
    p = proba(r["model"], getattr(te, k))
    m = metrics(te.y, p)
    out[k] = {x: m[x] for x in ("macro_f1", "roc_auc", "recall_inf", "recall_not")}
    out[k]["mean_probability_informative"] = float(p[te.y == 1].mean())
    # Oracle threshold: uses test labels, so it is a diagnosis and never a result
    out[k]["macro_f1_at_oracle_threshold"] = max(macro_f1(te.y, (p >= c).astype(float)) for c in np.linspace(.02, .98, 97))

fire = lambda x: x.clean_text.str.contains("fire", case=False).mean()  # noqa: E731
out["share_of_tweets_mentioning_fire"] = {"wildfires": fire(d[d.event == EV]), "other_events_informative": fire(o[o.y == 1]),
                                          "other_events_not_informative": fire(o[o.y == 0])}
p = pd.read_csv(RESULTS / "tables/test_predictions.csv")
by = pd.DataFrame([{"event": e, "n": len(g), **{k: macro_f1(g.y, g[k]) for k in ("T1", "I1", "E1", "L1", "D1")}} for e, g in p.groupby("event")])
by.to_csv(RESULTS / "tables/test_by_event.csv", index=False)
right = {k: (p[k] >= .5) == p.y for k in ("T1", "I1", "L1")}
out["test_outcomes"] = {"both_right": int((right["T1"] & right["I1"]).sum()), "only_text_right": int((right["T1"] & ~right["I1"]).sum()),
                        "only_image_right": int((~right["T1"] & right["I1"]).sum()), "both_wrong": int((~right["T1"] & ~right["I1"]).sum()),
                        "late_fusion_right_when_only_text_right": int((right["T1"] & ~right["I1"] & right["L1"]).sum()),
                        "late_fusion_right_when_only_image_right": int((~right["T1"] & right["I1"] & right["L1"]).sum())}
(RESULTS / "metrics/error_analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
print(by.round(3).to_string())
