"""Audit labels, splits, duplicates and image files. Writes results/metrics/audit.json."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import RAW, RESULTS, ROOT, load_dataset, load_split_membership  # noqa: E402
from crisisfuse.preprocessing import clean_text, load_image  # noqa: E402

HAMMING = 4


def inspect(rel):
    p = RAW / rel
    if not p.exists():
        return "missing", None, 0, 0
    try:
        im = load_image(p)
        return "ok", int(str(imagehash.phash(im)), 16), *im.size
    except Exception as e:
        return f"corrupt:{type(e).__name__}", None, 0, 0


df = load_dataset()
sp = load_split_membership()
a = {"rows": len(df), "unique_tweets": df.tweet_id.nunique(), "unique_images": df.image_id.nunique(),
     "events": df.event.nunique(), "tweets_with_multiple_images": int((df.groupby("tweet_id").size() > 1).sum()),
     "rows_without_split": int(df.split.isna().sum()),
     "text_label": df.text_info.value_counts().to_dict(), "image_label": df.image_info.value_counts().to_dict(),
     "agreed_rows": int(df.agreed.sum()), "agreed_tweets": int(df[df.agreed].tweet_id.nunique()),
     "agreed_label": df[df.agreed].text_info.value_counts().to_dict(),
     "text_yes_image_no": int(((df.y_text == 1) & (df.y_image == 0)).sum()),
     "text_no_image_yes": int(((df.y_text == 0) & (df.y_image == 1)).sum()),
     "or_target_positive_rate": float(df.y_or.mean()),
     "agreed_by_split": {k: v.value_counts().to_dict() for k, v in df[df.agreed].groupby("split").text_info},
     "agreed_by_event": {k: v.value_counts().to_dict() for k, v in df[df.agreed].groupby("event").text_info},
     "rows_by_split": df.split.value_counts().to_dict()}

g = sp.merge(df[["image_id", "text_info", "image_info", "agreed"]], on="image_id", how="left")
dis = g[g.agreed == False]  # noqa: E712
a["json_label_on_disagreements"] = {"rows": len(dis), "matches_text": float((dis.json_label == dis.text_info).mean()),
                                    "matches_image": float((dis.json_label == dis.image_info).mean())}
a["json_label_on_agreements_matches"] = float((g[g.agreed == True].pipe(lambda d: d.json_label == d.text_info)).mean())  # noqa: E712
ids = {s: set(df[df.split == s].tweet_id) for s in ("train", "dev", "test")}
a["tweet_overlap"] = {f"{p}-{q}": len(ids[p] & ids[q]) for p, q in (("train", "dev"), ("train", "test"), ("dev", "test"))}

df["clean_text"] = df.tweet_text.map(clean_text)
a["empty_clean_text"] = int((df.clean_text == "").sum())
a["mojibake_tweets"] = int(df.drop_duplicates("tweet_id").tweet_text.str.contains("â€|Ã|ðŸ").sum())
a["nan_in_model_fields"] = int(df[["tweet_id", "image_id", "tweet_text", "image_path", "text_info", "image_info"]].isna().sum().sum())

ag = df[df.agreed]
u = ag.drop_duplicates("tweet_id")
tr, te = u[u.split == "train"], u[u.split == "test"]
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit(tr.clean_text)
m = (vec.transform(te.clean_text) @ vec.transform(tr.clean_text).T).max(axis=1).toarray().ravel()
a["test_tweets_near_duplicate_text_in_train"] = {f">={c}": int((m >= c).sum()) for c in (.7, .8, .9)}

with ThreadPoolExecutor(6) as ex:
    info = list(ex.map(inspect, df.image_path))
df["image_status"], df["phash"], df["width"], df["height"] = zip(*info)
a["image_status"] = df.image_status.value_counts().to_dict()
a["median_image_size"] = [int(df[df.image_status == "ok"][c].median()) for c in ("width", "height")]


def bits(s):
    return np.array([[(int(h) >> k) & 1 for k in range(64)] for h in s], dtype=np.float32)


ok = df[(df.image_status == "ok") & df.agreed]
trn = ok[ok.split == "train"]
B = bits(trn.phash)
near = {}
for s in ("dev", "test"):
    q = ok[ok.split == s]
    Q = bits(q.phash)
    dist = Q @ (1 - B).T + (1 - Q) @ B.T
    hit = dist.min(axis=1) <= HAMMING
    j = dist.argmin(axis=1)
    near[s] = {"rows": len(q), "near_duplicate_image_in_train": int(hit.sum()),
               "of_which_same_label": int((hit & (trn.y.values[j] == q.y.values)).sum())}
    df.loc[q.index, "image_dup_in_train"] = hit
a["near_duplicate_images_phash_le_4"] = near

(ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
df["phash"] = df.phash.map(lambda h: "" if h is None or pd.isna(h) else f"{int(h):016x}")
df.to_csv(ROOT / "data/processed/dataset.csv", index=False)
(RESULTS / "metrics/audit.json").write_text(json.dumps(a, indent=2, default=float))
print(json.dumps(a, indent=1, default=float))
