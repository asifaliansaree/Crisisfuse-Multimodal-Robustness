"""Join cached embeddings to dataset rows by ID, never by position."""
import numpy as np
import pandas as pd

from .data import CACHE, ROOT


def lookup(name, ids):
    z = np.load(CACHE / f"{name}.npz")
    pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"])
    if not pos.index.is_unique:
        raise ValueError(f"{name}: duplicate ids")
    return z["X"][pos.loc[list(ids)].to_numpy()]


def load_table():
    d = pd.read_csv(ROOT / "data/processed/dataset.csv", dtype={"tweet_id": str, "image_id": str}, keep_default_na=False)
    d["y"] = pd.to_numeric(d.y)
    d["agreed"] = d.agreed.astype(str) == "True"
    d["image_dup_in_train"] = d.image_dup_in_train.astype(str) == "True"
    return d[d.image_status == "ok"].reset_index(drop=True)


class Split:
    """Aligned features and labels for one partition."""

    def __init__(self, d, target="y"):
        self.d, self.y, self.groups = d, d[target].to_numpy().astype(int), d.tweet_id.to_numpy()
        self.T, self.I = lookup("text_mpnet", d.tweet_id), lookup("image_dinov2", d.image_id)
        self.text = d.clean_text.tolist()

    @property
    def H(self):
        return lookup("image_hsv", self.d.image_id)

    def __len__(self):
        return len(self.y)


def duplicate_groups(d, max_distance=4):
    """Group rows that share a tweet or a near-duplicate image (perceptual hash distance <= 4)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    bits = np.array([[(int(h, 16) >> k) & 1 for k in range(64)] for h in d.phash], dtype=np.float32)
    a, b = np.nonzero(bits @ (1 - bits).T + (1 - bits) @ bits.T <= max_distance)
    code = d.tweet_id.astype("category").cat.codes.to_numpy()
    first = pd.Series(np.arange(len(d))).groupby(code).transform("first").to_numpy()
    a, b = np.r_[a, np.arange(len(d))], np.r_[b, first]
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(d),) * 2), directed=False)[1]
