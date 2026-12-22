"""Load CrisisMMD annotations, attach the official split and build the targets."""
import csv
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW, CACHE, RESULTS = ROOT / "data/raw", ROOT / "data/cache", ROOT / "results"
CFG = yaml.safe_load((ROOT / "configs/baseline.yaml").read_text())

LABELS = {"not_informative": 0, "informative": 1}
# Annotations made by humans after the fact. Never use these as model inputs.
FORBIDDEN_FEATURES = ["text_info", "image_info", "text_info_conf", "image_info_conf", "text_human",
                      "text_human_conf", "image_human", "image_human_conf", "image_damage",
                      "image_damage_conf", "event"]


def load_annotations():
    """One row per tweet-image pair, with separate text and image labels."""
    frames = []
    for f in sorted((RAW / "files_individual_events").glob("*.tsv")):
        d = pd.read_csv(f, sep="\t", dtype=str, quoting=csv.QUOTE_NONE)
        frames.append(d.assign(event=f.name.replace("_final_data.tsv", "")))
    df = pd.concat(frames, ignore_index=True)
    df["image_path"] = df.image_path.str.strip()
    return df


def load_split_membership():
    """Official split per image. The JSON `label` field is returned only for the audit."""
    rows = []
    for split in ("train", "dev", "test"):
        for r in json.loads((RAW / f"informative/{split}.json").read_text(encoding="utf-8")):
            rows.append({"image_id": str(r["image_id"]), "json_tweet_id": str(r["tweet_id"]),
                         "split": split, "json_label": r["label"]})
    return pd.DataFrame(rows)


def load_dataset():
    """Annotations + split + targets. `y` is NaN where text and image labels disagree."""
    df = load_annotations()
    bad = set(df.text_info) | set(df.image_info)
    if bad - set(LABELS):
        raise ValueError(f"unexpected label values: {bad - set(LABELS)}")
    sp = load_split_membership()
    by_tweet = sp.groupby("json_tweet_id").split.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
    df["split"] = df.tweet_id.map(by_tweet)
    df["y_text"] = df.text_info.map(LABELS)
    df["y_image"] = df.image_info.map(LABELS)
    df["agreed"] = df.y_text == df.y_image
    df["y"] = df.y_text.where(df.agreed)
    df["y_or"] = df[["y_text", "y_image"]].max(axis=1)
    return df
