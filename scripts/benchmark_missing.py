"""End-to-end inference time when one modality is completely missing.

Same method as benchmark_cost.py (500 test posts, one warm-up, median of three). The encoder of the
missing modality is never called. T1 and I1 are timed again here as references, because late fusion
with fallback is exactly those models, and because the machine may be in a different power state.
"""
import json
import pickle
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import CACHE, RAW, RESULTS  # noqa: E402
from crisisfuse.encoders import DEVICE, ImageEncoder, TextEncoder, sync  # noqa: E402
from crisisfuse.features import load_table  # noqa: E402
from crisisfuse.fusion import concat  # noqa: E402
from crisisfuse.models import proba  # noqa: E402
from crisisfuse.preprocessing import clean_text, load_image  # noqa: E402

N, REPEATS = 500, 3
d = load_table()
train = d[d.agreed & (d.split == "train")]
d = d[d.agreed & (d.split == "test")].sample(N, random_state=42)
M = pickle.load(open(CACHE / "models.pkl", "rb"))["models"]
te, ie = TextEncoder(), ImageEncoder()
yes, no = np.ones(N, bool), np.zeros(N, bool)
from crisisfuse.features import Split  # noqa: E402
s = Split(train)
fill_t, fill_i = np.tile(s.T.mean(0), (N, 1)), np.tile(s.I.mean(0), (N, 1))


def text():
    return te.encode([clean_text(t) for t in d.tweet_text])


def image():
    out, paths = [], d.image_path.tolist()
    with ThreadPoolExecutor(6) as ex:
        arrays = ex.map(lambda r: ie.transform(load_image(RAW / r)), paths)
        for i in range(0, N, ie.batch):
            out.append(ie.encode_batch([next(arrays) for _ in paths[i:i + ie.batch]]))
    sync()
    return np.concatenate(out)


jobs = {"image missing": {"L1 fallback": lambda: proba(M["T1"], text()),
                          "E1 mean-fill": lambda: proba(M["E1"], concat(text(), fill_i)),
                          "D1 dropout": lambda: M["D1"].predict(text(), fill_i, no, yes)},
        "text missing": {"L1 fallback": lambda: proba(M["I1"], image()),
                         "E1 mean-fill": lambda: proba(M["E1"], concat(fill_t, image())),
                         "D1 dropout": lambda: M["D1"].predict(fill_t, image(), yes, no)}}
out = {"device": DEVICE, "posts": N, "repeats": REPEATS, "seconds_per_1000": {}}
for cond, fs in jobs.items():
    out["seconds_per_1000"][cond] = {}
    for k, f in fs.items():
        f()
        r = []
        for _ in range(REPEATS):
            t = time.perf_counter()
            f()
            r.append((time.perf_counter() - t) * 1000 / N)
        out["seconds_per_1000"][cond][k] = {"median": st.median(r), "min": min(r), "max": max(r)}
        print(cond, k, [round(x, 2) for x in r], flush=True)
(RESULTS / "metrics/cost_missing.json").write_text(json.dumps(out, indent=2))
