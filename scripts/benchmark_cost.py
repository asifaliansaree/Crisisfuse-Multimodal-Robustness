"""End-to-end inference time: read, preprocess, encode, classify.

Times 500 test posts and reports seconds per 1,000. One warm-up, then the median of three runs. Run it with nothing else using the machine.
"""
import json
import pickle
import statistics as st
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import CACHE, RAW, RESULTS  # noqa: E402
from crisisfuse.encoders import DEVICE, ImageEncoder, TextEncoder, sync  # noqa: E402
from crisisfuse.features import load_table  # noqa: E402
from crisisfuse.fusion import concat, late  # noqa: E402
from crisisfuse.models import make_lr, proba  # noqa: E402
from crisisfuse.preprocessing import clean_text, load_image  # noqa: E402

N, REPEATS = 500, 3
d = load_table()
tr = d[d.agreed & (d.split == "train")]
d = d[d.agreed & (d.split == "test")].sample(N, random_state=42)
bundle = pickle.load(open(CACHE / "models.pkl", "rb"))
M, w, tau = bundle["models"], bundle["w"], bundle["tau"]
te, ie = TextEncoder(), ImageEncoder()


def text(x):
    return te.encode([clean_text(t) for t in x.tweet_text])


def image(x):
    out, paths = [], x.image_path.tolist()
    with ThreadPoolExecutor(6) as ex:
        arrays = ex.map(lambda r: ie.transform(load_image(RAW / r)), paths)
        for i in range(0, len(paths), ie.batch):
            out.append(ie.encode_batch([next(arrays) for _ in paths[i:i + ie.batch]]))
    sync()
    return np.concatenate(out)


def run_cascade():
    p = proba(M["T1"], text(d))
    ask = np.maximum(p, 1 - p) < tau
    if ask.any():
        p[ask] = late(p[ask], proba(M["I1"], image(d[ask])), w)
    return p


def run_late():
    return late(proba(M["T1"], text(d)), proba(M["I1"], image(d)), w)


jobs = {"T0": lambda: M["T0"].predict_proba(M["tfidf"].transform([clean_text(t) for t in d.tweet_text])),
        "T1": lambda: proba(M["T1"], text(d)), "I1": lambda: proba(M["I1"], image(d)),
        "E1": lambda: proba(M["E1"], concat(text(d), image(d))), "L1": run_late,
        "D1": lambda: M["D1"].predict(text(d), image(d)), "K1": run_cascade}


def timed(f, k=REPEATS):
    f()
    r = []
    for _ in range(k):
        t = time.perf_counter()
        f()
        r.append(time.perf_counter() - t)
    return {"median": st.median(r), "min": min(r), "max": max(r)}


def per_1000(t):
    return {k: v * 1000 / N for k, v in t.items()}


def power():
    try:
        s = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
        return "battery" if "Battery Power" in s else "mains"
    except OSError:
        return "unknown"


out = {"device": DEVICE, "power": power(), "posts": N, "repeats": REPEATS, "seconds_per_1000": {}}
for k, f in jobs.items():
    out["seconds_per_1000"][k] = per_1000(timed(f))
    print(k, out["seconds_per_1000"][k], flush=True)

from crisisfuse.features import Split  # noqa: E402
s = Split(tr)
par = {k: json.loads(v) for k, v in bundle["best_params"].items()}
out["final_fit_seconds"] = {k: timed(lambda k=k, X=X: make_lr(**par[k]).fit(X, s.y), 3)["median"]
                            for k, X in (("T1", s.T), ("I1", s.I), ("E1", concat(s.T, s.I)))}
out["classifier_only_ms_per_1000"] = {k: 1000 * timed(lambda k=k, X=X: proba(M[k], X[:1000]))["median"]
                                      for k, X in (("T1", s.T), ("I1", s.I), ("E1", concat(s.T, s.I)))}
out["encoder_parameters_millions"] = {"text": sum(p.numel() for p in te.model.parameters()) / 1e6,
                                      "image": sum(p.numel() for p in ie.model.parameters()) / 1e6}
out["embedding_KB_per_post"] = {"T1": 768 * 4 / 1024, "I1": 768 * 4 / 1024, "E1": 1536 * 4 / 1024}
(RESULTS / "metrics/cost.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
