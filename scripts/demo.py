"""Live demo: score one post, then hide its image and its text.

  python scripts/demo.py --list                       show suitable test posts
  python scripts/demo.py --image-id 9177..._0         score a test post
  python scripts/demo.py --text "..." --image a.jpg   score your own input (either may be omitted)
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import CACHE, RAW  # noqa: E402
from crisisfuse.features import load_table  # noqa: E402
from crisisfuse.fusion import concat, late  # noqa: E402
from crisisfuse.models import proba  # noqa: E402
from crisisfuse.preprocessing import clean_text, load_image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true")
ap.add_argument("--image-id")
ap.add_argument("--text")
ap.add_argument("--image")
o = ap.parse_args()
bundle = pickle.load(open(CACHE / "models.pkl", "rb"))
M, w, tau = bundle["models"], bundle["w"], bundle["tau"]

if o.list:
    import pandas as pd
    from crisisfuse.data import RESULTS
    p = pd.read_csv(RESULTS / "tables/test_predictions.csv", dtype={"image_id": str})
    p = p.merge(load_table()[["image_id", "clean_text"]], on="image_id")
    ok = lambda k: (p[k] >= .5) == p.y  # noqa: E731
    for title, m in (("Fusion fixes text", ~ok("T1") & ok("L1") & ok("I1")), ("Fusion fixes image", ok("T1") & ok("L1") & ~ok("I1")),
                     ("Everything wrong", ~ok("T1") & ~ok("L1") & ~ok("I1"))):
        print(f"\n{title}: {m.sum()} test posts")
        for r in p[m].head(4).itertuples():
            print(f"  {r.image_id}  true={'informative' if r.y else 'not informative'}  {r.clean_text[:80]}")
    sys.exit()

truth = None
if o.image_id:
    r = load_table().set_index("image_id").loc[o.image_id]
    o.text, o.image, truth = r.tweet_text, RAW / r.image_path, r.text_info
if not (o.text or o.image):
    ap.error("give --image-id, --text or --image")

from crisisfuse.encoders import ImageEncoder, TextEncoder  # noqa: E402
xt = xi = None
if o.text:
    enc, t = TextEncoder(), clean_text(o.text)
    enc.encode(["warm up"])
    s = time.perf_counter()
    xt = enc.encode([t])
    print(f"\nText   : {t}\n         {xt.shape[1]} numbers in {1000 * (time.perf_counter() - s):.0f} ms")
if o.image:
    enc = ImageEncoder()
    enc.encode_batch([np.zeros((3, 224, 224), np.float32)])
    s = time.perf_counter()
    xi = enc.encode_batch([enc.transform(load_image(o.image))])
    print(f"Image  : {o.image}\n         {xi.shape[1]} numbers in {1000 * (time.perf_counter() - s):.0f} ms")
if truth:
    print(f"Annotators said: {truth}")


def show(name, p):
    print(f"  {name:34s} {p:6.1%}  -> {'INFORMATIVE' if p >= .5 else 'not informative'}")


print("\nProbability that the post is informative")
pt = proba(M["T1"], xt)[0] if xt is not None else None
pi = proba(M["I1"], xi)[0] if xi is not None else None
if pt is not None:
    show("Text only", pt)
if pi is not None:
    show("Image only", pi)
if pt is not None and pi is not None:
    show("Early fusion", proba(M["E1"], concat(xt, xi))[0])
    show(f"Late fusion (text weight {w:.2f})", late(pt, pi, w))
    no = np.array([True])
    print("\nNow hide one input")
    show("Dropout model, image hidden", M["D1"].predict(xt, xi, None, no)[0])
    show("Dropout model, text hidden", M["D1"].predict(xt, xi, no, None)[0])
    sure = max(pt, 1 - pt) >= tau
    print(f"\nCascade: text confidence {max(pt, 1 - pt):.0%}, threshold {tau:.0%} -> {'image model not needed' if sure else 'calls the image model'}")
else:
    print("  One input is missing, so late fusion falls back to the model above.")
