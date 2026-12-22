"""Encode every post once with frozen encoders and cache the vectors with their IDs."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisisfuse.data import CACHE, RAW, RESULTS, ROOT  # noqa: E402
from crisisfuse.encoders import DEVICE, ImageEncoder, TextEncoder, sync  # noqa: E402
from crisisfuse.preprocessing import hsv_histogram, load_image  # noqa: E402

CACHE.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(ROOT / "data/processed/dataset.csv", dtype={"tweet_id": str, "image_id": str}, keep_default_na=False)
log = {"device": DEVICE}

tweets = df.drop_duplicates("tweet_id")
enc = TextEncoder()
t = time.perf_counter()
E = enc.encode(tweets.clean_text)
log["text"] = {"items": len(tweets), "seconds": time.perf_counter() - t, "dim": E.shape[1]}
assert np.isfinite(E).all()
np.savez(CACHE / "text_mpnet.npz", ids=tweets.tweet_id.to_numpy(str), X=E)
print(log["text"], flush=True)
del enc

ok = df[df.image_status == "ok"]
enc, bs = ImageEncoder(), 32


def prep(rel):
    im = load_image(RAW / rel)
    return enc.transform(im), hsv_histogram(im)


F, H = [], []
t = time.perf_counter()
with ThreadPoolExecutor(6) as ex:
    paths = ok.image_path.tolist()
    pending = [ex.submit(lambda b: [prep(r) for r in b], paths[i:i + bs]) for i in range(0, min(len(paths), bs * 8), bs)]
    nxt = len(pending) * bs
    done = 0
    while pending:
        batch = pending.pop(0).result()
        if nxt < len(paths):  # keep only a few batches in memory
            pending.append(ex.submit(lambda b: [prep(r) for r in b], paths[nxt:nxt + bs]))
            nxt += bs
        F.append(enc.encode_batch([a for a, _ in batch]))
        H.append(np.stack([h for _, h in batch]))
        done += len(batch)
        if done % (bs * 50) == 0:
            print(f"{done}/{len(paths)} {time.perf_counter() - t:.0f}s", flush=True)
sync()
F, H = np.concatenate(F), np.concatenate(H).astype(np.float32)
log["image"] = {"items": len(F), "seconds": time.perf_counter() - t, "dim": F.shape[1],
                "note": "includes decoding, resizing and the HSV histogram"}
assert np.isfinite(F).all() and np.isfinite(H).all() and len(F) == len(ok)
np.savez(CACHE / "image_dinov2.npz", ids=ok.image_id.to_numpy(str), X=F)
np.savez(CACHE / "image_hsv.npz", ids=ok.image_id.to_numpy(str), X=H)
for k in ("text_mpnet", "image_dinov2", "image_hsv"):
    log[k + "_cache_MB"] = (CACHE / f"{k}.npz").stat().st_size / 1e6
(RESULTS / "metrics/extraction.json").write_text(json.dumps(log, indent=2))
print(json.dumps(log))
