"""Download CrisisMMD v2.0 from the official QCRI Hugging Face copy (pinned revision).

Resumable: files already on disk with non-zero size are skipped. Agreed-label
images are fetched first, because the primary experiment needs only those.
"""
import csv
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO = "QCRI/CrisisMMD"
REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
EVENTS = ["california_wildfires", "hurricane_harvey", "hurricane_irma", "hurricane_maria",
          "iraq_iran_earthquake", "mexico_earthquake", "srilanka_floods"]
ANNOTATIONS = [f"files_individual_events/{e}_final_data.tsv" for e in EVENTS] + [
    f"informative/{s}.json" for s in ("train", "dev", "test")]

_local = threading.local()
_pause_until = 0.0


def fetch(rel):
    """Download one file atomically. Returns None on success, else the error."""
    global _pause_until
    dst = RAW / rel
    if dst.exists() and dst.stat().st_size > 0:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    session = getattr(_local, "session", None) or requests.Session()
    _local.session = session
    err = "unknown"
    for attempt in range(12):
        time.sleep(max(0.0, _pause_until - time.time()))
        try:
            r = session.get(BASE + rel, timeout=60)
            if r.status_code == 200 and r.content:
                tmp = dst.with_name(dst.name + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dst)
                return None
            err = f"HTTP {r.status_code}"
            if r.status_code == 404:
                break
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 0) or 30)
                _pause_until = time.time() + min(wait, 300)
                continue
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(min(2 ** attempt, 20))
    return f"{rel}\t{err}"


def main():
    for a in ANNOTATIONS:
        if (e := fetch(a)):
            sys.exit(f"annotation download failed: {e}")
    agreed, rest = [], []
    for ev in EVENTS:
        with open(RAW / f"files_individual_events/{ev}_final_data.tsv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                (agreed if r["text_info"] == r["image_info"] else rest).append(r["image_path"].strip())
    todo, t0, failed = agreed + rest, time.time(), []
    print(f"{len(agreed)} agreed-label images first, then {len(rest)} others", flush=True)
    with ThreadPoolExecutor(16) as ex:
        for i, e in enumerate(ex.map(fetch, todo), 1):
            if e:
                failed.append(e)
            if i % 1000 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} failed={len(failed)} {time.time() - t0:.0f}s", flush=True)
    (RAW / "download_failures.txt").write_text("\n".join(failed))
    if failed:
        sys.exit(f"{len(failed)} files failed; rerun to retry")


if __name__ == "__main__":
    main()
