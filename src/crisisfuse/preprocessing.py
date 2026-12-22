"""Independent preprocessing for each modality."""
import html
import re

import ftfy
import numpy as np
from PIL import Image

URL, MENTION, RETWEET = re.compile(r"https?://\S+"), re.compile(r"@\w+"), re.compile(r"^RT\s+@\w+:?\s*")
HASHTAG = re.compile(r"#(\w+)")
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def clean_text(text):
    """Repair encoding, drop the retweet prefix and links, anonymise users, unpack hashtags.

    Stop words and punctuation are kept: the sentence encoder expects natural text.
    """
    t = html.unescape(ftfy.fix_text(str(text)))
    t = RETWEET.sub("", t)
    t = URL.sub(" ", t)
    t = MENTION.sub("@user", t)
    t = HASHTAG.sub(lambda m: CAMEL.sub(" ", m.group(1)).replace("_", " "), t)
    return re.sub(r"\s+", " ", t).strip()


def load_image(path):
    """Decode fully (so truncated files raise) and convert to RGB."""
    with Image.open(path) as im:
        if im.mode in ("P", "LA", "PA"):
            im = im.convert("RGBA")
        return im.convert("RGB")


def hsv_histogram(image, bins=16):
    """Normalised 16-bin histogram for each of H, S and V: 48 features."""
    a = np.asarray(image.resize((128, 128)).convert("HSV")).reshape(-1, 3)
    return np.concatenate([np.histogram(a[:, c], bins=bins, range=(0, 256))[0] for c in range(3)]) / len(a)
