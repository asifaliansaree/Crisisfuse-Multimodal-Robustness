"""Frozen pretrained encoders. Neither is fine-tuned."""
import numpy as np
import torch

from .data import CFG

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def sync():
    """Wait for queued GPU work, so timings are real."""
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


class TextEncoder:
    """all-mpnet-base-v2: mean-pooled, L2-normalised, 768 dimensions."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        c = CFG["text_encoder"]
        self.model = SentenceTransformer(c["name"], revision=c["revision"], device=DEVICE)
        self.model.max_seq_length, self.batch = c["max_length"], c["batch_size"]

    def encode(self, texts):
        out = self.model.encode(list(texts), batch_size=self.batch, normalize_embeddings=True,
                                show_progress_bar=False)
        sync()
        return np.asarray(out, dtype=np.float32)


class ImageEncoder:
    """DINOv2 ViT-B/14 class token, 768 dimensions."""

    def __init__(self):
        from transformers import AutoModel
        c = CFG["image_encoder"]
        self.model = AutoModel.from_pretrained(c["name"], revision=c["revision"]).to(DEVICE).eval()
        self.size, self.batch = c["size"], c["batch_size"]

    def transform(self, im):
        """Resize the short side to 256, centre crop, scale with ImageNet statistics."""
        from PIL import Image
        s, short = self.size, 256
        w, h = im.size
        k = short / min(w, h)
        im = im.resize((max(s, round(w * k)), max(s, round(h * k))), Image.BICUBIC)
        l, t = (im.width - s) // 2, (im.height - s) // 2
        a = np.asarray(im.crop((l, t, l + s, t + s)), dtype=np.float32) / 255
        a = (a - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        return a.transpose(2, 0, 1)

    @torch.no_grad()
    def encode_batch(self, arrays):
        x = torch.from_numpy(np.stack(arrays)).to(DEVICE)
        return self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy()
