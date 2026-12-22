import numpy as np
import pytest

from crisisfuse.data import CACHE, RAW, load_dataset
from crisisfuse.features import Split, duplicate_groups, load_table, lookup

cached = pytest.mark.skipif(not (CACHE / "image_dinov2.npz").exists(), reason="embeddings not extracted")


@pytest.mark.skipif(not any(RAW.rglob("*.tsv")), reason="dataset not downloaded")
def test_every_row_has_one_split_and_no_tweet_crosses():
    df = load_dataset()
    assert df.split.notna().all()
    assert df.groupby("tweet_id").split.nunique().max() == 1


@cached
def test_embedding_shapes_values_and_pairing():
    d = load_table()
    s = Split(d[d.agreed & (d.split == "test")])
    assert s.T.shape == (len(s), 768) and s.I.shape == (len(s), 768) and s.H.shape == (len(s), 48)
    assert np.isfinite(s.T).all() and np.isfinite(s.I).all()
    k = len(s) // 2
    assert (s.d.image_id.str.rsplit("_", n=1).str[0] == s.d.tweet_id).all()
    assert np.array_equal(s.I[k], lookup("image_dinov2", [s.d.image_id.iloc[k]])[0])
    assert np.array_equal(s.T[k], lookup("text_mpnet", [s.d.tweet_id.iloc[k]])[0])


@cached
def test_cached_vectors_match_a_fresh_encoding():
    from crisisfuse.data import RAW
    from crisisfuse.encoders import ImageEncoder, TextEncoder
    from crisisfuse.preprocessing import load_image
    d = load_table().sample(4, random_state=1)
    e = ImageEncoder()
    x = e.encode_batch([e.transform(load_image(RAW / p)) for p in d.image_path])
    np.testing.assert_allclose(x, lookup("image_dinov2", d.image_id), atol=2e-2)
    np.testing.assert_allclose(TextEncoder().encode(d.clean_text), lookup("text_mpnet", d.tweet_id), atol=2e-3)


@cached
def test_duplicate_groups_keep_tweets_and_identical_images_together():
    d = load_table()
    d = d[d.agreed & (d.split == "train")].head(2000)
    g = duplicate_groups(d)
    assert max(len(set(g[d.tweet_id == t])) for t in d.tweet_id[d.tweet_id.duplicated()].unique()) == 1
    assert max(len(set(g[d.phash == h])) for h in d.phash[d.phash.duplicated()].unique()) == 1
