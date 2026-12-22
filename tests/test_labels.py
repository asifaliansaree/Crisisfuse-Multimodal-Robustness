import pytest

from crisisfuse.data import FORBIDDEN_FEATURES, LABELS, RAW, load_dataset, load_split_membership
from crisisfuse.preprocessing import clean_text


@pytest.fixture(scope="module")
def df():
    if not any(RAW.rglob("*.tsv")):
        pytest.skip("dataset not downloaded")
    return load_dataset()


def test_label_mapping(df):
    assert LABELS == {"not_informative": 0, "informative": 1}
    assert (df.y_text == (df.text_info == "informative")).all()
    assert (df.y_image == (df.image_info == "informative")).all()


def test_target_only_defined_on_agreement(df):
    assert df[df.agreed].y.notna().all() and df[~df.agreed].y.isna().all()
    assert (df[df.agreed].y == df[df.agreed].y_image).all()


def test_generic_json_label_is_unreliable_on_disagreements(df):
    g = load_split_membership().merge(df[["image_id", "text_info", "image_info", "agreed"]], on="image_id")
    dis = g[~g.agreed]
    assert 0.4 < (dis.json_label == dis.text_info).mean() < 0.6


def test_no_missing_model_fields(df):
    assert not df[["tweet_id", "image_id", "tweet_text", "image_path"]].isna().any().any()


def test_annotation_columns_are_listed_as_forbidden(df):
    leaky = [c for c in df.columns if c.endswith("_conf") or c.endswith("_human") or "damage" in c or c.endswith("_info")]
    assert set(leaky) <= set(FORBIDDEN_FEATURES)


def test_clean_text():
    t = clean_text("RT @Cal_OES: Weâ€™re here &amp; safe #HurricaneIrma @bob https://t.co/x")
    assert t == "We're here & safe Hurricane Irma @user"
