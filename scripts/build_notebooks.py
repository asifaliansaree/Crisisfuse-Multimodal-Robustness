"""Build and execute the three walkthrough notebooks. They read saved results and show no tweet text or images."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

N = Path(__file__).resolve().parents[1] / "notebooks"
HEAD = """import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))
T, F = ROOT / 'results/tables', ROOT / 'results/figures'
pd.set_option('display.precision', 3)"""
fig = lambda n: f"display(Image(str(F / '{n}.png'), width=800))"  # noqa: E731

BOOKS = {
    "01_dataset_audit": [
        "# 1. Dataset audit\nWhat is in CrisisMMD, which label can be trusted, and is there leakage?",
        HEAD + "\nfrom crisisfuse.data import load_dataset, load_split_membership\ndf = load_dataset()\nprint(len(df), 'pairs,', df.tweet_id.nunique(), 'tweets,', df.event.nunique(), 'events')",
        "## Text and image labels\nEach post was labelled twice, once from the text and once from the image.",
        "pd.crosstab(df.text_info, df.image_info, margins=True)", fig("01_label_agreement"),
        "## Trap: the generic `label` field\nIf it were the text label, `matches text` would be 1.0. If it were the image label, `matches image` would be 1.0.",
        "g = load_split_membership().merge(df[['image_id', 'text_info', 'image_info', 'agreed']], on='image_id')\n"
        "g.assign(matches_text=g.json_label == g.text_info, matches_image=g.json_label == g.image_info).groupby('agreed')[['matches_text', 'matches_image']].mean()",
        "## Splits and leakage\nNo tweet may appear in two partitions.",
        "print('partitions per tweet, max:', df.groupby('tweet_id').split.nunique().max())\npd.crosstab(df[df.agreed].split, df[df.agreed].text_info, margins=True)",
        "## Class balance by event", fig("02_events"),
        "## Data quality and near-duplicates",
        "a = json.loads((ROOT / 'results/metrics/audit.json').read_text())\n{k: a[k] for k in ('image_status', 'nan_in_model_fields', 'empty_clean_text', 'mojibake_tweets', 'test_tweets_near_duplicate_text_in_train', 'near_duplicate_images_phash_le_4')}",
        "## Text cleaning on an invented example",
        "from crisisfuse.preprocessing import clean_text\nclean_text('RT @SomeUser: Weâ€™re safe &amp; dry #HurricaneIrma https://t.co/abc')"],
    "02_baselines_and_fusion": [
        "# 2. Baselines and fusion\nDoes using both modalities beat the best single one?",
        HEAD + "\nres = pd.read_csv(T / 'main_results.csv').set_index('id')\nres[['method', 'dim', 'dev_macro_f1', 'macro_f1', 'ci_low', 'ci_high', 'accuracy', 'roc_auc', 'recall_inf', 'recall_not']]",
        fig("03_model_comparison"),
        "## Recompute from saved predictions\nThis checks the table without retraining.",
        "from sklearn.metrics import f1_score\np = pd.read_csv(T / 'test_predictions.csv')\npd.Series({k: f1_score(p.y, p[k] >= .5, average='macro') for k in res.index}).round(4)",
        "## Is the difference real?", "pd.read_csv(T / 'comparisons.csv')[['comparison', 'a', 'b', 'confirmatory', 'diff', 'ci_low', 'ci_high', 'p_mcnemar', 'p_mcnemar_holm']]",
        fig("04_paired_differences"), "## Where do the models fail?", fig("05_confusion_matrices"), fig("06_roc"),
        "## Do real images matter?", "s = json.loads((ROOT / 'results/metrics/summary.json').read_text())\nprint('real images', round(res.macro_f1['E1'], 3))\npd.DataFrame(s['shuffle']).T",
        "## Unseen disasters", fig("09_unseen_events")],
    "03_missing_modality_and_cost": [
        "# 3. Missing modality and cost\nWhat happens when an input is absent, and what does the second modality cost?",
        HEAD + "\nm = pd.read_csv(T / 'missing_modality.csv')\nm.pivot_table(index=['missing', 'method'], columns='rate', values='macro_f1')",
        fig("07_missing_modality"), "## Regret at 100% missing\nPositive means the unimodal model would have been better.", "pd.read_csv(T / 'regret_100.csv')",
        "## Cost", "c = json.loads((ROOT / 'results/metrics/cost.json').read_text())\npd.DataFrame(c['seconds_per_1000']).T", fig("08_cost")]}


def build(item):
    name, cells = item
    nb = nbf.v4.new_notebook(cells=[(nbf.v4.new_markdown_cell if c.startswith("#") else nbf.v4.new_code_cell)(c) for c in cells])
    ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(N)}})
    nbf.write(nb, N / f"{name}.ipynb")
    return name


with ThreadPoolExecutor(3) as ex:
    print(list(ex.map(build, BOOKS.items())))
