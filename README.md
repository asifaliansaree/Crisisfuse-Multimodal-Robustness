# CrisisFuse

**When is a second modality worth it?** Cost-aware and missing-modality-robust fusion of text and images for disaster-tweet triage.

DS311 Data Mining, Complex Engineering Activity, NUST SEECS, Fall 2026.
Authors: Asif Ali Ansaree, Ali Ahmad, Huzaifa

**Start here:** [full project report (PDF)](docs/CrisisFuse_Project_Report.pdf)

## Answer

**Yes, on this data.** Combining text and image raises test macro-F1 from 0.866 (image only, the better single modality) to 0.905. We recommend **late fusion with a fallback**, which keeps working when one input is missing. A **cascade** gives nearly the same score in about 40% less time. The main warning: on a type of disaster absent from training, fusion can be worse than one modality.

| System | Test macro-F1 [95% CI] | Input size | Seconds per 1,000 posts |
|---|---|---:|---:|
| Majority class | 0.402 | 0 | |
| Text: TF-IDF | 0.803 [0.781, 0.824] | 5,000 | 0.05 |
| Text: MPNet | 0.842 [0.822, 0.860] | 768 | 2.3 |
| Image: DINOv2 | 0.866 [0.848, 0.883] | 768 | 17.9 |
| Early fusion | 0.901 [0.884, 0.917] | 1,536 | 21.1 |
| **Late fusion (recommended)** | **0.905 [0.889, 0.920]** | 768 + 768 | 20.9 |
| Modality dropout | 0.898 [0.882, 0.914] | 1,538 | 21.4 |
| Cascade | 0.903 [0.886, 0.918] | 768 + 768 | 12.5 |

Timed on an Apple M1 Pro GPU on battery power. The final comparison table, including the missing-modality configurations, is in [results/RESULTS.md](results/RESULTS.md) and [results/final_comparison_table.csv](results/final_comparison_table.csv).

![Model comparison](results/figures/03_model_comparison.png)

## What we found

1. **Fusion beats the best single modality.** Early fusion, the candidate chosen on dev, gains 3.5 points (95% CI 1.8 to 5.2, Holm-corrected McNemar p < 0.001). Our bar, fixed before training, was 1.0 point.
2. **Image beats text by 2.4 points here**, but the evidence on the test set is borderline (bootstrap p = 0.03, McNemar p = 0.07). Cross-validation agrees (+3.2 points). The order **reverses** under a different target, so it is not a general rule.
3. **Early and late fusion are not clearly different** (-0.4 points, CI -1.5 to 0.75).
4. **Naive early fusion is fragile.** With every image missing it falls to 0.803, which is 3.9 points *below* a plain text model. Fallback and modality dropout avoid this.
5. **The images matter, but not the exact pairing.** With shuffled images the gain disappears (0.842). Swapping in an image from another tweet of the *same class* does no harm (0.919), so the model adds up two separate pieces of evidence. It does not learn how a text and its image relate.
6. **Fusion helped on 6 of 7 unseen disasters and hurt on one.** On California wildfires it was 7 points worse than image alone. The text model had almost never seen the word "fire".

![Missing modality](results/figures/07_missing_modality.png)

## Decision

The rules were committed in [DECISION_RULES.md](DECISION_RULES.md) before any model was trained.

| Gate | Early fusion | Late fusion + fallback |
|---|---|---|
| 1. Gain ≥ 1.0 point, CI above 0 | Pass: +3.5 [1.8, 5.2] | Pass: +3.9 [2.4, 5.5] |
| 2. Beats shuffled images | Pass: +6.3 [4.4, 8.2] | Tested on early fusion only |
| 3. Regret ≤ 1.0 point when an input is missing | **Fail: 3.9 and 1.7** | Pass: 0, by construction |
| 4. ≥ 1,000 posts per minute | Pass: about 2,800 | Pass: about 2,900 |

Gate 3 rules out plain early fusion, so the rules point to the best robust variant, which is late fusion with fallback.

## Run it

Needs Python 3.11 or newer (tested on 3.14.6), about 2.5 GB for data and 1 GB for models. A GPU helps but is not required.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` downloads the data, audits it, extracts embeddings, runs every experiment, draws the figures and runs the tests. On our machine the download took about 25 minutes, embedding extraction 6.5 minutes and the main experiments about 1 minute.

| Order | Script | Output |
|---|---|---|
| 1 | `scripts/download_data.py` | `data/raw/` |
| 2 | `scripts/audit_dataset.py` | `results/metrics/audit.json` |
| 3 | `scripts/extract_embeddings.py` | `data/cache/*.npz` |
| 4 | `scripts/run_experiments.py` | Main tables and predictions |
| 5 | `scripts/run_extensions.py cv`, `loeo`, `or_target`, `nonlinear` | Supporting tables |
| 6 | `scripts/error_analysis.py`, `scripts/benchmark_cost.py`, `scripts/benchmark_missing.py` | Error analysis, timings |
| 7 | `scripts/make_figures.py`, `scripts/make_report.py` | Figures, `RESULTS.md` |
| 8 | `scripts/build_notebooks.py` | Three executed notebooks |
| 9 | `scripts/build_slides.py`, `scripts/build_report_pdf.py` | Slides and PDF report (the PDF needs Google Chrome) |

To run the steps one at a time, use `.venv/bin/python <script>` in this order. On Windows, use `.venv\Scripts\python` and `.venv\Scripts\pip`; we have only tested on a Mac.

**Demo:** `.venv/bin/python scripts/demo.py --image-id 909437299640778752_0`

**Tests:** `.venv/bin/python -m pytest -q` (tests that need the dataset are skipped until it is downloaded)

## Data

[CrisisMMD v2.0](https://huggingface.co/datasets/QCRI/CrisisMMD): 18,082 tweet-image pairs from 16,058 tweets and seven 2017 disasters. Text and image were labelled separately. We use the 12,743 pairs (70.5%) where both labels agree.

**Warning for anyone reusing this dataset:** the `label` field in the Hugging Face JSON files matches the text label 49% of the time and the image label 51% of the time when the two disagree. We take labels from the per-event files. Details: [data/README.md](data/README.md).

## What is in this folder

| Required item | Where |
|---|---|
| Code | `src/crisisfuse/` (library), `scripts/` (experiments), `notebooks/` (three executed notebooks), `tests/` |
| Dataset source and instructions | The Data section above and [data/README.md](data/README.md) |
| Documentation | This README, [project report (PDF)](docs/CrisisFuse_Project_Report.pdf), [methodology](docs/methodology.md), [limitations](docs/limitations.md) |
| Generated results | [Final comparison table](results/final_comparison_table.csv), [all results](results/RESULTS.md), `results/figures/`, `results/tables/` |
| Slides | [docs/CrisisFuse_slides.pptx](docs/CrisisFuse_slides.pptx) |

Also included: [viva guide](docs/viva_preparation.md), [presentation script](docs/presentation.md), [demo script](docs/demo_script.md), [status](docs/STATUS.md).

## Ethics

The posts come from real people in distress. We replace usernames, publish no tweet text or images, and avoid distressing pictures in demonstrations. The system ranks posts for human reviewers. It must not decide who gets help: late fusion still missed 79 of 1,030 informative test posts.

## Licence and citation

Our code is MIT. CrisisMMD is CC BY-NC-SA 4.0 and is not redistributed. The MPNet and DINOv2 weights are Apache 2.0 and are downloaded at run time.

- Alam, Ofli, Imran. *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters.* ICWSM 2018. [arXiv:1805.00713](https://arxiv.org/abs/1805.00713)
- Ofli, Alam, Imran. *Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response.* ISCRAM 2020. [arXiv:2004.11838](https://arxiv.org/abs/2004.11838)
- Encoders: [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), [dinov2-base](https://huggingface.co/facebook/dinov2-base)
