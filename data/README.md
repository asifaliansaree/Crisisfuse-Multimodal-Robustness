# Data

Nothing in this folder except this file is committed.

**Source:** the official QCRI copy of CrisisMMD v2.0, <https://huggingface.co/datasets/QCRI/CrisisMMD>, pinned to revision `10a5626ba112ab9c50369c473a2062bcf205d708`. The older site, `crisisnlp.qcri.org`, did not resolve when tested on 22 December 2026.

**Get it:** from the repository root run

```bash
python scripts/download_data.py
```

This fetches 18,082 images (about 1.9 GB) and 10 annotation files into `data/raw/`. It resumes if interrupted.

| Path | Contents |
|---|---|
| `raw/files_individual_events/*.tsv` | Tweet text and **separate** text and image labels. This is the label source |
| `raw/informative/*.json` | Used **only** for official split membership |
| `raw/data_image/` | Images |
| `processed/dataset.csv` | Written by `scripts/audit_dataset.py` |
| `cache/*.npz` | Embeddings, written by `scripts/extract_embeddings.py` |

**Do not train on the JSON `label` field.** Where the text and image labels disagree, it matches each of them about half the time. See `results/metrics/audit.json`.

## Licence and redistribution

| Item | Licence | In this repository? |
|---|---|---|
| CrisisMMD v2.0 | CC BY-NC-SA 4.0 (dataset card) | No. The licence allows non-commercial sharing with attribution under the same terms, but the posts are personal content, so we link instead |
| Embeddings | Derived from the dataset. We treat them as covered by the same terms, which is our cautious reading and not legal advice | No |
| `all-mpnet-base-v2` weights | Apache 2.0 (model card) | No, downloaded at run time |
| `dinov2-base` weights | Apache 2.0 (model card; the DINOv2 repository states that code **and weights** are Apache 2.0) | No, downloaded at run time |
| Source code here | MIT | Yes |

`results/tables/test_predictions.csv` contains tweet IDs, labels and model scores, but no tweet text or images.
