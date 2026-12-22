# Project status, 22 December 2026

| Item | Status |
|---|---|
| Dataset download, audit, duplicate checks | [COMPLETED AND VERIFIED] |
| Preprocessing and embeddings for both modalities | [COMPLETED AND VERIFIED] |
| Majority, TF-IDF and HSV baselines | [COMPLETED AND VERIFIED] |
| Text-only (MPNet) and image-only (DINOv2) | [COMPLETED AND VERIFIED] |
| Early fusion; late fusion, simple and weighted | [COMPLETED AND VERIFIED] |
| Modality dropout (3 training seeds) | [COMPLETED AND VERIFIED] |
| Missing-modality experiment (5 rates, 20 masks, both directions) | [COMPLETED AND VERIFIED] |
| Shuffled-image controls (5 seeds, 3 variants) | [COMPLETED AND VERIFIED] |
| Bootstrap (2,000), McNemar, Holm | [COMPLETED AND VERIFIED] |
| Cascade; PCA-128 and PCA-768; small neural network | [COMPLETED AND VERIFIED] |
| Grouped cross-validation, unseen-event test, either-one target | [COMPLETED AND VERIFIED] |
| Cost benchmark | [COMPLETED AND VERIFIED], on battery power, 500 posts x 3 runs |
| Execution time with a missing modality | [COMPLETED AND VERIFIED], on mains power, 500 posts x 3 runs |
| Figures, results report, three executed notebooks | [COMPLETED AND VERIFIED] |
| Detailed project report (PDF) | [COMPLETED AND VERIFIED] |
| Automated tests | [COMPLETED AND VERIFIED] |
| Full `run_all.sh` in one go, including a fresh download | [IMPLEMENTED BUT NOT EXECUTED] as a single command; every step was run separately |
| Running on Windows, Linux, Colab or Kaggle | [NOT COMPLETED] |
| Encoder fine-tuning, CLIP, cross-attention, five-class task | [PROPOSED FUTURE WORK] |

## Problems met and how they were handled

- The first download attempt failed because a package was missing. It was rerun in the project environment.
- The generic dataset label was unusable where annotators disagreed. We rebuilt labels from the per-event files.
- Near-duplicate images were found across splits. We re-scored without them and grouped them in cross-validation.
- The cost benchmark was cut from 1,000 posts and five runs to 500 and three, to save time.
- Fusion failed on the held-out wildfire event. It is reported in the README, limitations and slides.

## Files for GitHub

Upload everything git tracks (`git ls-files`). `.gitignore` already leaves out `.venv/`, `logs/`, `data/raw/`, `data/processed/` and `data/cache/`. Never upload the images, the tweet text or the embeddings.

## Still to do by the team

- [ ] Confirm that the instructor has approved CrisisMMD
- [x] Add the authors' names to `README.md` and slide 1
- [ ] Rehearse the talk and the demo on the presentation laptop
- [x] Create the GitHub repository and push
