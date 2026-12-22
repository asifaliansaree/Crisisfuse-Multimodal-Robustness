# Decision rules

Written and committed on 22 December 2026, **before any classifier was trained**. The git history shows the order. Do not edit the thresholds afterwards; add a dated note instead.

## Primary question

Does image + text fusion beat the best single modality by enough to justify its cost?

- **Data:** rows whose text and image informativeness labels agree, official train/dev/test split.
- **Model selection:** dev set only (`C`, class weight, fusion weight, dropout rate, cascade threshold, and which unimodal model counts as "best").
- **Final evaluation:** official test set.
- **Primary metric:** macro-F1.
- **Meaningful gain:** at least **1.0 macro-F1 point**, with a 95% paired tweet-level bootstrap interval above zero.

## Fusion candidate

The fusion model compared in Gate 1 is whichever of early fusion (E1) and weighted late fusion (L1) has the higher **dev** macro-F1. Test results play no part in that choice.

## Selection rules for the extra systems

- **Modality dropout (D1):** choose `C`, class weight and dropout rate by the mean of three dev scores: full input, all text missing, all images missing.
- **Cascade:** text model first. On dev, choose the confidence threshold that calls the image model least often while staying within 0.5 macro-F1 point of weighted late fusion.
- **Classification threshold:** fixed at 0.5 everywhere. Class weighting is tuned instead.

## Gates

| Gate | Rule |
|---|---|
| 1. Performance | Test gain over the dev-selected best unimodal model is ≥ 1.0 point and the 95% CI is above 0 |
| 2. Alignment | Early fusion beats the shuffled-image control, with the 95% CI above 0 |
| 3. Robustness | Regret is ≤ 1.0 point at 100% missing, for each modality |
| 4. Cost | End-to-end inference handles at least 1,000 posts per minute on the demo machine |

**Regret** = macro-F1 of the unimodal model that uses the surviving modality, minus macro-F1 of the fusion model when the other modality is missing. Positive regret means fusion is worse than never having built it.

## Outcomes

| Result | Decision |
|---|---|
| All gates pass | Deploy the fusion candidate |
| 1 and 2 pass, 3 fails | Deploy the best robust variant (late fusion with fallback, or modality dropout) if it also passes gate 1 |
| 1 and 2 pass, 4 fails | Deploy a cascade |
| 1 or 2 fails | Deploy the best single modality |

If the Gate 1 interval contains both 0 and 1.0, the result is reported as **inconclusive**, not as "no difference". The default is then the simpler system.

## Known limit on power

The official test set has 1,534 agreed posts. If two models differ in correctness on 10% of posts, the standard error of their accuracy difference is about 0.8 points, so true gains below about 1.6 points may not be detectable. Grouped 5-fold cross-validation inside the training partition is reported as supporting evidence. It never replaces the test result.

## Confirmatory comparisons (Holm-corrected together)

1. Fusion candidate against best unimodal model
2. Early against late fusion
3. Early fusion against shuffled-image control

Everything else is exploratory.
