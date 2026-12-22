# Methodology

## Task and target

Decide whether a disaster tweet (text plus one attached image) is *informative* for humanitarian response. Annotators labelled the text and the image separately. The primary experiment uses rows where both labels agree, as in Ofli et al. (2020), because there the post has one unambiguous label.

Rows that disagree are excluded, counted, and studied in a sensitivity run with the target "informative if text **or** image is informative". That is another annotation-derived target. It is not independent ground truth, and it favours fusion by construction, because neither input alone determines it.

## Splits

- The official train, dev and test partitions are kept. No tweet appears in more than one, which a test checks.
- **Train** fits models. **Dev** chooses every setting. **Test** is scored after all choices are fixed.
- Grouped 5-fold cross-validation runs *inside the training partition only*, keeping tweets and near-duplicate images (perceptual hash distance of 4 or less) in one fold, with settings already chosen on dev.
- The unseen-event experiment is separate. The held-out event is removed from both training and tuning. It uses rows from all three partitions, so it is not comparable with the official test score.

## Preprocessing

| Text | Image |
|---|---|
| Repair broken encoding (`ftfy`), unescape HTML | Decode fully, convert to RGB |
| Remove links and the "RT @user:" prefix | Resize the short side to 256, centre crop to 224 |
| Replace usernames with `@user` | Normalise with ImageNet mean and standard deviation |
| Unpack hashtags: `#HurricaneIrma` becomes `Hurricane Irma` | |

Stop words stay in for MPNet, which expects natural sentences. They are removed for TF-IDF only. Annotator confidence, humanitarian and damage labels, and the event name are never model inputs.

## Representations

| ID | Encoder | Dimensions |
|---|---|---:|
| T0 | TF-IDF, 1-2 word phrases | up to 5,000 |
| I0 | HSV histogram, 16 bins x 3 channels | 48 |
| T1 | `all-mpnet-base-v2`, mean pooled | 768 |
| I1 | `dinov2-base`, class token | 768 |

Both deep encoders are frozen. Each post is encoded once and cached by ID.

## Classifier and tuning

Every configuration uses standardised features and L2-regularised logistic regression. TF-IDF is the exception: it is not standardised, to keep it sparse. Each gets the same search: six values of `C` and two class-weight settings, chosen by dev macro-F1. The threshold is always 0.5.

## Fusion

- **E1, early:** standardise, then concatenate 768 + 768 = 1,536 features.
- **L0 / L1, late:** average T1 and I1 probabilities, equally (L0) or with a dev-chosen weight (L1).
- **D1, modality dropout:** early fusion trained on the original rows plus three copies in which text or image is randomly removed. Removed blocks are set to the training mean, and two extra 0/1 inputs flag what is missing (1,538 inputs). Both are never removed together.
- **K1, cascade:** text first. The image model runs only when text confidence is below a dev-chosen threshold.
- **P128 / P768:** E1 after PCA.

## Missing-modality experiment

One modality is hidden from 0, 25, 50, 75 or 100% of test posts. Masks are shared by all methods and repeated with 20 seeds. At 0% and 100% every seed gives the same mask, so the spread there is zero by design.

- **Mean fill:** ordinary early fusion with the missing block replaced by its training mean. This is a *naive baseline*. The classifier never saw such inputs, so it is a genuine distribution shift.
- **Fallback:** late fusion uses the surviving model. At 100% missing it equals the unimodal model by construction.
- **Routing:** early fusion hands affected posts to the surviving unimodal model.
- **Dropout:** D1 as above.

`Degradation = full-input score - missing-input score`. `Regret = surviving unimodal model - fusion model`. Positive regret means fusion did worse than never being built.

Masks are random, so results describe data missing completely at random. Real failures may be linked to event severity.

## Shuffled-image controls

- **Retrained (N1):** every tweet gets another tweet's image, in train and test, and early fusion is refitted with E1's settings. This keeps 1,536 features but removes the link to the label.
- **Test only:** the trained E1 receives another tweet's image.
- **Test only, same class:** the replacement image comes from a tweet with the same label. If the score holds up, the model benefits from the image's *class evidence*, not from a specific match between this text and this image. It uses true labels, so it is a diagnostic and never a system.

No row ever keeps an image from its own tweet.

## Statistics

- Primary metric: macro-F1.
- 95% intervals: 2,000 paired bootstrap resamples of tweets, with the same resamples for every model.
- Exact McNemar tests compare correctness post by post.
- Holm correction covers the three comparisons fixed in `DECISION_RULES.md`. All others are exploratory and uncorrected.
- The intervals reflect sampling of test posts. They do not cover the choice of training data or encoder.

## Cost

End-to-end time covers reading, preprocessing, encoding and classifying 500 test posts, scaled to 1,000, with one warm-up and the median of three runs. Early and late fusion pay for both encoders.
