# Limitations

Most important first.

1. **We excluded the hard cases.** 5,339 of 18,082 pairs (29.5%) have conflicting text and image labels and are not in the main experiment. Real streams contain such posts, so 0.905 is not an estimate of performance on all tweets.
2. **On all posts the benefit of fusion is smaller and less certain.** With the target "informative if text or image is informative", early fusion beats text by 2.4 points (CI 0.5 to 4.3), but late fusion, our recommendation, gains 1.4 points with an interval that includes zero (-0.2 to 2.9). That target is also only a rule applied to annotations. It is not independent ground truth.
3. **Fusion can fail on a new type of disaster.** With wildfires held out, late fusion scored 0.748 against 0.818 for image alone. The text model found only 41% of informative wildfire posts. 95% of wildfire tweets mention fire, compared with 0.6% of informative tweets from other events. In that experiment the "best single modality" was picked using the held-out event's own results, which makes the comparison slightly harsh on fusion.
4. **Missing inputs were simulated at random.** In reality, images may be missing because networks are down in the worst-hit areas. We cannot measure that here.
5. **No text-image reasoning.** Our fusion adds evidence from each side. The same-class shuffle shows that the specific pairing gave no benefit. A small neural network on the same features scored about the same (0.904), but we did not test cross-attention models.
6. **Near-duplicate images.** 116 of 1,534 test images (7.6%) have a near-duplicate in training. Without them the gain remains: image 0.862, early fusion 0.900, late fusion 0.903. Perceptual hashing can miss edited copies.
7. **One year, seven events, mostly English, one platform.** Results may not carry over to Urdu or Roman Urdu posts, other platforms or later years.
8. **Labels are noisy.** They are crowd judgements about text and image separately.
9. **The encoders may have seen similar public content.** MPNet and DINOv2 were pretrained on large web collections. We cannot check for overlap.
10. **Encoder choice is confounded with modality.** "Image beats text" really means "DINOv2 features beat MPNet features here".
11. **Timing is from one laptop on battery power,** with 500 posts and three runs. Trust the ratios more than the exact seconds.
12. **The confidence intervals cover test-set sampling only.** They do not cover retraining on different data. Cross-validation gives a similar gain, which is reassuring.
13. **Few baselines from the literature.** Ofli et al. (2020) report accuracies of 80.8 (text), 83.3 (image) and 84.4 (both) on the same dev and test sizes. Ours are 85.8, 87.9 and 91.5. Encoders and training row counts differ, so this is context and not a controlled comparison.

## Not done

- Fine-tuning either encoder [PROPOSED FUTURE WORK]
- CLIP or other joint text-image encoders [PROPOSED FUTURE WORK]
- Cross-attention fusion [PROPOSED FUTURE WORK]
- Five-class humanitarian categories [PROPOSED FUTURE WORK]
- Probability calibration beyond reporting Brier scores [NOT COMPLETED]
