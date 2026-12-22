# Viva preparation

Every number here comes from `results/`. If you forget a number, say "I can show you in the results table" and open `results/RESULTS.md`. Never guess.

## 1. The project in 60 seconds

> "During a disaster, people post thousands of tweets with photos, and responders cannot read them all. We classify each post as informative or not. Our question is whether using both the text and the image is worth it compared with using one. We used CrisisMMD, with about 12,700 labelled pairs. Text alone scores 0.84 macro-F1, image alone 0.87, and both together about 0.90. That gain is statistically reliable and larger than the 1-point bar we set before training. But simple early fusion becomes worse than plain text when images are missing. So we recommend late fusion with a fallback. We also found that fusion can fail on a new type of disaster, wildfires, which we report openly."

### Numbers to memorise

| What | Value |
|---|---|
| Pairs / tweets / events | 18,082 / 16,058 / 7 |
| Pairs where labels agree | 12,743 (70.5%) |
| Train / dev / test | 9,636 / 1,573 / 1,534 |
| Class balance | 66% informative, 34% not |
| Text / image / early / late (macro-F1) | 0.842 / 0.866 / 0.901 / 0.905 |
| Fusion gain (early against image) | +3.5 points, CI 1.8 to 5.2 |
| Early fusion, all images missing | 0.803, below text alone at 0.842 |
| Time per 1,000 posts: text / image / late / cascade | 2.3 / 17.9 / 20.9 / 12.5 s |

## 2. How the system works

1. **Input:** one tweet and one attached image.
2. **Text preprocessing:** repair broken characters, remove links, replace usernames with `@user`, split hashtags into words.
3. **Image preprocessing:** RGB, short side to 256, centre crop to 224 x 224, normalise. Shape 3 x 224 x 224.
4. **Text encoder (MPNet):** 768 numbers.
5. **Image encoder (DINOv2):** 768 numbers.
6. **Fusion:** early joins them (1,536 numbers). Late trains one classifier per input and averages probabilities, 0.45 text and 0.55 image.
7. **Classifier:** logistic regression gives a probability. At 0.5 or above the post is informative.
8. **Evaluation:** macro-F1 on 1,534 unseen test posts, with bootstrap intervals.

## 3. Concepts in plain language

Learn the bold sentence for each one, then the detail.

### Representations

- **TF-IDF: a word counts more if it is frequent in this tweet but rare across all tweets.** Each tweet becomes a long, mostly empty vector with one position per word or phrase. It knows nothing about meaning, so "flood" and "inundation" are unrelated.
- **Embedding: a list of numbers that places similar things close together.** Our tweets and images each become 768 numbers.
- **MPNet (`all-mpnet-base-v2`): a pretrained transformer that turns a sentence into 768 numbers.** It splits the text into word pieces, lets every piece attend to every other piece, then averages the results. It was trained so that sentences with similar meaning get similar vectors.
- **DINOv2 (`dinov2-base`): a pretrained vision transformer that turns an image into 768 numbers.** It cuts a 224 x 224 image into 14 x 14 pixel patches, which gives 16 x 16 = 256 patches, and adds one summary "class" token. We use that token. It learned from unlabelled images, by making different views of one image agree.
- **Feature extraction with frozen encoders: we use the pretrained networks as they are and never change their weights.** Only the small classifier on top is trained.
- **HSV histogram: how much of each hue, saturation and brightness is in the picture.** 16 bins for each of 3 channels gives 48 numbers. It is our cheap image baseline.

### Classifier

- **Logistic regression: a weighted sum of the features, squashed to a probability between 0 and 1.** `p = sigmoid(w · x + b)`. At 0.5 or more we predict "informative".
- **Regularisation (`C`): a brake on large weights to prevent overfitting.** Smaller `C` means a stronger brake.
- **Standardising: subtract the training mean and divide by the training standard deviation**, so no feature dominates because of its scale.
- **Class weight: makes mistakes on the smaller class cost more.** We let the dev set decide whether to use it.

### Fusion

- **Early fusion: join the two feature lists, then train one classifier.** 768 + 768 = 1,536 inputs.
- **Late fusion: train two classifiers, then average their probabilities.** `p = w · p_text + (1 - w) · p_image`.
- **Modality dropout: hide text or image at random during training, so the model learns to cope without it.** Two extra inputs say what is missing, giving 1,538.
- **Fallback: if one input is missing, use the classifier for the other.**
- **Cascade: ask the cheap model first and call the expensive one only when unsure.**
- **Why linear early fusion is limited:** its score is `text part + image part + bias`. It adds evidence from each side but cannot learn "this text changes the meaning of this image".

### Controls

- **Shuffled images: give each tweet someone else's image.** If fusion still improved, the gain would come from having more numbers and not from useful images.
- **Same-class shuffle: swap in an image from another tweet with the same label.** This asks whether the exact text-image match matters, or only the image's own evidence about the class.

### Metrics

Treat "informative" as positive.

- **Precision: of the posts we flagged, how many were truly informative?** Low precision wastes analysts' time.
- **Recall: of the truly informative posts, how many did we flag?** Low recall means missed information.
- **F1: the harmonic mean of precision and recall.** It is high only when both are high.
- **Macro-F1: the F1 of each class, averaged equally.** The smaller class counts as much as the larger one.
- **Balanced accuracy: the average of the recall for each class.**
- **ROC-AUC: the chance that a random informative post scores higher than a random uninformative one.** 0.5 is guessing and 1.0 is perfect. It does not depend on the threshold.
- **Confusion matrix: a 2 x 2 count of correct and wrong predictions by true class.**

### Statistics

- **Bootstrap: resample the test tweets with replacement 2,000 times and recompute the score each time.** The middle 95% of results is the confidence interval.
- **Paired: both models are scored on the same resampled tweets**, so shared difficulty cancels out.
- **McNemar's test: looks only at posts where exactly one of two models is right.** If they are equally good, those posts should split about 50/50.
- **Holm correction: testing several hypotheses raises the chance of a false alarm, so the p-value threshold gets stricter.**
- **Statistical significance asks "is it real?" Practical significance asks "is it big enough to matter?"** We fixed the second at 1.0 macro-F1 point before training.
- **Regret: how much worse fusion is, with an input missing, than a model that never expected that input.**

## 4. Research questions and answers

| Question | Expected | Found | Verdict |
|---|---|---|---|
| 1. Does fusion beat the best single modality? | Yes, by a small margin | +3.5 points (1.8 to 5.2) for early, +3.9 (2.4 to 5.5) for late | **Supported**, larger than expected |
| 2. Which modality is better alone? | Unsure | Image by 2.4 points. Borderline on test, clear in cross-validation (+3.2). Text wins when all posts are used with the either-one target | Depends on the target |
| 3. Early or late? | Within 1 point | -0.4 points, CI -1.5 to 0.75 | No clear difference. We **cannot** claim they are equal, because the interval goes past 1 point |
| 4. What happens when an input is missing? | Plain early fusion drops below the single model | Yes: 3.9 points below text when images are missing, 1.7 below image when text is missing | **Supported** |
| 5. Can fusion be made robust? | Yes | Fallback: no regret by construction. Dropout: within about half a point | **Supported** |
| 6. Is it worth the cost? | Image encoder dominates cost | Yes: 17.9 of 20.9 seconds. The cascade cuts 40% of the time for a 0.2-point loss that is not significant | Worth it for this use |
| 7. Does it work on a new disaster? | Smaller gain | Helped on 6 of 7, hurt on wildfires by 7.0 points | **Mixed** |

## 5. Questions and answers

### Problem and dataset

**1. What problem are you solving?**
Too many disaster posts and too few people to read them. We rank posts as informative or not, and ask whether processing images as well as text is worth it.

**2. Why is it a data mining problem?**
We extract useful patterns from large, noisy, mixed data: auditing, cleaning, feature representation, classification and evaluation.

**3. Why CrisisMMD?**
Text and image come from the same tweet, so they are truly aligned. Each was labelled separately, which is rare and lets us study agreement. It is also small enough for a laptop.

**4. Why binary classification?**
It is the first decision a triage system makes. With five categories, one class has only 9 test examples in the published split, too few for reliable conclusions.

**5. What is your contribution?**
A controlled comparison with cost, missing inputs and a shuffled-image control, using decision rules fixed in advance. Plus two warnings: the dataset's generic label is unreliable, and fusion can fail on an unseen disaster. We do not claim a new algorithm.

**6. What is wrong with the generic `label` field?**
When text and image labels disagree, it matches the text label 49% of the time and the image label 51%. Its meaning is unclear there, so training on it would add noise. We used the separate labels.

**7. Why use only posts where the labels agree?**
Then the post has one clear answer, and we can compare with the published baseline that did the same.

**8. Doesn't that bias the results?**
Yes. It removes 29.5% of pairs, and they are the confusing ones. So our scores are optimistic for a real stream. We tested all posts with an either-one target, and the gain over text shrank to 2.4 points for early fusion and 1.4 for late, where the interval includes zero.

**9. Is the either-one target the truth?**
No. It is a rule we applied to annotations. It also favours fusion, because you need both inputs to know the answer.

**10. Is the data imbalanced?**
Moderately, 66 to 34. Always saying "informative" gives 67% test accuracy but only 0.40 macro-F1. It also varies by event: Sri Lanka is only 27% informative.

### Splitting and leakage

**11. Why group by tweet ID?**
1,145 tweets have several images. If one tweet's images fell in both train and test, the model would see the same text twice, and the score would be inflated.

**12. Why is random row splitting dangerous?**
For exactly that reason. It splits rows, not tweets. We kept the official split and a test confirms zero shared tweets.

**13. Did you find any leakage?**
No shared tweets. But 116 of 1,534 test images are near-duplicates of training images. We removed them and re-scored: image 0.862, early 0.900, late 0.903. The conclusion holds.

**14. Why not tune on the test set?**
You would pick whatever fits those posts by luck, and the score would no longer estimate performance on new data. We tuned everything on dev.

**15. Which columns did you refuse to use?**
Annotator confidence, humanitarian and damage labels, and event name. They would not exist for a new tweet, and some reveal the answer.

### Models

**16. Why not fine-tune the encoders?**
Frozen features are quick, less likely to overfit, and make the comparison clean: only the input changes. The brief says large-scale training is not required. Fine-tuning might score higher. We did not test it.

**17. Why logistic regression?**
Good embeddings often make classes nearly linearly separable. It trains in under a second and is easy to explain. We checked a small neural network on the same features: 0.904 against 0.901 for early fusion, so the simple model was not holding us back.

**18. Why not train a CNN from scratch?**
We have under 10,000 training images. DINOv2 learned from a far larger collection, so its features should be much better than anything we could learn here.

**19. Why not use a transformer to fuse?**
It adds many parameters and tuning choices for a small dataset. It is the natural next step for learning text-image interactions, which our model does not do.

**20. Why MPNet and DINOv2?**
Both are strong general encoders with 768 outputs, so neither side has more features. Both have Apache 2.0 licences. They were trained separately, so neither already knows about the other modality.

**21. Why not CLIP?**
CLIP was trained on image-text pairs, so its two halves are already linked. We wanted independent representations. CLIP would be a good extra experiment.

**22. Why standardise before joining?**
So neither block dominates because its numbers are larger.

**23. How did you choose the late-fusion weight?**
We tried 0 to 1 in steps of 0.05 on dev and got 0.45 for text. It hardly matters: a simple average scores 0.904 against 0.905.

**24. Does fusion win only because it has more features?**
No. Reduced to 128 features by PCA it scores 0.906, which is fewer features than either single model. And with shuffled images, at the same 1,536 features, the gain disappears.

### Controls and missing data

**25. How do you know the model uses the images?**
We gave every tweet another tweet's image and retrained. The score fell from 0.901 to 0.842, the same as text alone.

**26. What does the same-class shuffle show?**
We swapped in an image from another tweet with the same label, and the score stayed high, at 0.919. So the model uses what the image says about the class. It does not use the link between this text and this image.

**27. Why is 0.919 higher than the real 0.901?**
Our explanation, which we have not proved: in real posts a difficult text often comes with a difficult image, so both sides fail together. Swapping breaks that link and errors become more independent.

**28. What happens if images are missing?**
Early fusion with a mean fill drops from 0.901 to 0.803. Late fusion with fallback drops to 0.842, the same as the text model.

**29. Why fill with the mean and not zeros?**
After standardising, the training mean *is* zero, so they are the same here. Raw zeros would be an unnatural value. Even the mean is unrealistic to the classifier, which is why we call it the naive baseline.

**30. Why does early fusion drop below the text model?**
It was trained to rely on both inputs. Without the image, only part of the evidence remains, and its decision boundary is wrong. It started calling too much informative: recall on the "not informative" class fell from 85% to 58%.

**31. Is fallback's zero regret a finding?**
No, it is true by construction, because it switches to the single model. The useful finding is how much the alternative loses.

**32. Is modality dropout better?**
It was nearly as robust, within about half a point, and slightly lower with full input (0.898). Fallback is simpler and at least as good here.

**33. Why 20 random masks?**
One random choice of missing posts could be lucky. We average 20 and use the same masks for every method.

### Evaluation

**34. Why macro-F1 and not accuracy?**
Accuracy rewards the majority class: always saying "informative" scores 67%. Macro-F1 weights both classes equally and gives that model 0.40.

**35. Which errors matter more?**
Missed informative posts, usually. Early fusion misses 55 and late fusion 79, but late fusion raises fewer false alarms, 51 against 77. If misses cost far more, you would lower the threshold or prefer early fusion with routing.

**36. What does your confidence interval mean?**
If we repeated the test-set sampling many times, about 95% of intervals built this way would contain the true gain. Ours is 1.8 to 5.2 points.

**37. Why both bootstrap and McNemar?**
Bootstrap gives an interval for the macro-F1 difference. McNemar tests whether the two models' errors differ. For image against text they gave p = 0.03 and p = 0.07, so we call that result borderline.

**38. Why Holm correction?**
We made three planned comparisons, and each extra test raises the chance of a false positive. The other comparisons are labelled exploratory.

**39. Did you check the result another way?**
Yes, 5-fold cross-validation inside training, keeping tweets and near-duplicate images together. The gain was 4.3 points for early and 3.7 for late.

### Decision, limits and future

**40. Is fusion worth its cost?**
For this use, yes. If you already run the image model, adding text costs about 17% more time and gains about 4 points. If you run only text, adding images costs about nine times more. The cascade is the compromise.

**41. When would you choose text only?**
When there is no GPU, bandwidth is poor, or images are rarely available. It is about nine times faster than late fusion.

**42. Why recommend late fusion when early fusion won on dev?**
Early fusion was the candidate, but it failed our robustness rule: 3.9 points of regret against a limit of 1.0. The rules then point to the best robust version.

**43. Did you change the rules after seeing results?**
No. They were committed to git before any model was trained, and the history shows it.

**44. What went wrong with wildfires?**
With wildfires removed from training, the text model had almost never seen fire-related tweets. It found only 41% of informative ones and pulled fusion down to 0.748, below image alone at 0.818.

**45. How would you fix that?**
Add a few labelled posts from the new event, or lower the weight of a modality that looks unfamiliar. We have not tested either.

**46. Would it work in Pakistan?**
We cannot claim that. The data is mostly English, and Urdu or Roman Urdu would need a multilingual encoder and local labels.

**47. What are the main limitations?**
Conflicting posts were excluded, missing data was simulated at random, there are only seven events from one year, and the model does not reason across text and image.

**48. What would you do with more time?**
Fine-tune the encoders, try cross-attention and CLIP, collect Urdu data, and test on a later disaster.

**49. Can this run without people?**
No. It misses about 8% of informative posts. It should order the queue for human reviewers.

**50. Did you use AI tools?**
Answer truthfully, following your course policy. Be ready to explain any file you are asked about.

## 6. Code you should be able to open and explain

| File | Be ready to explain |
|---|---|
| `src/crisisfuse/data.py` | How labels and splits are joined |
| `src/crisisfuse/fusion.py` | `concat`, `late`, `late_with_fallback`, `shuffled_partner`, `cascade` |
| `src/crisisfuse/models.py` | `tune_lr` (dev only) and `DropoutFusion` |
| `src/crisisfuse/evaluation.py` | How the paired bootstrap works |
| `scripts/run_experiments.py` | The order: train, choose on dev, score test |

## 7. Tonight's checklist

1. Read sections 1, 2 and 4 aloud twice.
2. Ask each other ten random questions from section 5.
3. Run the demo once on the laptop you will present with.
4. Time the talk. It must fit 7 to 10 minutes.
