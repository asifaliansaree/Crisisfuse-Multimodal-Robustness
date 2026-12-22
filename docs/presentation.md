# Presentation script

Ten slides, about 7.8 minutes plus a 90-second demo. The limit is 10 minutes, so rehearse with a timer. The deck is [CrisisFuse_slides.pptx](CrisisFuse_slides.pptx), with the same words in the speaker notes.

## Slide 1. When is a second modality worth it? (0.5 min)

- CrisisFuse: text and image fusion for disaster-tweet triage
- DS311 Data Mining, Complex Engineering Activity
- Asif Ali Ansaree, Ali Ahmad, Huzaifa

**Visual:** None, text only

**Say:** Good morning. We are Asif Ali Ansaree, Ali Ahmad and Huzaifa. Our project asks a simple engineering question: if you already have the text of a disaster tweet, is it worth processing the picture as well?

## Slide 2. Responders cannot read every post (0.5 min)

- Goal: flag posts that are informative for disaster response
- Images may help, but they cost time and bandwidth
- They may also be missing when networks fail
- So we measure accuracy, robustness and cost together

**Visual:** None, text only

**Say:** In a disaster, thousands of posts arrive with photos. We classify each as informative or not informative. Images can help, but they need a heavier model, and they may not load at all. So accuracy alone cannot answer our question.

## Slide 3. Text and image labels often disagree (1.1 min)

- 18,082 pairs, 16,058 tweets, 7 disasters
- We use the 70.5% where labels agree
- The generic label field is unreliable, so we rebuilt it
- No tweet appears in both train and test

**Visual:** ![Text and image labels often disagree](../results/figures/01_label_agreement.png)

**Say:** CrisisMMD labels the text and the image separately, and in almost 30 percent of posts they disagree. We found that the dataset's generic label behaves like a coin flip on those rows, so we used the separate labels. We keep posts where both agree. Look at the figure: top left and bottom right are agreement. The biggest disagreement, about 4,400 pairs, is an informative text with an uninformative picture, such as a real warning posted with a logo. We keep only posts where both agree. That gives one clear answer per post, but it removes the harder posts, and we come back to that. We also kept every tweet in a single split, because some tweets have up to four images.

## Slide 4. Two frozen encoders, two ways to fuse (0.8 min)

- Encoders are pretrained and not fine-tuned
- Same classifier and tuning for every system
- Settings chosen on dev; test used only at the end

**Visual:** Architecture diagram (drawn on the slide)

**Say:** Text goes through MPNet and the image through DINOv2. Each gives 768 numbers. Early fusion joins them into 1,536 numbers and trains one classifier. Late fusion trains two classifiers and averages their probabilities. Everything uses the same logistic regression and the same tuning, so only the input changes. We did not fine-tune the encoders. That keeps the comparison fair and lets the whole project run on a laptop. Settings were chosen on the development set, and the test set was scored once at the end.

## Slide 5. We fixed the decision rules before training (0.5 min)

- Gain of at least 1 macro-F1 point, interval above zero
- Must beat a shuffled-image control
- At most 1 point of regret when an input is missing
- At least 1,000 posts per minute

**Visual:** None, text only

**Say:** Before training we wrote down what would count as worth it, and committed it to git. Regret means: how much worse is fusion, with an input missing, than a model that never used that input? This stops us from choosing the rule after seeing the answer.

## Slide 6. Fusion beats either modality alone (1 min)

- Early fusion: +3.5 points over image (95% CI 1.8 to 5.2)
- Early and late fusion: no clear difference
- Shuffled images: the gain disappears

**Visual:** ![Fusion beats either modality alone](../results/figures/03_model_comparison.png)

**Say:** Text alone scores 0.842 and image alone 0.866. Fusion reaches about 0.90. The gain over image is 3.5 points, well above our 1-point bar. Each dot is a score, and each line is a 95 percent confidence interval. Notice that the green systems, which use both inputs, all sit together on the right. Early and late fusion are so close that we cannot say which is better. The grey point is our control: with someone else's image attached, the score falls back to text level. So the gain comes from real image information and not from having more features.

## Slide 7. Simple fusion breaks when images are missing (1.2 min)

- Early fusion falls 3.9 points below plain text
- Fallback and modality dropout avoid this
- Early fusion fails our robustness rule

**Visual:** ![Simple fusion breaks when images are missing](../results/figures/07_missing_modality.png)

**Say:** Now we hide inputs. Blue is ordinary early fusion. When all images are missing it scores 0.803, which is worse than never using images. The dashed line is the plain text model. On the left, images disappear step by step, from none to all. On the right we do the same with text. We used the same 20 random patterns for every method, so the comparison is fair. The orange line is late fusion with a fallback. It never drops below the dashed line, by design, because it simply switches to the model that still has input. The green line was trained with inputs randomly hidden, and it is almost as robust. So early fusion fails our third rule, and late fusion passes.

## Slide 8. Late fusion with fallback is our choice (0.8 min)

- Late fusion: 0.905 at 20.9 s per 1,000 posts
- Cascade: 0.903 at 12.5 s, about 40% faster
- Text only: 0.842 at 2.3 s, if compute is scarce

**Visual:** ![Late fusion with fallback is our choice](../results/figures/08_cost.png)

**Say:** The image model takes most of the time. Notice the scale: each step to the right is ten times slower. If you already run the image model, adding text costs only about 17 percent more time. We recommend late fusion with a fallback. If time matters, the cascade runs text first and calls the image model only when it is unsure, for about 58 percent of posts. It loses 0.2 points, which is not significant. [Run the demo here, about 90 seconds.]

## Slide 9. Fusion can fail on a new kind of disaster (0.8 min)

- Unseen events: fusion helped on 6 of 7
- On wildfires it was 7 points worse than image alone
- On all posts, the gain over text is only 1.4 to 2.4 points
- Missing data was simulated at random

**Visual:** ![Fusion can fail on a new kind of disaster](../results/figures/09_unseen_events.png)

**Say:** We also trained without one disaster and tested on it. Fusion helped six times out of seven. Orange squares are the image model, blue circles are text, and green triangles are fusion. In most rows the green triangle is furthest right. On wildfires it is not, because the text model had almost never seen tweets about fire. It missed most of the informative ones and dragged fusion down. Also, when we include posts whose labels disagree, the gain is much smaller. These are real limits.

## Slide 10. Worth it here, if missing inputs are handled (0.6 min)

- Yes: a reliable gain above our 1-point bar
- Use late fusion with fallback, or a cascade to save time
- Keep people in the loop: 8% of informative posts are missed
- Next: fine-tuning, cross-attention, Urdu data

**Visual:** None, text only

**Say:** To answer our question: yes, the second modality is worth it here, provided the system handles missing inputs. It should help people prioritise and not replace them. Next we would try fine-tuning, a model that learns how text and image relate, and Urdu data. Thank you. We are happy to take questions.
