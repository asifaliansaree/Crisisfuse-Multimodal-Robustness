"""Build docs/CrisisFuse_Project_Report.pdf. Result tables are read from results/. Needs Google Chrome (set CHROME to its path)."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T, M = ROOT / "results/tables", ROOT / "results/metrics"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
R = pd.read_csv(T / "main_results.csv").set_index("id")
C = pd.read_csv(T / "comparisons.csv")
MM, L, CV, O = (pd.read_csv(T / f"{n}.csv") for n in ("missing_modality", "loeo", "cv", "or_target"))
A, S, K, E = (json.loads((M / f"{n}.json").read_text()) for n in ("audit", "summary", "cost", "error_analysis"))
sec = {k: v["median"] for k, v in K["seconds_per_1000"].items()}


def table(head, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in head)
    return f"<table class='{cls}'><thead><tr>{h}</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</tbody></table>"


def fig(name, cap, w=100):
    return f"<figure><img style='width:{w}%' src='{(ROOT / 'results/figures' / (name + '.png')).as_uri()}'><figcaption>{cap}</figcaption></figure>"


def ul(*x):
    return "<ul>" + "".join(f"<li>{i}</li>" for i in x) + "</ul>"


def ci(k):
    return f"{R.macro_f1[k]:.3f} [{R.ci_low[k]:.3f}, {R.ci_high[k]:.3f}]"


def diff(r):
    return f"{100 * r['diff']:+.1f} [{100 * r.ci_low:+.1f}, {100 * r.ci_high:+.1f}]"


def pair(d, a, b):
    return diff(d[(d.a == a) & (d.b == b)].iloc[0])


def mm(which, method, rate=1.0):
    return MM[(MM.missing == which) & (MM.method == method) & (MM.rate == rate)].iloc[0].macro_f1


NAMES = {"B0": "Majority class", "T0": "Text: TF-IDF", "I0": "Image: colour histogram", "T1": "Text: MPNet", "I1": "Image: DINOv2", "E1": "Early fusion",
         "L0": "Late fusion, simple average", "L1": "Late fusion, weighted", "D1": "Early fusion + modality dropout", "K1": "Cascade",
         "P128": "Early fusion, reduced to 128", "P768": "Early fusion, reduced to 768", "N1": "Early fusion, shuffled images"}
main = table(["System", "Inputs", "Macro-F1 [95% CI]", "Accuracy", "Missed", "False alarms", "Sec. per 1,000"],
             [[f"<b>{NAMES[k]}</b>" if k == "L1" else NAMES[k], f"{int(R.dim[k]):,}", ci(k), f"{R.accuracy[k]:.3f}", int(R.fn[k]), int(R.fp[k]),
               f"{sec[k]:.2f}" if k in sec and sec[k] < 1 else f"{sec[k]:.1f}" if k in sec else "not timed"] for k in NAMES])
curve = lambda w: table(["Method", "0%", "25%", "50%", "75%", "100%"], [[n] + [f"{mm(w, m, r):.3f}" for r in (0, .25, .5, .75, 1)] for n, m in (  # noqa: E731
    ("Early fusion, mean fill", "E1 mean-fill"), ("Late fusion, fallback", "L1 fallback"), ("Modality dropout", "D1 dropout"),
    ("Single model on what survives", "Surviving modality only"))])
ev = {"srilanka_floods": "Sri Lanka Floods", "iraq_iran_earthquake": "Iraq-Iran Earthquake"}
unseen = table(["Held-out disaster", "Posts", "Text", "Image", "Late fusion", "Gain over better single model, points [95% CI]"],
               [[ev.get(r.event, r.event.replace("_", " ").title()), f"{r.n:,}", f"{r.T1:.3f}", f"{r.I1:.3f}", f"{r.L1:.3f}",
                 f"{100 * r.gain:+.1f} [{100 * r.ci_low:+.1f}, {100 * r.ci_high:+.1f}]"] for r in L[L.fusion == "L1"].itertuples()])
F = pd.read_csv(ROOT / "results/final_comparison_table.csv", keep_default_na=False, dtype=str)
final = table(["Configuration", "Method", "Macro-F1", "Accuracy", "Features", "Time", "Power"], F.iloc[:, [0, 1, 2, 3, 7, 8, 9]].values.tolist())
ofl = lambda k: f"{100 * R.accuracy[k]:.1f}"  # noqa: E731
late_time = sec["L1"]

FLOW = """<svg viewBox="0 0 760 210" font-family="Helvetica, Arial" font-size="12.5" text-anchor="middle">
<g stroke="#666" stroke-width="1.4" fill="none"><path d="M120 50H165M120 160H165M305 50H375M305 160H375M305 50L375 160M305 160L375 50M560 50L620 105M560 160L620 105"/></g>
<g><rect x="10" y="25" width="110" height="50" fill="#257de0"/><rect x="10" y="135" width="110" height="50" fill="#c2501a"/>
<rect x="165" y="25" width="140" height="50" fill="#257de0"/><rect x="165" y="135" width="140" height="50" fill="#c2501a"/>
<rect x="375" y="25" width="185" height="50" fill="#008f73"/><rect x="375" y="135" width="185" height="50" fill="#008f73"/><rect x="620" y="80" width="130" height="50" fill="#191919"/></g>
<g fill="#fff"><text x="65" y="54">Tweet text</text><text x="65" y="164">Image</text><text x="235" y="46">MPNet encoder</text><text x="235" y="63">768 numbers</text>
<text x="235" y="156">DINOv2 encoder</text><text x="235" y="173">768 numbers</text><text x="467" y="46">Early fusion</text><text x="467" y="63">join, then one classifier</text>
<text x="467" y="156">Late fusion</text><text x="467" y="173">two classifiers, then average</text><text x="685" y="101">Informative?</text><text x="685" y="118">probability</text></g></svg>"""

CSS = """@page{size:A4;margin:18mm 17mm 17mm}*{box-sizing:border-box}body{font:10.5pt/1.45 Helvetica,Arial,sans-serif;color:#191919;margin:0}
h1{font-size:25pt;line-height:1.15;margin:0 0 6pt}h2{font-size:16pt;margin:22pt 0 6pt;break-after:avoid}h3{font-size:11.5pt;margin:13pt 0 3pt;break-after:avoid}
p{margin:0 0 7pt}ul,ol{margin:0 0 8pt;padding-left:16pt}li{margin-bottom:3pt}.sub{color:#555;font-size:12pt;margin-bottom:14pt}
table{border-collapse:collapse;width:100%;margin:6pt 0 11pt;font-size:9pt;line-height:1.35}th{text-align:left;border-bottom:1.2pt solid #191919;padding:4pt 5pt;vertical-align:bottom}
td{border-bottom:.5pt solid #d8d8d8;padding:4pt 5pt;vertical-align:top}tr,table{break-inside:avoid}thead{display:table-header-group}
figure{margin:8pt 0 12pt;break-inside:avoid;text-align:center}figcaption{font-size:9pt;color:#555;text-align:left;margin-top:3pt}svg{width:100%}
code,pre{font-family:Menlo,monospace;font-size:8.6pt}pre{background:#f4f4f4;padding:7pt 9pt;margin:4pt 0 9pt;white-space:pre-wrap;break-inside:avoid}
.new{break-before:page}.qa p{margin:0 0 2pt}.qa .q{font-weight:bold;break-after:avoid;margin-top:8pt}a{color:#1b64be;text-decoration:none}"""

BODY = f"""
<h1>When is a second modality worth it?</h1>
<p class="sub">CrisisFuse: combining text and images to triage disaster tweets. Complete project report and presenter's guide.<br>
Asif Ali Ansaree, Ali Ahmad, Huzaifa<br>DS311 Data Mining, Complex Engineering Activity · NUST SEECS · December 2026</p>

<h2 style="margin-top:0">1. Summary</h2>
<p>During a disaster, people post thousands of tweets with photos. This project builds a system that decides whether each post is <b>informative</b> for responders, and asks an engineering question:
is it worth processing the image as well as the text?</p>
<p><b>Answer: yes on this data, if the system can cope with missing inputs.</b></p>
{table(["Finding", "Evidence"], [
 ["Fusion beats either input alone", f"Text {R.macro_f1['T1']:.3f}, image {R.macro_f1['I1']:.3f}, late fusion {R.macro_f1['L1']:.3f} macro-F1. Early fusion gains {pair(C, 'E1', 'I1')} points over image"],
 ["Simple early fusion is fragile", f"With every image missing it scores {mm('image', 'E1 mean-fill'):.3f}, below plain text at {R.macro_f1['T1']:.3f}"],
 ["The images really matter", f"With shuffled images, the score falls to {S['shuffle']['retrained']['macro_f1_mean']:.3f}, the level of text alone"],
 ["Most of the cost is the image model", f"{sec['I1']:.1f} of {late_time:.1f} seconds per 1,000 posts"],
 ["Fusion can fail on a new disaster", "It helped on 6 of 7 unseen disasters, but on wildfires it was 7 points worse than image alone"]])}
<p><b>Recommendation:</b> late fusion with a fallback to whichever input is available. If time is limited, use the cascade, which is about {100 * (1 - sec['K1'] / late_time):.0f}% faster with nearly the same score.</p>
<p><b>How to use this report.</b> Sections 2 to 9 explain what was done and what was found. Section 10 lists the work step by step. Section 11 shows how to run it. Section 12 says what to do for the presentation and viva. Section 13 explains the technical terms.</p>

<h2>2. The problem</h2>
<p>The course brief asks whether combining several kinds of data gives a meaningful advantage over using each one separately. We study this with tweets, because each post naturally has two modalities: its text and its attached picture.</p>
<p><b>Task:</b> binary classification. Given a tweet and its image, predict <i>informative</i> or <i>not informative</i>. The same task is used for every system, so the results can be compared.</p>
<p><b>Why it is not obvious that fusion wins:</b></p>
{ul("Images need a heavier pipeline to store, transfer and process.", "Images may not load when networks are damaged.", "Text and image may repeat the same information, so the second adds little.", "A model that expects both inputs may break when one is missing.")}

<h2>3. The dataset</h2>
<p>We used <a href="https://huggingface.co/datasets/QCRI/CrisisMMD">CrisisMMD v2.0</a> from the Qatar Computing Research Institute: {A['rows']:,} tweet-image pairs from {A['unique_tweets']:,} tweets about {A['events']} disasters in 2017. People labelled the text and the image of each post separately.</p>
{table(["Property", "Value"], [
 ["Pairs where text and image labels agree", f"{A['agreed_rows']:,} ({A['agreed_rows'] / A['rows']:.1%})"],
 ["Text informative, image not", f"{A['text_yes_image_no']:,}"], ["Image informative, text not", f"{A['text_no_image_yes']:,}"],
 ["Agreed pairs: informative / not informative", f"{A['agreed_label']['informative']:,} / {A['agreed_label']['not_informative']:,}"],
 ["Train / dev / test pairs used", f"{S['rows']['train']:,} / {S['rows']['dev']:,} / {S['rows']['test']:,}"],
 ["Tweets with more than one image", f"{A['tweets_with_multiple_images']:,}"], ["Tweets shared between train, dev and test", "0"],
 ["Corrupt images, missing text or missing labels", "0"], ["Tweets with broken character encoding, repaired", f"{A['mojibake_tweets']:,}"]])}
{fig("01_label_agreement", "Figure 1. Text and image labels agree on about seven posts in ten.", 58)}
<h3>Three data problems we found</h3>
<ol><li><b>The ready-made label is unreliable.</b> When text and image labels disagree, the dataset's general <code>label</code> field matches the text label {A['json_label_on_disagreements']['matches_text']:.0%} of the time and the image label {A['json_label_on_disagreements']['matches_image']:.0%}. We rebuilt the labels from the separate annotation files.</li>
<li><b>Labels conflict in {1 - A['agreed_rows'] / A['rows']:.1%} of pairs.</b> The main experiment uses only pairs that agree, because they have one clear answer. This makes the task easier than real life, so we also tested all posts (Section 8).</li>
<li><b>Some images repeat.</b> {A['near_duplicate_images_phash_le_4']['test']['near_duplicate_image_in_train']} of {A['near_duplicate_images_phash_le_4']['test']['rows']:,} test images have a near-duplicate in training. Without them, image alone scores {S['test_without_near_duplicate_images']['I1']:.3f} and late fusion {S['test_without_near_duplicate_images']['L1']:.3f}, so the conclusion holds.</li></ol>
{fig("02_events", "Figure 2. The share of informative posts changes a lot between events. Sri Lanka is the reverse of the others.", 80)}

<h2>4. How the system works</h2>
{FLOW}
{table(["Step", "What happens", "Why"], [
 ["Clean the text", "Repair characters, remove links, replace usernames with @user, split hashtags into words", "Removes noise and personal identifiers"],
 ["Prepare the image", "Convert to RGB, resize, crop to 224 x 224, normalise", "Matches what the encoder was trained on"],
 ["Encode the text", "<code>all-mpnet-base-v2</code> gives 768 numbers", "Posts with similar meaning get similar numbers"],
 ["Encode the image", "<code>dinov2-base</code> gives 768 numbers", "Captures visual content without needing labels"],
 ["Classify", "Logistic regression gives a probability; 0.5 or more means informative", "Fast, strong on good features, easy to explain"],
 ["Fuse", "Early: join to 1,536 numbers. Late: average two probabilities (0.45 text, 0.55 image)", "Compares two places to combine information"]])}
<p>Both encoders are <b>frozen</b>: we use them as they are and train only the small classifier. This keeps the comparison fair and lets the project run on a laptop.</p>
<h3>Systems compared</h3>
{ul("<b>Simple baselines:</b> always predict the majority class, TF-IDF for text, colour histogram for images.", "<b>Single modality:</b> MPNet text model, DINOv2 image model.",
 "<b>Fusion:</b> early fusion, late fusion with equal or tuned weights.", "<b>Robust versions:</b> late fusion with fallback, and early fusion trained with inputs randomly hidden (modality dropout).",
 "<b>Cascade:</b> run text first, and call the image model only when the text model is less than 90% sure.", "<b>Control:</b> early fusion with images shuffled between tweets.")}

<h2>5. How we kept the experiment fair</h2>
{ul("Models learned from <b>train</b>. Every setting was chosen on <b>dev</b>. <b>Test</b> was used only for final scores.", "No tweet appears in more than one part.", "Every system had the same classifier type and the same number of settings to try.",
 "Annotator confidence, damage labels and event names were never given to the models.", "Decision rules were written and committed to git before any model was trained.")}
<h3>Rules fixed in advance</h3>
{table(["Gate", "Rule", "Early fusion", "Late fusion + fallback"], [
 ["1. Performance", "At least 1.0 point better than the best single model, interval above zero", f"Pass: {pair(C, 'E1', 'I1')}", f"Pass: {pair(C, 'L1', 'I1')}"],
 ["2. Real images", "Beats shuffled images", f"Pass: {pair(C, 'E1', 'N1')}", "Tested on early fusion only"],
 ["3. Robustness", "At most 1.0 point worse than the surviving single model when an input is missing", f"<b>Fail:</b> {100 * (R.macro_f1['T1'] - mm('image', 'E1 mean-fill')):.1f} (no images), {100 * (R.macro_f1['I1'] - mm('text', 'E1 mean-fill')):.1f} (no text)", "Pass: 0, by design"],
 ["4. Speed", "At least 1,000 posts per minute", f"Pass: about {60000 / sec['E1']:,.0f}", f"Pass: about {60000 / sec['L1']:,.0f}"]])}
<p>Early fusion fails gate 3, so the rules point to the best robust version: late fusion with fallback.</p>

<h2>6. Main results</h2>
<p>Scores are on {S['rows']['test']:,} test posts. Macro-F1 is the main measure because it treats both classes equally. "Missed" counts informative posts the system rejected.</p>
{main}
{fig("03_model_comparison", "Figure 3. All systems that use both inputs sit clearly to the right of the single-modality systems.", 88)}
<h3>What the comparisons say</h3>
{table(["Comparison", "Difference in points [95% CI]", "Reading"], [
 ["Early fusion − image", pair(C, "E1", "I1"), "Clear gain, above the 1-point rule"], ["Late fusion − image", pair(C, "L1", "I1"), "Clear gain"], ["Late fusion − text", pair(C, "L1", "T1"), "Clear gain"],
 ["Early − late fusion", pair(C, "E1", "L1"), "No clear difference"], ["Image − text", pair(C, "I1", "T1"), "Image looks better, but the evidence is borderline (McNemar p = 0.07)"], ["Cascade − late fusion", pair(C, "K1", "L1"), "No clear loss"]])}
<p>The three planned comparisons (fusion against the best single model, early against late, real against shuffled images) were corrected for multiple testing. The rest are exploratory. Cross-validation inside the training data agrees: early fusion gains {pair(CV, 'E1', 'I1')} points over image.</p>
{fig("05_confusion_matrices", "Figure 4. Fusion reduces missed posts. Early fusion misses fewest; late fusion raises fewer false alarms.")}

<h2>7. What happens when an input is missing</h2>
<p>We hid images, then text, from 0% to 100% of test posts. Each level was repeated with 20 random patterns, and every system faced the same patterns.</p>
{fig("07_missing_modality", "Figure 5. Below the dashed line, fusion is worse than never having used the missing input at all.", 88)}
<h3>Images missing</h3>{curve("image")}<h3>Text missing</h3>{curve("text")}
{ul("Early fusion was trained to expect both inputs. When one disappears, its decisions become unreliable.", "Fallback switches to the single model, so at 100% missing it equals that model by design. This is a property of the method and not a discovery.", "Modality dropout is almost as robust, within about half a point.")}
<h3>Does the model really use the images?</h3>
{table(["Test", "Macro-F1", "Meaning"], [["Real images", f"{R.macro_f1['E1']:.3f}", "Normal early fusion"],
 ["Images shuffled, model retrained", f"{S['shuffle']['retrained']['macro_f1_mean']:.3f}", "The gain disappears, so it came from real image information"],
 ["Image from another post of the same class", f"{S['shuffle']['test_only_same_class']['macro_f1_mean']:.3f}", "The exact text-image match does not matter. The model adds up two separate pieces of evidence"]])}

<h3>Final comparison table</h3>{final}
<p>Time is seconds per 1,000 posts. The missing-modality rows were timed on mains power and the others on battery, where the same laptop is slower, so compare times only within one group.</p>

<h2>8. Cost, new disasters and limitations</h2>
{fig("08_cost", "Figure 6. Each step to the right is ten times slower. Measured on an Apple M1 Pro on battery power, 500 posts, three runs.", 72)}
{ul(f"If you already run the image model, adding text costs about {100 * (sec['L1'] / sec['I1'] - 1):.0f}% more time.", f"If you run only text, adding images takes about {sec['L1'] / sec['T1']:.0f} times as long.", f"The cascade called the image model for {S['cascade_test_image_calls']:.0%} of posts.")}
<h3>Testing on a disaster the model never saw</h3>{unseen}
<p>Fusion helped on six and hurt on one. With wildfires removed from training, the text model had almost never seen fire: {E['share_of_tweets_mentioning_fire']['wildfires']:.0%} of wildfire tweets mention it, against {E['share_of_tweets_mentioning_fire']['other_events_informative']:.1%} of informative tweets from other events. It found only {E['T']['recall_inf']:.0%} of informative posts and pulled fusion down.</p>
<h3>Limitations</h3>
<ol><li><b>Hard posts were excluded.</b> On all posts, counting a post as informative if either label says so, early fusion beats text by {pair(O, 'E1', 'T1')} points and late fusion by {pair(O, 'L1', 'T1')}. The second interval includes zero, so the benefit of our recommended system on all posts is uncertain.</li>
<li>Missing inputs were simulated at random. Real failures may be linked to how bad the disaster is.</li><li>The model does not learn how a text and its image relate to each other.</li>
<li>The data covers seven events from one year, one platform and mostly English. We cannot claim it works for Urdu or Roman Urdu.</li><li>"Image beats text" depends on the encoders and the target. With the either-label target, text wins.</li>
<li>The encoders were not fine-tuned, and CLIP and cross-attention were not tested.</li><li>Late fusion still missed {int(R.fn['L1'])} of {int(R.fn['L1'] + R.tp['L1']):,} informative posts, so people must stay in charge.</li></ol>
<p><b>Comparison with published work.</b> Ofli et al. (2020) report accuracy of 80.8 (text), 83.3 (image) and 84.4 (both) with the same dev and test sizes. Ours are {ofl('T1')}, {ofl('I1')} and {ofl('L1')}. The encoders and training rows differ, so this is context and not a controlled comparison.</p>

<h2>9. Conclusion</h2>
<p>The second modality is worth it here: the gain is reliable and above the bar set in advance. But how the inputs are combined matters as much as whether they are combined. Early and late fusion score about the same with complete data, but plain early fusion becomes worse than a single model when an input disappears. A fallback prevents that, and modality dropout comes close.</p>

<h2>10. What was done, step by step</h2>
{table(["Step", "Work done", "Where to find it"], [
 ["1. Set the rules", "Wrote what would count as \"worth it\" before training", "<code>DECISION_RULES.md</code>"],
 ["2. Get the data", "Downloaded 18,082 images and the annotation files", "<code>scripts/download_data.py</code>"],
 ["3. Audit", "Checked labels, splits, duplicates and damaged files", "<code>scripts/audit_dataset.py</code>, notebook 01"],
 ["4. Preprocess", "Cleaned text and images separately", "<code>src/crisisfuse/preprocessing.py</code>"],
 ["5. Extract features", "Turned every text and image into 768 numbers", "<code>src/crisisfuse/encoders.py</code>"],
 ["6. Baselines", "Trained text-only and image-only models", "<code>src/crisisfuse/models.py</code>, notebook 02"],
 ["7. Fusion", "Built early fusion, late fusion, dropout and cascade", "<code>src/crisisfuse/fusion.py</code>, notebook 02"],
 ["8. Missing inputs", "Hid text or images at five levels", "<code>scripts/run_experiments.py</code>, notebook 03"],
 ["9. Evaluate", "Scores, intervals, significance tests, timing", "<code>src/crisisfuse/evaluation.py</code>, <code>results/RESULTS.md</code>"],
 ["10. Extra checks", "Cross-validation, unseen disasters, all posts, small neural network", "<code>scripts/run_extensions.py</code>"],
 ["11. Test the code", "22 automated tests, plus an identical re-run of the main experiments from a fresh copy", "<code>tests/</code>"],
 ["12. Document", "README, slides, viva guide, demo, this report", "<code>docs/</code>"]])}

<h2>11. How to run it</h2>
<p><b>On a new computer.</b> You need Python 3.11 or newer (tested on 3.14.6, on a Mac only), about 2.5 GB of space for data and 1 GB for models.</p>
<pre>git clone https://github.com/asifaliansaree/Crisisfuse-Multimodal-Robustness.git
cd Crisisfuse-Multimodal-Robustness
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run_all.sh</pre>
<p><code>run_all.sh</code> does everything in order: download, audit, features, experiments, figures, report, tests. On our laptop the download took about 25 minutes and feature extraction about 6.5. Each step was run separately; the single command has not been run from start to finish.</p>
<p><b>The demo</b>, on the laptop that already has the data and models:</p>
<pre>.venv/bin/python scripts/demo.py --image-id 909437299640778752_0
.venv/bin/python scripts/demo.py --image-id 909700593093976064_0
.venv/bin/python scripts/demo.py --text "Bridge collapsed near the river, families need boats"</pre>
<p><b>The tests:</b></p><pre>.venv/bin/python -m pytest -q</pre>

<h2 class="new">12. What to do for the presentation and viva</h2>
<h3>The night before</h3>
<ol><li>Read Sections 1, 5, 6 and 7 of this report until you can explain them without looking.</li><li>Rehearse the ten slides with a timer. The talk is about 7.7 minutes plus a 90-second demo. The limit is 10 minutes.</li>
<li>Run both demo commands on the laptop you will use.</li><li>Practise the questions below aloud. All 50 are in <code>docs/viva_preparation.md</code>.</li><li>Charge the laptop, pack the charger, and keep a copy of the slides on a USB stick.</li></ol>
<h3>On the day</h3>
<ol><li>Open the slides, a terminal in the project folder, and <code>results/RESULTS.md</code> before you start.</li><li>Run the demo once to warm it up.</li><li>Present, then run the demo at slide 8.</li>
<li>If the demo fails, open <code>notebooks/02_baselines_and_fusion.ipynb</code>, which already shows its results.</li><li>If you do not know an answer, say what you would check. Do not guess a number.</li></ol>
<h3>Numbers to remember</h3>
{table(["Fact", "Value"], [["Pairs, tweets, disasters", f"{A['rows']:,}, {A['unique_tweets']:,}, {A['events']}"], ["Pairs used", f"{A['agreed_rows']:,}"],
 ["Text, image, early, late", ", ".join(f"{R.macro_f1[k]:.3f}" for k in ("T1", "I1", "E1", "L1"))], ["Gain of early fusion over image", pair(C, "E1", "I1") + " points"],
 ["Early fusion with no images", f"{mm('image', 'E1 mean-fill'):.3f}"], ["Seconds per 1,000: text, image, late, cascade", ", ".join(f"{sec[k]:.1f}" for k in ("T1", "I1", "L1", "K1"))]])}
<h3>Questions you should expect</h3><div class="qa">
""" + "".join(f"<p class='q'>{q}</p><p>{a}</p>" for q, a in [
    ("Why is this multimodal?", "Each post has a text and an image that were published together, so both describe the same event."),
    ("Why macro-F1 and not accuracy?", f"Always answering \"informative\" gives {R.accuracy['B0']:.0%} accuracy but only {R.macro_f1['B0']:.2f} macro-F1. Macro-F1 treats both classes equally."),
    ("Why not fine-tune the encoders?", "Frozen features are fast, less likely to overfit, and keep the comparison fair. Fine-tuning might score higher. We did not test it."),
    ("Why logistic regression?", "The encoders already do the hard work. A small neural network on the same fused features scored about the same: 0.904 against 0.901."),
    ("Why split by tweet?", "Some tweets have several images. If they were split between train and test, the model would see the same text twice."),
    ("Does fusion win only because it has more features?", f"No. Reduced to 128 features, fewer than either single model, it still scores {R.macro_f1['P128']:.3f}. With shuffled images the gain disappears."),
    ("Early fusion won on dev. Why recommend late fusion?", "Because our rules also test robustness. Early fusion failed that rule when images were missing."),
    ("Is the zero loss with fallback a result?", "No, it is true by design. The useful result is how much early fusion loses without it."),
    ("What does the confidence interval mean?", "It is a range of plausible values for the true gain. Ours is well above zero, so the gain is unlikely to be luck from this test set."),
    ("Where does your system fail?", "On a new type of disaster. With wildfires unseen, fusion was 7 points worse than image alone."),
    ("What is the biggest limitation?", "We removed posts whose text and image labels disagree, and those are probably the hardest ones."),
    ("Did you use AI tools?", "Answer truthfully and follow the course policy. Make sure you can explain every file you are asked about.")]) + f"""</div>

<h2>13. Terms in plain language</h2>
{table(["Term", "Meaning"], [
 ["Modality", "One kind of data, such as text or image"], ["Embedding", "A list of numbers that places similar items close together"], ["MPNet, DINOv2", "Pretrained networks that turn a sentence or an image into 768 numbers"],
 ["TF-IDF", "Counts words, giving more weight to words that are frequent here but rare elsewhere"], ["Logistic regression", "A weighted sum of features turned into a probability"],
 ["Early fusion", "Join the features, then classify once"], ["Late fusion", "Classify each input, then average the probabilities"], ["Modality dropout", "Hide an input at random during training so the model learns to cope"],
 ["Fallback", "Use the other model when an input is missing"], ["Regret", "How much worse fusion is, with an input missing, than a model that never needed it"], ["Precision", "Of the posts we flagged, how many were informative"],
 ["Recall", "Of the informative posts, how many we flagged"], ["Macro-F1", "F1 for each class, averaged equally. F1 balances precision and recall"], ["Bootstrap", "Resample the test posts many times to see how much a score could vary"],
 ["McNemar's test", "Checks whether two models differ, using only posts where exactly one is right"], ["Data leakage", "Test information reaching training, which makes scores look too good"]])}

<h2>14. Sources and licences</h2>
{ul('Alam, Ofli and Imran. <i>CrisisMMD: Multimodal Twitter Datasets from Natural Disasters.</i> ICWSM 2018. <a href="https://arxiv.org/abs/1805.00713">arXiv:1805.00713</a>',
 'Ofli, Alam and Imran. <i>Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response.</i> ISCRAM 2020. <a href="https://arxiv.org/abs/2004.11838">arXiv:2004.11838</a>',
 'Encoders: <a href="https://huggingface.co/sentence-transformers/all-mpnet-base-v2">all-mpnet-base-v2</a> and <a href="https://huggingface.co/facebook/dinov2-base">dinov2-base</a>, both Apache 2.0',
 'CrisisMMD is CC BY-NC-SA 4.0. Its images and tweets are not included in the repository. Our code is MIT.',
 'Project code: <a href="https://github.com/asifaliansaree/Crisisfuse-Multimodal-Robustness">github.com/asifaliansaree/Crisisfuse-Multimodal-Robustness</a>')}
"""

if __name__ == "__main__":
    out = ROOT / "docs/CrisisFuse_Project_Report.pdf"
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>CrisisFuse project report</title><style>{CSS}@page{{@bottom-right{{content:counter(page);font:8pt Helvetica;color:#666}}}}</style><body>{BODY}</body></html>", encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer", f"--print-to-pdf={out}", page.as_uri()],
                       check=True, timeout=90, capture_output=True)
    print(out.name, out.stat().st_size // 1024, "KB")
