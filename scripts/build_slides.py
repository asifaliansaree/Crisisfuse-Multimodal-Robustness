"""Build docs/CrisisFuse_slides.pptx and docs/presentation.md from one slide list."""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
INK, SOFT, BLUE, ORANGE, AQUA = (RGBColor.from_string(c) for c in ("191919", "666666", "257DE0", "F47230", "008F73"))

# title, minutes, bullets, visual (figure name, "table", "flow" or None), what to say
SLIDES = [
    ("When is a second modality worth it?", 0.5, ["CrisisFuse: text and image fusion for disaster-tweet triage", "DS311 Data Mining, Complex Engineering Activity", "Asif Ali Ansaree, Ali Ahmad, Huzaifa"], None,
     "Good morning. We are Asif Ali Ansaree, Ali Ahmad and Huzaifa. Our project asks a simple engineering question: if you already have the text of a disaster tweet, is it worth processing the picture as well?"),
    ("Responders cannot read every post", 0.75, ["Goal: flag posts that are informative for disaster response", "Images may help, but they cost time and bandwidth", "They may also be missing when networks fail", "So we measure accuracy, robustness and cost together"], None,
     "In a disaster, thousands of posts arrive with photos. We classify each as informative or not informative. Images can help, but they need a heavier model, and they may not load at all. So accuracy alone cannot answer our question."),
    ("Text and image labels often disagree", 1.25, ["18,082 pairs, 16,058 tweets, 7 disasters", "We use the 70.5% where labels agree", "The generic label field is unreliable, so we rebuilt it", "No tweet appears in both train and test"], "01_label_agreement",
     "CrisisMMD labels the text and the image separately, and in almost 30 percent of posts they disagree. We found that the dataset's generic label behaves like a coin flip on those rows, so we used the separate labels. We keep posts where both agree. Look at the figure: top left and bottom right are agreement. The biggest disagreement, about 4,400 pairs, is an informative text with an uninformative picture, such as a real warning posted with a logo. We keep only posts where both agree. That gives one clear answer per post, but it removes the harder posts, and we come back to that. We also kept every tweet in a single split, because some tweets have up to four images."),
    ("Two frozen encoders, two ways to fuse", 1.0, ["Encoders are pretrained and not fine-tuned", "Same classifier and tuning for every system", "Settings chosen on dev; test used only at the end"], "flow",
     "Text goes through MPNet and the image through DINOv2. Each gives 768 numbers. Early fusion joins them into 1,536 numbers and trains one classifier. Late fusion trains two classifiers and averages their probabilities. Everything uses the same logistic regression and the same tuning, so only the input changes. We did not fine-tune the encoders. That keeps the comparison fair and lets the whole project run on a laptop. Settings were chosen on the development set, and the test set was scored once at the end."),
    ("We fixed the decision rules before training", 0.75, ["Gain of at least 1 macro-F1 point, interval above zero", "Must beat a shuffled-image control", "At most 1 point of regret when an input is missing", "At least 1,000 posts per minute"], None,
     "Before training we wrote down what would count as worth it, and committed it to git. Regret means: how much worse is fusion, with an input missing, than a model that never used that input? This stops us from choosing the rule after seeing the answer."),
    ("Fusion beats either modality alone", 1.25, ["Early fusion: +3.5 points over image (95% CI 1.8 to 5.2)", "Early and late fusion: no clear difference", "Shuffled images: the gain disappears"], "03_model_comparison",
     "Text alone scores 0.842 and image alone 0.866. Fusion reaches about 0.90. The gain over image is 3.5 points, well above our 1-point bar. Each dot is a score, and each line is a 95 percent confidence interval. Notice that the green systems, which use both inputs, all sit together on the right. Early and late fusion are so close that we cannot say which is better. The grey point is our control: with someone else's image attached, the score falls back to text level. So the gain comes from real image information and not from having more features."),
    ("Simple fusion breaks when images are missing", 1.25, ["Early fusion falls 3.9 points below plain text", "Fallback and modality dropout avoid this", "Early fusion fails our robustness rule"], "07_missing_modality",
     "Now we hide inputs. Blue is ordinary early fusion. When all images are missing it scores 0.803, which is worse than never using images. The dashed line is the plain text model. On the left, images disappear step by step, from none to all. On the right we do the same with text. We used the same 20 random patterns for every method, so the comparison is fair. The orange line is late fusion with a fallback. It never drops below the dashed line, by design, because it simply switches to the model that still has input. The green line was trained with inputs randomly hidden, and it is almost as robust. So early fusion fails our third rule, and late fusion passes."),
    ("Late fusion with fallback is our choice", 1.0, ["Late fusion: 0.905 at 20.9 s per 1,000 posts", "Cascade: 0.903 at 12.5 s, about 40% faster", "Text only: 0.842 at 2.3 s, if compute is scarce"], "08_cost",
     "The image model takes most of the time. Notice the scale: each step to the right is ten times slower. If you already run the image model, adding text costs only about 17 percent more time. We recommend late fusion with a fallback. If time matters, the cascade runs text first and calls the image model only when it is unsure, for about 58 percent of posts. It loses 0.2 points, which is not significant. [Run the demo here, about 90 seconds.]"),
    ("Fusion can fail on a new kind of disaster", 1.0, ["Unseen events: fusion helped on 6 of 7", "On wildfires it was 7 points worse than image alone", "On all posts, the gain over text is only 1.4 to 2.4 points", "Missing data was simulated at random"], "09_unseen_events",
     "We also trained without one disaster and tested on it. Fusion helped six times out of seven. Orange squares are the image model, blue circles are text, and green triangles are fusion. In most rows the green triangle is furthest right. On wildfires it is not, because the text model had almost never seen tweets about fire. It missed most of the informative ones and dragged fusion down. Also, when we include posts whose labels disagree, the gain is much smaller. These are real limits."),
    ("Worth it here, if missing inputs are handled", 0.5, ["Yes: a reliable gain above our 1-point bar", "Use late fusion with fallback, or a cascade to save time", "Keep people in the loop: 8% of informative posts are missed", "Next: fine-tuning, cross-attention, Urdu data"], None,
     "To answer our question: yes, the second modality is worth it here, provided the system handles missing inputs. It should help people prioritise and not replace them. Next we would try fine-tuning, a model that learns how text and image relate, and Urdu data. Thank you. We are happy to take questions."),
]


def text(slide, x, y, w, h, paras, size, color=INK, bold=False, align=PP_ALIGN.LEFT, gap=10, anchor=MSO_ANCHOR.TOP):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        r = p.add_run()
        r.text, r.font.size, r.font.bold, r.font.name = t, Pt(size), bold, "Arial"
        r.font.color.rgb = color


def flow(s):
    def box(x, y, w, t, c):
        b = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(.95))
        b.fill.solid()
        b.fill.fore_color.rgb = c
        b.line.fill.background()
        b.shadow.inherit = False
        for i, line in enumerate(t.split("\n")):
            p = b.text_frame.paragraphs[0] if i == 0 else b.text_frame.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text, r.font.size, r.font.name, r.font.bold = line, Pt(15), "Arial", i == 0
            r.font.color.rgb = RGBColor(255, 255, 255)
        return b

    def join(a, b):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
        c.begin_connect(a, 3)
        c.end_connect(b, 1)
        c.line.color.rgb, c.line.width = SOFT, Pt(1.5)

    dark_orange = RGBColor.from_string("C2501A")
    t, i = box(.7, 1.75, 1.9, "Tweet text", BLUE), box(.7, 3.65, 1.9, "Image", dark_orange)
    te, ie = box(3.3, 1.75, 2.3, "MPNet\n768 numbers", BLUE), box(3.3, 3.65, 2.3, "DINOv2\n768 numbers", dark_orange)
    e, l = box(6.4, 1.75, 3.2, "Early fusion\njoin: 1,536 numbers", AQUA), box(6.4, 3.65, 3.2, "Late fusion\naverage two predictions", AQUA)
    o = box(10.4, 2.7, 2.2, "Informative?\nprobability", INK)
    for a, b in ((t, te), (i, ie), (te, e), (ie, e), (te, l), (ie, l), (e, o), (l, o)):
        join(a, b)


# Speaking time from the word count at 125 words a minute, plus 10 seconds per slide change
SLIDES = [(t, round(len(say.split()) / 125 + 1 / 6, 1), b, v, say) for t, _, b, v, say in SLIDES]
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
md = ["# Presentation script", "", f"Ten slides, about {sum(s[1] for s in SLIDES):.1f} minutes plus a 90-second demo. The limit is 10 minutes, so rehearse with a timer. "
      "The deck is [CrisisFuse_slides.pptx](CrisisFuse_slides.pptx), with the same words in the speaker notes.", ""]
for n, (title, mins, bullets, visual, say) in enumerate(SLIDES, 1):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.notes_slide.notes_text_frame.text = say
    h = s.shapes.title
    first = n == 1
    h.left, h.top, h.width, h.height = Inches(.7), Inches(2.3 if first else .5), Inches(11.9), Inches(1.2 if first else .9)
    h.text_frame.text, h.text_frame.word_wrap = title, True
    h.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = h.text_frame.paragraphs[0]
    p.alignment, p.font.size, p.font.bold, p.font.name = PP_ALIGN.LEFT, Pt(44 if first else 32), True, "Arial"
    p.font.color.rgb = INK
    if first:
        text(s, .7, 3.7, 11.5, 2, bullets, 22, SOFT)
    elif visual == "flow":
        flow(s)
        text(s, .7, 5.2, 11.9, 1.8, bullets, 20, gap=6)
    elif visual:
        img = FIG / f"{visual}.png"
        w, hh = Image.open(img).size
        if w / hh > 2:  # wide charts get the full width, with the points underneath
            k = 9.8 / w
            s.shapes.add_picture(str(img), Inches(1.75), Inches(1.35), Inches(w * k), Inches(hh * k))
            text(s, .7, 5.85, 11.4, 1.4, bullets, 18, gap=3)
            w = 0
        k = min(7.3 / max(w, 1), 5.2 / hh)
        if w:
            s.shapes.add_picture(str(img), Inches(5.5 + (7.3 - w * k) / 2), Inches(1.6 + (5.2 - hh * k) / 2), Inches(w * k), Inches(hh * k))
            text(s, .7, 1.7, 4.5, 5, bullets, 21, gap=18, anchor=MSO_ANCHOR.MIDDLE)
    else:
        text(s, .7, 1.9, 11.5, 4.5, bullets, 26, gap=24)
    if not first:
        text(s, 12.2, 6.95, .7, .4, [str(n)], 12, SOFT, align=PP_ALIGN.RIGHT)
    vis = {"flow": "Architecture diagram (drawn on the slide)", None: "None, text only"}.get(visual, f"![{title}](../results/figures/{visual}.png)")
    md += [f"## Slide {n}. {title} ({mins:g} min)", "", *[f"- {b}" for b in bullets], "", f"**Visual:** {vis}", "", f"**Say:** {say}", ""]
prs.save(ROOT / "docs/CrisisFuse_slides.pptx")
(ROOT / "docs/presentation.md").write_text("\n".join(md))
print(len(SLIDES), "slides,", sum(s[1] for s in SLIDES), "minutes,", sum(len(s[4].split()) for s in SLIDES), "words")
