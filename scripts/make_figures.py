"""Draw every figure from saved results. No model is run here."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
T, M, F = ROOT / "results/tables", ROOT / "results/metrics", ROOT / "results/figures"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"T0": BLUE, "T1": BLUE, "I0": ORANGE, "I1": ORANGE, "B0": SOFT, "N1": SOFT}
NAME = {"B0": "Majority class", "T0": "Text: TF-IDF", "I0": "Image: HSV histogram", "T1": "Text: MPNet", "I1": "Image: DINOv2",
        "E1": "Early fusion", "L0": "Late fusion (average)", "L1": "Late fusion (weighted)", "P128": "Early fusion, PCA-128",
        "P768": "Early fusion, PCA-768", "D1": "Modality dropout", "K1": "Cascade", "N1": "Shuffled images"}
plt.rcParams.update({"font.size": 10, "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11,
                     "savefig.dpi": 180, "savefig.bbox": "tight", "axes.axisbelow": True})


def event_name(k):
    return {"srilanka_floods": "Sri Lanka Floods", "iraq_iran_earthquake": "Iraq-Iran Earthquake"}.get(k, k.replace("_", " ").title())


def save(fig, name):
    fig.savefig(F / f"{name}.png")
    plt.close(fig)
    print(name)


a = json.loads((M / "audit.json").read_text())
res = pd.read_csv(T / "main_results.csv").set_index("id")
cmp = pd.read_csv(T / "comparisons.csv")
pred = pd.read_csv(T / "test_predictions.csv")

# 1. Label agreement
g = np.array([[a["agreed_label"]["informative"], a["text_yes_image_no"]], [a["text_no_image_yes"], a["agreed_label"]["not_informative"]]])
cm = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(5, 3.8))
ax.imshow(g, cmap=cm)
for (i, j), v in np.ndenumerate(g):
    ax.text(j, i, f"{v:,}\n{v / g.sum():.1%}", ha="center", va="center", color="white" if v > 4000 else INK, fontsize=12)
ax.set_xticks([0, 1], ["Image informative", "Image not"])
ax.set_yticks([0, 1], ["Text informative", "Text not"])
ax.tick_params(length=0)
ax.spines[:].set_visible(False)
ax.set_title(f"Text and image labels agree on {np.trace(g) / g.sum():.1%} of pairs")
save(fig, "01_label_agreement")

# 2. Class mix by event
e = pd.DataFrame(a["agreed_by_event"]).T.fillna(0)
e = e.loc[e.sum(axis=1).sort_values().index]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
y = [event_name(k) for k in e.index]
ax.barh(y, e.informative, color=BLUE, height=.62, label="Informative", edgecolor="white", linewidth=2)
ax.barh(y, e.not_informative, left=e.informative, color=YELLOW, height=.62, label="Not informative", edgecolor="white", linewidth=2)
for i, (inf, tot) in enumerate(zip(e.informative, e.sum(axis=1))):
    ax.text(tot + 40, i, f"{inf / tot:.0%} informative", va="center", color=SOFT, fontsize=9)
ax.set_xlim(0, e.sum(axis=1).max() * 1.25)
ax.set_xlabel("Agreed-label pairs")
ax.legend(frameon=False, loc="lower right")
ax.set_title("Class balance differs by event")
save(fig, "02_events")

# 3. Model comparison
o = res.drop(index=["B0"]).sort_values("macro_f1")
fig, ax = plt.subplots(figsize=(8, 4.8))
for i, (k, r) in enumerate(o.iterrows()):
    c = COLOR.get(k, AQUA)
    ax.plot([r.ci_low, r.ci_high], [i, i], color=c, lw=2, solid_capstyle="round")
    ax.plot(r.macro_f1, i, "o", color=c, ms=8, mec="white", mew=1.5)
    ax.text(o.ci_high.max() + .008, i, f"{r.macro_f1:.3f}", va="center", fontsize=9)
ax.set_yticks(range(len(o)), [NAME[k] for k in o.index])
ax.set_xlabel(f"Test macro-F1 with 95% bootstrap interval (majority class scores {res.macro_f1['B0']:.3f})")
ax.grid(axis="x", color=GRID)
for c, l in ((BLUE, "Text only"), (ORANGE, "Image only"), (AQUA, "Uses both"), (SOFT, "Control")):
    ax.plot([], [], "o", color=c, label=l, ms=8)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Test performance of every configuration")
save(fig, "03_model_comparison")

# 4. Paired differences
c = cmp[cmp.a != "I1"].drop_duplicates(["a", "b"]).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
for i, r in enumerate(c.itertuples()):
    col = INK if r.confirmatory else "#9c9c9c"
    ax.plot([100 * r.ci_low, 100 * r.ci_high], [i, i], color=col, lw=2)
    ax.plot(100 * r.diff, i, "o", color=col, ms=8, mec="white", mew=1.5)
ax.axvline(0, color=SOFT, lw=1)
ax.axvline(1, color=ORANGE, lw=1.5, ls="--")
ax.text(1, len(c) - .35, " +1.0 point rule", color=SOFT, fontsize=9)
ax.set_yticks(range(len(c)), [f"{NAME[r.a]} − {NAME[r.b]}" for r in c.itertuples()])
ax.set_xlabel("Difference in test macro-F1, points (95% interval). Black: fixed in advance. Grey: exploratory.")
ax.grid(axis="x", color=GRID)
ax.set_title("Paired differences between models", pad=18)
save(fig, "04_paired_differences")

# 5. Confusion matrices
fig, axs = plt.subplots(1, 4, figsize=(12, 3.3))
for ax, k in zip(axs, ("T1", "I1", "E1", "L1")):
    r = res.loc[k]
    m = np.array([[r.tp, r.fn], [r.fp, r.tn]])
    q = m / m.sum(1, keepdims=True)
    ax.imshow(q, cmap=cm, vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{int(v)}\n{q[i, j]:.0%}", ha="center", va="center", color="white" if q[i, j] > .5 else INK)
    ax.set_xticks([0, 1], ["Pred. inf.", "Pred. not"])
    ax.set_yticks([0, 1], ["True inf.", "True not"] if ax is axs[0] else ["", ""])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(NAME[k], fontsize=10)
save(fig, "05_confusion_matrices")

# 6. ROC
fig, ax = plt.subplots(figsize=(4.8, 4.6))
for k, col in (("T1", BLUE), ("I1", ORANGE), ("E1", AQUA)):
    fpr, tpr, _ = roc_curve(pred.y, pred[k])
    ax.plot(fpr, tpr, color=col, lw=2, label=f"{NAME[k]} (AUC {res.roc_auc[k]:.3f})")
ax.plot([0, 1], [0, 1], color=GRID, lw=1)
ax.set(xlabel="False positive rate", ylabel="True positive rate")
ax.legend(frameon=False, loc="lower right")
ax.set_title("ROC curves, test set")
save(fig, "06_roc")

# 7. Missing modality
g = pd.read_csv(T / "missing_modality.csv")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
sty = {"E1 mean-fill": (BLUE, "-", "o"), "L1 fallback": (ORANGE, "-", "s"), "D1 dropout": (AQUA, "-", "^"),
       "Surviving modality only": (SOFT, "--", None)}
for ax, which in zip(axs, ("image", "text")):
    for k, (col, ls, mk) in sty.items():
        q = g[(g.missing == which) & (g.method == k)]
        ax.plot(100 * q.rate, q.macro_f1, color=col, ls=ls, marker=mk, lw=2, ms=7, mec="white",
                label={"E1 mean-fill": "Early fusion, mean fill", "L1 fallback": "Late fusion, fallback", "D1 dropout": "Modality dropout"}.get(
                    k, "Unimodal model on what survives"))
        if ls == "-":
            ax.fill_between(100 * q.rate, q.macro_f1 - q.sd, q.macro_f1 + q.sd, color=col, alpha=.12, lw=0)
    ax.set_title(f"{which.capitalize()} missing")
    ax.set_xlabel(f"Test posts with no {which} (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID)
axs[0].set_ylabel("Test macro-F1 (mean of 20 masks, band = 1 SD)")
axs[0].legend(frameon=False)
save(fig, "07_missing_modality")

# 8. Cost against performance
if (M / "cost.json").exists():
    s = json.loads((M / "cost.json").read_text())["seconds_per_1000"]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    off = {"T0": (8, -3), "T1": (8, -3), "I1": (-8, -14), "E1": (10, -3), "L1": (10, 9), "D1": (10, -15), "K1": (-8, 8)}
    for k, v in s.items():
        ax.plot(v["median"], res.macro_f1[k], "o", color=COLOR.get(k, AQUA), ms=9, mec="white", mew=1.5)
        ax.annotate(NAME[k], (v["median"], res.macro_f1[k]), xytext=off[k], textcoords="offset points", fontsize=9,
                    ha="left" if off[k][0] > 0 else "right")
    ax.set_xscale("log")
    ax.set_xlabel("Seconds per 1,000 posts, end to end (log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.set_xlim(.02, 130)
    ax.margins(y=.15)
    ax.grid(color=GRID)
    ax.set_title("Cost against performance")
    save(fig, "08_cost")

# 9. Unseen events
if (T / "loeo.csv").exists():
    q = pd.read_csv(T / "loeo.csv")
    q = q[q.fusion == "L1"].sort_values("n")
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, col, mk, dy in (("T1", BLUE, "o", .16), ("I1", ORANGE, "s", -.16), ("L1", AQUA, "^", 0)):
        ax.plot(q[k], np.arange(len(q)) + dy, mk, color=col, ms=9, mec="white", mew=1.5, label=NAME[k])
    ax.set_yticks(range(len(q)), [f"{event_name(r.event)} (n={r.n:,})" for r in q.itertuples()])
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Macro-F1 on the held-out event")
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.08))
    ax.set_title("Generalisation to an unseen disaster")
    save(fig, "09_unseen_events")
