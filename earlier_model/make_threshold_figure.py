"""
Draws the tipping-point explanation figure from results_threshold.json.
Run after run_threshold_tests.py:  python3 make_threshold_figure.py
"""

import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})

R = json.load(open("results_threshold.json"))
P = R["p_grid"]
agg = collections.defaultdict(list)
for r in R["runs"]:
    agg[(r["tag"], r["par"]["p"])].append(r)


def curve(tag, key):
    return [np.mean([r[key] for r in agg[(tag, p)]]) for p in P]


series = (("baseline", BLUE, "Experienced hires arrive scattered (the model)"),
          ("experienced hires all alike", ORANGE, "Experienced hires all arrive alike (test)"))
pct = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

ax = axes[0]
ax.plot([0.3, 0.8], [0.3, 0.8], color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(0.80, 0.67, "if both types left\nat the same rate", color=INK2, fontsize=9.5, ha="right", va="top")
ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (1, 3)))
ax.text(0.305, 0.515, "half of the members", color=INK2, fontsize=9.5)
for tag, col, lab in series:
    ax.plot(P, curve(tag, "share_experienced"), color=col, label=lab)
ax.set_title("Who is actually in the organization")
ax.set_xlabel("Experienced share of hires")
ax.set_ylabel("Experienced share of members")
ax.set_xticks(pct); ax.set_xticklabels([f"{int(v * 100)}%" for v in pct])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_ylim(0, 1)
ax.legend(loc="upper left", fontsize=9.5)

ax = axes[1]
for tag, col, lab in series:
    ax.plot(P, curve(tag, "link"), color=col, label=lab)
ax.set_title("When practice collapses")
ax.set_xlabel("Experienced share of hires")
ax.set_ylabel("Link between stated culture and practice\n(1 = works as stated, 0 = all work alike)")
ax.set_xticks(pct); ax.set_xticklabels([f"{int(v * 100)}%" for v in pct])
ax.set_ylim(-0.05, 1.05)

fig.suptitle("Practice tips when experienced hires become half of the members, which takes more than half of the hires",
             x=0.06, ha="left", fontweight="bold", fontsize=12.5)
fig.text(0.06, -0.03, "Strong misfit exit. Average of 3 runs.", color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig20_why_sixty.png", dpi=170, bbox_inches="tight")
print("wrote figures/fig20_why_sixty.png")
