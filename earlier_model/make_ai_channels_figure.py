"""
Draws the imitation-versus-judgment figure from results_ai_channels.json.
Run after run_ai_channels.py:  python3 make_ai_channels_figure.py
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
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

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

R = json.load(open("results_ai_channels.json"))
X = R["ai_shares"]
agg = collections.defaultdict(list)
for r in R["runs"]:
    agg[(r["tag"], r["par"]["lam"], round(r["par"]["ai_share"], 4))].append(r)


def curve(tag, key="people_link", lam=10):
    return [np.mean([r[key] for r in agg[(tag, lam, round(a, 4))]]) for a in X]


lines = (("both", BLUE, "-", "People imitate AI and are judged against it"),
         ("imitated only", AQUA, "-", "People imitate AI, judged against people only"),
         ("judged only", ORANGE, "-", "People do not imitate AI, but are judged against it"),
         ("neither", MUTED, (0, (4, 3)), "Neither"))
panels = (("30% experienced|same everywhere", "Same AI everywhere\n(human hires: 30% experienced)"),
          ("70% experienced|tuned", "AI tuned to stated culture\n(human hires: 70% experienced)"))
pct = [0, 0.2, 0.4, 0.6, 0.8]

os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for ax, (tag, title) in zip(axes, panels):
    for ch, col, ls, lab in lines:
        ax.plot(X, curve(f"{tag}|{ch}"), color=col, ls=ls, label=lab)
    ax.set_title(title)
    ax.set_xlabel("Share of seats held by AI")
    ax.set_xticks(pct)
    ax.set_xticklabels([f"{int(v * 100)}%" for v in pct])
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel("How different people's practice is across organizations\n(1 = as different as stated cultures, 0 = all alike)")
axes[0].legend(loc="lower left", fontsize=9, bbox_to_anchor=(0.0, -0.02))
fig.suptitle("Most of AI's effect on people comes through imitation",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.text(0.07, -0.03, "People only. Moderate misfit exit. Average of 3 runs.", color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig19_ai_channels.png", dpi=170, bbox_inches="tight")
print("wrote figures/fig19_ai_channels.png")
