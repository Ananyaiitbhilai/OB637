"""
Draws the two-organization figure from results_two_orgs.json into figures/.
Run after run_two_orgs.py:  python3 make_two_orgs_figure.py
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
RAMP = {0.0: "#86b6ef", 0.5: "#2a78d6", 1.0: "#0d366b"}     # one hue, light to dark
LABEL = {0.0: "None are committed", 0.5: "Half are committed", 1.0: "All are committed"}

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

R = json.load(open("results_two_orgs.json"))
P = R["p_grid"]
agg = collections.defaultdict(list)
for r in R["runs"]:
    par = r["par"]
    agg[(r["tag"], par["lam"], par["fixed_share"], par["p"])].append(r["link"])

os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
titles = {"far apart": "Stated cultures far apart (0.2 and 0.8)",
          "close": "Stated cultures close (0.4 and 0.6)"}
for ax, tag in zip(axes, ("far apart", "close")):
    for g in (0.0, 0.5, 1.0):
        for p in P:
            v = agg[(tag, 10, g, p)]
            ax.plot([p] * len(v), v, "o", color=RAMP[g], ms=4, alpha=0.3, mew=0)
        ax.plot(P, [np.mean(agg[(tag, 10, g, p)]) for p in P], color=RAMP[g], label=LABEL[g])
    ax.axhline(0.2, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_title(titles[tag])
    ax.set_xlabel("Share of hires who are experienced (p)")
    ax.set_ylim(-0.08, 1.08)
axes[0].set_ylabel("Gap in practice between the two organizations\n(1 = as far apart as their stated cultures, 0 = identical)")
axes[1].text(0.02, 0.215, "below this line: homogenized", color=INK2, fontsize=9.5, va="bottom")
axes[1].legend(title="Of the novices hired", loc="upper right")
fig.suptitle("Two organizations: which hiring mix makes them work alike",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.text(0.07, -0.03, "Moderate misfit exit. Lines are averages; dots are single runs (8 per point).",
         color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig14_two_orgs.png", dpi=170, bbox_inches="tight")
print("wrote figures/fig14_two_orgs.png")
