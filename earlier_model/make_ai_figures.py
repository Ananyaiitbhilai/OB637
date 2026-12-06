"""
Draws the AI figures from results_ai.json into figures/.
Run after run_ai.py:  python3 make_ai_figures.py
"""

import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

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

R = json.load(open("results_ai.json"))
X = R["ai_shares"]
agg = collections.defaultdict(list)
for r in R["runs"]:
    par = r["par"]
    agg[(r["tag"], par["lam"], par["ai_habit"], round(par["ai_share"], 4))].append(r)


def curve(tag, lam, habit, key):
    return np.array([np.mean([r[key] for r in agg[(tag, lam, habit, round(a, 4))]]) for a in X])


os.makedirs("figures", exist_ok=True)
XLAB = "Share of seats held by AI"
pct = [0, 0.2, 0.4, 0.6, 0.8]

# ---------- Figure 15: AI homogenizes people's practice ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
for ax, lam, name in zip(axes, (0, 10, 20),
                         ("Random exit", "Moderate misfit exit", "Strong misfit exit")):
    for tag, c in (("novices only", BLUE), ("mixed", ORANGE)):
        ax.plot(X, curve(tag, lam, 0.5, "people_link"), color=c)
        ax.plot(X, curve(tag, lam, 0.8, "people_link"), color=c, ls=(0, (4, 2)))
    ax.axhline(0.2, color=MUTED, lw=1, ls=(0, (1, 3)))
    ax.set_title(name)
    ax.set_xlabel(XLAB)
    ax.set_xticks(pct)
    ax.set_xticklabels([f"{int(v * 100)}%" for v in pct])
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel("How different people's practice is across organizations\n(1 = as different as stated cultures, 0 = all alike)")
axes[0].text(0.0, 0.185, "homogenized below this line", color=INK2, fontsize=9.5, ha="left", va="top")
handles = [Line2D([], [], color=BLUE, label="Human hires: adaptable novices only"),
           Line2D([], [], color=ORANGE, label="Human hires: 30% experienced, 70% novices"),
           Line2D([], [], color=INK2, label="AI habit in the middle (0.5)"),
           Line2D([], [], color=INK2, ls=(0, (4, 2)), label="AI habit off-centre (0.8)")]
axes[0].legend(handles=handles, loc="upper right", fontsize=9.5)
fig.suptitle("A small share of identical AI coworkers makes people in different organizations work alike",
             x=0.05, ha="left", fontweight="bold", fontsize=13)
fig.text(0.05, -0.03, "People only (AI seats left out of the measure). Stated cultures stay fixed and far apart. Average of 4 runs.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig15_ai_homogenizes.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig15_ai_homogenizes.png")

# ---------- Figure 16: where practice ends up ----------
fig, ax = plt.subplots(figsize=(7.8, 5))
series = (("experienced only", AQUA, "Human hires: experienced only"),
          ("mixed", ORANGE, "Human hires: 30% experienced, 70% novices"),
          ("novices only", BLUE, "Human hires: adaptable novices only"))
for tag, c, lab in series:
    ax.plot(X, curve(tag, 10, 0.8, "people_level"), color=c, label=lab, marker="o", ms=5,
            mec=SURFACE, mew=1)
ax.axhline(0.8, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(0.80, 0.807, "the AI's habit", color=INK2, fontsize=9.5, ha="right", va="bottom")
ax.text(0.80, 0.493, "average of the stated cultures", color=INK2, fontsize=9.5, ha="right", va="top")
ax.set(xlabel=XLAB, ylabel="Average practice of people, across all organizations", ylim=(0.44, 0.86))
ax.set_xticks(pct)
ax.set_xticklabels([f"{int(v * 100)}%" for v in pct])
ax.set_title("People's practice moves to the AI's habit.\nWith experienced-only hiring, one AI seat in 30 is enough", fontsize=13)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36))
fig.text(0.02, -0.03, "AI habit 0.8, moderate misfit exit. Average of 4 runs.", color=INK2, fontsize=9.5)
fig.savefig("figures/fig16_ai_level.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig16_ai_level.png")
