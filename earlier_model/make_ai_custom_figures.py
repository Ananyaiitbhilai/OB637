"""
Draws the tuned-AI figures from results_ai_custom.json into figures/.
Run after run_ai_custom.py:  python3 make_ai_custom_figures.py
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
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]    # one hue, light to dark
TUNE_LABEL = {0.0: "Same AI everywhere", 0.5: "Half tuned to stated culture",
              0.8: "Mostly tuned (80%)", 1.0: "Fully tuned to stated culture"}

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

R = json.load(open("results_ai_custom.json"))
X, P = R["ai_shares"], R["p_grid"]
agg = collections.defaultdict(list)
for r in R["runs"]:
    par = r["par"]
    agg[(r["tag"], par["lam"], par["ai_custom"], round(par["ai_share"], 4), par["p"])].append(r)


def val(tag, lam, c, a, p, key="people_link"):
    return np.mean([r[key] for r in agg[(tag, lam, c, round(a, 4), p)]])


os.makedirs("figures", exist_ok=True)
YLAB = "How different people's practice is across organizations\n(1 = as different as stated cultures, 0 = all alike)"
pct = [0, 0.2, 0.4, 0.6, 0.8]

# ---------- Figure 17: tuned AI keeps organizations different ----------
titles = {"novices only": "Human hires: novices only", "30% experienced": "Human hires: 30% experienced",
          "70% experienced": "Human hires: 70% experienced", "experienced only": "Human hires: experienced only"}
fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.4), sharey=True)
for ax, (mix, p) in zip(axes, R["mixes"].items()):
    for c, col in zip(R["tuning"], RAMP):
        ax.plot(X, [val(f"share|{mix}", 10, c, a, p) for a in X], color=col, label=TUNE_LABEL[c])
    ax.set_title(titles[mix])
    ax.set_xlabel("Share of seats held by AI")
    ax.set_xticks(pct)
    ax.set_xticklabels([f"{int(v * 100)}%" for v in pct])
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel(YLAB)
handles, labs = axes[0].get_legend_handles_labels()
axes[0].legend(handles[::-1], labs[::-1], loc="lower left", fontsize=9.5)
fig.suptitle("AI tuned to each organization's stated culture keeps practice different, and can restore lost differences",
             x=0.05, ha="left", fontweight="bold", fontsize=13)
fig.text(0.05, -0.03, "People only. Moderate misfit exit. Stated cultures fixed and far apart. Average of 3 runs.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig17_tuned_ai.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig17_tuned_ai.png")

# ---------- Figure 18: the experienced-hire tipping point with 20% AI ----------
style = {"no AI": (MUTED, (0, (4, 3))), "same AI everywhere": (RAMP[0], "-"),
         "half tuned": (RAMP[1], "-"), "fully tuned": (RAMP[3], "-")}
names = {"no AI": "No AI", "same AI everywhere": "Same AI everywhere",
         "half tuned": "AI half tuned to stated culture", "fully tuned": "AI fully tuned to stated culture"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
for ax, lam, name in zip(axes, (10, 20), ("Moderate misfit exit", "Strong misfit exit")):
    for v, (a, c) in R["variants"].items():
        col, ls = style[v]
        ax.plot(P, [val(f"hiring|{v}", lam, c, a, p) for p in P], color=col, ls=ls, label=names[v])
    ax.set_title(name)
    ax.set_xlabel("Share of human hires who are experienced (p)")
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel(YLAB)
axes[0].legend(loc="lower left", fontsize=9.5)
fig.suptitle("With AI in 20% of seats, the kind of AI matters more than who is hired",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.text(0.07, -0.03, "People only. Stated cultures fixed and far apart. Average of 3 runs.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig18_ai_and_hiring.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig18_ai_and_hiring.png")
