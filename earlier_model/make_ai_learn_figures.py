"""
Draws the learning-AI figures from results_ai_learn.json into figures/.
Run after run_ai_learn.py:  python3 make_ai_learn_figures.py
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
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]    # one hue, light to dark
LOCAL_LABEL = {0.0: "Never learns (same AI everywhere)", 0.5: "Half learned from coworkers",
               0.8: "Mostly learned (80%)", 1.0: "Fully learned from coworkers"}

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

R = json.load(open("results_ai_learn.json"))
X, P = R["ai_shares"], R["p_grid"]
agg = collections.defaultdict(list)
for r in R["runs"]:
    par = r["par"]
    agg[(r["tag"], par["lam"], round(par["ai_share"], 4), par["p"])].append(r)
N_RUNS = len(agg[("share|novices only|0.0", 10, round(X[1], 4), 0.0)])


def val(tag, lam, a, p, key="people_link"):
    return np.mean([r[key] for r in agg[(tag, lam, round(a, 4), p)]])


os.makedirs("figures", exist_ok=True)
YLAB = "How different people's practice is across organizations\n(1 = as different as stated cultures, 0 = all alike)"
pct = [0, 0.2, 0.4, 0.6, 0.8]

# ---------- Figure 21: an AI that learns from coworkers stops homogenizing ----------
titles = {"novices only": "Human hires: novices only", "30% experienced": "Human hires: 30% experienced",
          "70% experienced": "Human hires: 70% experienced", "experienced only": "Human hires: experienced only"}
fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.4), sharey=True)
for ax, (mix, p) in zip(axes, R["mixes"].items()):
    for g, col in zip(R["local"], RAMP):
        ax.plot(X, [val(f"share|{mix}|{g}", 10, a, p) for a in X], color=col, label=LOCAL_LABEL[g])
    ax.set_title(titles[mix])
    ax.set_xlabel("Share of seats held by AI")
    ax.set_xticks(pct)
    ax.set_xticklabels([f"{int(v * 100)}%" for v in pct])
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel(YLAB)
handles, labs = axes[0].get_legend_handles_labels()
axes[-1].legend(handles[::-1], labs[::-1], loc="upper right", fontsize=9.5)
fig.suptitle("An AI that learns from coworkers stops pulling organizations together, but it cannot restore lost differences",
             x=0.05, ha="left", fontweight="bold", fontsize=13)
fig.text(0.05, -0.03, f"People only. Moderate misfit exit. Stated cultures fixed and far apart. Average of {N_RUNS} runs.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig21_learning_ai.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig21_learning_ai.png")

# ---------- Figure 22: three kinds of AI and the experienced-hire tipping point ----------
style = {"no AI": (MUTED, (0, (4, 3))), "same AI everywhere": (ORANGE, "-"),
         "learns, half forgotten": (BLUE, (0, (4, 2))), "learns from coworkers": (BLUE, "-"),
         "tuned to stated culture": (AQUA, "-")}
names = {"no AI": "No AI", "same AI everywhere": "AI never learns (same everywhere)",
         "learns, half forgotten": "AI learns from coworkers, forgets half",
         "learns from coworkers": "AI learns from coworkers",
         "tuned to stated culture": "AI tuned to stated culture"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
for ax, lam, name in zip(axes, (10, 20), ("Moderate misfit exit", "Strong misfit exit")):
    for v, (a, c, g) in R["variants"].items():
        col, ls = style[v]
        ax.plot(P, [val(f"hiring|{v}", lam, a, p) for p in P], color=col, ls=ls, label=names[v])
    ax.set_title(name)
    ax.set_xlabel("Share of human hires who are experienced (p)")
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel(YLAB)
fig.suptitle("With AI in 20% of seats: a learning AI follows people, a tuned AI follows the stated culture",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="upper left", bbox_to_anchor=(0.07, 0.0), ncol=3, fontsize=9.5,
           handlelength=2.6, columnspacing=1.8)
fig.text(0.07, -0.14, f"People only. Stated cultures fixed and far apart. Average of {N_RUNS} runs.",
         color=INK2, fontsize=9.5)
fig.savefig("figures/fig22_three_kinds_of_ai.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig22_three_kinds_of_ai.png")
