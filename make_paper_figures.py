"""
Draws Figures 2, 3 and A1 of the paper from results/ (run reproduce.py first).

    python3 make_paper_figures.py   ->  figures/figure2.png, figure3.png, figureA1.png

Figure 1, the diagram of the model, comes from make_model_diagram.py.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "results", "series.json")))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#898781"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "figure.dpi": 200})


def panel(ax, src, lines, title, marks, start=1500):
    t = np.array(src["t"])
    keep = t >= start
    for label, key, color in lines:
        ax.plot(t[keep], np.array(src[key])[keep], color=color, lw=1.6, label=label)
    for x, text in marks:
        ax.axvline(x, color="#c3c2b7", ls=(0, (3, 3)), lw=0.8)
        ax.text(x + 40, 1.0, text, fontsize=7.5, color=INK2, va="top")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(start, t.max())
    ax.set_xlabel("Round")
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.4)


# Figure 2
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
arrive = [(2000, "AI arrives")]
panel(axes[0], S["figure2"], [("No AI", "no AI", GREY), ("AI coworker", "AI coworker, never learns", BLUE),
                              ("AI assistant", "AI assistant, never learns", ORANGE)],
      "The AI never learns", arrive)
panel(axes[1], S["figure2"], [("No AI", "no AI", GREY), ("AI coworker", "AI coworker, learns", BLUE),
                              ("AI assistant, handed on", "AI assistant, learns, handed on", AQUA),
                              ("AI assistant, moves with the person", "AI assistant, learns, moves with the person", ORANGE)],
      "The AI learns and remembers", arrive)
axes[0].set_ylabel("D: difference on paper that shows up in practice")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figure2.png"))

# Figure 3
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
both = [(2000, "AI arrives"), (4000, "rule changes")]
panel(axes[0], S["figure3_left"],
      [("No AI", "no AI", GREY), ("Kept as they are", "AI assistant moves with the person, kept", ORANGE),
       ("Handed on from round 4,000", "AI assistant moves with the person -> handed on", AQUA),
       ("Removed at round 4,000", "AI assistant moves with the person -> removed", YELLOW)],
      "Baseline: AI assistants that move with the person", both)
panel(axes[1], S["figure3_right"],
      [("No AI", "no AI", GREY), ("Kept as it is", "AI coworker never learns, kept", BLUE),
       ("Starts to learn", "AI coworker never learns -> starts to learn", AQUA),
       ("No longer counts in fit", "AI coworker never learns -> no longer counts in fit", YELLOW),
       ("Switched off", "AI coworker never learns -> switched off", ORANGE)],
      "70% experienced hires, habits settle early:\nan AI coworker that never learns", both)
axes[0].set_ylabel("D")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figure3.png"))

# Figure A1: the comparison in 21 settings (every AI learns and remembers)
A = S["figureA1"]
labels = list(A)
fig, ax = plt.subplots(figsize=(7.2, 6.4))
y = np.arange(len(labels))
marks = [("No AI", "no AI", GREY, "|"), ("AI coworker", "AI coworker, learns", BLUE, "o"),
         ("AI assistant, handed on", "AI assistant, learns, handed on", AQUA, "s"),
         ("AI assistant, moves with the person", "AI assistant, learns, moves with the person", ORANGE, "D")]
for i, lab in enumerate(labels):
    vals = [A[lab][key] for _, key, _, _ in marks]
    ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=1.2, zorder=1)
for name, key, color, m in marks:
    ax.scatter([A[lab][key] for lab in labels], y, color=color, marker=m, s=60 if m == "|" else 26, label=name, zorder=3,
               linewidths=1.6 if m == "|" else 0.8, edgecolors="white" if m != "|" else None)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlim(0, 1.05)
ax.set_xlabel("D in the long run")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figureA1.png"))
print("wrote figures/figure2.png, figure3.png, figureA1.png")
