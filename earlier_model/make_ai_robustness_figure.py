"""
Draws the robustness figure from results_ai_robustness.json and prints a
table of the checks.
Run after run_ai_robustness.py:  python3 make_ai_robustness_figure.py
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
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})

R = json.load(open("results_ai_robustness.json"))
agg = collections.defaultdict(list)
for r in R["runs"]:
    agg[(r["config"], r["variant"], r["p"])].append(r["people_link"])
N_RUNS = len(agg[("Baseline", "no AI", 0.3)])


def mean(config, variant, p):
    return float(np.mean(agg[(config, variant, p)]))


def sd(config, variant, p):
    return float(np.std(agg[(config, variant, p)], ddof=1))


# marker: (colour, face, shape, label)
MARK = {"no AI": (INK2, SURFACE, "D", "No AI"),
        "never learns": (ORANGE, ORANGE, "o", "AI never learns (same everywhere)"),
        "learns, forgets half": (BLUE, SURFACE, "o", "AI learns from coworkers, forgets half"),
        "learns": (BLUE, BLUE, "o", "AI learns from coworkers"),
        "tuned": (AQUA, AQUA, "o", "AI tuned to stated culture")}
ORDER = ["tuned", "never learns", "learns, forgets half", "learns", "no AI"]   # drawn back to front

# rows, top to bottom, with a heading line before each group
rows, y = [], 0.0
last_group = None
for group, label, _ in R["configs"]:
    if group != last_group and group != "Baseline":
        y += 0.9
        rows.append((y, group, None))
        y += 1.0
    elif group != last_group:
        pass
    rows.append((y, label, group))
    y += 1.0
    last_group = group
ymax = y

os.makedirs("figures", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 12.5), sharey=True)
for ax, p in zip(axes, R["p_values"]):
    for yy, label, group in rows:
        if group is None:
            continue
        vals = [mean(label, v, p) for v in MARK]
        ax.plot([min(vals), max(vals)], [yy, yy], color=AXIS, lw=1.2, zorder=1)
        for v in ORDER:
            col, face, shape, _ = MARK[v]
            ax.plot(mean(label, v, p), yy, marker=shape, ms=6 if shape == "D" else 7.5, mfc=face,
                    mec=col, mew=1.6, ls="none", zorder=3)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(ymax - 0.3, -0.9)
    ax.set_title(f"Human hires: {int(p * 100)}% experienced")
    ax.set_xlabel("How different people's practice is across organizations\n(1 = as different as stated cultures, 0 = all alike)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks([yy for yy, _, _ in rows])
axes[0].set_yticklabels([label for _, label, _ in rows])
for tick, (_, _, group) in zip(axes[0].get_yticklabels(), rows):
    if group is None:
        tick.set_fontweight("bold")
        tick.set_color(INK)
    else:
        tick.set_color(INK2)
handles = [Line2D([], [], marker=MARK[v][2], ms=7, mfc=MARK[v][1], mec=MARK[v][0], mew=1.6, ls="none",
                  label=MARK[v][3]) for v in MARK]
fig.suptitle("The three kinds of AI keep the same order under every change to the model",
             x=0.02, ha="left", fontweight="bold", fontsize=13, y=0.995)
fig.tight_layout(rect=(0, 0.05, 1, 0.985))
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.012), ncol=3, fontsize=9.5,
           columnspacing=1.8, handletextpad=0.4)
fig.text(0.02, 0.0, f"AI in 20% of seats. People only. Each row changes one setting from the baseline. Average of {N_RUNS} runs.",
         color=INK2, fontsize=9.5)
fig.savefig("figures/fig23_ai_robustness.png", dpi=170, bbox_inches="tight")
print("wrote figures/fig23_ai_robustness.png")

# ---------- table of checks ----------
print(f"\n{'':40s}  p    noAI  never half  learns tuned | never<noAI  learns=noAI  tuned>=noAI  max sd")
fails = collections.Counter()
for group, label, _ in R["configs"]:
    for p in R["p_values"]:
        v = {k: mean(label, k, p) for k in MARK}
        s = max(sd(label, k, p) for k in MARK)
        c1 = v["never learns"] < v["no AI"] - 0.02
        c2 = abs(v["learns"] - v["no AI"]) <= 0.05
        c3 = v["tuned"] >= v["no AI"] - 0.02
        c4 = v["never learns"] <= v["learns, forgets half"] + 0.02 <= v["learns"] + 0.04
        for name, ok in (("never<noAI", c1), ("learns=noAI", c2), ("tuned>=noAI", c3), ("order", c4)):
            fails[name] += (not ok)
        print(f"{label:40s} {p:.1f}  {v['no AI']:.2f}  {v['never learns']:.2f}  "
              f"{v['learns, forgets half']:.2f}  {v['learns']:.2f}   {v['tuned']:.2f}  |"
              f"    {'yes' if c1 else 'NO ':3s}        {'yes' if c2 else 'NO ':3s}"
              f"          {'yes' if c3 else 'NO ':3s}       {s:.3f}")
print("\nfailures out of", 2 * len(R["configs"]), "rows:", dict(fails))
