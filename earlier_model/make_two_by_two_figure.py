"""
Draws the 2x2 figure from results_two_by_two.json into figures/ and prints
the tables behind it.
Run after run_two_by_two.py:  python3 make_two_by_two_figure.py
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

R = json.load(open("results_two_by_two.json"))
series = collections.defaultdict(list)
final = collections.defaultdict(list)
for r in R["runs"]:
    series[(r["kind"], r["settle"], r["p"])].append(r["series"])
    final[(r["kind"], r["settle"], r["p"])].append(r["final"])
N_RUNS = len(final[("no AI", "never", 0.3)])
t = np.arange(len(R["runs"][0]["series"])) * R["every"] - R["ai_start"]


def mean_series(kind, settle, p):
    return np.mean(series[(kind, settle, p)], axis=0)


def summary(kind, settle, p):
    m = mean_series(kind, settle, p)
    before = m[(t >= -300) & (t < 0)].mean()
    end = float(np.mean(final[(kind, settle, p)]))
    after = m[t >= 0]
    low = after.min()
    t_low = int(t[t >= 0][after.argmin()])
    half = t[(t >= 0) & (m <= (before + low) / 2)]
    return before, low, t_low, end, (int(half[0]) if half.size else None)


KINDS = (("no AI", MUTED, (0, (4, 3)), "No AI"),
         ("learns and remembers", AQUA, "-", "AI learns local ways and remembers"),
         ("learns, forgets half", BLUE, "-", "AI learns but forgets half"),
         ("never learns", ORANGE, "-", "AI never learns"))
YLAB = "How different people's practice is across organizations\n(1 = as different as stated cultures, 0 = all alike)"

os.makedirs("figures", exist_ok=True)


def draw(p, settled, fname, how, xmax=800):
    panels = (("never", "People's habits never settle"),
              (settled, f"People's habits settle\n({how})"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    for ax, (settle, title) in zip(axes, panels):
        for kind, col, ls, lab in KINDS:
            ax.plot(t, mean_series(kind, settle, p), color=col, ls=ls, label=lab)
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (1, 3)))
        ax.set_xlim(-150, xmax)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title)
        ax.set_xlabel("Rounds since the AI was introduced")
    axes[0].text(10, 0.0, "AI introduced", color=INK2, fontsize=9.5, ha="left")
    axes[0].set_ylabel(YLAB)
    fig.suptitle("An AI that never learns makes organizations alike. One that learns and remembers does not.",
                 x=0.07, y=0.97, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.11, 1, 0.96))
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower left", bbox_to_anchor=(0.07, 0.045), ncol=4, fontsize=9.5)
    fig.text(0.07, 0.015, f"AI in 20% of seats, arriving with the same behaviour in every organization. Human hires: {int(p * 100)}% experienced. "
             f"Moderate misfit exit. People only. Average of {N_RUNS} runs.", color=INK2, fontsize=9.5)
    fig.savefig(fname, dpi=160)
    plt.close(fig)
    print("wrote", fname)


# every hire arrives open and settles with time in the organization
draw(0.3, "tenure|3", "figures/fig27_two_by_two.png",
     "adaptation halves every 3 rounds in the organization")
# habits settle over a working life: novices arrive open, experienced hires arrive partly settled
draw(0.3, "career|3", "figures/fig27b_two_by_two_career.png",
     "adaptation halves every 3 rounds of a working life")

# ---------- tables ----------
for p in R["p_values"]:
    print(f"\nhuman hires {int(p * 100)}% experienced")
    print(f"  {'settling':10s} {'AI kind':29s} before   lowest (round)   long run   halfway to lowest")
    for settle in R["settle"]:
        for kind in R["ai_kinds"]:
            b, low, tl, end, half = summary(kind, settle, p)
            print(f"  {settle:10s} {kind:29s} {b:5.2f}    {low:5.2f} ({tl:4d})     {end:5.2f}      {half}")
