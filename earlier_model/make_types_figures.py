"""
Draws the three-type figures from results_types.json into figures/.
Run after run_types.py:  python3 make_types_figures.py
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
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]    # one hue, light to dark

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

R = json.load(open("results_types.json"))
P = R["p_grid"]
os.makedirs("figures", exist_ok=True)
agg = collections.defaultdict(list)
for r in R["runs"]:
    par = r["par"]
    third = par["fixed_share"] if r["tag"] == "types" else par["spread"]
    agg[(r["tag"], par["lam"], third, par["p"])].append(r)


def curve(tag, lam, third, key, ps=P):
    return np.array([np.mean([r[key] for r in agg[(tag, lam, third, p)]]) for p in ps])


def save(fig, name):
    fig.savefig(f"figures/{name}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name)


XLAB = "Share of hires who are experienced (p)"
YLAB = "Link between stated culture and practice\n(1 = works as stated, 0 = all work alike)"

# ---------- Figure 11: committed novices move the tipping point ----------
shares = [0.0, 0.2, 0.6, 1.0]
labels = ["None are committed", "20% are committed", "60% are committed", "All are committed"]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
for ax, lam, name in zip(axes, (0, 10, 20),
                         ("Random exit", "Moderate misfit exit", "Strong misfit exit")):
    for g, c, lab in zip(shares, RAMP, labels):
        ax.plot(P, curve("types", lam, g, "link"), color=c, label=lab)
    ax.set_title(name)
    ax.set_xlabel(XLAB)
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel(YLAB)
axes[0].legend(title="Of the novices hired", loc="lower left")
fig.suptitle("Committed novices hold practice in place for longer, then the collapse is sharper",
             x=0.05, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig11_three_types.png")

# ---------- Figure 12: who leaves, by type ----------
inner = [p for p in P if 0 < p < 1]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, lam, name in zip(axes, (10, 20), ("Moderate misfit exit", "Strong misfit exit")):
    e = curve("types", lam, 0.4, "hazard_experienced", inner)
    ax.plot(inner, curve("types", lam, 0.4, "hazard_committed", inner) / e, color=BLUE,
            label="Committed novices")
    ax.plot(inner, curve("types", lam, 0.4, "hazard_novice", inner) / e, color=ORANGE,
            label="Adaptable novices")
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4])
    ax.set_yticklabels(["8x slower", "4x slower", "2x slower", "same rate", "2x faster", "4x faster"])
    ax.minorticks_off()
    ax.set_title(name)
    ax.set_xlabel(XLAB)
    ax.set_xlim(0, 1)
axes[0].set_ylabel("How fast they leave,\ncompared with experienced hires")
axes[0].legend(loc="upper left")
fig.suptitle("Committed novices are the safest people before the tipping point and the first out after it",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.text(0.07, -0.03, "40% of novices are committed. Average of 3 runs.", color=INK2, fontsize=9.5)
fig.tight_layout()
save(fig, "fig12_who_leaves_by_type.png")

# ---------- Figure 13: how far apart the stated cultures are ----------
fig, ax = plt.subplots(figsize=(7.6, 5))
names = {0.45: "Far apart (0.05 to 0.95)", 0.2: "Closer (0.30 to 0.70)", 0.1: "Very close (0.40 to 0.60)"}
for sp, c in zip([0.1, 0.2, 0.45], [RAMP[0], RAMP[1], RAMP[3]]):
    ax.plot(P, curve("spread", 20, sp, "link"), color=c, label=names[sp])
ax.set(xlabel=XLAB, ylabel=YLAB, ylim=(-0.05, 1.05))
ax.set_title("The cliff needs stated cultures that are far apart", fontsize=13)
handles, labs = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labs[::-1], title="Stated cultures across organizations", loc="lower left")
fig.text(0.02, -0.03, "Strong misfit exit, all novices adaptable. Average of 3 runs.", color=INK2, fontsize=9.5)
save(fig, "fig13_spread.png")
