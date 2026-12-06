"""
Draws the figures from results.json into figures/.
Run after run_experiments.py:  python3 make_figures.py
"""

import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, RED = "#2a78d6", "#eb6834", "#e34948"
BLUES = {0: "#86b6ef", 10: "#3987e5", 20: "#1c5cab", 40: "#0d366b"}   # one hue, light to dark
STRENGTH = {0: "none (exit is random)", 10: "moderate (about what field data show)",
            20: "strong", 40: "very strong"}

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})

XLAB = "Share of hires who are experienced (p)"
YLAB = "Link between stated culture and practice\n(1 = works as stated, 0 = all work alike)"

R = json.load(open("results.json"))
runs = R["runs"]
P = R["p_grid"]
os.makedirs("figures", exist_ok=True)

main = collections.defaultdict(list)
for r in runs:
    if r["tag"] == "main":
        par = r["par"]
        main[(par["lam"], par["p"], par["start"])].append(r)


def col(lam, p, start, key):
    return np.array([r[key] for r in main[(lam, p, start)]], dtype=float)


def mean_curve(lam, start, key="slope"):
    return np.array([col(lam, p, start, key).mean() for p in P])


def save(fig, name):
    fig.savefig(f"figures/{name}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name)


# ---------- Figure 1: sanity check ----------
fig, ax = plt.subplots(figsize=(7, 4.6))
pred = [R["predicted_slope"][f"{p:.2f}"] for p in P]
ax.plot(P, pred, color=MUTED, lw=2, label="Paper formula")
coarse = [p for p in P if abs(p * 20 - round(p * 20)) < 1e-9]
ax.plot(coarse, [col(0, p, "stated", "slope").mean() for p in coarse], "o", color=BLUE,
        ms=8, mec=SURFACE, mew=1.5, label="Simulation (average of 6 runs)")
ax.set(xlabel=XLAB, ylabel=YLAB, xlim=(-0.02, 1.02), ylim=(-0.05, 1.05))
ax.set_title("With random exit, the simulation matches the formula")
ax.legend(loc="upper right")
save(fig, "fig1_check.png")

# ---------- Figure 2: misfit exit creates a tipping point ----------
fig, ax = plt.subplots(figsize=(7.6, 5))
for lam in (0, 10, 20, 40):
    ax.plot(P, mean_curve(lam, "stated"), color=BLUES[lam], label=STRENGTH[lam])
ax.annotate("random exit", xy=(0.30, 0.686), xytext=(0.12, 0.52), color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("very strong\nmisfit exit", xy=(0.62, 0.52), xytext=(0.70, 0.66), color=INK2,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set(xlabel=XLAB, ylabel=YLAB, xlim=(-0.02, 1.02), ylim=(-0.05, 1.05))
ax.set_title("When misfits are pushed out, the gradual slide becomes a cliff")
ax.legend(title="How strongly misfit raises the chance of exit", loc="lower left")
save(fig, "fig2_tipping.png")

# ---------- Figure 3: history matters near the tipping point ----------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
zoom = [p for p in P if 0.5 <= p <= 0.7]
for ax, lam in zip(axes, (20, 40)):
    for start, c, lab in (("stated", BLUE, "Starts working as stated"),
                          ("field", ORANGE, "Starts at the field's common practice")):
        for p in zoom:
            v = col(lam, p, start, "slope")
            ax.plot([p] * len(v), v, "o", color=c, ms=5, alpha=0.35, mew=0)
        ax.plot(zoom, [col(lam, p, start, "slope").mean() for p in zoom], color=c, label=lab)
    ax.set_title(f"{STRENGTH[lam].capitalize()} misfit exit", fontsize=12)
    ax.set_xlabel(XLAB)
    ax.set_xlim(0.49, 0.71)
    ax.set_xticks([0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_xticklabels(["0.50", "0.55", "0.60", "0.65", "0.70"])
axes[0].set_ylabel(YLAB)
axes[0].legend(loc="lower left")
fig.suptitle("Near the tipping point, the same field can end up in either state",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.text(0.07, -0.03, "Lines are averages; dots are single runs (6 per point), measured over rounds 3,500 to 5,000.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
save(fig, "fig3_history.png")

# ---------- Figure 4: who gets pushed out ----------
fig, ax = plt.subplots(figsize=(7.6, 5))
inner = [p for p in P if 0 < p < 1]
for lam in (10, 20, 40):
    ratio = [col(lam, p, "stated", "hazard_novice").mean() /
             col(lam, p, "stated", "hazard_experienced").mean() for p in inner]
    ax.plot(inner, ratio, color=BLUES[lam], label=STRENGTH[lam])
ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.set_yscale("log")
ax.set_yticks([0.25, 0.5, 1, 2, 4])
ax.set_yticklabels(["4x slower", "2x slower", "same rate", "2x faster", "4x faster"])
ax.minorticks_off()
ax.text(0.03, 3.3, "Novices, who follow the stated culture,\nare pushed out faster", color=INK2, va="top")
ax.text(0.97, 0.24, "Experienced hires are\npushed out faster", color=INK2, ha="right", va="bottom")
ax.set(xlabel=XLAB, ylabel="How fast novices leave,\ncompared with experienced hires", xlim=(0, 1))
ax.set_title("Past the tipping point, the people who follow\nthe stated culture are the ones who leave")
ax.legend(title="Misfit exit", loc="upper left", bbox_to_anchor=(0.01, 0.84))
save(fig, "fig4_who_leaves.png")

# ---------- Figure 5: organizations over time ----------
cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#a9a8a2", RED])
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, tr in zip(axes, R["trajectories"]):
    S = np.array(tr["S"]); ser = np.array(tr["series"])
    t = np.arange(ser.shape[0]) * tr["step"]
    for k in range(len(S)):
        ax.plot(t, ser[:, k], color=cmap(S[k]), lw=1.3)
        ax.plot([t[-1] + 25, t[-1] + 60], [S[k], S[k]], color=cmap(S[k]), lw=2, clip_on=False)
    ax.set_title(f"{int(tr['p'] * 100)}% of hires are experienced", fontsize=12)
    ax.set_xlabel("Round")
    ax.set_xlim(0, t[-1])
axes[0].set_ylabel("Average habit in each organization")
axes[1].text(1.06, 0.5, "ticks: what each\norganization says", transform=axes[1].transAxes,
             color=INK2, fontsize=9.5, va="center")
fig.suptitle("Twenty organizations with strong misfit exit: one line each, colored by stated culture",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig5_over_time.png")

# ---------- Figure 6: robustness ----------
rob = collections.defaultdict(list)
for r in runs:
    if r["tag"] != "main":
        rob[(r["tag"], r["par"]["p"])].append(r["slope"])
RG = R["rob_grid"]
base = [np.mean(rob[("baseline", p)]) for p in RG]
others = [v for v in R["variants"] if v != "baseline"]
fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), sharey=True)
for ax, v in zip(axes, others):
    ax.plot(RG, base, color=AXIS, lw=2, label="Baseline")
    ax.plot(RG, [np.mean(rob[(v, p)]) for p in RG], color=BLUE, label="Variant")
    ax.set_title(v[0].upper() + v[1:], fontsize=11)
    ax.set_xlabel("Share experienced (p)")
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel("Link between stated\nculture and practice")
axes[0].legend(loc="lower left")
fig.suptitle("The tipping point survives most changes; fast practice smooths it away (strong misfit exit)",
             x=0.05, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "fig6_robustness.png")
