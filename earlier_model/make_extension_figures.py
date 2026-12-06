"""
Draws the extension figures from results_extension.json into figures/.
Run after run_extension.py:  python3 make_extension_figures.py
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
# anchor strength as one hue, dark (fixed) to light (weak)
ANCHOR_COLOR = {"fixed": "#0d366b", "strong anchor": "#1c5cab",
                "equal pull": "#3987e5", "weak anchor": "#86b6ef"}
ANCHOR_LABEL = {"fixed": "Stated culture fixed", "strong anchor": "Strong identity anchor",
                "equal pull": "Anchor equals rewriting", "weak anchor": "Weak identity anchor"}
ORDER = ["fixed", "strong anchor", "equal pull", "weak anchor"]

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

R = json.load(open("results_extension.json"))
P = R["p_grid"]
os.makedirs("figures", exist_ok=True)
agg = collections.defaultdict(list)
for r in R["runs"]:
    agg[(r["par"]["lam"], r["tag"], r["par"]["p"])].append(r)


def curve(lam, anchor, key, ps=P):
    return np.array([np.mean([r[key] for r in agg[(lam, anchor, p)]]) for p in ps])


def save(fig, name):
    fig.savefig(f"figures/{name}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name)


def suptitle(fig, text, x=0.06):
    fig.suptitle(text, x=x, ha="left", fontweight="bold", fontsize=13)


XLAB = "Share of hires who are experienced (p)"

# ---------- Figure 7: no anchor, over time ----------
ot = collections.defaultdict(list)
for t in R["over_time"]:
    ot[t["p"]].append((t["stated"], t["practice"]))
step = R["over_time"][0]["step"]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
for ax, p in zip(axes, sorted(ot)):
    v = np.array(ot[p]).mean(axis=0)
    t = np.arange(v.shape[1]) * step
    ax.fill_between(t, v[1], v[0], color=AXIS, alpha=0.35, lw=0)
    ax.plot(t, v[0], color=BLUE, label="What organizations say")
    ax.plot(t, v[1], color=ORANGE, label="What people do")
    ax.set_title(f"{int(p * 100)}% of hires experienced")
    ax.set_xlabel("Round")
    ax.set_xlim(0, 4000)
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel("How different organizations are\n(1 = as at founding, 0 = all alike)")
axes[0].legend(loc="upper right")
axes[1].text(520, 0.44, "gap", color=INK2, fontsize=10, ha="center")
suptitle(fig, "With no identity anchor, stated cultures follow practice down: the gap is a passing phase")
fig.text(0.06, -0.04, "Moderate misfit exit; average of 4 runs. Stated culture drifts toward practice by 0.3% of the distance each round.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
save(fig, "fig7_no_anchor.png")

# ---------- Figure 8: with an anchor, the gap is permanent ----------
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
for ax, a in zip(axes, ORDER):
    s, m = curve(10, a, "stated_link"), curve(10, a, "practice_link")
    ax.fill_between(P, m, s, color=AXIS, alpha=0.35, lw=0)
    ax.plot(P, s, color=BLUE, label="What organizations say")
    ax.plot(P, m, color=ORANGE, label="What people do")
    ax.set_title(ANCHOR_LABEL[a])
    ax.set_xlabel("Share experienced (p)")
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel("How different organizations are\n(1 = as at founding, 0 = all alike)")
axes[0].legend(loc="lower left")
suptitle(fig, "The gap lasts only as far as organizations hold on to their stated identity")
fig.text(0.06, -0.04, "Long-run values with moderate misfit exit; average of 4 runs. The shaded band is the gap between saying and doing.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
save(fig, "fig8_anchor.png")

# ---------- Figure 9: rewriting moves the collapse earlier ----------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, lam, name in zip(axes, (10, 20), ("Moderate misfit exit", "Strong misfit exit")):
    for a in ORDER:
        ax.plot(P, curve(lam, a, "practice_link"), color=ANCHOR_COLOR[a], label=ANCHOR_LABEL[a])
    ax.set_title(name)
    ax.set_xlabel(XLAB)
    ax.set_ylim(-0.05, 1.05)
axes[0].set_ylabel("How different organizations' practice is\n(1 = as at founding, 0 = all alike)")
axes[0].legend(loc="lower left")
suptitle(fig, "The more freely values are rewritten, the earlier distinct practice collapses", x=0.07)
fig.tight_layout()
save(fig, "fig9_collapse_earlier.png")

# ---------- Figure 10: rewriting repairs onboarding ----------
inner = [p for p in P if 0 < p < 1]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, lam, name in zip(axes, (10, 20), ("Moderate misfit exit", "Strong misfit exit")):
    for a in ORDER:
        ratio = curve(lam, a, "hazard_novice", inner) / curve(lam, a, "hazard_experienced", inner)
        ax.plot(inner, ratio, color=ANCHOR_COLOR[a], label=ANCHOR_LABEL[a])
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2])
    ax.set_yticklabels(["4x slower", "2x slower", "same rate", "2x faster"])
    ax.minorticks_off()
    ax.set_title(name)
    ax.set_xlabel(XLAB)
    ax.set_xlim(0, 1)
axes[0].set_ylabel("How fast novices leave,\ncompared with experienced hires")
axes[0].legend(loc="upper left")
suptitle(fig, "Novices are pushed out only where the stated culture is held in place", x=0.07)
fig.tight_layout()
save(fig, "fig10_onboarding.png")
