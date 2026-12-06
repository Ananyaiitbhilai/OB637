"""
Draws the ownership figures from results_ownership.json into figures/ and
prints the tables behind them.
Run after run_ownership.py:  python3 make_ownership_figures.py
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
RAMP = ["#86b6ef", "#2a78d6", "#0d366b"]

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
os.makedirs("figures", exist_ok=True)

R = json.load(open("results_ownership.json"))
A, B, C = (collections.defaultdict(list) for _ in range(3))
for r in R["runs"]:
    key = tuple(r["tag"])
    if r["part"] == "A":
        A[key].append(r)
    elif r["part"] == "B":
        B[key].append(r["end"])
    else:
        C[key].append(r["end"])
YLAB = "How different firms stay in practice\n(1 = as different as stated cultures, 0 = alike)"
SHARED_N, SHARED_L = "shared, never learns", "shared, learns"
PERS_N, PERS_MOVE, PERS_HAND = ("personal, never learns", "personal, learns, moves with person",
                                "personal, learns, handed on")

# ---------- Figure 30: trajectories ----------
n_a = len(A[("no AI", 0)])
t = np.arange(len(A[("no AI", 0)][0]["series"])) * 5 - R["start"]


def mean_series(cond, h):
    return np.mean([r["series"] for r in A[(cond, h)]], axis=0)


def end(cond, h):
    return float(np.mean([r["end"] for r in A[(cond, h)]]))


def draw_traj(h, fname, note):
    panels = (("The AI never learns",
               ((SHARED_N, BLUE, "AI coworker"), (PERS_N, ORANGE, "AI assistant"))),
              ("The AI learns and remembers",
               ((SHARED_L, BLUE, "AI coworker"),
                (PERS_HAND, AQUA, "AI assistant,\nhanded on to the newcomer"),
                (PERS_MOVE, ORANGE, "AI assistant,\nmoves with the person"))))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.80, top=0.82, bottom=0.17, wspace=0.42)
    for ax, (title, lines) in zip(axes, panels):
        ax.plot(t, mean_series("no AI", h), color=MUTED, ls=(0, (4, 3)))
        labels = [(mean_series("no AI", h)[t >= 1000].mean(), MUTED, "No AI")]
        for cond, col, lab in lines:
            m = mean_series(cond, h)
            ax.plot(t, m, color=col)
            labels.append((m[t >= 1000].mean(), col, lab))
        labels.sort(key=lambda v: v[0])
        pos = [v[0] for v in labels]
        for i in range(1, len(pos)):
            pos[i] = max(pos[i], pos[i - 1] + 0.105)
        for (yv, col, lab), yp in zip(labels, pos):
            ax.plot([1205, 1235], [yv, yp], color=col, lw=1.2, clip_on=False)
            ax.text(1245, yp, lab, color=INK, fontsize=9.5, va="center", ha="left")
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (1, 3)))
        ax.set_xlim(-150, 1200)
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(title)
        ax.set_xlabel("Rounds since the AI was introduced")
    axes[0].set_ylabel(YLAB)
    fig.suptitle("An AI coworker that learns lets firms recover. An AI assistant that moves with the person does not.",
                 x=0.03, y=0.955, ha="left", fontweight="bold", fontsize=13)
    fig.text(0.03, 0.02, f"Same exposure to AI in every case (one in five role models). 30% of hires experienced. {note} "
             f"Moderate misfit exit. People only. Average of {n_a} runs.", color=INK2, fontsize=9.5)
    fig.savefig(fname, dpi=160)
    plt.close(fig)
    print("wrote", fname)


draw_traj(0, "figures/fig30_where_memory_lives.png", "Habits stay open.")
draw_traj(3, "figures/fig30b_where_memory_lives_settled.png", "Habits settle over a working life.")

# ---------- Figure 31: robustness ----------
def bval(label, cond):
    return float(np.mean(B[(label, cond)]))


rows = R["settings"]
DOTS = (("no AI", MUTED, "No AI"), (SHARED_L, BLUE, "AI coworker"),
        (PERS_HAND, AQUA, "AI assistant, handed on"),
        (PERS_MOVE, ORANGE, "AI assistant, moves with the person"))
fig, ax = plt.subplots(figsize=(10.5, 9.6))
fig.subplots_adjust(left=0.27, right=0.97, top=0.90, bottom=0.15)
for y, label in enumerate(rows[::-1]):
    xs = [bval(label, c) for c, _, _ in DOTS]
    ax.plot([min(xs), max(xs)], [y, y], color=AXIS, lw=1.2, zorder=1)
    for (cond, col, _), x, dy in zip(DOTS, xs, (0.22, 0.0, -0.22, 0.0)):
        ax.plot(x, y + dy, "o", ms=8, color=col, mec=SURFACE, mew=1.5, zorder=3)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rows[::-1])
ax.set_xlim(-0.03, 1.03)
ax.set_ylim(-0.7, len(rows) - 0.3)
ax.grid(axis="y", visible=False)
ax.set_xlabel("How different firms stay in practice (1 = as different as stated cultures, 0 = alike)")
handles = [Line2D([], [], marker="o", ls="", ms=9, color=c, mec=SURFACE, mew=1.5, label=lab) for _, c, lab in DOTS]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.045), ncol=4, fontsize=9.5)
fig.suptitle("Across settings, a learning AI protects firms when its memory stays in the firm",
             x=0.03, y=0.965, ha="left", fontweight="bold", fontsize=13)
fig.text(0.03, 0.015, f"Every AI here learns and remembers. One setting changed at a time. Long-run average of {len(B[(rows[0], 'no AI')])} runs.",
         color=INK2, fontsize=9.5)
fig.savefig("figures/fig31_ownership_robustness.png", dpi=160)
plt.close(fig)
print("wrote figures/fig31_ownership_robustness.png")

# ---------- Figure 32: mechanism ----------
fig, ax = plt.subplots(figsize=(8.2, 5.2))
fig.subplots_adjust(left=0.13, right=0.96, top=0.84, bottom=0.2)
for tau, col in zip(R["taus"], RAMP):
    lo = float(np.mean(C[("never learns", tau, 0)]))
    hi = float(np.mean(C[("no AI", tau, 0)]))
    x = R["learn"]
    y = [(float(np.mean(C[("learns", tau, l)])) - lo) / (hi - lo) for l in R["learn"]]
    ax.plot(x, y, color=col, marker="o", ms=8, mec=SURFACE, mew=1.5,
            label=f"People stay {round(1 / tau)} rounds on average")
ax.set_xscale("log")
ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.axhline(0, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.text(0.0027, 1.03, "as good as no AI", color=INK2, fontsize=9.5, va="bottom")
ax.text(1.1, 0.03, "no better than an AI assistant that never learns", color=INK2, fontsize=9.5, va="bottom", ha="right")
ax.axvline(0.02, color=MUTED, lw=1, ls=(0, (1, 3)))
ax.text(0.0215, -0.11, "speed at which a person\ncopies their AI assistant", color=INK2, fontsize=9, va="bottom", ha="left")
ax.set_ylim(-0.15, 1.2)
ax.set_xlabel("How fast the AI assistant learns its owner\n(share of the gap it closes each round)")
ax.set_ylabel("Share of the damage that learning removes")
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.66), fontsize=9.5)
fig.suptitle("What matters is how fast the AI assistant learns compared with how fast\nits owner copies it. How long people stay matters little.",
             x=0.03, y=0.965, ha="left", fontweight="bold", fontsize=13)
fig.text(0.03, 0.015, f"AI assistant that learns, remembers and moves with the person. Average of {len(C[('no AI', R['taus'][0], 0)])} runs.",
         color=INK2, fontsize=9.5)
fig.savefig("figures/fig32_ownership_mechanism.png", dpi=160)
plt.close(fig)
print("wrote figures/fig32_ownership_mechanism.png")

# ---------- tables ----------
print("\ntrajectories (baseline): long-run value, lowest point after arrival and when")
for h in (0, 3):
    for cond in R["conditions"]:
        m = mean_series(cond, h)
        after = m[t >= 0]
        print(f"  h={h} {cond:38s} before {m[(t >= -300) & (t < 0)].mean():.2f}  lowest {after.min():.2f} "
              f"(round {int(t[t >= 0][after.argmin()]):4d})  end {end(cond, h):.2f}")

print("\nrobustness: long-run values")
print(f"  {'setting':33s}" + "".join(f"{c[:22]:>24s}" for c in R["conditions"]))
ok = collections.Counter()
for label in rows:
    v = {c: bval(label, c) for c in R["conditions"]}
    gap = v["no AI"] - v[PERS_N]
    ok["moves < shared by 0.05"] += v[PERS_MOVE] < v[SHARED_L] - 0.05
    ok["handed on within 0.03 of no AI"] += abs(v[PERS_HAND] - v["no AI"]) <= 0.03
    ok["shared learns within 0.03 of no AI"] += abs(v[SHARED_L] - v["no AI"]) <= 0.03
    ok["moves recovers under half the damage"] += (v[PERS_MOVE] - v[PERS_N]) < 0.5 * gap
    print(f"  {label:33s}" + "".join(f"{v[c]:24.2f}" for c in R["conditions"]))
print()
for k, n in ok.items():
    print(f"  {k}: {n} of {len(rows)} settings")

print("\nmechanism: share of the damage that learning removes")
print("  learning speed:      " + "".join(f"{l:8.3f}" for l in R["learn"]))
for tau in R["taus"]:
    lo = float(np.mean(C[("never learns", tau, 0)]))
    hi = float(np.mean(C[("no AI", tau, 0)]))
    print(f"  turnover {tau:.2f} (no AI {hi:.2f}, never learns {lo:.2f}): "
          + "".join(f"{(float(np.mean(C[('learns', tau, l)])) - lo) / (hi - lo):8.2f}" for l in R["learn"]))
