"""
Draws the follow-up study figures from results_assistants.json and
results_teams.json into figures/.
Run after run_assistants.py and run_teams.py:  python3 make_followup_figures.py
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
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})
os.makedirs("figures", exist_ok=True)

# ---------- Figure 28: personal assistants ----------
A = json.load(open("results_assistants.json"))
runs = collections.defaultdict(list)
for r in A["runs"]:
    runs[(r["behaviour"], r["ownership"], r["coworker"], r["p"], r["h"])].append(r)
N_RUNS = len(runs[("none", "-", "none", 0.3, 0)])


def val(key, behaviour, own, cw, p, h=0):
    return float(np.mean([r[key] for r in runs[(behaviour, own, cw, p, h)]]))


ROWS = (("tuned, never learns", "Given the firm's stated culture,\nnever learns"),
        ("starts tuned, learns, remembers", "Starts with the stated culture,\nthen learns from its owner"),
        ("learns fast, remembers", "Learns fast from its owner,\nremembers"),
        ("learns, remembers", "Learns from its owner,\nremembers"),
        ("learns, forgets half", "Learns from its owner,\nforgets half"),
        ("default, never learns", "Default, never learns"))
OWN = (("portable", BLUE, "Moves with the person"),
       ("fresh", ORANGE, "Firm issues a new one to every hire"),
       ("inherited", AQUA, "Firm hands it on to the replacement"))
PANELS = (("link|assistants only", "none", 0.3, "Assistants only\n30% of hires experienced", "No AI"),
          ("link|assistants only", "none", 0.7, "Assistants only\n70% of hires experienced", "No AI"),
          ("link|end", "never learns", 0.3, "Then AI coworkers that never learn\n30% of hires experienced", "Coworkers only"))

fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6), sharey=True)
fig.subplots_adjust(left=0.215, right=0.985, top=0.80, bottom=0.29, wspace=0.08)
for ax, (key, cw, p, title, ref_lab) in zip(axes, PANELS):
    ref = val(key, "none", "-", cw, p)
    ax.axvline(ref, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.text(ref + 0.02, -0.62, ref_lab, color=INK2, fontsize=9, ha="left", va="center")
    for y, (behaviour, _) in enumerate(ROWS[::-1]):
        if behaviour == "default, never learns":
            ax.plot(val(key, behaviour, "-", cw, p), y, "o", ms=9, color=INK2, mec=SURFACE, mew=1.5)
            continue
        owners = [o for o in OWN if (behaviour, o[0], cw, p, 0) in runs]
        for j, (own, col, _) in enumerate(owners):
            dy = (j - (len(owners) - 1) / 2) * 0.24
            ax.plot(val(key, behaviour, own, cw, p), y - dy, "o", ms=9, color=col, mec=SURFACE, mew=1.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.9, len(ROWS) - 0.4)
    ax.set_title(title)
    ax.set_xlabel("How different firms stay in practice\n(1 = as different as stated cultures, 0 = alike)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(ROWS)))
axes[0].set_yticklabels([lab for _, lab in ROWS[::-1]])
handles = [Line2D([], [], marker="o", ls="", ms=9, color=c, mec=SURFACE, mew=1.5, label=lab) for _, c, lab in OWN]
handles.append(Line2D([], [], marker="o", ls="", ms=9, color=INK2, mec=SURFACE, mew=1.5,
                      label="Same under every ownership rule"))
fig.text(0.03, 0.125, "Who owns the assistant's memory", color=INK, fontsize=9.5, fontweight="bold")
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.06), ncol=4, fontsize=9.5)
fig.suptitle("A personal assistant that learns from its owner does not keep firms different unless its memory stays with the firm",
             x=0.03, y=0.955, ha="left", fontweight="bold", fontsize=13)
fig.text(0.03, 0.02, f"Every person has an assistant; one in five of the colleagues a person looks at is their own assistant. Habits stay open. "
         f"Moderate misfit exit. Average of {N_RUNS} runs.", color=INK2, fontsize=9.5)
fig.savefig("figures/fig28_personal_assistants.png", dpi=160)
plt.close(fig)
print("wrote figures/fig28_personal_assistants.png")

# ---------- Figure 29: fixed teams ----------
Tm = json.load(open("results_teams.json"))
tr = collections.defaultdict(list)
for r in Tm["runs"]:
    tr[(r["coworker"], r["layout"], r["mix"], r["h"])].append(r)
N_T = len(tr[("none", "spread", 1.0, 0)])


def tv(key, cw, layout, mix, h=0):
    return float(np.mean([r[key] for r in tr[(cw, layout, mix, h)]]))


MIX = Tm["mixes"]
x = range(len(MIX))
XT = ["Everyone mixes", "80% own team", "95% own team"]
fig, ax = plt.subplots(figsize=(8.6, 5.4))
fig.subplots_adjust(left=0.115, right=0.70, top=0.84, bottom=0.17)
series = (("link|end", "none", "spread", MUTED, (0, (4, 3)), "No AI"),
          ("link_far|end", "never learns", "clustered", BLUE, "-", "AI in two teams:\npeople in the other teams"),
          ("link|end", "never learns", "clustered", INK2, "-", "AI in two teams:\neveryone"),
          ("link|end", "never learns", "spread", AQUA, "-", "One AI in every team:\neveryone"),
          ("link_near|end", "never learns", "clustered", ORANGE, "-", "AI in two teams:\npeople in those teams"))
ends = []
for key, cw, layout, col, ls, lab in series:
    y = [tv(key, cw, layout, m) for m in MIX]
    ax.plot(x, y, color=col, ls=ls, marker="o", ms=8, mec=SURFACE, mew=1.5)
    ends.append([y[-1], col, lab])
# direct labels, nudged apart so they do not collide
ends.sort(key=lambda e: e[0])
pos = [e[0] for e in ends]
for i in range(1, len(pos)):
    pos[i] = max(pos[i], pos[i - 1] + 0.095)
for (yv, col, lab), yp in zip(ends, pos):
    ax.text(len(MIX) - 1 + 0.1, yp, lab, color=INK, fontsize=9.5, va="center", ha="left")
    ax.plot([len(MIX) - 1 + 0.03, len(MIX) - 1 + 0.08], [yv, yp], color=col, lw=1.2, clip_on=False)
ax.set_xticks(list(x))
ax.set_xticklabels(XT)
ax.set_xlim(-0.2, len(MIX) - 1 + 0.05)
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("How closed teams are (share of colleagues a person looks at who are in their own team)")
ax.set_ylabel("How different firms stay in practice\n(1 = as different as stated cultures, 0 = alike)")
fig.suptitle("Teams change the result only when the AI sits in a few of them",
             x=0.03, y=0.955, ha="left", fontweight="bold", fontsize=13)
fig.text(0.03, 0.02, f"AI coworkers that never learn, 20% of seats. Six teams of five seats. 30% of hires experienced. Habits stay open. "
         f"Average of {N_T} runs.", color=INK2, fontsize=9.5)
fig.savefig("figures/fig29_teams.png", dpi=160)
plt.close(fig)
print("wrote figures/fig29_teams.png")
