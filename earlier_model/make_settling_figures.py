"""
Draws the settling-habits figures from results_settling.json into figures/.
Run after run_settling.py:  python3 make_settling_figures.py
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

R = json.load(open("results_settling.json"))
H = R["half_lives"]
A = collections.defaultdict(list)
B = collections.defaultdict(list)
for r in R["runs"]:
    if r["kind"] == "A":
        A[(r["settle"], r["variant"], r["p"], r["tau"])].append(r["people_link"])
    else:
        B[r["settle"]].append(r["series"])
N_RUNS = len(A[("never", "no AI", 0.3, 0.03)])


def val(settle, variant, p, tau=0.03):
    return float(np.mean(A[(settle, variant, p, tau)]))


def curve(clock, variant, p, tau=0.03):
    return [val("never", variant, p, tau)] + [val(f"{clock}|{h}", variant, p, tau) for h in H]


os.makedirs("figures", exist_ok=True)
YLAB = "How different people's practice is\nacross organizations (1 = as stated, 0 = alike)"
XT = ["never"] + [str(h) for h in H]
LINES = (("no AI", MUTED, (0, (4, 3)), "No AI"),
         ("never learns", ORANGE, "-", "AI never learns (same everywhere)"),
         ("tuned", AQUA, "-", "AI tuned to stated culture"))
CLOCK_NAME = {"career": "Settle over a career\n(experienced hires arrive settled)",
              "tenure": "Settle with time in the organization\n(every hire arrives adaptable)"}

# ---------- Figure 24: long-run outcome by how fast people settle ----------
fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6), sharey=True, sharex=True)
for i, clock in enumerate(R["clocks"]):
    for j, p in enumerate(R["p_values"]):
        ax = axes[i, j]
        for variant, col, ls, lab in LINES:
            ax.plot(range(len(XT)), curve(clock, variant, p), color=col, ls=ls, label=lab,
                    marker="o", ms=5, mec=SURFACE, mew=1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(range(len(XT)))
        ax.set_xticklabels(XT)
        hires = "novices only" if p == 0 else f"{int(p * 100)}% experienced"
        ax.set_title(f"Human hires: {hires}" if i == 0 else "")
        if j == 0:
            ax.set_ylabel(CLOCK_NAME[clock].split("\n")[0] + "\n\n" + YLAB, fontsize=10)
        if i == 1:
            ax.set_xlabel("Rounds for a person's adaptation to halve\n(people stay 33 rounds on average)")
fig.suptitle("Settled habits protect against a default AI only when people settle within a few rounds of arriving",
             x=0.03, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout(rect=(0, 0.06, 1, 0.98))
handles, labs = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower left", bbox_to_anchor=(0.03, 0.02), ncol=3, fontsize=9.5)
fig.text(0.03, 0.0, f"AI in 20% of seats, present from the start. People only. Moderate misfit exit. Long-run average of {N_RUNS} runs. "
         "Top row: experienced hires arrive already settled. Bottom row: every hire arrives adaptable.",
         color=INK2, fontsize=9.5)
fig.savefig("figures/fig24_settling.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig24_settling.png")

# ---------- Figure 25: AI introduced into settled organizations ----------
t = (np.arange(len(B["never"][0])) * R["every"]) - R["ai_start"]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
for ax, clock in zip(axes, ("tenure", "career")):
    for name, col, lab in (("never", RAMP[0], "People never settle"),
                           (f"{clock}|10", RAMP[1], "Adaptation halves every 10 rounds"),
                           (f"{clock}|3", RAMP[2], "Adaptation halves every 3 rounds")):
        ax.plot(t, np.mean(B[name], axis=0), color=col, label=lab)
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (1, 3)))
    ax.set_xlim(-200, 1500)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(CLOCK_NAME[clock])
    ax.set_xlabel("Rounds since the AI was introduced")
axes[0].text(12, 0.03, "AI introduced", color=INK2, fontsize=9.5, ha="left")
axes[0].set_ylabel(YLAB)
axes[1].legend(loc="upper right", fontsize=9.5)
fig.suptitle("When AI arrives among settled people, the change comes as they are replaced",
             x=0.07, ha="left", fontweight="bold", fontsize=13)
fig.text(0.07, -0.03, f"AI never learns, 20% of seats. Human hires: 30% experienced. Moderate misfit exit. People stay 33 rounds on average. Average of {N_RUNS} runs.",
         color=INK2, fontsize=9.5)
fig.tight_layout()
fig.savefig("figures/fig25_ai_arrives.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("wrote figures/fig25_ai_arrives.png")

# ---------- tables ----------
for tau in R["taus"]:
    print(f"\nturnover {tau}:  columns = adaptation halves every: never, " + ", ".join(map(str, H)))
    for clock in R["clocks"]:
        for p in R["p_values"]:
            for variant, *_ in LINES:
                print(f"  {clock:7s} p={p:.1f} {variant:13s}",
                      "  ".join(f"{v:.2f}" for v in curve(clock, variant, p, tau)))
print("\nrounds after AI arrives for the link to fall halfway to its final value:")
for name in R["settle_b"]:
    m = np.mean(B[name], axis=0)
    before = m[(t >= -300) & (t < 0)].mean()
    after = m[t >= t.max() - 500].mean()
    half = t[(t >= 0) & (m <= (before + after) / 2)]
    print(f"  {name:10s} before {before:.2f}  final {after:.2f}  halfway after {int(half[0]) if half.size else 'never'} rounds")
