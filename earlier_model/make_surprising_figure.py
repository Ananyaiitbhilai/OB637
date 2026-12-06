"""
Checks and draws the robustness of the surprising results from
results_surprising.json (and results_ai_robustness.json for S3 and S4).
Run after run_surprising.py:  python3 make_surprising_figure.py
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
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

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

R = json.load(open("results_surprising.json"))
D = collections.defaultdict(list)
for r in R["runs"]:
    key = (r["test"], r["setting"], r["case"], round(r["p"], 3), r["lam"], round(r["ai_share"], 3))
    D[key].append((r["people_link"], r["members_experienced"]))


def cross(xs, ys, level):
    """First x at which ys falls to level (linear interpolation); None if never."""
    for i in range(1, len(xs)):
        if ys[i] <= level < ys[i - 1] or (ys[i] <= level and ys[i - 1] == level):
            f = (ys[i - 1] - level) / (ys[i - 1] - ys[i])
            return xs[i - 1] + f * (xs[i] - xs[i - 1])
    return None


# ---------- S1 ----------
s1 = {}
for name in R["s1_settings"]:
    ai = sorted((k[5], np.mean([v[0] for v in vals])) for k, vals in D.items()
                if k[0] == "S1" and k[1] == name and k[2] == "ai")
    hires = sorted((k[3], np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals]))
                   for k, vals in D.items() if k[0] == "S1" and k[1] == name and k[2] == "hires")
    start = ai[0][1]                                   # no AI, novices only
    xa, ya = [a for a, _ in ai], [y for _, y in ai]
    xp, yp, mp = [0.0] + [h[0] for h in hires], [start] + [h[1] for h in hires], [0.0] + [h[2] for h in hires]
    a50, p50 = cross(xa, ya, start / 2), cross(xp, yp, start / 2)
    m50 = float(np.interp(p50, xp, mp)) if p50 is not None else None
    s1[name] = (a50, p50, m50, ya[-1] / start)

# ---------- S2 ----------
s2 = {}
for name in R["s2_settings"]:
    row = []
    for lam in R["s2_lam"]:
        no = np.mean([v[0] for v in D[("S2", name, "no AI", 0.3, lam, 0.0)]])
        ai = np.mean([v[0] for v in D[("S2", name, "AI", 0.3, lam, 0.2)]])
        row.append((no, ai))
    s2[name] = row

# ---------- S5 ----------
s5 = {}
for name in R["s5_settings"]:
    for p in R["s5_p"]:
        out = {}
        for k, vals in D.items():
            if k[0] == "S5" and k[1] == name and k[3] == p:
                out[k[2]] = (np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals]))
        s5[(name, p)] = out

# ---------- S3, S4 from the earlier sweep ----------
Q = json.load(open("results_ai_robustness.json"))
G = collections.defaultdict(list)
for r in Q["runs"]:
    G[(r["config"], r["variant"], r["p"])].append(r["people_link"])
gm = lambda c, v, p: float(np.mean(G[(c, v, p)]))
configs = [c[1] for c in Q["configs"]]

# ---------- print ----------
fmt = lambda v: "  never" if v is None else f"{v:7.2f}"
print("S1  share needed to halve differences")
print(f"{'':38s} AI seats   exp. hires   exp. members   AI needs less than exp. members?")
for name, (a50, p50, m50, left) in s1.items():
    ok = a50 is not None and m50 is not None and a50 < m50
    print(f"{name:38s}{fmt(a50)}     {fmt(p50)}      {fmt(m50)}         {'yes' if ok else 'NO'}"
          + ("" if a50 is not None else f"   (at 67% AI seats, {left:.0%} of differences remain)"))
print("\nS2  share of differences left once AI holds 20% of seats (AI / no AI), by misfit exit strength")
print(f"{'':38s} random  moderate  strong  very strong   falls as exit gets stronger?")
for name, row in s2.items():
    ratio = [ai / no for no, ai in row]
    ok = all(ratio[i + 1] < ratio[i] + 0.01 for i in range(3)) and ratio[3] < ratio[0] - 0.05
    print(f"{name:38s}" + "".join(f"{x:8.2f}" for x in ratio) + f"        {'yes' if ok else 'NO'}")
print("\nS3  learning AI cannot restore (70% experienced, 30 settings):"
      f" largest |learns - no AI| = {max(abs(gm(c, 'learns', 0.7) - gm(c, 'no AI', 0.7)) for c in configs):.3f};"
      f" smallest tuned - no AI = {min(gm(c, 'tuned', 0.7) - gm(c, 'no AI', 0.7) for c in configs):.2f}")
fr = [(gm(c, 'learns', 0.3) - gm(c, 'learns, forgets half', 0.3)) / (gm(c, 'learns', 0.3) - gm(c, 'never learns', 0.3))
      for c in configs]
print(f"S4  forgetting half brings back {min(fr):.0%} to {max(fr):.0%} of the full effect (30% experienced, 30 settings)")
print("\nS5  people settle on arrival, nobody copies AI, fit judged against it")
print(f"{'':48s} p    no AI   with AI   members who came as experienced: no AI -> AI")
for (name, p), out in s5.items():
    no, ai = out["no AI"], out["AI, nobody copies it"]
    extra = f"   ignored entirely: {out['AI, ignored entirely'][0]:.2f}" if "AI, ignored entirely" in out else ""
    print(f"{name:48s} {p:.1f}   {no[0]:.2f}    {ai[0]:.2f}      {no[1]:.2f} -> {ai[1]:.2f}{extra}")

# ---------- figure ----------
os.makedirs("figures", exist_ok=True)
n1, n2, n5 = len(s1), len(s2), len(R["s5_settings"])
fig, axes = plt.subplots(3, 1, figsize=(10.5, 19.5),
                         gridspec_kw={"height_ratios": [n1, n2, n5], "hspace": 0.36})
fig.subplots_adjust(top=0.945, bottom=0.075, left=0.37, right=0.97)


def rows(ax, names):
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


ax = axes[0]
for i, (name, (a50, p50, m50, left)) in enumerate(s1.items()):
    xs = [v for v in (a50, m50, p50) if v is not None] + ([0.72] if a50 is None else [])
    ax.plot([min(xs), max(xs)], [i, i], color=AXIS, lw=1.2, zorder=1)
    if p50 is not None:
        ax.plot(p50, i, "o", ms=7.5, mfc=SURFACE, mec=BLUE, mew=1.6, zorder=3)
    if m50 is not None:
        ax.plot(m50, i, "o", ms=7.5, mfc=BLUE, mec=BLUE, mew=1.6, zorder=3)
    if a50 is not None:
        ax.plot(a50, i, "o", ms=7.5, mfc=ORANGE, mec=ORANGE, mew=1.6, zorder=4)
    else:
        ax.plot(0.72, i, ">", ms=7.5, mfc=ORANGE, mec=ORANGE, zorder=4)
        ax.text(0.745, i, "not reached", va="center", fontsize=9, color=INK2)
rows(ax, list(s1))
ax.set_xlim(0, 0.9)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"])
ax.set_title("1. How much is needed to halve the differences between organizations")
ax.set_xlabel("Share needed (novices-only hiring for the AI case, no AI for the experienced case)", fontsize=9.5)
ax.legend(handles=[Line2D([], [], marker="o", ms=7, mfc=ORANGE, mec=ORANGE, ls="none", label="AI: share of seats"),
                   Line2D([], [], marker="o", ms=7, mfc=BLUE, mec=BLUE, ls="none", label="Experienced people: share of members"),
                   Line2D([], [], marker="o", ms=7, mfc=SURFACE, mec=BLUE, mew=1.6, ls="none", label="Experienced people: share of hires")],
          loc="upper center", bbox_to_anchor=(0.42, -0.12), ncol=3, fontsize=9, handletextpad=0.3, columnspacing=1.4)

ax = axes[1]
lam_name = ["Random exit", "Moderate misfit exit", "Strong", "Very strong"]
for i, (name, row) in enumerate(s2.items()):
    ratio = [ai / no for no, ai in row]
    ax.plot([min(ratio), max(ratio)], [i, i], color=AXIS, lw=1.2, zorder=1)
    for x, col in zip(ratio, RAMP):
        ax.plot(x, i, "o", ms=7.5, mfc=col, mec=col, zorder=3)
rows(ax, list(s2))
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
ax.set_title("2. Share of the differences left once a default AI holds 20% of seats")
ax.set_xlabel("Differences with AI as a share of differences without it (30% experienced hires)", fontsize=9.5)
ax.legend(handles=[Line2D([], [], marker="o", ms=7, mfc=c, mec=c, ls="none", label=l) for c, l in zip(RAMP, lam_name)],
          loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=4, fontsize=9, handletextpad=0.3, columnspacing=1.4)

ax = axes[2]
names5 = R["s5_settings"]
for i, name in enumerate(names5):
    out = s5[(name, 0.7)]
    no, ai = out["no AI"][0], out["AI, nobody copies it"][0]
    ax.plot([min(no, ai), max(no, ai)], [i, i], color=AXIS, lw=1.2, zorder=1)
    ax.plot(no, i, "D", ms=6, mfc=SURFACE, mec=INK2, mew=1.6, zorder=3)
    ax.plot(ai, i, "o", ms=7.5, mfc=ORANGE, mec=ORANGE, zorder=4)
rows(ax, names5)
ax.set_xlim(-0.04, 1.04)
ax.set_title("3. People settle on arrival and nobody copies the AI (70% experienced hires)")
ax.set_xlabel("How different people's practice is across organizations (1 = as stated, 0 = all alike)", fontsize=9.5)
ax.legend(handles=[Line2D([], [], marker="D", ms=6, mfc=SURFACE, mec=INK2, mew=1.6, ls="none", label="No AI"),
                   Line2D([], [], marker="o", ms=7, mfc=ORANGE, mec=ORANGE, ls="none",
                          label="Default AI (20% of seats unless the row says otherwise), counted when fit is judged")],
          loc="upper center", bbox_to_anchor=(0.42, -0.10), ncol=2, fontsize=9, handletextpad=0.3, columnspacing=1.4)

fig.suptitle("Do the surprising results survive changes to the model?", x=0.02, ha="left",
             fontweight="bold", fontsize=13, y=0.975)
fig.text(0.02, 0.022, "Each row changes one setting from the baseline. Averages of 8 to 10 runs.", color=INK2, fontsize=9.5)
fig.savefig("figures/fig26_surprising_results.png", dpi=150)
print("\nwrote figures/fig26_surprising_results.png")
