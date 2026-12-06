"""Plot exit rates in the 4,000-round fit-weight experiment."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


folder = Path(__file__).resolve().parent
output = folder / "AI weight and employee exits.png"

with (folder / "runs.csv").open(newline="") as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 420:
    raise ValueError(f"Expected 420 completed runs, found {len(rows)}")

groups = {}
for row in rows:
    w = float(row["weight"])
    seed = int(row["seed"])
    values = np.array([float(row[k]) for k in ("novice_exit", "experienced_exit")])
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Exit rate outside the unit interval")
    by_seed = groups.setdefault(w, {})
    if seed in by_seed:
        raise ValueError("Duplicate seed at a given fit weight")
    by_seed[seed] = 100 * values

weights = np.array(sorted(groups))
means, margins = [], []
for w in weights:
    group = groups[w]
    size = len(group)
    if set(group) != set(range(size)) or size not in (10, 40):
        raise ValueError(f"Unexpected replications for weight {w}")
    samples = np.array([group[seed] for seed in sorted(group)])
    means.append(samples.mean(axis=0))
    margins.append(t.ppf(0.975, size-1) * samples.std(axis=0, ddof=1) / np.sqrt(size))
means, margins = np.array(means), np.array(margins)
gaps = means[:,1] - means[:,0]
brackets = np.flatnonzero((gaps[:-1] > 0) & (gaps[1:] <= 0))
if len(brackets) != 1:
    raise ValueError("The data require a different crossover annotation")
i = brackets.item()
fraction = gaps[i] / (gaps[i] - gaps[i+1])
crossing = weights[i] + fraction * (weights[i+1] - weights[i])
height = means[i,0] + fraction * (means[i+1,0] - means[i,0])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": .68})
fig, ax = plt.subplots(figsize=(7.3,4.45))
fig.subplots_adjust(left=.11, right=.787, top=.835, bottom=.28)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#dfe3e6", linewidth=.58)
ax.spines[["top","right"]].set_visible(False)
ax.spines[["bottom","left"]].set_color("#657074")
ax.tick_params(width=.55,length=3,pad=4,color="#657074")
ax.set(xlim=(0,1), ylim=(0,10), xticks=np.linspace(0,1,6), yticks=np.arange(0,11,2))
ax.set_xlabel("Fit weight of each AI coworker (human coworker = 1)", labelpad=8)
ax.set_ylabel("Exit rate per round (%)", labelpad=7)
colors = ["#17686b", "#8e401e"]
for k, (label, style) in enumerate([("Novice hires", "--"),("Experienced hires", "-")]):
    y, d, color = means[:,k], margins[:,k], colors[k]
    ax.fill_between(weights,y-d,y+d,color=color,alpha=.135,lw=0)
    ax.plot(weights,y,color=color,linestyle=style,linewidth=1.65,
            marker="o" if k else "s",markersize=2.75,
            markeredgecolor="white",markeredgewidth=.2,clip_on=False)
    ax.annotate(label,(1,y[-1]),xytext=(6,0),textcoords="offset points",
                ha="left",va="center",color=color,fontsize=8.9,fontweight="semibold")

ax.annotate(f"Mean rates cross\nnear {crossing:.2f}", xy=(crossing,height),
            xytext=(.82,7.25), color="#30373a", ha="center",va="center",
            fontsize=9.3, linespacing=1.16,
            arrowprops={"arrowstyle":"-","linewidth":.7,"color":"#657074",
                        "shrinkA":3, "shrinkB":4})
fig.text(.11,.937,"Employee exits as AI counts more toward fit",
         fontsize=13.2,weight="semibold",ha="left",va="center",color="#1c2427")
fig.text(.11,.098,
         "Group exit rates cover the final 1,000 of 4,000 rounds. Points are means across simulation runs.\n"
         "Employees never copied the AI. Shading shows pointwise 95% Monte Carlo intervals.",
         ha="left",va="center",fontsize=8,color="#455056",linespacing=1.3)
fig.savefig(output,dpi=360,facecolor="white")
plt.close(fig)
print(f"{len(rows)} runs, {len(weights)} weights; nearest observed bracket {weights[i]}–{weights[i+1]}, interpolated crossing {crossing:.4f}.")
print(f"Endpoints (novice, experienced) in percent: {means[0]} and {means[-1]}.")
