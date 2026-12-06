"""Draw Figure 2 from the reconstructed per-seed human outcomes."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

def main(curve_dir, output):
    groups = defaultdict(list)
    labels = {
        "fixed": ("Assistant never learns", "#9f4f26", "-."),
        "portable": ("Moves with person", "#1b6a97", "-"),
        "inherited": ("Handed on", "#087e70", "-"),
        "no_ai": ("No AI", "#333333", (0, (3, 2))),
    }
    seed_files = sorted(curve_dir.glob("curve-*.csv"))
    for file in seed_files:
        with file.open() as stream:
            for row in csv.DictReader(stream):
                if (float(row["turnover"]) == .03 and float(row["entry_weight"]) == 1
                        and float(row["fit"]) == 10 and float(row["transfer"]) == 1
                        and row["policy"] in labels and int(row["round"]) <= 2500):
                    groups[row["policy"],int(row["round"])-2000].append(
                        (float(row["D"]),float(row["gap"])))
    samples = len(seed_files)
    if samples < 2 or any(len(v) != samples for v in groups.values()):
        raise ValueError("Incomplete curve data")
    plt.rcParams.update({"font.size":8, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.linewidth":.65,"font.family":"DejaVu Sans","pdf.fonttype":42})
    fig, axes = plt.subplots(1, 2, figsize=(6.50, 2.704))
    fig.subplots_adjust(left=.080, right=.985, bottom=.29, top=.84, wspace=.25)
    times = sorted({time for _,time in groups})
    for k, (name,color,dash) in labels.items():
        means, margins = [], []
        for time in times:
            vals = np.array(groups[k,time])
            means.append(vals.mean(axis=0))
            margins.append(t.ppf(.975,samples-1)*vals.std(axis=0,ddof=1)/np.sqrt(samples))
        means, margins=np.array(means),np.array(margins)
        for j,ax in enumerate(axes):
            ax.fill_between(times,means[:,j]-margins[:,j],means[:,j]+margins[:,j],
                            color=color,alpha=.15,linewidth=0)
            ax.plot(times,means[:,j],label=name,color=color,linestyle=dash,
                    linewidth=1.45 if k!="no_ai" else 1.05)
    for ax,title,ticks in zip(axes,["A   Alignment with stated culture (D)",
                                   "B   Mean gap between firms’ practices"],
                             [[0,.2,.4,.6,.8,1.0],[0,.1,.2,.3]]):
        ax.set_title(title,loc="left",fontsize=8.4,fontweight="semibold",pad=5)
        ax.set_xlim(0,500)
        ax.set_ylim(0,1.0 if ax is axes[0] else .34)
        ax.set_xticks([0,100,250,500])
        ax.set_yticks(ticks)
        ax.grid(axis="y",color="#dedede",linewidth=.45)
        ax.set_axisbelow(True)
        ax.tick_params(length=2.5,width=.6,pad=2.5,labelsize=7.4)
        ax.set_xlabel("Rounds after AI arrives",fontsize=7.8,labelpad=2)
    handles, names=axes[0].get_legend_handles_labels()
    order=[3,2,1,0]
    fig.legend([handles[i] for i in order],[names[i] for i in order],loc="lower center",
               bbox_to_anchor=(.5,.015),ncol=4,frameon=False,handlelength=2,
               columnspacing=1.5,fontsize=7.5)
    fig.savefig(output,dpi=300,facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curve_dir",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.curve_dir,args.output)
