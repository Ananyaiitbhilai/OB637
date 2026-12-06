"""Summarize neutral runs at each turnover rate and differences within each seed."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

from scipy.stats import t

def interval(values):
    average = mean(values)
    half_width = t.ppf(0.975, len(values)-1) * stdev(values) / sqrt(len(values))
    return [average, average-half_width, average+half_width]

def write_table(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

def summarize(raw_dir, tables):
    cells = defaultdict(dict)
    expected_seeds = set(range(30))
    for path in sorted(raw_dir.glob("seed-*.csv")):
        with path.open() as f:
            for r in csv.DictReader(f):
                seed, policy, tau = int(r["seed"]), r["policy"], float(r["turnover"])
                assert float(r["entry_weight"]) == 0 and seed not in cells[policy,tau]
                cells[policy,tau][seed] = {k: float(r[k]) for k in
                    ("D","gap","pre_D","pre_gap","exit_rate")}
    policies = ["no_ai","inherited","portable"]
    assert set(cells) == {(p,tau) for p in policies for tau in (.01,.06)}
    assert all(set(c)==expected_seeds for c in cells.values())
    summaries, differences = [], []
    for policy in policies:
        for tau in (.01,.06):
            for metric in ("D","gap","pre_D","pre_gap","exit_rate"):
                summaries.append([policy,tau,metric,30,*interval([cells[policy,tau][s][metric]
                                  for s in range(30)])])
            for s in range(30):
                for m in ("pre_D","pre_gap"):
                    assert cells[policy,tau][s][m] == cells["no_ai",tau][s][m]
        for metric in ("D","gap"):
            changes=[cells[policy,.06][s][metric]-cells[policy,.01][s][metric] for s in range(30)]
            differences.append([policy,metric,30,*interval(changes)])
    tables.mkdir(parents=True, exist_ok=True)
    write_table(tables/"conditions.csv",["policy","turnover","metric","seeds","mean","lo95","hi95"],summaries)
    write_table(tables/"higher_minus_lower_turnover.csv",
                ["policy","metric","seeds","mean_difference","lo95","hi95"],differences)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path,default=Path("raw"))
    parser.add_argument("--tables",type=Path,default=Path("tables"))
    args=parser.parse_args()
    summarize(args.raw_dir,args.tables)
