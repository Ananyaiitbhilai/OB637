"""Summarize independent runs and paired contrasts in the two ABM experiments.

Requires Python 3.9+ and SciPy. Run with --help for paths and seed-count checks.
"""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


METRICS = ("D", "gap", "pre_D", "pre_gap", "exit_rate")
POLICIES = ("no_ai", "inherited", "portable")


@dataclass(frozen=True, order=True)
class Condition:
    experiment: str
    policy: str
    transfer: float = 1.0
    turnover: float = 0.03
    entry_weight: float = 1.0


def read_runs(raw_dir, expected_seeds):
    cells = defaultdict(dict)
    for path in sorted(raw_dir.glob("seed-*.csv")):
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                cell = Condition(row["experiment"], row["policy"], float(row["transfer"]),
                                 float(row["turnover"]), float(row["entry_weight"]))
                seed = int(row["seed"])
                if seed in cells[cell]:
                    raise ValueError(f"Repeated observation for {cell}, seed {seed}")
                values = {metric: float(row[metric]) for metric in METRICS}
                if not all(math.isfinite(x) for x in values.values()):
                    raise ValueError(f"Non-finite observation for {cell}, seed {seed}")
                if min(values["gap"], values["pre_gap"], values["exit_rate"]) < 0:
                    raise ValueError(f"Negative distance or rate for {cell}, seed {seed}")
                cells[cell][seed] = values
    seeds = set().union(*(values.keys() for values in cells.values()))
    if len(seeds) < 2 or expected_seeds is not None and len(seeds) != expected_seeds:
        raise ValueError(f"Read {len(seeds)} independent seeds from {raw_dir}")
    for cell, values in cells.items():
        if set(values) != seeds:
            raise ValueError(f"Incomplete {cell}, missing seeds {sorted(seeds - values.keys())}")
    return dict(cells), sorted(seeds)


def build_design(cells):
    # The full-transfer conditions and no-AI benchmark are shared with baseline.
    # A simulator can write a shared condition once or repeat identical records.
    for transfer in (0.0, 0.5, 1.0):
        for policy in POLICIES:
            cell = Condition("transfer", policy, transfer)
            if transfer == 1.0 or policy == "no_ai":
                shared = cells[Condition("baseline", policy)]
                if cell in cells and cells[cell] != shared:
                    raise ValueError(f"Inconsistent shared baseline for {cell}")
                cells[cell] = shared

    expected = {Condition("baseline", p) for p in (*POLICIES, "fixed", "fresh")}
    expected.update(Condition("transfer", p, c) for c in (0.0, 0.5, 1.0) for p in POLICIES)
    expected.update(Condition("entry", p, 1.0, tau, w) for tau in (0.01, 0.06)
                    for w in (0.5, 1.0) for p in POLICIES)
    if any(cell.experiment == "random_exit" for cell in cells):
        expected.update(Condition("random_exit", p) for p in (*POLICIES, "fixed"))
    if set(cells) != expected:
        raise ValueError(f"Design mismatch. Missing {sorted(expected - cells.keys())}. "
                         f"Unexpected {sorted(cells.keys() - expected)}")

    # Architectures branch after the same pre-adoption state at fixed tau and w.
    starts = {}
    for cell, values in cells.items():
        for seed, row in values.items():
            key = seed, cell.experiment == "random_exit", cell.turnover, cell.entry_weight
            observed = (row["pre_D"], row["pre_gap"])
            if key in starts and any(abs(a-b) > 1e-8 for a, b in zip(observed, starts[key])):
                raise ValueError(f"Pre-adoption statistics differ across paired branches {key}")
            starts[key] = observed


def summarize(values, tcrit):
    estimate = mean(values)
    se = stdev(values) / math.sqrt(len(values))
    margin = tcrit * se
    return estimate, se, estimate - margin, estimate + margin


def estimates(row, name, values, tcrit):
    for suffix, value in zip(("", "_mcse", "_lo95", "_hi95"), summarize(values, tcrit)):
        row[name + suffix] = format(value, ".10g")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(raw_dir, output_dir, expected_seeds=None):
    cells, seeds = read_runs(raw_dir, expected_seeds)
    build_design(cells)
    tcrit = t.ppf(0.975, df=len(seeds)-1)
    conditions = []
    for cell in sorted(cells):
        row = {**vars(cell), "seeds": len(seeds)}
        for metric in METRICS:
            estimates(row, metric, [cells[cell][s][metric] for s in seeds], tcrit)
        conditions.append(row)

    contrasts = []

    def contrast(experiment, name, terms, policy="", transfer="", turnover="", entry_weight=""):
        row = dict(experiment=experiment, contrast=name, policy=policy, transfer=transfer,
                   turnover=turnover, entry_weight=entry_weight, seeds=len(seeds))
        for metric in ("D", "gap"):
            paired = [sum(coef * cells[cell][s][metric] for coef, cell in terms) for s in seeds]
            estimates(row, metric, paired, tcrit)
        contrasts.append(row)

    def policy_contrasts(experiment, transfer, turnover, entry_weight):
        def arm(policy):
            return Condition(experiment, policy, transfer, turnover, entry_weight)

        comparisons = [("inherited", "portable"), ("portable", "no_ai"), ("inherited", "no_ai")]
        if experiment == "baseline":
            comparisons.extend([("fixed", "no_ai"), ("fresh", "no_ai"), ("fresh", "portable")])
        for lhs, rhs in comparisons:
            contrast(experiment, f"{lhs}_minus_{rhs}", [(1, arm(lhs)), (-1, arm(rhs))],
                     transfer=transfer, turnover=turnover, entry_weight=entry_weight)

    policy_contrasts("baseline", 1.0, 0.03, 1.0)
    for c in (0.0, 0.5, 1.0):
        policy_contrasts("transfer", c, 0.03, 1.0)
    for lower, higher in ((0.0, 0.5), (0.5, 1.0), (0.0, 1.0)):
        contrast("transfer", f"memory_gap_at_{higher:g}_minus_at_{lower:g}",
                 [(1, Condition("transfer", "inherited", higher)), (-1, Condition("transfer", "portable", higher)),
                  (-1, Condition("transfer", "inherited", lower)), (1, Condition("transfer", "portable", lower))],
                 turnover=0.03, entry_weight=1.0)

    for tau in (0.01, 0.06):
        for w in (0.5, 1.0):
            policy_contrasts("entry", 1.0, tau, w)

    def entry(policy, tau, weight):
        return Condition("entry", policy, 1.0, tau, weight)

    for p in POLICIES:
        for w in (0.5, 1.0):
            contrast("entry", "high_minus_low_turnover", [(1, entry(p, .06, w)), (-1, entry(p, .01, w))],
                     policy=p, transfer=1, entry_weight=w)
        contrast("entry", "turnover_effect_full_minus_half_alignment",
                 [(1, entry(p, .06, 1)), (-1, entry(p, .01, 1)),
                  (-1, entry(p, .06, .5)), (1, entry(p, .01, .5))], policy=p, transfer=1)
    for tau in (0.01, 0.06):
        contrast("entry", "memory_gap_full_minus_half_alignment",
                 [(1, entry("inherited", tau, 1)), (-1, entry("portable", tau, 1)),
                  (-1, entry("inherited", tau, .5)), (1, entry("portable", tau, .5))],
                 transfer=1, turnover=tau)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "conditions.csv", conditions)
    write_csv(output_dir / "contrasts.csv", contrasts)
    print(f"Validated {len(seeds)} paired seed blocks; "
          f"wrote {len(conditions)} condition summaries and {len(contrasts)} contrasts to {output_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("work/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/analysis"))
    parser.add_argument("--expect-seeds", type=int)
    args = parser.parse_args()
    analyze(args.raw_dir, args.output_dir, args.expect_seeds)
