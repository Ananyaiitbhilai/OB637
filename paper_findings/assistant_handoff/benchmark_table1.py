"""Reproduce Table 1 with human alignment D, relative spread G and the mean pairwise gap.

Usage: python benchmark_table1.py --source-dir /path/to/OB637 --output-dir checks
Requires numpy. The source directory is read only. Use at most two processes.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

for threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[threads] = "1"

import numpy as np


def read_instrumented_model(source_dir):
    source = (source_dir / "assistant_abm.py").read_text()
    edits = [
        ('("t", "link", "within_sd",', '("t", "link", "pairwise_gap", "relative_spread", "within_sd",'),
        ('    def slope(x):', '    pairs = np.triu_indices(K, k=1)\n    stated_sd = S.std()\n\n    def slope(x):'),
        ('            out["t"].append(t)',
         '            firm_means = people.mean(axis=1)\n'
         '            out["relative_spread"].append(float(firm_means.std() / stated_sd))\n'
         '            out["pairwise_gap"].append(float(np.abs(firm_means[pairs[0]] - firm_means[pairs[1]]).mean()))\n'
         '            out["t"].append(t)'),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected author source around {old!r}")
        source = source.replace(old, new)
    model = types.ModuleType("table1_instrumented_model")
    sys.modules[model.__name__] = model
    exec(compile(source, str(source_dir / "assistant_abm.py"), "exec"), model.__dict__)
    return model


def load_conditions(source_dir):
    runner_code = (source_dir / "run_ownership.py").read_text()
    # Map the runner to the instrumented model in memory. Its __main__ is skipped.
    runner = types.ModuleType("table1_original_runner")
    model = read_instrumented_model(source_dir)
    sys.modules["assistant_abm"] = model
    exec(compile(runner_code, str(source_dir / "run_ownership.py"), "exec"), runner.__dict__)
    return model, runner


def run_condition(job):
    source_dir, name, seed, archived = job
    model, runner = load_conditions(source_dir)
    run = model.run(model.Params(seed=seed, T=runner.T, every=5, settle_half=0,
                                 cw_start=runner.START, pa_start=runner.START,
                                 **runner.conditions()[name]))
    rounded = np.asarray(run["link"]).round(4)
    archive_series = np.asarray(archived["series"])
    if rounded.shape != archive_series.shape:
        raise ValueError(f"Unexpected trajectory length for {name}, seed {seed}")
    row = {"condition": name, "seed": seed}
    for window, select in [("pre", (run["t"] >= runner.START - 1000) & (run["t"] < runner.START)),
                           ("post", run["t"] >= runner.T-1000)]:
        if select.sum() != 200:
            raise ValueError(f"Unexpected number of recorded rounds in {window} window")
        row[f"{window}_D"] = float(run["link"][select].mean())
        row[f"{window}_G"] = float(run["relative_spread"][select].mean())
        row[f"{window}_gap"] = float(run["pairwise_gap"][select].mean())
    row["archived_post_D"] = archived["end"]
    row["abs_D_endpoint_error"] = abs(row["post_D"] - archived["end"])
    row["unmatched_rounded_trajectory_points"] = int(np.count_nonzero(rounded != archive_series))
    row["max_abs_rounded_trajectory_error"] = float(np.max(np.abs(rounded - archive_series)))
    return row


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def add_summary(row, key, values):
    if len(values) != 10:
        raise ValueError("The original baseline uses exactly ten seeds per condition")
    m = mean(values)
    se = stdev(values) / math.sqrt(len(values))
    half_width = 2.262157162798205 * se  # two-sided 95%, Student t with 9 df
    row.update({key: m, key + "_lo95": m-half_width, key + "_hi95": m+half_width,
                key + "_seed_min": min(values), key + "_seed_max": max(values)})


def paired_contrasts(rows, conditions):
    by_id = {(r["condition"], int(r["seed"])): r for r in rows}
    comparisons = [(name, "no AI") for name in conditions if name != "no AI"]
    comparisons.append(("personal, learns, handed on", "personal, learns, moves with person"))
    contrasts = []
    for lhs, rhs in comparisons:
        row = {"condition": lhs, "reference": rhs, "seeds": 10}
        for metric in ("D", "G", "gap"):
            key = "post_" + metric
            add_summary(row, key, [float(by_id[lhs, s][key]) - float(by_id[rhs, s][key]) for s in range(10)])
        contrasts.append(row)
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=[1,2], default=2)
    args = parser.parse_args()
    src = args.source_dir.resolve()
    archive = json.loads((src / "results_ownership.json").read_text())
    archived = {(r["tag"][0], r["seed"]): r for r in archive["runs"] if r["part"] == "A" and r["tag"][1] == 0}
    conds = archive["conditions"]
    assert len(conds) == 6 and len(archived) == 60
    jobs = [(src, condition, seed, archived[condition,seed]) for condition in conds for seed in range(10)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(run_condition, jobs))

    conditions = []
    by_id = {(r["condition"], r["seed"]): r for r in rows}
    for name in conds:
        subset = [by_id[name, s] for s in range(10)]
        summary = dict(condition=name, seeds=10)
        for key in ("pre_D", "post_D", "pre_G", "post_G", "pre_gap", "post_gap"):
            add_summary(summary, key, [s[key] for s in subset])
        for metric in ("D", "G", "gap"):
            add_summary(summary, "post_minus_pre_"+metric, [s[f"post_{metric}"]-s[f"pre_{metric}"] for s in subset])
        summary["archived_post_D"] = mean(s["archived_post_D"] for s in subset)
        summary["max_abs_D_endpoint_error"] = max(s["abs_D_endpoint_error"] for s in subset)
        summary["unmatched_rounded_trajectory_points"] = sum(s["unmatched_rounded_trajectory_points"] for s in subset)
        conditions.append(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "table1_by_seed.csv", rows)
    write_csv(args.output_dir / "table1_convergence.csv", conditions)
    write_csv(args.output_dir / "table1_contrasts.csv", paired_contrasts(rows, conds))
    hashes = {f: hashlib.sha256((src / f).read_bytes()).hexdigest() for f in
              ["assistant_abm.py", "run_ownership.py", "results_ownership.json"]}
    (args.output_dir / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    errors = max(r["abs_D_endpoint_error"] for r in rows)
    mismatches = sum(r["unmatched_rounded_trajectory_points"] for r in rows)
    print(f"{len(rows)} runs. Max absolute endpoint error {errors:.4g}. "
          f"{mismatches} of 60,000 archived trajectory entries differ at four decimals.")
    if errors > 1e-9 or mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
