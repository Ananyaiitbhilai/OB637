"""Test the turnover effect when every novice enters at the common midpoint."""
import argparse
import csv
from itertools import product
from multiprocessing import Pool
from pathlib import Path

from assistant_experiments import Params, run

POLICIES = {
    "no_ai": {},
    "inherited": {"pa_rely": 0.20, "pa_learn": 0.03, "pa_handover": "inherited"},
    "portable": {"pa_rely": 0.20, "pa_learn": 0.03, "pa_handover": "portable"},
}

def run_seed(job):
    seed, raw_dir = job
    file = raw_dir / f"seed-{seed}.csv"
    temporary = file.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "policy", "turnover", "entry_weight", "D", "gap",
                         "pre_D", "pre_gap", "exit_rate"])
        for tau, (name, policy) in product((0.01, 0.06), POLICIES.items()):
            params = Params(seed=seed, T=5000, every=5, cw_start=2000, pa_start=2000,
                            tau=tau, novice_alignment=0.0, carryover=1.0, **policy)
            result = run(params)
            time = result["t"]
            pre = (time >= 1000) & (time < 2000)
            end = time >= 4000
            assert pre.sum() == end.sum() == 200
            d, gap = result["link"], result["pair_gap"]
            writer.writerow((seed, name, tau, 0, d[end].mean(), gap[end].mean(),
                             d[pre].mean(), gap[pre].mean(), result["exit_share"][end].mean()))
    temporary.replace(file)
    return seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("raw"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        for seed in pool.imap_unordered(run_seed, [(i, args.raw_dir) for i in range(30)]):
            print("Finished seed", seed, flush=True)
