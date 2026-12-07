"""
Do the main results depend on the random seeds?

    python3 tests/check_seeds.py

Re-runs the six conditions of Table 1 with ten new seeds (10 to 19) and puts
them next to the saved results, which use seeds 0 to 9.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from reproduce import conditions   # noqa: E402


def one(job):
    from assistant_abm import Params, run
    name, kw, seed = job
    r = run(Params(seed=seed, T=5000, every=5, cw_start=2000, pa_start=2000, **kw))
    m = r["t"] >= 4000
    return name, float(r["link"][m].mean()), float(r["gap"][m].mean())


if __name__ == "__main__":
    saved = json.load(open(os.path.join(ROOT, "results", "main.json")))
    jobs = [(n, kw, s) for n, kw in conditions().items() for s in range(10, 20)]
    with Pool() as pool:
        outs = pool.map(one, jobs)
    worst = 0.0
    print(f"{'':46s} D saved  D new seeds  spread across runs    G saved  G new seeds")
    for name in conditions():
        d = np.array([o[1] for o in outs if o[0] == name]); g = np.array([o[2] for o in outs if o[0] == name])
        worst = max(worst, abs(d.mean() - saved[name]["link|end"]), abs(g.mean() - saved[name]["gap|end"]))
        print(f"{name:46s} {saved[name]['link|end']:.3f}    {d.mean():.3f}        {d.min():.3f} to {d.max():.3f}       "
              f"{saved[name]['gap|end']:.3f}    {g.mean():.3f}")
    print(f"\nLargest difference between the two sets of seeds: {worst:.3f}")
