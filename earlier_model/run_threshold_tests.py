"""
Why does the tipping point sit near 60% experienced hires?
Idea: novices all arrive with the same habit (the stated culture), while
experienced hires arrive scattered, with habits from many organizations. A
scattered group is easier to push out, so it takes more of them to win.
Tests: make experienced hires arrive all alike, make novices arrive scattered,
or both, and see whether the tipping point moves toward 50%.
Saves results_threshold.json. Run:  python3 run_threshold_tests.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, run

T, BURN = 5000, 3500
P_GRID = np.round(np.arange(0.30, 0.8001, 0.02), 2).tolist()
VARIANTS = {
    "baseline": {},
    "experienced hires all alike": {"pool": "field_mean"},
    "novices scattered": {"novice_sd": 0.26},
    "both": {"pool": "field_mean", "novice_sd": 0.26},
}


def one(job):
    tag, par = job
    r = run(par)
    return {"tag": tag, "par": asdict(par), "link": r["slope"],
            "share_experienced": r["share_experienced"],
            "hazard_novice": r["hazard_novice"],
            "hazard_experienced": r["hazard_experienced"]}


if __name__ == "__main__":
    jobs = [(name, Params(p=p, lam=lam, seed=seed, T=T, burn=BURN, **kw))
            for (name, kw), lam, p, seed in itertools.product(
                VARIANTS.items(), [20], P_GRID, range(3))]
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=4)
    with open("results_threshold.json", "w") as f:
        json.dump({"runs": outs, "p_grid": P_GRID, "variants": list(VARIANTS)}, f)
    print(f"saved {len(outs)} runs")
