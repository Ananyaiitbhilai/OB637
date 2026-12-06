"""
Two organizations only. Their stated cultures are far apart (0.2 and 0.8),
close (0.4 and 0.6) or the same (0.5 and 0.5). Which hiring mix makes the two
work alike?  Saves results_two_orgs.json. Run:  python3 run_two_orgs.py
"""

import itertools
import json
import warnings
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, run

T, BURN = 3000, 2000
P_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2).tolist()
SPREADS = {"far apart": 0.3, "close": 0.1, "same": 0.0}
G_GRID = [0.0, 0.5, 1.0]        # share of novices who are committed
SEEDS = 8


def one(job):
    tag, par = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run(par)
    m = r["m_k"]
    return {"tag": tag, "par": asdict(par), "link": r["slope"],
            "practice_gap": float(abs(m[1] - m[0]))}


if __name__ == "__main__":
    jobs = []
    for (tag, sp), lam, g, p, seed in itertools.product(
            SPREADS.items(), [0, 10, 20], G_GRID, P_GRID, range(SEEDS)):
        if tag == "same" and lam != 10:
            continue
        jobs.append((tag, Params(K=2, p=p, lam=lam, fixed_share=g, spread=sp,
                                 seed=seed, T=T, burn=BURN)))
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=8)
    with open("results_two_orgs.json", "w") as f:
        json.dump({"runs": outs, "p_grid": P_GRID, "g_grid": G_GRID,
                   "spreads": SPREADS}, f)
    print(f"saved {len(outs)} runs")
