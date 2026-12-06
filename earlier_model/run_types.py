"""
Three types of hire: committed novices (never update), adaptable novices,
and experienced hires. Also: how far apart the stated cultures are.
Saves results_types.json. Run:  python3 run_types.py
Then:                           python3 make_types_figures.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, predicted_link_three_types, run

T, BURN = 4000, 3000
P_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2).tolist()
G_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]     # share of novices who are committed
SPREADS = [0.45, 0.20, 0.10]                # half-range of stated cultures


def one(job):
    tag, par = job
    r = run(par)
    return {"tag": tag, "par": asdict(par), "link": r["slope"],
            "practice_sd": float(np.std(r["m_k"])),
            "hazard_novice": r["hazard_novice"],
            "hazard_experienced": r["hazard_experienced"],
            "hazard_committed": r["hazard_committed"],
            "share_committed": r["share_committed"]}


if __name__ == "__main__":
    jobs = []
    for lam, g, p, seed in itertools.product([0, 10, 20], G_GRID, P_GRID, range(3)):
        jobs.append(("types", Params(p=p, lam=lam, fixed_share=g, seed=seed, T=T, burn=BURN)))
    for sp, p, seed in itertools.product(SPREADS, P_GRID, range(3)):
        jobs.append(("spread", Params(p=p, lam=20, spread=sp, seed=seed, T=T, burn=BURN)))
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=4)
    pred = {f"{g}": [predicted_link_three_types(p, g, 0.10, 0.03) for p in P_GRID] for g in G_GRID}
    with open("results_types.json", "w") as f:
        json.dump({"runs": outs, "p_grid": P_GRID, "g_grid": G_GRID, "spreads": SPREADS,
                   "predicted": pred}, f)
    print(f"saved {len(outs)} runs")
