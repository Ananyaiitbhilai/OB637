"""
Extension experiments: what happens when stated culture can change?
Saves results_extension.json. Run:  python3 run_extension.py
Then:                               python3 make_extension_figures.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, predicted_stated_link, run

DELTA = 0.003            # rationalization speed
T, BURN = 8000, 6500
P_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2).tolist()
# identity anchor, as a multiple of the rationalization speed
ANCHORS = {"fixed": None, "strong anchor": 3.0, "equal pull": 1.0, "weak anchor": 0.3}


def params(p, lam, anchor, seed):
    if ANCHORS[anchor] is None:
        return Params(p=p, lam=lam, seed=seed, T=T, burn=BURN)
    return Params(p=p, lam=lam, seed=seed, T=T, burn=BURN,
                  delta=DELTA, kappa=ANCHORS[anchor] * DELTA)


def steady(job):
    tag, par = job
    r = run(par)
    return {"tag": tag, "par": asdict(par), "practice_link": r["slope"],
            "stated_link": r["stated_link"], "mean_gap": r["mean_gap"],
            "hazard_novice": r["hazard_novice"],
            "hazard_experienced": r["hazard_experienced"]}


def links(x, S0):
    Sc = S0 - S0.mean()
    return ((x - x.mean(axis=1, keepdims=True)) @ Sc) / (Sc @ Sc)


def over_time(job):
    """No anchor: follow stated and practice distinctiveness round by round."""
    p, lam, seed = job
    Tt = 6000
    r = run(Params(p=p, lam=lam, seed=seed, T=Tt, burn=Tt - 1, delta=DELTA),
            record_series=True)
    step = 20
    return {"p": p, "lam": lam, "seed": seed, "step": step,
            "practice": links(r["series"][::step], r["S"]).tolist(),
            "stated": links(r["series_S"][::step], r["S"]).tolist()}


if __name__ == "__main__":
    jobs = []
    for lam, anchor, p, seed in itertools.product([10, 20], ANCHORS, P_GRID, range(4)):
        jobs.append((anchor, params(p, lam, anchor, seed)))
    # check against the paper formula (random exit)
    for anchor, p, seed in itertools.product(["strong anchor", "equal pull", "weak anchor"],
                                             P_GRID, range(2)):
        jobs.append((anchor, params(p, 0, anchor, seed)))
    tjobs = list(itertools.product([0.3, 0.5, 0.7, 0.9], [10], range(4)))

    with Pool() as pool:
        outs = pool.map(steady, jobs, chunksize=4)
        tout = pool.map(over_time, tjobs)

    predicted = {a: [predicted_stated_link(p, DELTA, k * DELTA) for p in P_GRID]
                 for a, k in ANCHORS.items() if k is not None}
    with open("results_extension.json", "w") as f:
        json.dump({"runs": outs, "over_time": tout, "p_grid": P_GRID, "delta": DELTA,
                   "anchors": {a: k for a, k in ANCHORS.items()},
                   "predicted_stated_link": predicted}, f)
    print(f"saved {len(outs)} steady-state runs and {len(tout)} time series")
