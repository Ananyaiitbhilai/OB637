"""
Runs every experiment for the stated-vs-enacted culture model and saves the
numbers to results.json. Run:  python3 run_experiments.py
Then make the figures with:   python3 make_figures.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, predicted_means, run, stated_cultures

T, BURN = 5000, 3500


def one(par):
    r = run(par)
    return {
        "par": asdict(par),
        "slope": r["slope"],
        "mean_gap": r["mean_gap"],
        "within_sd": r["within_sd"],
        "hazard_novice": r["hazard_novice"],
        "hazard_experienced": r["hazard_experienced"],
        "misfit_hazard_ratio": r["misfit_hazard_ratio"],
        "m_k": r["m_k"].tolist(),
    }


def trajectories(p, lam, seed=1, T=1500):
    r = run(Params(p=p, lam=lam, T=T, burn=T - 1, seed=seed), record_series=True)
    return {"p": p, "lam": lam, "S": r["S"].tolist(),
            "series": r["series"][::5].tolist(), "step": 5}


if __name__ == "__main__":
    jobs = []

    # A. Sanity check: no misfit exit, compare with the paper formula.
    # B. Misfit exit: sweep the experienced-hire share for several strengths,
    #    from two starting points (habits at stated culture / at field average).
    coarse = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    fine = np.round(np.arange(0.50, 0.7001, 0.02), 2)
    p_grid = sorted(set(coarse.tolist()) | set(fine.tolist()))
    for lam, p, start, seed in itertools.product(
            [0, 10, 20, 40], p_grid, ["stated", "field"], range(6)):
        jobs.append(("main", Params(p=p, lam=lam, start=start, seed=seed, T=T, burn=BURN)))

    # C. Robustness of the tipping point (lam = 20, habits start at stated culture).
    variants = {
        "baseline": {},
        "slow practice (alpha=0.03)": {"alpha": 0.03},
        "fast practice (alpha=0.30)": {"alpha": 0.30},
        "small orgs (n=15)": {"n": 15},
        "large orgs (n=60)": {"n": 60},
        "hires come from leavers": {"pool": "leavers"},
    }
    rob_grid = np.round(np.arange(0.30, 0.9001, 0.04), 2).tolist()
    for (name, kw), p, seed in itertools.product(variants.items(), rob_grid, range(3)):
        jobs.append((name, Params(p=p, lam=20, seed=seed, T=T, burn=BURN, **kw)))

    with Pool() as pool:
        outs = pool.map(one, [j[1] for j in jobs], chunksize=4)
    for (tag, _), o in zip(jobs, outs):
        o["tag"] = tag

    S = stated_cultures(20)
    predicted = {f"{p:.2f}": predicted_means(S, p)[1] for p in p_grid}

    traj = [trajectories(0.50, 20), trajectories(0.70, 20)]

    with open("results.json", "w") as f:
        json.dump({"runs": outs, "predicted_slope": predicted, "S": S.tolist(),
                   "trajectories": traj, "p_grid": p_grid, "rob_grid": rob_grid,
                   "variants": list(variants)}, f)
    print(f"saved {len(outs)} runs to results.json")
