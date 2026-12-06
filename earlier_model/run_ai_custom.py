"""
AI tuned to each organization's stated culture (but still never learning).
Do organizations start to look the same?
Saves results_ai_custom.json. Run:  python3 run_ai_custom.py
Then:                               python3 make_ai_custom_figures.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, run

T, BURN = 4000, 3000
N = 30
AI_SEATS = [0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 24]
TUNING = [0.0, 0.5, 0.8, 1.0]      # 0 = same AI everywhere, 1 = follows stated culture
MIXES = {"novices only": 0.0, "30% experienced": 0.3,
         "70% experienced": 0.7, "experienced only": 1.0}
P_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2).tolist()
VARIANTS = {"no AI": (0.0, 0.0), "same AI everywhere": (0.2, 0.0),
            "half tuned": (0.2, 0.5), "fully tuned": (0.2, 1.0)}   # (AI share, tuning)


def one(job):
    tag, par = job
    r = run(par)
    return {"tag": tag, "par": asdict(par), "people_link": r["human_link"],
            "org_link": r["slope"], "people_gap": r["human_gap"],
            "hazard_novice": r["hazard_novice"],
            "hazard_experienced": r["hazard_experienced"]}


if __name__ == "__main__":
    jobs = []
    # A. vary the AI share, for each tuning level and human hiring mix
    for (mix, p), lam, c, seats, seed in itertools.product(
            MIXES.items(), [0, 10], TUNING, AI_SEATS, range(3)):
        jobs.append((f"share|{mix}", Params(p=p, lam=lam, ai_share=seats / N, ai_custom=c,
                                             seed=seed, T=T, burn=BURN)))
    # B. hold AI at 20% of seats and vary the experienced-hire share
    for (name, (a, c)), lam, p, seed in itertools.product(
            VARIANTS.items(), [10, 20], P_GRID, range(3)):
        jobs.append((f"hiring|{name}", Params(p=p, lam=lam, ai_share=a, ai_custom=c,
                                              seed=seed, T=T, burn=BURN)))
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=4)
    with open("results_ai_custom.json", "w") as f:
        json.dump({"runs": outs, "ai_shares": [s / N for s in AI_SEATS], "tuning": TUNING,
                   "mixes": MIXES, "p_grid": P_GRID,
                   "variants": {k: list(v) for k, v in VARIANTS.items()}}, f)
    print(f"saved {len(outs)} runs")
