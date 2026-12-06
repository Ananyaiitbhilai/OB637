"""
AI that learns from coworkers. Tuning gives the AI the organization's stated
rules; learning gives it what the people around it actually do. Does an AI
that learns local practice still make organizations work alike?
Saves results_ai_learn.json. Run:  python3 run_ai_learn.py
Then:                              python3 make_ai_learn_figures.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, run

T, BURN = 4000, 3000
N = 30
SPEED = 0.10                       # learning + forgetting speed (same as people's alpha)
AI_SEATS = [0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 24]
LOCAL = [0.0, 0.5, 0.8, 1.0]       # share of the AI's behaviour learned from coworkers
MIXES = {"novices only": 0.0, "30% experienced": 0.3,
         "70% experienced": 0.7, "experienced only": 1.0}
P_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2).tolist()
# (AI share, tuning to stated culture, share learned from coworkers)
VARIANTS = {"no AI": (0.0, 0.0, 0.0), "same AI everywhere": (0.2, 0.0, 0.0),
            "learns, half forgotten": (0.2, 0.0, 0.5), "learns from coworkers": (0.2, 0.0, 1.0),
            "tuned to stated culture": (0.2, 1.0, 0.0)}
SEEDS = range(6)


def rates(g, speed=SPEED):
    """Learning and forgetting speeds that give a locally learned share g."""
    return speed * g, speed * (1 - g)


def one(job):
    tag, par = job
    r = run(par)
    return {"tag": tag, "par": asdict(par), "people_link": r["human_link"],
            "ai_link": r["ai_link"], "org_link": r["slope"], "people_gap": r["human_gap"],
            "hazard_novice": r["hazard_novice"],
            "hazard_experienced": r["hazard_experienced"]}


if __name__ == "__main__":
    jobs = []
    # A. vary the AI share, for each level of local learning and human hiring mix
    for (mix, p), g, seats, seed in itertools.product(MIXES.items(), LOCAL, AI_SEATS, SEEDS):
        b, f = rates(g)
        jobs.append((f"share|{mix}|{g}", Params(p=p, lam=10, ai_share=seats / N, ai_learn=b,
                                                 ai_forget=f, seed=seed, T=T, burn=BURN)))
    # B. hold AI at 20% of seats and vary the experienced-hire share
    for (name, (a, c, g)), lam, p, seed in itertools.product(
            VARIANTS.items(), [10, 20], P_GRID, SEEDS):
        b, f = rates(g)
        jobs.append((f"hiring|{name}", Params(p=p, lam=lam, ai_share=a, ai_custom=c, ai_learn=b,
                                              ai_forget=f, seed=seed, T=T, burn=BURN)))
    # C. does the speed of learning matter in the long run? (no forgetting)
    for speed, p, seed in itertools.product([0.003, 0.01, 0.03, 0.10, 0.30], [0.3, 0.7], SEEDS):
        jobs.append((f"speed|{speed}", Params(p=p, lam=10, ai_share=0.2, ai_learn=speed,
                                              seed=seed, T=T, burn=BURN)))
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=4)
    with open("results_ai_learn.json", "w") as f:
        json.dump({"runs": outs, "ai_shares": [s / N for s in AI_SEATS], "local": LOCAL,
                   "mixes": MIXES, "p_grid": P_GRID,
                   "variants": {k: list(v) for k, v in VARIANTS.items()}}, f)
    print(f"saved {len(outs)} runs")
