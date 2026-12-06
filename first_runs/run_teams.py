"""
Follow-up study, part 2: fixed teams in place of random mixing.

Each firm has 6 teams of 5 seats. A colleague comes from the person's own team
with probability 1 - mix, and from the whole firm with probability mix.
AI coworkers (20% of seats, arriving at round 2,000) are either spread one per
team or clustered three to a team in two teams.
Saves results_teams.json. Run:  python3 run_teams.py
Then:                           python3 make_followup_figures.py
"""

import itertools
import json
from multiprocessing import Pool

import numpy as np

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from assistant_abm import Params, run

CW_START, T, EVERY = 2000, 5000, 10
SEEDS = range(10)
MIXES = [1.0, 0.2, 0.05]         # 1 = everyone can meet everyone (the paper's model)
LAYOUTS = ["spread", "clustered"]
HALF_LIVES = [0, 3]
COWORKERS = {"none": dict(),
             "never learns": dict(cw_share=0.2),
             "learns and remembers": dict(cw_share=0.2, cw_learn=0.03)}


def one(job):
    cw, layout, mix, h, seed = job
    r = run(Params(p=0.3, settle_half=h, seed=seed, T=T, every=EVERY, cw_start=CW_START,
                   team_size=5, mix=mix, cw_layout=layout, **COWORKERS[cw]))
    t = r["t"]
    out = {"coworker": cw, "layout": layout, "mix": mix, "h": h, "seed": seed}
    for key in ("link", "within_sd", "link_near", "link_far"):
        if key in r:
            out[key] = r[key].round(4).tolist()
            out[f"{key}|before"] = float(r[key][(t >= 1700) & (t < 2000)].mean())
            out[f"{key}|end"] = float(r[key][t >= 4000].mean())
    return out


if __name__ == "__main__":
    jobs = [(cw, layout, mix, h, seed)
            for cw, layout, mix, h, seed in itertools.product(COWORKERS, LAYOUTS, MIXES, HALF_LIVES, SEEDS)
            if not (cw == "none" and layout == "clustered")]
    with Pool() as pool:
        outs = list(pool.imap_unordered(one, jobs, chunksize=4))
    with open("results_teams.json", "w") as f:
        json.dump({"runs": outs, "cw_start": CW_START, "T": T, "every": EVERY, "mixes": MIXES,
                   "layouts": LAYOUTS, "half_lives": HALF_LIVES, "coworkers": list(COWORKERS)}, f)
    print(f"saved {len(outs)} runs")
