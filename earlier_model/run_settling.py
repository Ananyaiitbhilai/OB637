"""
Habits that settle. People adapt less the longer they have worked. Do settled
people protect an organization from an AI that never learns?
  A. long-run outcomes, for different settling speeds
  B. what happens over time when AI is introduced into organizations whose
     people have already settled
Saves results_settling.json. Run:  python3 run_settling.py
Then:                              python3 make_settling_figures.py
"""

import itertools
import json
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, run

T, BURN = 4000, 3000
AI_SHARE = 0.2
SEEDS = range(10)
HALF_LIVES = [30, 10, 3, 1]          # rounds for adaptation to halve
CLOCKS = ["career", "tenure"]
SETTLE = [("never", 0, "career")] + [(f"{c}|{h}", h, c) for c in CLOCKS for h in HALF_LIVES]
P_VALUES = [0.0, 0.3, 0.7]
TAUS = [0.01, 0.03]
VARIANTS = {"no AI": (0.0, 0.0), "never learns": (AI_SHARE, 0.0), "tuned": (AI_SHARE, 1.0)}
# B. AI switched on at round AI_START
AI_START, T_B, EVERY = 2000, 5000, 10
SETTLE_B = [("never", 0, "career"), ("tenure|10", 10, "tenure"), ("tenure|3", 3, "tenure"),
            ("career|10", 10, "career"), ("career|3", 3, "career")]


def one(job):
    kind, tag, par = job
    if kind == "A":
        r = run(par)
        return {"kind": "A", "settle": tag[0], "variant": tag[1], "p": par.p, "tau": par.tau,
                "seed": par.seed, "people_link": r["human_link"], "people_gap": r["human_gap"],
                "within_sd": r["within_sd"]}
    r = run(par, record_series=True)
    return {"kind": "B", "settle": tag[0], "p": par.p, "seed": par.seed,
            "series": r["series_people_link"][::EVERY].round(4).tolist()}


if __name__ == "__main__":
    jobs = []
    for (name, h, clock), (variant, (a, c)), p, tau, seed in itertools.product(
            SETTLE, VARIANTS.items(), P_VALUES, TAUS, SEEDS):
        jobs.append(("A", (name, variant), Params(p=p, lam=10, tau=tau, ai_share=a, ai_custom=c,
                                                  settle_half=h, settle_clock=clock,
                                                  seed=seed, T=T, burn=BURN)))
    for (name, h, clock), p, seed in itertools.product(SETTLE_B, [0.3], SEEDS):
        jobs.append(("B", (name,), Params(p=p, lam=10, ai_share=AI_SHARE, ai_start=AI_START,
                                          settle_half=h, settle_clock=clock,
                                          seed=seed, T=T_B, burn=T_B - 500)))
    with Pool() as pool:
        outs = list(pool.imap_unordered(one, jobs, chunksize=4))
    with open("results_settling.json", "w") as f:
        json.dump({"runs": outs, "half_lives": HALF_LIVES, "clocks": CLOCKS, "p_values": P_VALUES,
                   "taus": TAUS, "ai_share": AI_SHARE, "ai_start": AI_START, "every": EVERY,
                   "settle_b": [s[0] for s in SETTLE_B]}, f)
    print(f"saved {len(outs)} runs")
