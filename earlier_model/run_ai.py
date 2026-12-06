"""
AI employees: a share of seats in every organization is held by AI with the
same habit everywhere. Does people's practice homogenize, and at what share?
Saves results_ai.json. Run:  python3 run_ai.py   then   python3 make_ai_figures.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

import numpy as np

from culture_abm import Params, predicted_with_ai, run

T, BURN = 4000, 3000
N = 30
AI_SEATS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21, 24]
# who the human hires are: share of them who are experienced (the rest are
# adaptable novices)
MIXES = {"novices only": 0.0, "mixed": 0.3, "experienced only": 1.0}
AI_HABITS = [0.5, 0.8]


def one(job):
    tag, par = job
    r = run(par)
    return {"tag": tag, "par": asdict(par), "people_link": r["human_link"],
            "people_level": r["human_level"],
            "people_sd": float(np.std(r["human_m_k"])),
            "org_link": r["slope"],
            "hazard_novice": r["hazard_novice"],
            "hazard_experienced": r["hazard_experienced"]}


if __name__ == "__main__":
    jobs = []
    for (tag, p), lam, A, seats, seed in itertools.product(
            MIXES.items(), [0, 10, 20], AI_HABITS, AI_SEATS, range(4)):
        jobs.append((tag, Params(p=p, lam=lam, ai_share=seats / N, ai_habit=A,
                                 seed=seed, T=T, burn=BURN)))
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=4)
    pred = {f"{tag}|{A}": [predicted_with_ai(p, s / N, A, 0.10, 0.03) for s in AI_SEATS]
            for tag, p in MIXES.items() for A in AI_HABITS}
    with open("results_ai.json", "w") as f:
        json.dump({"runs": outs, "ai_shares": [s / N for s in AI_SEATS], "mixes": MIXES,
                   "ai_habits": AI_HABITS, "predicted": pred}, f)
    print(f"saved {len(outs)} runs")
