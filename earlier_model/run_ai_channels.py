"""
What if people do not imitate AI? AI can affect people in two ways: people
copy it (imitation), and people's fit is judged against it (judgment). This
switches each one on and off.
Saves results_ai_channels.json. Run:  python3 run_ai_channels.py
Then:                                 python3 make_ai_channels_figure.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

from culture_abm import Params, run

T, BURN = 4000, 3000
N = 30
AI_SEATS = [0, 2, 3, 6, 9, 12, 15, 18, 24]
MIXES = {"novices only": 0.0, "30% experienced": 0.3, "70% experienced": 0.7}
AI_TYPES = {"same everywhere": 0.0, "tuned": 1.0}
# (imitation, judgment)
CHANNELS = {"both": (1.0, 1.0), "judged only": (0.0, 1.0),
            "imitated only": (1.0, 0.0), "neither": (0.0, 0.0)}


def one(job):
    tag, par = job
    r = run(par)
    return {"tag": tag, "par": asdict(par), "people_link": r["human_link"],
            "org_link": r["slope"], "people_level": r["human_level"],
            "hazard_novice": r["hazard_novice"],
            "hazard_experienced": r["hazard_experienced"]}


if __name__ == "__main__":
    jobs = []
    for (mix, p), lam, (kind, c), (ch, (w, v)), seats, seed in itertools.product(
            MIXES.items(), [10, 20], AI_TYPES.items(), CHANNELS.items(), AI_SEATS, range(3)):
        jobs.append((f"{mix}|{kind}|{ch}", Params(
            p=p, lam=lam, ai_share=seats / N, ai_custom=c, ai_influence=w, ai_judged=v,
            seed=seed, T=T, burn=BURN)))
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=4)
    with open("results_ai_channels.json", "w") as f:
        json.dump({"runs": outs, "ai_shares": [s / N for s in AI_SEATS], "mixes": MIXES,
                   "ai_types": AI_TYPES, "channels": {k: list(v) for k, v in CHANNELS.items()}}, f)
    print(f"saved {len(outs)} runs")
