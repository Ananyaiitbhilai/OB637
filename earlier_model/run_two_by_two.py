"""
The 2x2 for the paper: does the AI learn local ways, and are people's habits
settled when it arrives?

Organizations run for 2,000 rounds with no AI. Then AI takes 20% of the seats.
The AI arrives with its deployed behaviour (the same in every organization).
  AI kinds     never learns / learns and forgets half / learns and remembers
  People       habits never settle / habits settle (adaptation halves every
               3 or 10 rounds, by time in the organization or over a career)
Records how different people's practice is across organizations, round by round.
Saves results_two_by_two.json. Run:  python3 run_two_by_two.py
Then:                                python3 make_two_by_two_figure.py
"""

import itertools
import json
from multiprocessing import Pool

from culture_abm import Params, run

AI_SHARE = 0.2
AI_START, T, BURN, EVERY = 2000, 5000, 4000, 5
SEEDS = range(10)
P_VALUES = [0.0, 0.3, 0.7]
# name: (share of seats, learning speed, forgetting speed)
AI_KINDS = {
    "no AI": (0.0, 0.0, 0.0),
    "never learns": (AI_SHARE, 0.0, 0.0),
    "learns, forgets half": (AI_SHARE, 0.03, 0.03),
    "learns and remembers": (AI_SHARE, 0.03, 0.0),
    # the same learning AI at other speeds, to see how long the dip lasts
    "learns and remembers (slow)": (AI_SHARE, 0.003, 0.0),
    "learns and remembers (fast)": (AI_SHARE, 0.3, 0.0),
}
# name: (rounds for adaptation to halve, clock)
SETTLE = {
    "never": (0, "career"),
    "tenure|3": (3, "tenure"),
    "tenure|10": (10, "tenure"),
    "career|3": (3, "career"),
    "career|10": (10, "career"),
}


def one(job):
    kind, settle, par = job
    r = run(par, record_series=True)
    return {"kind": kind, "settle": settle, "p": par.p, "seed": par.seed,
            "final": r["human_link"], "ai_link": r["ai_link"],
            "series": r["series_people_link"][::EVERY].round(4).tolist()}


if __name__ == "__main__":
    jobs = []
    for (kind, (a, learn, forget)), (settle, (h, clock)), p, seed in itertools.product(
            AI_KINDS.items(), SETTLE.items(), P_VALUES, SEEDS):
        jobs.append((kind, settle, Params(
            p=p, lam=10, ai_share=a, ai_learn=learn, ai_forget=forget, ai_start=AI_START,
            settle_half=h, settle_clock=clock, seed=seed, T=T, burn=BURN)))
    with Pool() as pool:
        outs = list(pool.imap_unordered(one, jobs, chunksize=4))
    with open("results_two_by_two.json", "w") as f:
        json.dump({"runs": outs, "ai_share": AI_SHARE, "ai_start": AI_START, "every": EVERY,
                   "T": T, "burn": BURN, "p_values": P_VALUES,
                   "ai_kinds": {k: list(v) for k, v in AI_KINDS.items()},
                   "settle": {k: list(v) for k, v in SETTLE.items()}}, f)
    print(f"saved {len(outs)} runs")
