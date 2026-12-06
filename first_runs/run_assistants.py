"""
Follow-up study, part 1: personal assistants, then AI coworkers.

Firms run with no AI for 2,000 rounds. At round 2,000 every person gets a
personal assistant. At round 4,000 AI coworkers take 20% of the seats.
  assistant behaviour   default / tuned to stated culture / learns from its
                        owner (forgets half, remembers, or starts tuned)
  assistant ownership   portable (moves with the person), fresh (the firm
                        wipes it for every hire), inherited (the firm hands it
                        to the replacement)
  AI coworker           none / never learns / learns and remembers
Saves results_assistants.json. Run:  python3 run_assistants.py
Then:                                python3 make_followup_figures.py
"""

import itertools
import json
from multiprocessing import Pool

import numpy as np

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from assistant_abm import Params, run

RELY = 0.2                       # one in five role models is the person's own assistant
PA_START, CW_START, T, EVERY = 2000, 4000, 6000, 20
SEEDS = range(10)
P_VALUES = [0.3, 0.7]
HALF_LIVES = [0, 3]              # habits stay open / settle over a working life

# (behaviour, ownership): settings
ASSISTANTS = {("none", "-"): dict()}
ASSISTANTS[("default, never learns", "-")] = dict(pa_rely=RELY)
for own in ("portable", "fresh"):
    ASSISTANTS[("tuned, never learns", own)] = dict(pa_rely=RELY, pa_base="stated", pa_handover=own)
for own in ("portable", "fresh", "inherited"):
    ASSISTANTS[("learns, forgets half", own)] = dict(pa_rely=RELY, pa_learn=0.03, pa_forget=0.03, pa_handover=own)
    ASSISTANTS[("learns, remembers", own)] = dict(pa_rely=RELY, pa_learn=0.03, pa_handover=own)
    ASSISTANTS[("starts tuned, learns, remembers", own)] = dict(pa_rely=RELY, pa_base="stated",
                                                                 pa_learn=0.03, pa_handover=own)
ASSISTANTS[("learns fast, remembers", "portable")] = dict(pa_rely=RELY, pa_learn=0.3, pa_handover="portable")

COWORKERS = {"none": dict(),
             "never learns": dict(cw_share=0.2),
             "learns and remembers": dict(cw_share=0.2, cw_learn=0.03)}

WINDOWS = {"before": (1700, 2000), "assistants only": (3000, 4000), "end": (5000, 6000)}


def one(job):
    (behaviour, own), cw, p, h, seed = job
    par = Params(p=p, settle_half=h, seed=seed, T=T, every=EVERY, pa_start=PA_START, cw_start=CW_START,
                 **ASSISTANTS[(behaviour, own)], **COWORKERS[cw])
    r = run(par)
    t = r["t"]
    out = {"behaviour": behaviour, "ownership": own, "coworker": cw, "p": p, "h": h, "seed": seed,
           "link": r["link"].round(4).tolist(), "within_sd": r["within_sd"].round(4).tolist()}
    for name, (lo, hi) in WINDOWS.items():
        w = (t >= lo) & (t < hi)
        for key in ("link", "within_sd", "pa_link", "cw_link"):
            v = r[key][w]
            out[f"{key}|{name}"] = None if np.isnan(v).all() else float(np.nanmean(v))
    return out


if __name__ == "__main__":
    jobs = list(itertools.product(ASSISTANTS, COWORKERS, P_VALUES, HALF_LIVES, SEEDS))
    with Pool() as pool:
        outs = list(pool.imap_unordered(one, jobs, chunksize=4))
    with open("results_assistants.json", "w") as f:
        json.dump({"runs": outs, "rely": RELY, "pa_start": PA_START, "cw_start": CW_START, "T": T,
                   "every": EVERY, "p_values": P_VALUES, "half_lives": HALF_LIVES,
                   "assistants": [list(k) for k in ASSISTANTS], "coworkers": list(COWORKERS),
                   "windows": WINDOWS}, f)
    print(f"saved {len(outs)} runs")
