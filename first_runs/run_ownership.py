"""
Where does the AI's memory live? Tests of the ownership finding.

Six conditions, with AI arriving at round 2,000:
  no AI
  shared coworker, never learns          shared coworker, learns and remembers
  personal assistant, never learns
  personal assistant, learns and remembers, moves with the person
  personal assistant, learns and remembers, handed on to the replacement

  A. trajectories at the baseline, with open and with settled habits
  B. robustness: one setting changed at a time
  C. mechanism: learning speed against turnover. If a personal assistant
     fails because it has to start again with every new person, then what
     matters should be how many times it can learn its owner within one stay.
Saves results_ownership.json. Run:  python3 run_ownership.py
Then:                               python3 make_ownership_figures.py
"""

import itertools
import json
from multiprocessing import Pool

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from assistant_abm import Params, run

START, T = 2000, 5000


def conditions(share=0.2, learn=0.03):
    return {
        "no AI": dict(),
        "shared, never learns": dict(cw_share=share),
        "shared, learns": dict(cw_share=share, cw_learn=learn),
        "personal, never learns": dict(pa_rely=share),
        "personal, learns, moves with person": dict(pa_rely=share, pa_learn=learn, pa_handover="portable"),
        "personal, learns, handed on": dict(pa_rely=share, pa_learn=learn, pa_handover="inherited"),
    }


# B. one setting changed at a time: label -> (model settings, AI share, learning speed)
SETTINGS = {
    "Baseline": (dict(), 0.2, 0.03),
    "AI exposure: 10%": (dict(), 0.1, 0.03),
    "AI exposure: 40%": (dict(), 0.4, 0.03),
    "AI learns slower (0.01)": (dict(), 0.2, 0.01),
    "AI learns faster (0.1)": (dict(), 0.2, 0.1),
    "Turnover low (1%)": (dict(tau=0.01), 0.2, 0.03),
    "Turnover high (6%)": (dict(tau=0.06), 0.2, 0.03),
    "Exit random": (dict(lam=0.0), 0.2, 0.03),
    "Misfit exit strong": (dict(lam=20.0), 0.2, 0.03),
    "Hires: novices only": (dict(p=0.0), 0.2, 0.03),
    "Hires: 50% experienced": (dict(p=0.5), 0.2, 0.03),
    "Hires: 70% experienced": (dict(p=0.7), 0.2, 0.03),
    "People practice slower": (dict(alpha=0.05), 0.2, 0.03),
    "People practice faster": (dict(alpha=0.2), 0.2, 0.03),
    "Firms of 15": (dict(n=15), 0.2, 0.03),
    "Firms of 60": (dict(n=60), 0.2, 0.03),
    "10 firms": (dict(K=10), 0.2, 0.03),
    "40 firms": (dict(K=40), 0.2, 0.03),
    "Habits settle (every 10 rounds)": (dict(settle_half=10), 0.2, 0.03),
    "Habits settle (every 3 rounds)": (dict(settle_half=3), 0.2, 0.03),
    "AI default off-centre (0.8)": (dict(a0=0.8), 0.2, 0.03),
}
# C. mechanism grid
LEARN = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
TAUS = [0.01, 0.03, 0.06]


def one(job):
    part, tag, kw, seed, every = job
    r = run(Params(seed=seed, T=T, every=every, cw_start=START, pa_start=START, **kw))
    out = {"part": part, "tag": tag, "seed": seed, "end": float(r["link"][r["t"] >= T - 1000].mean())}
    if part == "A":
        out["series"] = r["link"].round(4).tolist()
    return out


if __name__ == "__main__":
    jobs = []
    for h, (cond, kw), seed in itertools.product([0, 3], conditions().items(), range(10)):
        jobs.append(("A", [cond, h], dict(settle_half=h, **kw), seed, 5))
    for (label, (model, share, learn)), seed in itertools.product(SETTINGS.items(), range(8)):
        for cond, kw in conditions(share, learn).items():
            jobs.append(("B", [label, cond], dict(**model, **kw), seed, 20))
    for tau, seed in itertools.product(TAUS, range(8)):
        jobs.append(("C", ["no AI", tau, 0], dict(tau=tau), seed, 20))
        jobs.append(("C", ["never learns", tau, 0], dict(tau=tau, pa_rely=0.2), seed, 20))
        for learn in LEARN:
            jobs.append(("C", ["learns", tau, learn],
                         dict(tau=tau, pa_rely=0.2, pa_learn=learn, pa_handover="portable"), seed, 20))
    with Pool() as pool:
        outs = list(pool.imap_unordered(one, jobs, chunksize=4))
    with open("results_ownership.json", "w") as f:
        json.dump({"runs": outs, "start": START, "T": T, "settings": list(SETTINGS),
                   "conditions": list(conditions()), "learn": LEARN, "taus": TAUS}, f)
    print(f"saved {len(outs)} runs")
