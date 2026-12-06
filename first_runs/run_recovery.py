"""
Can firms get their differences back once they have lost them?

Firms run with no AI for 2,000 rounds. A damaging AI arrives at round 2,000.
At round 4,000 the firm fixes it (the AI starts to learn, the assistant is
handed on from then on, or the AI is taken away). The run goes on to 7,000.
Records how different people's practice is across firms, round by round.
Saves results_recovery.json and prints the table.
Run:  python3 run_recovery.py
"""

import itertools
import json
from multiprocessing import Pool

import numpy as np

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from assistant_abm import Params, run

ARRIVE, FIX, T, EVERY = 2000, 4000, 7000, 10
SEEDS = range(10)
Q = 0.2

# name: (settings from round 2,000, settings that take over at round 4,000)
CASES = {
    "no AI": (dict(), None),
    "coworker never learns -> starts to learn":
        (dict(cw_share=Q, cw_start=ARRIVE), dict(cw_learn=0.03)),
    "assistant never learns -> learns, handed on":
        (dict(pa_rely=Q, pa_start=ARRIVE, pa_handover="inherited"), dict(pa_learn=0.03)),
    "assistant never learns -> learns, moves with person":
        (dict(pa_rely=Q, pa_start=ARRIVE), dict(pa_learn=0.03)),
    "assistant never learns -> taken away":
        (dict(pa_rely=Q, pa_start=ARRIVE), dict(pa_rely=0.0)),
    "assistant learns, moves with person -> handed on":
        (dict(pa_rely=Q, pa_start=ARRIVE, pa_learn=0.03), dict(pa_handover="inherited")),
    "assistant learns, moves with person -> taken away":
        (dict(pa_rely=Q, pa_start=ARRIVE, pa_learn=0.03), dict(pa_rely=0.0)),
    "assistant learns, moves with person -> learning coworker added":
        (dict(pa_rely=Q, pa_start=ARRIVE, pa_learn=0.03, cw_share=Q, cw_learn=0.03, cw_start=FIX), None),
}
# name: settings of the world
WORLDS = {
    "baseline": dict(),
    "habits settle (halve every 3 rounds)": dict(settle_half=3),
    "random exit": dict(lam=0.0),
    "misfit exit strong": dict(lam=20.0),
    "70% experienced hires": dict(p=0.7),
}


def one(job):
    case, world, seed = job
    first, later = CASES[case]
    par = Params(T=T, every=EVERY, seed=seed, switch_at=FIX, switch_to=later, **WORLDS[world], **first)
    r = run(par)
    return {"case": case, "world": world, "seed": seed, "link": r["link"].round(4).tolist()}


if __name__ == "__main__":
    jobs = list(itertools.product(CASES, WORLDS, SEEDS))
    with Pool() as pool:
        outs = list(pool.imap_unordered(one, jobs, chunksize=4))
    with open("results_recovery.json", "w") as f:
        json.dump({"runs": outs, "arrive": ARRIVE, "fix": FIX, "T": T, "every": EVERY,
                   "cases": list(CASES), "worlds": list(WORLDS)}, f)

    t = np.arange(0, T, EVERY)
    mean = {}
    for case, world in itertools.product(CASES, WORLDS):
        mean[(case, world)] = np.mean([o["link"] for o in outs
                                       if o["case"] == case and o["world"] == world], axis=0)

    def win(m, lo, hi):
        return float(m[(t >= lo) & (t < hi)].mean())

    for world in WORLDS:
        base = win(mean[("no AI", world)], FIX, T)
        print(f"\n{world}   (no AI: {base:.2f})")
        print(f"  {'case':62s} before fix  +100  +250  +500  +1000  end   rounds to within 0.03 of no AI")
        for case in CASES:
            m = mean[(case, world)]
            after = t >= FIX
            # smooth over 50 rounds, then find the first round after which it stays close
            k = 5
            sm = np.convolve(m, np.ones(k) / k, mode="same")
            close = np.abs(sm - base) <= 0.03
            back = None
            for j in np.nonzero(after)[0][:-k]:
                if close[j:-k].all():
                    back = int(t[j] - FIX)
                    break
            print(f"  {case:62s} {win(m, FIX - 1000, FIX):.2f}       "
                  f"{win(m, FIX + 80, FIX + 120):.2f}  {win(m, FIX + 220, FIX + 280):.2f}  "
                  f"{win(m, FIX + 450, FIX + 550):.2f}  {win(m, FIX + 950, FIX + 1050):.2f}   "
                  f"{win(m, T - 1000, T):.2f}  {back}")
