"""
Checks equation 7 of the paper against simulation with random exit, and the
pair result (equation 6) by direct iteration.
Run:  python3 check_equation.py
"""
import collections
import numpy as np
from multiprocessing import Pool
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from assistant_abm import Params, run

LEARN = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3]
TAUS = [0.01, 0.03, 0.06]
RULES = ["portable", "fresh", "inherited"]

def one(job):
    rule, tau, l, seed = job
    r = run(Params(lam=0.0, tau=tau, pa_rely=0.2, pa_learn=l, pa_handover=rule, T=4000, every=20, seed=seed))
    return job[:3], float(r["link"][r["t"] >= 2500].mean())

if __name__ == "__main__":
    jobs = [(rule, tau, l, s) for rule in RULES for tau in TAUS for l in LEARN for s in range(4)
            if rule == "portable" or tau == 0.03]
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=2)
    agg = collections.defaultdict(list)
    for k, v in outs:
        agg[k].append(v)
    a, q, p = 0.10, 0.20, 0.30
    print("random exit. simulated / predicted (1-p)(l+tau)/(a q + l + tau)")
    for rule in RULES:
        for tau in TAUS:
            if (rule, tau, 0.0) not in agg:
                continue
            row = []
            for l in LEARN:
                pred = (1 - p) * (l + tau) / (a * q + l + tau) if rule != "inherited" else ((1 - p) if l > 0 else (1 - p) * tau / (a * q + tau))
                row.append(f"{np.mean(agg[(rule, tau, l)]):.2f}/{pred:.2f}")
            print(f"  {rule:9s} tau {tau}:  " + "   ".join(row))
    # one person and one assistant, no colleagues: where they meet
    print("dyad: share of the person's own way kept, iterated / l/(l+a q)")
    for l in LEARN[1:]:
        e, b = 1.0, 0.0
        for _ in range(20000):
            e, b = e + a * q * (b - e), b + l * (e - b)
        print(f"  l={l}: {e:.3f} / {l / (l + a * q):.3f}")
