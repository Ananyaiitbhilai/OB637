"""
Robustness of the main AI result. For each change to the model's settings,
compare five cases with AI in 20% of seats:
  no AI / AI never learns / AI learns but forgets half / AI learns from
  coworkers / AI tuned to stated culture
at two human hiring mixes (30% and 70% experienced). 10 runs per point.
Saves results_ai_robustness.json. Run:  python3 run_ai_robustness.py
Then:                                   python3 make_ai_robustness_figure.py
"""

import itertools
import json
from dataclasses import asdict
from multiprocessing import Pool

from culture_abm import Params, run

T, BURN = 4000, 3000
AI_SHARE = 0.2
SPEED = 0.10
SEEDS = range(10)
P_VALUES = [0.3, 0.7]
BASE = dict(alpha=0.10, tau=0.03, n=30, K=20, sigma=0.02, m=3, lam=10.0, ai_habit=0.5,
            spread=0.45, pool="members", ai_influence=1.0, ai_judged=1.0, start="stated")
# (AI share, tuning to stated culture, share learned from coworkers)
VARIANTS = {"no AI": (0.0, 0.0, 0.0), "never learns": (AI_SHARE, 0.0, 0.0),
            "learns, forgets half": (AI_SHARE, 0.0, 0.5), "learns": (AI_SHARE, 0.0, 1.0),
            "tuned": (AI_SHARE, 1.0, 0.0)}

speed_name = {0.03: "slow", 0.10: "medium", 0.30: "fast"}
turn_name = {0.01: "low", 0.03: "medium", 0.10: "high"}
CONFIGS = [("Baseline", "Baseline", {})]
for a, t in itertools.product((0.03, 0.10, 0.30), (0.01, 0.03, 0.10)):
    if (a, t) != (0.10, 0.03):
        CONFIGS.append(("Practice speed and turnover",
                        f"Practice {speed_name[a]}, turnover {turn_name[t]}", dict(alpha=a, tau=t)))
CONFIGS += [
    ("Size", "15 people per organization", dict(n=15)),
    ("Size", "60 people per organization", dict(n=60)),
    ("Size", "5 organizations", dict(K=5)),
    ("Size", "10 organizations", dict(K=10)),
    ("Size", "40 organizations", dict(K=40)),
    ("People", "No noise in habits", dict(sigma=0.0)),
    ("People", "More noise in habits", dict(sigma=0.05)),
    ("People", "Watch 1 coworker per round", dict(m=1)),
    ("People", "Watch 6 coworkers per round", dict(m=6)),
    ("Misfit exit", "Random exit", dict(lam=0.0)),
    ("Misfit exit", "Strong misfit exit", dict(lam=20.0)),
    ("Misfit exit", "Very strong misfit exit", dict(lam=40.0)),
    ("AI", "AI default habit low (0.2)", dict(ai_habit=0.2)),
    ("AI", "AI default habit high (0.8)", dict(ai_habit=0.8)),
    ("AI", "People imitate AI half as much", dict(ai_influence=0.5)),
    ("AI", "People imitate AI a quarter as much", dict(ai_influence=0.25)),
    ("AI", "Fit judged against people only", dict(ai_judged=0.0)),
    ("Setup", "Stated cultures closer (0.2 to 0.8)", dict(spread=0.30)),
    ("Setup", "Stated cultures close (0.35 to 0.65)", dict(spread=0.15)),
    ("Setup", "Experienced hires come from leavers", dict(pool="leavers")),
    ("Setup", "Everyone starts with the same habit", dict(start="field")),
]


def one(job):
    label, variant, par = job
    r = run(par)
    return {"config": label, "variant": variant, "p": par.p, "seed": par.seed,
            "people_link": r["human_link"], "ai_link": r["ai_link"],
            "people_gap": r["human_gap"]}


if __name__ == "__main__":
    jobs = []
    for (group, label, over), (variant, (a, c, g)), p, seed in itertools.product(
            CONFIGS, VARIANTS.items(), P_VALUES, SEEDS):
        kw = {**BASE, **over}
        jobs.append((label, variant, Params(p=p, ai_share=a, ai_custom=c, ai_learn=SPEED * g,
                                            ai_forget=SPEED * (1 - g) if g else 0.0,
                                            seed=seed, T=T, burn=BURN, **kw)))
    # biggest jobs first so the pool stays busy
    jobs.sort(key=lambda j: -(j[2].K * j[2].n))
    with Pool() as pool:
        outs = []
        for i, o in enumerate(pool.imap_unordered(one, jobs, chunksize=4), 1):
            outs.append(o)
            if i % 300 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    with open("results_ai_robustness.json", "w") as f:
        json.dump({"runs": outs, "configs": [[g, l, o] for g, l, o in CONFIGS], "base": BASE,
                   "variants": {k: list(v) for k, v in VARIANTS.items()},
                   "p_values": P_VALUES, "ai_share": AI_SHARE}, f)
    print(f"saved {len(outs)} runs")
