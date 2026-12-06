"""
Robustness of the results that do not follow directly from the assumptions.

  S1  A little AI does what a lot of experienced hiring does.
      AI share of seats needed to halve differences (novices-only hiring),
      against the experienced-hire share needed with no AI.
  S2  Organizations that enforce fit hardest are the most exposed to a
      default AI. The AI's effect at four strengths of misfit exit.
  S5  AI can make organizations alike without anyone copying it, by changing
      who stays. People settle on arrival, nobody imitates AI, fit is judged
      against it.
(S3, a learning AI cannot restore lost differences, and S4, forgetting brings
the effect back, are already covered by results_ai_robustness.json.)

Saves results_surprising.json. Run:  python3 run_surprising.py
Then:                                python3 make_surprising_figure.py
"""

import itertools
import json
from multiprocessing import Pool

from culture_abm import Params, run

T, BURN = 4000, 3000
BASE = dict(alpha=0.10, tau=0.03, n=30, K=20, lam=10.0, spread=0.45, pool="members")

COMMON = [("Baseline", {}),
          ("Practice slow", dict(alpha=0.03)), ("Practice fast", dict(alpha=0.30)),
          ("Turnover low", dict(tau=0.01)), ("Turnover high", dict(tau=0.10)),
          ("15 people per organization", dict(n=15)), ("60 people per organization", dict(n=60)),
          ("10 organizations", dict(K=10)),
          ("Stated cultures closer (0.2 to 0.8)", dict(spread=0.30)),
          ("Experienced hires come from leavers", dict(pool="leavers"))]

# ---- S1 ----
S1_SETTINGS = COMMON + [("Random exit", dict(lam=0.0)), ("Strong misfit exit", dict(lam=20.0)),
                        ("Very strong misfit exit", dict(lam=40.0)),
                        ("People imitate AI half as much", dict(ai_influence=0.5)),
                        ("Fit judged against people only", dict(ai_judged=0.0))]
S1_AI = [0.0, 2 / 30, 4 / 30, 0.2, 0.3, 0.4, 0.5, 2 / 3]
S1_P = [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
S1_SEEDS = range(8)

# ---- S2 ----
S2_SETTINGS = COMMON + [("People imitate AI half as much", dict(ai_influence=0.5)),
                        ("Fit judged against people only", dict(ai_judged=0.0)),
                        ("AI default habit high (0.8)", dict(ai_habit=0.8))]
S2_LAM = [0.0, 10.0, 20.0, 40.0]
S2_SEEDS = range(10)

# ---- S5 ----
S5_BASE = dict(settle_half=1.0, settle_clock="career", ai_share=0.2)
S5_SETTINGS = [("Baseline", {}),
               ("Random exit", dict(lam=0.0)), ("Weak misfit exit", dict(lam=5.0)),
               ("Strong misfit exit", dict(lam=20.0)), ("Very strong misfit exit", dict(lam=40.0)),
               ("Turnover low", dict(tau=0.01)), ("Turnover high", dict(tau=0.10)),
               ("15 people per organization", dict(n=15)), ("60 people per organization", dict(n=60)),
               ("10 organizations", dict(K=10)),
               ("AI in 10% of seats", dict(ai_share=0.1)), ("AI in 30% of seats", dict(ai_share=0.3)),
               ("AI default habit low (0.2)", dict(ai_habit=0.2)),
               ("AI default habit high (0.8)", dict(ai_habit=0.8)),
               ("Stated cultures closer (0.2 to 0.8)", dict(spread=0.30)),
               ("Experienced hires come from leavers", dict(pool="leavers")),
               ("Settle with time in the organization", dict(settle_clock="tenure")),
               ("Settle a little slower (halves every 3 rounds)", dict(settle_half=3.0))]
S5_P = [0.5, 0.7]
S5_SEEDS = range(10)


def one(job):
    test, setting, case, par = job
    r = run(par)
    n_ai = int(round(par.ai_share * par.n))
    return {"test": test, "setting": setting, "case": case, "p": par.p, "lam": par.lam,
            "ai_share": n_ai / par.n, "seed": par.seed, "people_link": r["human_link"],
            "members_experienced": r["share_experienced"]}


if __name__ == "__main__":
    jobs = []
    for (name, over), seed in itertools.product(S1_SETTINGS, S1_SEEDS):
        kw = {**BASE, **over}
        for a in S1_AI:                       # AI sweep, novices-only hiring
            jobs.append(("S1", name, "ai", Params(p=0.0, ai_share=a, seed=seed, T=T, burn=BURN, **kw)))
        kw_no_ai = {k: v for k, v in kw.items() if not k.startswith("ai_")}
        for p in S1_P:                        # experienced-hire sweep, no AI
            jobs.append(("S1", name, "hires", Params(p=p, seed=seed, T=T, burn=BURN, **kw_no_ai)))
    for (name, over), lam, seed in itertools.product(S2_SETTINGS, S2_LAM, S2_SEEDS):
        kw = {**BASE, **over, "lam": lam}
        kw_no_ai = {k: v for k, v in kw.items() if not k.startswith("ai_")}
        jobs.append(("S2", name, "no AI", Params(p=0.3, seed=seed, T=T, burn=BURN, **kw_no_ai)))
        jobs.append(("S2", name, "AI", Params(p=0.3, ai_share=0.2, seed=seed, T=T, burn=BURN, **kw)))
    for (name, over), p, seed in itertools.product(S5_SETTINGS, S5_P, S5_SEEDS):
        kw = {**BASE, **S5_BASE, **over}
        no_ai = {k: v for k, v in kw.items() if not k.startswith("ai_")}
        jobs.append(("S5", name, "no AI", Params(p=p, seed=seed, T=T, burn=BURN, **no_ai)))
        jobs.append(("S5", name, "AI, nobody copies it",
                     Params(p=p, ai_influence=0.0, seed=seed, T=T, burn=BURN, **kw)))
        if name == "Baseline":
            jobs.append(("S5", name, "AI, ignored entirely",
                         Params(p=p, ai_influence=0.0, ai_judged=0.0, seed=seed, T=T, burn=BURN, **kw)))
    jobs.sort(key=lambda j: -(j[3].K * j[3].n))
    with Pool() as pool:
        outs = []
        for i, o in enumerate(pool.imap_unordered(one, jobs, chunksize=4), 1):
            outs.append(o)
            if i % 400 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    with open("results_surprising.json", "w") as f:
        json.dump({"runs": outs, "s1_settings": [s[0] for s in S1_SETTINGS],
                   "s2_settings": [s[0] for s in S2_SETTINGS],
                   "s5_settings": [s[0] for s in S5_SETTINGS],
                   "s1_p": S1_P, "s2_lam": S2_LAM, "s5_p": S5_P}, f)
    print(f"saved {len(outs)} runs")
