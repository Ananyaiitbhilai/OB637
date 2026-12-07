"""
Reproduces every number in "The Iron Cage Gets an Assistant".

    python3 reproduce.py                 run everything (about 25 minutes on 8 cores)
    python3 reproduce.py main coming_back   run only the named experiments
    python3 reproduce.py --quick         3 runs per condition, for a fast check
    python3 reproduce.py --report        rebuild the report from saved runs

Each experiment saves results/<name>.json. The report puts the paper's numbers
next to the reproduced ones in results/REPORT.md, and the series for the
figures in results/series.json (then: python3 make_paper_figures.py).

Experiments
    main           Table 1, Figure 2, the dip and the recovery time
    settings       Table 2, Figure A1, G against D in 21 settings
    equation       equation 6 against simulation (Tables A2 and A3)
    rule_change    the rule changes at round 4,000 (Figure 3 left, Appendix)
    coming_back    firms that do not come back (Figure 3 right, Appendix)
    workforces     the same two tests in nine workforces
    other_ais      forgetting, AI given the stated culture, fast learning
    teams          AI coworkers spread across teams or placed in two teams
    channels       copying and fit switched off in turn
    carryover      half of what people learn from the AI assistant carries over
    novice_start   turnover when novices start at the stated culture or at 0.5
    earlier_model  who stays, slow learning (Table A4), size of misfit exit
"""

import collections
import itertools
import json
import os
import sys
from multiprocessing import Pool

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
ARRIVE, Q, LEARN = 2000, 0.2, 0.03          # AI arrives at round 2,000; exposure; learning speed


def conditions(share=Q, learn=LEARN):
    return {
        "no AI": dict(),
        "AI coworker, never learns": dict(cw_share=share),
        "AI coworker, learns": dict(cw_share=share, cw_learn=learn),
        "AI assistant, never learns": dict(pa_rely=share),
        "AI assistant, learns, moves with the person": dict(pa_rely=share, pa_learn=learn, pa_handover="portable"),
        "AI assistant, learns, handed on": dict(pa_rely=share, pa_learn=learn, pa_handover="inherited"),
    }


SETTINGS = {   # label: (model settings, exposure to AI, learning speed)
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
LEARN_SPEEDS = [0.0, 0.003, 0.01, 0.03, 0.1, 0.3]
TAUS = [0.01, 0.03, 0.06]
SETTLED = dict(p=0.7, settle_half=3.0)       # the workforce in which firms do not come back
CW = dict(cw_share=Q, cw_start=ARRIVE)
PA = dict(pa_rely=Q, pa_start=ARRIVE)


# --------------------------------------------------------------------------
# job lists. A job is (experiment, condition, settings, seed, windows, series)
# --------------------------------------------------------------------------
def jobs_main(seeds):
    w = {"before": (1000, 2000), "end": (4000, 5000)}
    conds = dict(conditions())
    conds["AI assistant, learns, new one for each hire"] = dict(pa_rely=Q, pa_learn=LEARN, pa_handover="fresh")
    return [("main", c, dict(T=5000, every=5, cw_start=ARRIVE, pa_start=ARRIVE, **kw), s, w, True)
            for c, kw in conds.items() for s in range(seeds)]


def jobs_settings(seeds):
    w = {"end": (4000, 5000)}
    seeds = min(seeds, 8)
    return [("settings", f"{label} | {c}", dict(T=5000, every=20, cw_start=ARRIVE, pa_start=ARRIVE, **model, **kw),
             s, w, False)
            for label, (model, share, learn) in SETTINGS.items()
            for c, kw in conditions(share, learn).items() for s in range(seeds)]


def jobs_equation(seeds):
    seeds = min(seeds, 8)
    jobs = []
    for tau, l, s in itertools.product(TAUS, LEARN_SPEEDS, range(seeds)):      # random exit, AI from round 0
        jobs.append(("equation", f"random exit | moves | tau {tau} | learn {l}",
                     dict(lam=0.0, tau=tau, pa_rely=Q, pa_learn=l, T=4000, every=20), s, {"end": (2500, 4000)}, False))
    for s in range(seeds):
        jobs.append(("equation", "random exit | AI coworker that learns",
                     dict(lam=0.0, cw_share=Q, cw_learn=LEARN, T=4000, every=20), s, {"end": (2500, 4000)}, False))
    for l, s in itertools.product(LEARN_SPEEDS, range(seeds)):                 # misfit exit, as in the main runs
        jobs.append(("equation", f"misfit exit | moves | learn {l}",
                     dict(pa_learn=l, T=5000, every=20, **PA), s, {"end": (4000, 5000)}, False))
    return jobs


def jobs_rule_change(seeds):
    w = {"with AI": (3000, 4000), "end": (6000, 7000)}
    moves = dict(pa_learn=LEARN, **PA)
    cases = {
        "no AI": (dict(), None),
        "AI assistant moves with the person, kept": (moves, None),
        "AI assistant moves with the person -> handed on": (moves, {"pa_handover": "inherited"}),
        "AI assistant moves with the person -> removed": (moves, {"pa_rely": 0.0}),
        "AI assistant moves with the person -> new one for each hire": (moves, {"pa_handover": "fresh"}),
        "AI assistant moves with the person -> AI coworker that learns added":
            (dict(cw_share=Q, cw_learn=LEARN, cw_start=4000, **moves), None),
        "AI coworker never learns, kept": (CW, None),
        "AI coworker never learns -> starts to learn": (CW, {"cw_learn": LEARN}),
    }
    return [("rule_change", c, dict(T=7000, every=10, switch_at=4000, switch_to=sw, **kw), s, w, True)
            for c, (kw, sw) in cases.items() for s in range(seeds)]


def jobs_coming_back(seeds):
    w = {"before": (1000, 2000), "with AI": (3000, 4000), "end": (7000, 8000)}
    cases = {
        "no AI": (dict(), None),
        "AI coworker never learns, kept": (CW, None),
        "AI coworker never learns -> starts to learn": (CW, {"cw_learn": LEARN}),
        "AI coworker never learns -> no longer counts in fit": (CW, {"cw_judged": 0.0}),
        "AI coworker never learns -> switched off": (CW, {"cw_judged": 0.0, "cw_copied": 0.0}),
        "AI coworker learns from the start": (dict(cw_learn=LEARN, **CW), None),
        "AI assistant never learns, kept": (PA, None),
        "AI assistant never learns -> removed": (PA, {"pa_rely": 0.0}),
    }
    jobs = [("coming_back", c, dict(T=8000, every=10, switch_at=4000, switch_to=sw, **SETTLED, **kw), s, w, True)
            for c, (kw, sw) in cases.items() for s in range(seeds)]
    for l, s in itertools.product([0.003, 0.006, 0.01, 0.03], range(seeds)):   # how slow is too slow
        jobs.append(("coming_back", f"AI coworker learns at {l}",
                     dict(T=8000, every=10, cw_learn=l, **SETTLED, **CW), s, w, False))
    w2 = {"before": (1000, 2000), "end": (10000, 11000)}                       # slow, then sped up
    for s in range(seeds):
        jobs.append(("coming_back", "AI coworker learns at 0.003 -> 0.03 from round 5,000",
                     dict(T=11000, every=10, cw_learn=0.003, switch_at=5000, switch_to={"cw_learn": LEARN},
                          **SETTLED, **CW), s, w2, False))
    return jobs


def jobs_workforces(seeds):
    seeds = min(seeds, 6)
    w = {"end": (7000, 8000)}
    jobs = []
    for p, h, s in itertools.product([0.0, 0.3, 0.7], [0, 10, 3], range(seeds)):
        world = dict(p=p, settle_half=h, T=8000, every=20)
        tag = f"{int(p * 100)}% experienced, settle {h}"
        jobs.append(("workforces", f"{tag} | no AI", dict(**world), s, w, False))
        jobs.append(("workforces", f"{tag} | never learns -> learns from 4,000",
                     dict(switch_at=4000, switch_to={"cw_learn": LEARN}, **world, **CW), s, w, False))
        jobs.append(("workforces", f"{tag} | learns at 0.003 -> 0.03 from 5,000",
                     dict(cw_learn=0.003, switch_at=5000, switch_to={"cw_learn": LEARN}, **world, **CW), s, w, False))
    return jobs


def jobs_other_ais(seeds):
    w = {"end": (3000, 4000)}
    jobs = []
    for p in (0.3, 0.7):
        cases = {
            "no AI": dict(),
            "AI assistant learns, moves with the person": dict(pa_learn=LEARN, **PA),
            "AI assistant given the stated culture, moves with the person":
                dict(pa_base="stated", pa_handover="portable", **PA),
            "AI assistant given the stated culture, new one for each hire":
                dict(pa_base="stated", pa_handover="fresh", **PA),
        }
        if p == 0.3:
            cases.update({
                "AI coworker learns, forgets half": dict(cw_learn=LEARN, cw_forget=LEARN, **CW),
                "AI assistant handed on, learns, forgets half":
                    dict(pa_learn=LEARN, pa_forget=LEARN, pa_handover="inherited", **PA),
                "AI assistant moves with the person, learns, forgets half":
                    dict(pa_learn=LEARN, pa_forget=LEARN, **PA),
                "AI assistant moves with the person, learns fast (0.3)": dict(pa_learn=0.3, **PA),
            })
        for c, kw in cases.items():
            for s in range(seeds):
                jobs.append(("other_ais", f"{int(p * 100)}% experienced | {c}",
                             dict(p=p, T=4000, every=20, **kw), s, w, False))
    return jobs


def jobs_teams(seeds):
    w = {"end": (4000, 5000)}
    teams = dict(team_size=5, mix=0.05, T=5000, every=10)
    cases = {
        "no AI": dict(),
        "never learns, one per team": dict(cw_layout="spread", **CW),
        "never learns, placed in two teams": dict(cw_layout="clustered", **CW),
        "learns, one per team": dict(cw_layout="spread", cw_learn=LEARN, **CW),
        "learns, placed in two teams": dict(cw_layout="clustered", cw_learn=LEARN, **CW),
    }
    return [("teams", c, dict(**teams, **kw), s, w, False) for c, kw in cases.items() for s in range(seeds)]


def jobs_channels(seeds):
    w = {"end": (4000, 5000)}
    worlds = {"habits stay open, 30% experienced": dict(),
              "habits settle early, 50% experienced": dict(p=0.5, settle_half=3.0)}
    on = {"neither": (0.0, 0.0), "copying only": (1.0, 0.0), "fit only": (0.0, 1.0), "both": (1.0, 1.0)}
    return [("channels", f"{wn} | {c}", dict(T=5000, every=20, cw_copied=cop, cw_judged=jud, **world, **CW), s, w, False)
            for wn, world in worlds.items() for c, (cop, jud) in on.items() for s in range(seeds)]


def jobs_carryover(seeds):
    seeds = seeds * 3
    w = {"end": (4000, 5000)}
    jobs = []
    for c, rule, s in itertools.product([0.0, 0.5, 1.0], ["inherited", "portable"], range(seeds)):
        name = "handed on" if rule == "inherited" else "moves with the person"
        jobs.append(("carryover", f"carryover {c} | {name}",
                     dict(T=5000, every=5, pa_learn=LEARN, pa_handover=rule, carryover=c, **PA), s, w, False))
    return jobs


def jobs_novice_start(seeds):
    seeds = seeds * 3
    w = {"end": (4000, 5000)}
    arms = {"no AI": dict(),
            "AI assistant handed on": dict(pa_learn=LEARN, pa_handover="inherited", **PA),
            "AI assistant moves with the person": dict(pa_learn=LEARN, **PA)}
    jobs = []
    for tau, align, (c, kw), s in itertools.product([0.01, 0.06], [1.0, 0.0], arms.items(), range(seeds)):
        start = "stated culture" if align == 1.0 else "0.5 in every firm"
        jobs.append(("novice_start", f"novices start at {start} | turnover {tau} | {c}",
                     dict(T=5000, every=5, tau=tau, novice_alignment=align, **kw), s, w, False))
    return jobs


EARLIER_BASE = dict(alpha=0.10, tau=0.03, n=30, K=20, lam=10.0, spread=0.45, pool="members")


def jobs_earlier_model(seeds):
    jobs = []
    for wgt, s in itertools.product([0.0, 0.8, 0.85, 0.9, 0.95, 1.0], range(seeds)):
        jobs.append(("earlier_model", f"who stays | AI coworker weight in fit {wgt}", "who_stays", s, wgt, False))
    for (pname, p, h), l, s in itertools.product(
            [("Baseline", 0.3, 0), ("70% experienced, habits settle early", 0.7, 3)],
            [0.3, 0.03, 0.003, 0.0], range(seeds)):
        jobs.append(("earlier_model", f"slow learning | {pname} | learn {l}", "slow", s, (p, h, l), True))
    for s in range(seeds):
        jobs.append(("earlier_model", "slow learning | Baseline | no AI", "slow", s, (0.3, 0, None), True))
        jobs.append(("earlier_model", "slow learning | 70% experienced, habits settle early | no AI",
                     "slow", s, (0.7, 3, None), True))
        jobs.append(("earlier_model", "misfit exit | baseline", "misfit", s, None, False))
    return jobs


JOBS = {"main": jobs_main, "settings": jobs_settings, "equation": jobs_equation,
        "rule_change": jobs_rule_change, "coming_back": jobs_coming_back, "workforces": jobs_workforces,
        "other_ais": jobs_other_ais, "teams": jobs_teams, "channels": jobs_channels,
        "carryover": jobs_carryover, "novice_start": jobs_novice_start, "earlier_model": jobs_earlier_model}


# --------------------------------------------------------------------------
# running one job
# --------------------------------------------------------------------------
def one(job):
    exp, cond, kw, seed, windows, keep = job
    if exp == "earlier_model":
        return one_earlier(job)
    from assistant_abm import Params, run
    r = run(Params(seed=seed, **kw))
    t = r["t"]
    vals = {}
    for name, (lo, hi) in windows.items():
        m = (t >= lo) & (t < hi)
        for key in ("link", "gap", "corr", "pair_gap", "within_sd", "link_near", "link_far"):
            if key in r:
                vals[f"{key}|{name}"] = float(np.nanmean(r[key][m]))
    for key in ("share_experienced", "exit_novice", "exit_experienced", "misfit_ratio"):
        vals[key] = r[key]
    out = {"exp": exp, "cond": cond, "seed": seed, "vals": vals}
    if keep:
        out["t"] = t.tolist()
        out["series"] = r["link"].round(4).tolist()
    return out


def one_earlier(job):
    exp, cond, kind, seed, arg, keep = job
    sys.path.insert(0, os.path.join(HERE, "earlier_model"))
    from culture_abm import Params, run
    if kind == "who_stays":          # nobody copies the AI; habits are fixed within a few rounds
        r = run(Params(p=0.5, settle_half=1.0, settle_clock="career", ai_share=0.2, ai_influence=0.0,
                       ai_judged=arg, seed=seed, T=4000, burn=3000, **EARLIER_BASE))
        vals = {"link|end": r["human_link"], "share_experienced": r["share_experienced"],
                "exit_novice": r["hazard_novice"], "exit_experienced": r["hazard_experienced"]}
        return {"exp": exp, "cond": cond, "seed": seed, "vals": vals}
    if kind == "misfit":
        r = run(Params(p=0.3, seed=seed, T=4000, burn=3000, **EARLIER_BASE))
        return {"exp": exp, "cond": cond, "seed": seed, "vals": {"ratio": r["misfit_hazard_ratio"]}}
    p, h, learn = arg
    ai = dict() if learn is None else dict(ai_share=0.2, ai_learn=learn, ai_start=ARRIVE)
    r = run(Params(p=p, lam=10, settle_half=h, settle_clock="career", seed=seed, T=5000, burn=4000, **ai),
            record_series=True)
    series = np.asarray(r["series_people_link"])[::5]
    return {"exp": exp, "cond": cond, "seed": seed, "vals": {"link|end": r["human_link"]},
            "t": list(range(0, 5000, 5)), "series": series.round(4).tolist()}


def clean(x):
    """NaN is not valid JSON, so store it as null."""
    if isinstance(x, dict):
        return {k: clean(val) for k, val in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(val) for val in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def run_experiment(name, seeds, pool):
    jobs = JOBS[name](seeds)
    outs = list(pool.imap_unordered(one, jobs, chunksize=2))
    by = collections.defaultdict(list)
    for o in outs:
        by[o["cond"]].append(o)
    res = {}
    for cond, runs in by.items():
        runs.sort(key=lambda o: o["seed"])
        keys = runs[0]["vals"].keys()
        entry = {"runs": len(runs)}
        for k in keys:
            v = np.array([o["vals"][k] for o in runs], dtype=float)
            entry[k] = float(np.nanmean(v))
            entry[k + "|min"] = float(np.nanmin(v))
            entry[k + "|max"] = float(np.nanmax(v))
        if "series" in runs[0]:
            entry["t"] = runs[0]["t"]
            entry["series"] = np.mean([o["series"] for o in runs], axis=0).round(4).tolist()
        res[cond] = entry
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(clean(res), f)
    print(f"  {name}: {len(jobs)} runs, {len(res)} conditions", flush=True)
    return res


# --------------------------------------------------------------------------
# the report: the paper's numbers next to the reproduced ones
# --------------------------------------------------------------------------
def load(name):
    path = os.path.join(OUT, f"{name}.json")
    return json.load(open(path)) if os.path.exists(path) else None


def predicted(l, tau, alpha=0.10, q=Q, p=0.3, rule="moves"):
    """Equation 6: long-run D with random exit."""
    g = 1.0 if rule == "kept" else (l / (l + tau) if l > 0 else 0.0)
    return tau * (1 - p) / (alpha * q * (1 - g) + tau)


def report():
    R = {name: load(name) for name in JOBS}
    rows = []          # (where in the paper, what, paper value, reproduced value)

    def add(where, what, paper, got, digits=2):
        rows.append((where, what, paper, None if got is None else round(float(got), digits)))

    def v(exp, cond, key="link|end"):
        d = R.get(exp)
        return None if d is None or cond not in d else d[cond].get(key)

    series = {}
    if R["main"]:
        m = R["main"]
        paper = {"no AI": (0.87, 0.86), "AI coworker, never learns": (0.36, 0.35),
                 "AI coworker, learns": (0.86, 0.86), "AI assistant, never learns": (0.41, 0.40),
                 "AI assistant, learns, handed on": (0.87, 0.87),
                 "AI assistant, learns, moves with the person": (0.61, 0.61)}
        for c, (g, dd) in paper.items():
            add("Table 1", f"G, {c}", g, v("main", c, "gap|end"))
            add("Table 1", f"D, {c}", dd, v("main", c, "link|end"))
            add("Appendix, Two outcomes", f"correlation with stated culture, {c}", None, v("main", c, "corr|end"))
        add("Results", "D when the firm issues every hire a new AI assistant", 0.60,
            v("main", "AI assistant, learns, new one for each hire"))
        add("Results", "share of the gap kept when the AI assistant moves with the person", 0.71,
            v("main", "AI assistant, learns, moves with the person") / v("main", "no AI"))
        t = np.array(m["no AI"]["t"])
        for c in ("AI coworker, learns", "AI assistant, learns, handed on", "AI assistant, learns, moves with the person"):
            s = np.array(m[c]["series"])
            before = s[(t >= 1000) & (t < 2000)].mean()
            at35 = s[(t >= ARRIVE + 30) & (t <= ARRIVE + 40)].mean()
            add("Results", f"D 35 rounds after the AI arrives, {c}", 0.64, at35)
            if "moves" not in c:
                sm = np.convolve(s, np.ones(10) / 10, mode="same")       # 50-round average
                near = np.nonzero((t >= ARRIVE + 50) & (np.abs(sm - before) <= 0.03))[0]
                add("Results", f"rounds until back within 0.03 of the start, {c}", 250,
                    int(t[near[0]] - ARRIVE) if len(near) else None, 0)
        series["figure2"] = {c: m[c]["series"] for c in m} | {"t": m["no AI"]["t"]}
        add("Model", "worst-fitting 5% leave this many times as often as a typical person (paper: three to five)", None,
            v("main", "no AI", "misfit_ratio"), 1)
        add("Results", "spread of habits inside firms before AI", 0.06, v("main", "no AI", "within_sd|end"))
        add("Results", "spread of habits inside firms, AI coworker never learns", 0.07,
            v("main", "AI coworker, never learns", "within_sd|end"))

    if R["settings"]:
        s = R["settings"]
        table2 = {"Baseline": (0.86, 0.35, 0.61, 0.86), "Hires: novices only": (0.99, 0.54, 0.75, 0.99),
                  "Hires: 70% experienced": (0.24, 0.11, 0.16, 0.24), "Turnover low (1%)": (0.77, 0.20, 0.49, 0.76),
                  "Turnover high (6%)": (0.91, 0.46, 0.71, 0.90), "Exit random": (0.69, 0.42, 0.52, 0.69),
                  "Misfit exit strong": (0.92, 0.20, 0.67, 0.91)}
        cols = ["no AI", "AI coworker, never learns", "AI assistant, learns, moves with the person", "AI coworker, learns"]
        for label, vals in table2.items():
            for c, pv in zip(cols, vals):
                add("Table 2", f"{label}: {c}", pv, v("settings", f"{label} | {c}"))
        add("Appendix, Alternative explanations", "default 0.8: AI assistant moves with the person", 0.60,
            v("settings", "AI default off-centre (0.8) | AI assistant, learns, moves with the person"))
        add("Appendix, Alternative explanations", "default 0.8: AI coworker that learns", 0.85,
            v("settings", "AI default off-centre (0.8) | AI coworker, learns"))
        add("Appendix, Other settings", "habits settle every 3 rounds: moves with the person", 0.90,
            v("settings", "Habits settle (every 3 rounds) | AI assistant, learns, moves with the person"))
        add("Appendix, Other settings", "habits settle every 3 rounds: AI coworker that learns", 0.96,
            v("settings", "Habits settle (every 3 rounds) | AI coworker, learns"))
        add("Discussion (earlier draft)", "exposure 10%: moves with the person", 0.73,
            v("settings", "AI exposure: 10% | AI assistant, learns, moves with the person"))
        add("Discussion (earlier draft)", "exposure 40%: moves with the person", 0.47,
            v("settings", "AI exposure: 40% | AI assistant, learns, moves with the person"))
        diffs = [e["gap|end"] - e["link|end"] for e in s.values()]
        add("Appendix, Two outcomes", "number of cases", 126, len(diffs), 0)
        add("Appendix, Two outcomes", "G minus D, average", 0.01, np.mean(diffs))
        add("Appendix, Two outcomes", "G minus D, largest", 0.05, np.max(diffs))
        add("Appendix, Two outcomes", "lowest correlation with stated culture", 0.81, min(e["corr|end"] for e in s.values()))
        worse, close = 0, 0
        for label in SETTINGS:
            g = lambda c: s[f"{label} | {c}"]["link|end"]
            worse += g("AI assistant, learns, moves with the person") < g("AI coworker, learns")
            close += (abs(g("AI coworker, learns") - g("no AI")) <= 0.03
                      and abs(g("AI assistant, learns, handed on") - g("no AI")) <= 0.03)
        add("Appendix, Other settings", "settings where moving with the person ends below the AI coworker", 21, worse, 0)
        add("Appendix, Other settings", "settings where firm-kept AI ends within 0.03 of no AI", 21, close, 0)
        series["figureA1"] = {label: {c: s[f"{label} | {c}"]["link|end"] for c in conditions()} for label in SETTINGS}

    if R["equation"]:
        a2 = {0.0: (0.42, 0.42, 0.40), 0.003: (0.44, 0.43, 0.43), 0.01: (0.47, 0.46, 0.50),
              0.03: (0.52, 0.52, 0.61), 0.1: (0.61, 0.60, 0.75), 0.3: (0.66, 0.65, 0.83)}
        for l, (eq, rnd, mis) in a2.items():
            add("Table A2", f"equation 6, learn {l}", eq, predicted(l, 0.03))
            add("Table A2", f"simulated, random exit, learn {l}", rnd, v("equation", f"random exit | moves | tau 0.03 | learn {l}"))
            add("Table A2", f"simulated, misfit exit, learn {l}", mis, v("equation", f"misfit exit | moves | learn {l}"))
        add("Table A2", "AI coworker that learns: equation 6", 0.70, predicted(0.03, 0.03, rule="kept"))
        add("Table A2", "AI coworker that learns: simulated, random exit", 0.69, v("equation", "random exit | AI coworker that learns"))
        worst = 0.0
        for tau, l in itertools.product(TAUS, LEARN_SPEEDS):
            got = v("equation", f"random exit | moves | tau {tau} | learn {l}")
            worst = max(worst, abs(got - predicted(l, tau)))
            if tau != 0.03:
                add("Table A3", f"simulated, tau {tau}, learn {l} (predicted {predicted(l, tau):.2f})", None, got)
        add("Results", "largest gap between equation 6 and simulation with random exit", 0.01, worst)
    e, b = 0.9, 0.5
    for _ in range(20000):
        e, b = e + 0.10 * Q * (b - e), b + LEARN * (e - b)
    add("Results", "one novice at 0.9 and a new AI assistant at 0.5: where they end", 0.74, e)

    if R["rule_change"]:
        rc = "rule_change"
        add("Appendix, Changing the rule", "AI assistant moves with the person, before the change", 0.61,
            v(rc, "AI assistant moves with the person, kept", "link|with AI"))
        for c, pv in [("AI assistant moves with the person -> handed on", 0.87),
                      ("AI assistant moves with the person -> removed", 0.87),
                      ("AI assistant moves with the person -> new one for each hire", 0.60),
                      ("AI assistant moves with the person -> AI coworker that learns added", 0.61),
                      ("AI coworker never learns -> starts to learn", 0.86)]:
            add("Appendix, Changing the rule", c, pv, v(rc, c))
        add("Appendix, Changing the rule", "AI coworker never learns, before the change", 0.34,
            v(rc, "AI coworker never learns, kept", "link|with AI"))
        series["figure3_left"] = {c: R[rc][c]["series"] for c in R[rc] if "moves" in c or c == "no AI"} | {"t": R[rc]["no AI"]["t"]}

    if R["coming_back"]:
        cb = "coming_back"
        add("Results, Coming back", "D before the AI arrives", 0.81, v(cb, "AI coworker never learns, kept", "link|before"))
        add("Results, Coming back", "D with an AI coworker that never learns", 0.05, v(cb, "AI coworker never learns, kept", "link|with AI"))
        changed = ["AI coworker never learns -> starts to learn", "AI coworker never learns -> no longer counts in fit",
                   "AI coworker never learns -> switched off"]
        for c in changed:
            add("Results, Coming back", f"D at the end, {c}", None, v(cb, c))
        add("Results, Coming back", "lowest run after a change (last 1,000 rounds)", 0.05, min(v(cb, c, "link|end|min") for c in changed))
        add("Results, Coming back", "highest run after a change (last 1,000 rounds)", 0.07, max(v(cb, c, "link|end|max") for c in changed))
        add("Results, Coming back", "share of people who are experienced hires, with the AI coworker", 0.86,
            v(cb, "AI coworker never learns -> switched off", "share_experienced"))
        add("Results, Coming back", "share of people who are experienced hires, no AI", 0.39, v(cb, "no AI", "share_experienced"))
        add("Results, Coming back", "novices leaving per round, with the AI coworker", 0.06,
            v(cb, "AI coworker never learns -> switched off", "exit_novice"), 3)
        add("Results, Coming back", "novices leaving per round, no AI", 0.015, v(cb, "no AI", "exit_novice"), 3)
        add("Results, Coming back", "AI coworker that learns from the start", 0.80, v(cb, "AI coworker learns from the start"))
        add("Results, Coming back", "AI assistant never learns, then removed", None, v(cb, "AI assistant never learns -> removed"))
        add("Appendix, Lock-in", "slow AI coworker (0.003), end", 0.06, v(cb, "AI coworker learns at 0.003"))
        add("Appendix, Lock-in", "slow, then 0.03 from round 5,000, end", 0.06,
            v(cb, "AI coworker learns at 0.003 -> 0.03 from round 5,000"))
        base = v(cb, "no AI")
        for l in (0.003, 0.006, 0.01, 0.03):
            c = f"AI coworker learns at {l}"
            add("Appendix, Lock-in", f"learn {l}: lowest run / highest run at the end", None,
                None if v(cb, c) is None else v(cb, c, "link|end|min"))
            add("Appendix, Lock-in", f"learn {l}: highest run at the end (no AI {base:.2f})", None, v(cb, c, "link|end|max"))
        series["figure3_right"] = {c: R[cb][c]["series"] for c in R[cb] if "series" in R[cb][c]} | {"t": R[cb]["no AI"]["t"]}

    if R["workforces"]:
        w = R["workforces"]
        stuck = {"never learns -> learns from 4,000": [], "learns at 0.003 -> 0.03 from 5,000": []}
        tags = sorted({c.split(" | ")[0] for c in w})
        for tag in tags:
            for case in stuck:
                if w[f"{tag} | {case}"]["link|end"] < w[f"{tag} | no AI"]["link|end"] - 0.1:
                    stuck[case].append(tag)
        add("Results, Coming back", "workforces (of nine) where firms do not come back after the AI starts to learn", 1,
            len(stuck["never learns -> learns from 4,000"]), 0)
        add("Appendix, Lock-in", "workforces (of nine) where a slow AI coworker that sped up left firms below no AI", 1,
            len(stuck["learns at 0.003 -> 0.03 from 5,000"]), 0)
        series["workforces_stuck"] = stuck

    if R["other_ais"]:
        o = "other_ais"
        add("Appendix, Other follow-up runs", "AI coworker that loses half of what it learns", 0.51,
            v(o, "30% experienced | AI coworker learns, forgets half"))
        add("Appendix, Other follow-up runs", "handed-on AI assistant that loses half", 0.56,
            v(o, "30% experienced | AI assistant handed on, learns, forgets half"))
        add("Appendix (earlier draft)", "AI assistant that moves with the person and loses half", 0.51,
            v(o, "30% experienced | AI assistant moves with the person, learns, forgets half"))
        add("Table A2", "moves with the person, learns fast (0.3)", 0.83,
            v(o, "30% experienced | AI assistant moves with the person, learns fast (0.3)"))
        for p, vals in (("30", (0.87, 0.92, 0.93)), ("70", (0.24, 0.21, 0.75))):
            for c, pv in zip(["no AI", "AI assistant given the stated culture, moves with the person",
                              "AI assistant given the stated culture, new one for each hire"], vals):
                add("Appendix, AI assistant given the stated culture", f"{p}% experienced: {c}", pv,
                    v(o, f"{p}% experienced | {c}"))

    if R["teams"]:
        add("Appendix, Other follow-up runs", "AI coworkers that never learn, one per team", 0.34, v("teams", "never learns, one per team"))
        add("Appendix, Other follow-up runs", "placed in two teams: those teams", 0.29,
            v("teams", "never learns, placed in two teams", "link_near|end"))
        add("Appendix, Other follow-up runs", "placed in two teams: the other teams", 0.60,
            v("teams", "never learns, placed in two teams", "link_far|end"))
        add("Appendix, Other follow-up runs", "AI coworkers that learn, one per team", 0.87, v("teams", "learns, one per team"))
        add("Appendix, Other follow-up runs", "AI coworkers that learn, placed in two teams", 0.87, v("teams", "learns, placed in two teams"))

    if R["channels"]:
        for wn in ("habits stay open, 30% experienced", "habits settle early, 50% experienced"):
            for c in ("neither", "copying only", "fit only", "both"):
                add("Appendix, Who stays, other tests", f"{wn}: {c}", None, v("channels", f"{wn} | {c}"))

    if R["carryover"]:
        add("Appendix, What carries over", "half carries over: handed on", 0.88, v("carryover", "carryover 0.5 | handed on"))
        add("Appendix, What carries over", "half carries over: moves with the person", 0.72, v("carryover", "carryover 0.5 | moves with the person"))
        add("Appendix, What carries over", "nothing carries over: handed on minus moves with the person", 0.0,
            v("carryover", "carryover 0.0 | handed on") - v("carryover", "carryover 0.0 | moves with the person"), 3)

    if R["novice_start"]:
        n = "novice_start"
        for start, lo, hi in (("stated culture", 0.259, 0.300), ("0.5 in every firm", 0.030, 0.013)):
            add("Appendix, Where novices start", f"no AI, novices at {start}: gap between firms at 1% turnover", lo,
                v(n, f"novices start at {start} | turnover 0.01 | no AI", "pair_gap|end"), 3)
            add("Appendix, Where novices start", f"no AI, novices at {start}: gap between firms at 6% turnover", hi,
                v(n, f"novices start at {start} | turnover 0.06 | no AI", "pair_gap|end"), 3)

    if R["earlier_model"]:
        em = "earlier_model"
        a, bb = "who stays | AI coworker weight in fit 0.0", "who stays | AI coworker weight in fit 1.0"
        add("Results, Who stays", "D when only people count", 0.95, v(em, a))
        add("Results, Who stays", "D when AI coworkers count too", 0.22, v(em, bb))
        add("Results, Who stays", "experienced share when only people count", 0.17, v(em, a, "share_experienced"))
        add("Results, Who stays", "experienced share when AI coworkers count too", 0.64, v(em, bb, "share_experienced"))
        add("Results, Who stays", "experienced hires leaving per round, only people count", 0.087, v(em, a, "exit_experienced"), 3)
        add("Results, Who stays", "novices leaving per round, only people count", 0.018, v(em, a, "exit_novice"), 3)
        add("Results, Who stays", "experienced hires leaving per round, AI coworkers count", 0.024, v(em, bb, "exit_experienced"), 3)
        add("Results, Who stays", "novices leaving per round, AI coworkers count", 0.041, v(em, bb, "exit_novice"), 3)
        for wgt in (0.8, 0.85, 0.9, 0.95):
            c = f"who stays | AI coworker weight in fit {wgt}"
            add("Appendix, Who stays, other tests", f"weight {wgt}: experienced minus novice exit rate", None,
                v(em, c, "exit_experienced") - v(em, c, "exit_novice"), 4)
        add("Model", "earlier model: worst-fitting 5% leave this many times as often as a typical person", None, v(em, "misfit exit | baseline", "ratio"), 1)
        a4 = {("Baseline", 0.3): (0.86, 0.80, 0.85, 0.85), ("Baseline", 0.03): (0.86, 0.63, 0.85, 0.86),
              ("Baseline", 0.003): (0.86, 0.41, 0.73, 0.85),
              ("70% experienced, habits settle early", 0.3): (0.81, 0.79, 0.83, 0.81),
              ("70% experienced, habits settle early", 0.03): (0.81, 0.73, 0.79, 0.80),
              ("70% experienced, habits settle early", 0.003): (0.81, 0.05, 0.09, 0.06)}
        for (world, l), (bef, lowv, aft, end) in a4.items():
            ent = R[em][f"slow learning | {world} | learn {l}"]
            t, s = np.array(ent["t"]), np.array(ent["series"])
            add("Table A4", f"{world}, learn {l}: before AI", bef, s[(t >= 1500) & (t < 2000)].mean())
            add("Table A4", f"{world}, learn {l}: lowest", lowv, s[t >= ARRIVE].min())
            add("Table A4", f"{world}, learn {l}: 1,000 rounds after", aft, s[(t >= 2950) & (t < 3050)].mean())
            add("Table A4", f"{world}, learn {l}: end (last 1,000 rounds)", end, ent["link|end"])
        add("Table A4 note", "habits settle early, AI that never learns", 0.05,
            v(em, "slow learning | 70% experienced, habits settle early | learn 0.0"))

    lines = ["# Paper numbers and reproduced numbers", "",
             "Made by `python3 reproduce.py`. A row is marked when the two differ by more than 0.02",
             "(or by more than 10% for counts and rates). Rows with no paper value are for reference.", "",
             "| Where | What | Paper | Reproduced | |", "| --- | --- | --- | --- | --- |"]
    flagged = 0
    for where, what, paper, got in rows:
        mark = ""
        if paper is not None and got is not None:
            tol = 0.02 if abs(paper) <= 1.5 else 0.1 * abs(paper)
            if paper <= 0.1 and isinstance(paper, float):
                tol = max(0.005, 0.25 * abs(paper))
            if abs(got - paper) > tol + 1e-9:
                mark, flagged = "check", flagged + 1
        lines.append(f"| {where} | {what} | {'' if paper is None else paper} | {'' if got is None else got} | {mark} |")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "series.json"), "w") as f:
        json.dump(clean(series), f)
    summary = {name: {c: {k: val for k, val in e.items() if k not in ("t", "series")} for c, e in d.items()}
               for name, d in R.items() if d}
    with open(os.path.join(OUT, "paper_results.json"), "w") as f:
        json.dump(clean({"rows": rows, "experiments": summary}), f)
    print(f"report: {len(rows)} numbers compared, {flagged} marked 'check'  ->  results/REPORT.md")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    seeds = 3 if "--quick" in sys.argv else 10
    if "--report" not in sys.argv:
        names = args or list(JOBS)
        unknown = [n for n in names if n not in JOBS]
        if unknown:
            sys.exit(f"unknown experiment: {unknown}. Choose from {list(JOBS)}")
        with Pool() as pool:
            for name in names:
                run_experiment(name, seeds, pool)
    report()
