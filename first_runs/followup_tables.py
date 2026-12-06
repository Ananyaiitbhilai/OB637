"""
Prints the tables for the follow-up study from results_assistants.json and
results_teams.json.  Run:  python3 followup_tables.py
"""

import collections
import json

import numpy as np

A = json.load(open("results_assistants.json"))
runs = collections.defaultdict(list)
for r in A["runs"]:
    runs[(r["behaviour"], r["ownership"], r["coworker"], r["p"], r["h"])].append(r)


def val(key, behaviour, own, cw, p, h):
    v = [r[key] for r in runs[(behaviour, own, cw, p, h)] if r[key] is not None]
    return float(np.mean(v)) if v else float("nan")


for p in A["p_values"]:
    for h in A["half_lives"]:
        print(f"\n=== human hires {int(p * 100)}% experienced, habits {'stay open' if h == 0 else 'settle'} ===")
        print(f"{'assistant':34s}{'owner':10s} | assistants only: differ  spread-in-firm  asst-local |"
              f" then coworker: none  never-learns  learns")
        for behaviour, own in map(tuple, A["assistants"]):
            a = val("link|assistants only", behaviour, own, "none", p, h)
            sd = val("within_sd|assistants only", behaviour, own, "none", p, h)
            pl = val("pa_link|assistants only", behaviour, own, "none", p, h)
            ends = [val("link|end", behaviour, own, cw, p, h) for cw in A["coworkers"]]
            print(f"{behaviour:34s}{own:10s} | {a:22.2f}  {sd:14.3f}  {pl:10.2f} |"
                  f" {ends[0]:19.2f}  {ends[1]:12.2f}  {ends[2]:6.2f}")

Tm = json.load(open("results_teams.json"))
tr = collections.defaultdict(list)
for r in Tm["runs"]:
    tr[(r["coworker"], r["layout"], r["mix"], r["h"])].append(r)


def tv(key, cw, layout, mix, h):
    v = [r[key] for r in tr[(cw, layout, mix, h)] if key in r]
    return float(np.mean(v)) if v else float("nan")


def halfway(cw, layout, mix, h, key="link"):
    m = np.mean([r[key] for r in tr[(cw, layout, mix, h)]], axis=0)
    t = np.arange(len(m)) * Tm["every"] - Tm["cw_start"]
    before = m[(t >= -300) & (t < 0)].mean()
    low = m[t >= 0].min()
    hit = t[(t >= 0) & (m <= (before + low) / 2)]
    return (int(hit[0]) if hit.size else None), float(low)


for h in Tm["half_lives"]:
    print(f"\n=== teams, habits {'stay open' if h == 0 else 'settle'} (30% experienced hires) ===")
    print(f"{'coworker':22s}{'layout':11s}{'mix':>5s} | before   end   spread-in-firm | near-AI teams  other teams | lowest  halfway(rounds)")
    for cw in Tm["coworkers"]:
        for layout in Tm["layouts"]:
            if cw == "none" and layout == "clustered":
                continue
            for mix in Tm["mixes"]:
                hw, low = halfway(cw, layout, mix, h)
                print(f"{cw:22s}{layout:11s}{mix:5.2f} | {tv('link|before', cw, layout, mix, h):6.2f}  "
                      f"{tv('link|end', cw, layout, mix, h):5.2f}  {tv('within_sd|end', cw, layout, mix, h):13.3f}  | "
                      f"{tv('link_near|end', cw, layout, mix, h):12.2f}  {tv('link_far|end', cw, layout, mix, h):11.2f} | "
                      f"{low:6.2f}  {hw}")
