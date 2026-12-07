"""
The model behind "The Iron Cage Gets an Assistant: AI and Enacted Isomorphism".

K firms, n seats each. Every firm k has a stated culture S_k that never moves.
Every person has one enacted habit e on the same 0-1 scale. Each round:

  1. practice   every person moves a share alpha of the way toward the average
                habit of m colleagues picked at random, plus noise
  2. exit       people leave with a chance that rises with their distance from
                everyone else in the firm (lam = 0 gives random exit)
  3. hiring     every leaver is replaced. A share p of hires are experienced:
                they arrive with the habit of a random person at another firm.
                The rest are novices, who start at the firm's stated culture.

Two kinds of AI
---------------
AI coworker   holds a seat (cw_share of the seats in every firm). People can
              pick it as a colleague (cw_copied) and it counts when fit is
              judged (cw_judged). All AI coworkers in a firm share one memory.
              A learning coworker moves toward the firm's average at cw_learn.

AI assistant  one per person, no seat. Each colleague a person looks at is
              replaced by their own assistant with probability pa_rely. A
              learning assistant moves toward its owner's habit at pa_learn.
              pa_handover says who keeps it when the owner leaves:
                "inherited"  handed on: the newcomer takes it over as it is
                "portable"   moves with the person: an experienced hire brings
                             theirs, a novice gets a new one
                "fresh"      the firm issues a new one to every hire
              pa_base is what a new assistant starts with: "default" (a0, the
              same everywhere) or "stated" (the firm's stated culture).

Both kinds can also forget (cw_forget, pa_forget): each round they move back
toward what they started with.

Other switches
--------------
settle_half       habits settle early: a person's practice speed halves every
                  settle_half rounds of working life (0 = never settles)
novice_alignment  where novices start: 1 = the firm's stated culture,
                  0 = the middle of the scale (0.5) in every firm
carryover         share of an adjustment toward the AI assistant that carries
                  into work with colleagues (1 = one habit for both)
switch_at/_to     a change of policy part-way through a run, for example
                  {"pa_handover": "inherited"} or {"cw_learn": 0.03}
team_size, mix    fixed teams inside firms (off by default)

Outputs (people only; AI is never counted)
------------------------------------------
link   D: slope of firms' average habit on their stated culture
gap    G: spread of firms' average habits over the spread of stated cultures
corr   correlation between firms' average habits and stated cultures
pair_gap, within_sd, exit_share, pa_link, cw_link as time series, plus
share_experienced, exit_novice, exit_experienced and misfit_ratio (how many
times as often the worst-fitting 5% leave as people in the middle) over the
rounds from stat_from to the end (default: the last 1,000 rounds).

With default settings this file gives the same numbers, seed for seed, as the
version used for the first runs in the paper.
"""

from dataclasses import dataclass, replace

import numpy as np


@dataclass
class Params:
    K: int = 20
    n: int = 30
    alpha: float = 0.10
    sigma: float = 0.02
    m: int = 3
    tau: float = 0.03
    p: float = 0.3
    lam: float = 10.0
    spread: float = 0.45
    a0: float = 0.5              # the behaviour every AI is deployed with
    settle_half: float = 0.0     # rounds of working life for adaptation to halve (0 = never)
    # AI coworkers
    cw_share: float = 0.0
    cw_learn: float = 0.0
    cw_forget: float = 0.0
    cw_start: int = 0
    cw_copied: float = 1.0       # 1 = people can pick an AI coworker as a colleague, 0 = they cannot
    cw_judged: float = 1.0       # weight of an AI coworker when a person's fit is judged
    # AI assistants
    pa_rely: float = 0.0         # 0 = nobody has an assistant
    pa_base: str = "default"
    pa_learn: float = 0.0
    pa_forget: float = 0.0
    pa_handover: str = "portable"
    pa_start: int = 0
    carryover: float = 1.0       # share of an AI-induced adjustment used with colleagues
    novice_alignment: float = 1.0  # position between the middle of the scale and the stated culture
    # teams
    team_size: int = 0
    mix: float = 1.0
    cw_layout: str = "spread"    # "spread" or "clustered"
    T: int = 5000
    every: int = 10              # record every this many rounds
    switch_at: int = 0           # round at which the settings in switch_to take over
    switch_to: dict = None       # e.g. {"cw_learn": 0.03}; None = no change
    stat_from: int = -1          # first round counted in the workforce statistics (-1 = T - 1000)
    seed: int = 0


FOUNDER, NOVICE, EXPERIENCED = 0, 1, 2


def team_layout(n, n_ai, team_size, layout):
    """Team of every seat. AI coworkers hold the first n_ai seats."""
    n_teams = n // team_size
    if layout == "spread":
        ai_team = [j % n_teams for j in range(n_ai)]
    else:
        per = team_size // 2 + 1                  # AI coworkers per team when clustered
        ai_team = [j // per for j in range(n_ai)]
    counts = np.bincount(ai_team, minlength=n_teams) if n_ai else np.zeros(n_teams, dtype=int)
    people_team = []
    for tm in range(n_teams):
        people_team += [tm] * (team_size - counts[tm])
    team = np.array(list(ai_team) + people_team)
    return team, counts


def run(par: Params):
    rng = np.random.default_rng(par.seed)
    K, n = par.K, par.n
    S = np.linspace(0.5 - par.spread, 0.5 + par.spread, K)
    Sc = S - S.mean()
    rows = np.arange(K)[:, None]

    n_ai = int(round(par.cw_share * n))
    human = np.zeros((K, n), dtype=bool)
    human[:, n_ai:] = True
    human_w = human.astype(float)

    e = np.repeat(S[:, None], n, axis=1)
    e[:, :n_ai] = par.a0
    age = np.zeros((K, n))
    origin = np.full((K, n), FOUNDER)
    # what a newly issued assistant starts with in each firm
    firm_base = np.full((K, n), par.a0) if par.pa_base == "default" else np.repeat(S[:, None], n, axis=1)
    pa_base = firm_base.copy()                       # what each assistant is pulled back to
    b = firm_base.copy()                             # assistants' behaviour
    has_pa = par.pa_rely > 0
    pa_adapts = has_pa and (par.pa_learn > 0 or par.pa_forget > 0)
    cw_adapts = bool(n_ai) and (par.cw_learn > 0 or par.cw_forget > 0)

    teams = par.team_size > 0 and par.mix < 1.0
    near = np.ones(n, dtype=bool)                    # people whose team has an AI coworker
    if par.team_size > 0:
        team, counts = team_layout(n, n_ai, par.team_size, par.cw_layout)
        near = counts[team] > 0
        L = par.team_size
        cand = {True: np.zeros((n, L), dtype=int), False: np.zeros((n, L), dtype=int)}
        size = {True: np.ones(n), False: np.ones(n)}
        for j in range(n):
            mates = [s for s in range(n) if team[s] == team[j]]
            for on in (True, False):
                lst = mates if on else [s for s in mates if s >= n_ai]
                lst = lst or [j]
                cand[on][j, :len(lst)] = lst
                size[on][j] = len(lst)
    near_people = near[n_ai:]
    split = par.team_size > 0 and n_ai > 0 and (~near_people).any()

    out = {k: [] for k in ("t", "link", "gap", "corr", "within_sd", "pa_link", "cw_link",
                           "link_near", "link_far", "pair_gap", "exit_share")}

    def slope(x):
        return float(np.dot(x - x.mean(), Sc) / np.dot(Sc, Sc))

    if not (0 <= par.carryover <= 1 and 0 <= par.novice_alignment <= 1):
        raise ValueError("carryover and novice_alignment must both lie in [0, 1]")
    firm_pairs = np.triu_indices(K, 1)
    novice_start = S if par.novice_alignment == 1 else 0.5 + par.novice_alignment * (S - 0.5)
    # a separate AI-facing habit is needed only when carryover is partial
    assisted = None
    stat_from = par.T - 1000 if par.stat_from < 0 else par.stat_from
    exits = np.zeros(3)
    person_rounds = np.zeros(3)
    top_sum = mid_sum = 0.0             # exit chance of the worst-fitting 5% and of people in the middle

    for t in range(par.T):
        if par.switch_to and t == par.switch_at:
            par = replace(par, **par.switch_to, switch_to=None)
            pa_adapts = has_pa and (par.pa_learn > 0 or par.pa_forget > 0)
            cw_adapts = bool(n_ai) and (par.cw_learn > 0 or par.cw_forget > 0)
        cw_on = bool(n_ai) and t >= par.cw_start
        pa_on = has_pa and t >= par.pa_start
        copied = cw_on and par.cw_copied > 0
        lo = 0 if (copied or n_ai == 0) else n_ai

        if pa_on and par.carryover < 1 and assisted is None:
            assisted = e.copy()
        # 1. practice
        idx = rng.integers(lo, n, size=(K, n, par.m))
        if teams:
            u = rng.random((K, n, par.m))
            pick = (u * size[copied][None, :, None]).astype(int)
            idx_team = cand[copied][np.arange(n)[None, :, None], pick]
            idx = np.where(rng.random((K, n, par.m)) < par.mix, idx, idx_team)
        vals = e[rows[:, :, None], idx]
        from_people = vals
        if pa_on:
            use_pa = rng.random((K, n, par.m)) < par.pa_rely
            vals = np.where(use_pa, b[:, :, None], vals)
        peers = vals.mean(axis=2)
        noise = rng.normal(0, par.sigma, size=(K, n))
        if assisted is None:
            step = par.alpha * (peers - e) + noise
        else:
            # The owner follows the assistant fully on assisted tasks. With colleagues
            # only the share `carryover` of that adjustment is used. Fit is judged on e.
            assisted_step = par.alpha * (peers - assisted) + noise
            ai_target = e + par.carryover * (b - e)
            targets = np.where(use_pa, ai_target[:, :, None], from_people)
            step = par.alpha * (targets.mean(axis=2) - e) + noise
            if par.settle_half:
                assisted_step = assisted_step * 0.5 ** (age / par.settle_half)
        if par.settle_half:
            step = step * 0.5 ** (age / par.settle_half)
        if cw_adapts and cw_on:
            ai_now = e[:, 0]
            ai_next = (ai_now + par.cw_learn * (e[:, n_ai:].mean(axis=1) - ai_now)
                       + par.cw_forget * (par.a0 - ai_now))
        if pa_adapts and pa_on:
            owner = e if assisted is None else assisted
            b = b + par.pa_learn * (owner - b) + par.pa_forget * (pa_base - b)
        if assisted is not None:
            assisted = np.clip(assisted + human * assisted_step, 0.0, 1.0)
        e = e + human * step
        if cw_adapts and cw_on:
            e[:, :n_ai] = ai_next[:, None]
        e = np.clip(e, 0.0, 1.0)

        # 2. exit
        if cw_on and par.cw_judged == 1.0:
            jw = np.ones((K, n))
        elif cw_on and par.cw_judged > 0:
            jw = human_w + (1.0 - human_w) * par.cw_judged
        else:
            jw = human_w
        others = ((e * jw).sum(axis=1, keepdims=True) - e * jw) / (jw.sum(axis=1, keepdims=True) - jw)
        w = np.exp(par.lam * np.abs(e - others))
        w_people = (w * human).sum(axis=1, keepdims=True) / human.sum(axis=1, keepdims=True)
        leave = rng.random((K, n)) < np.minimum(1.0, par.tau * w / w_people) * human

        if t >= stat_from:
            for o in (FOUNDER, NOVICE, EXPERIENCED):
                mask = human & (origin == o)
                person_rounds[o] += mask.sum()
                exits[o] += (leave & mask).sum()
            d_h = np.abs(e - others)[human]
            p_h = np.minimum(1.0, par.tau * w / w_people)[human]
            q45, q55, q95 = np.quantile(d_h, [0.45, 0.55, 0.95])
            top_sum += p_h[d_h >= q95].mean()
            mid_sum += p_h[(d_h >= q45) & (d_h <= q55)].mean()

        # 3. hiring
        kk, ii = np.nonzero(leave)
        if kk.size:
            snap, age_snap = e.copy(), age.copy()
            b_snap, base_snap = b.copy(), pa_base.copy()
            experienced = rng.random(kk.size) < par.p
            new_e, new_age = novice_start[kk].copy(), np.zeros(kk.size)
            if experienced.any():
                k_exp = kk[experienced]
                other = (k_exp + rng.integers(1, K, size=k_exp.size)) % K
                who = rng.integers(n_ai, n, size=k_exp.size)
                new_e[experienced] = snap[other, who]
                new_age[experienced] = age_snap[other, who]
            if assisted is not None:
                new_assisted = novice_start[kk].copy()
                if experienced.any():
                    new_assisted[experienced] = assisted[other, who]
                assisted[kk, ii] = new_assisted
            e[kk, ii] = new_e
            age[kk, ii] = new_age
            origin[kk, ii] = np.where(experienced, EXPERIENCED, NOVICE)
            if pa_on and par.pa_handover != "inherited":
                new_b, new_base = firm_base[kk, ii].copy(), firm_base[kk, ii].copy()
                if par.pa_handover == "portable" and experienced.any():
                    # an experienced hire brings their own assistant along
                    new_b[experienced] = b_snap[other, who]
                    new_base[experienced] = base_snap[other, who]
                b[kk, ii] = new_b
                pa_base[kk, ii] = new_base
        age += 1

        if t % par.every == 0:
            people = e[:, n_ai:]
            firm_means = people.mean(axis=1)
            sd = firm_means.std()
            out["t"].append(t)
            out["link"].append(slope(firm_means))
            out["gap"].append(float(sd / S.std()))
            out["corr"].append(float(np.corrcoef(firm_means, S)[0, 1]) if sd > 0 else 0.0)
            out["pair_gap"].append(float(np.abs(firm_means[firm_pairs[0]] - firm_means[firm_pairs[1]]).mean()))
            out["exit_share"].append(float(leave[:, n_ai:].mean()))
            out["within_sd"].append(float(people.std(axis=1).mean()))
            out["pa_link"].append(slope(b[:, n_ai:].mean(axis=1)) if pa_on else np.nan)
            out["cw_link"].append(slope(e[:, 0]) if cw_on else np.nan)
            if split:
                out["link_near"].append(slope(people[:, near_people].mean(axis=1)))
                out["link_far"].append(slope(people[:, ~near_people].mean(axis=1)))
    res = {k: np.array(v) for k, v in out.items() if len(v)}
    rounds = person_rounds.sum()
    res["share_experienced"] = float(person_rounds[EXPERIENCED] / rounds) if rounds else float("nan")
    res["exit_novice"] = float(exits[NOVICE] / person_rounds[NOVICE]) if person_rounds[NOVICE] else float("nan")
    res["exit_experienced"] = (float(exits[EXPERIENCED] / person_rounds[EXPERIENCED])
                               if person_rounds[EXPERIENCED] else float("nan"))
    res["misfit_ratio"] = float(top_sum / mid_sum) if mid_sum else float("nan")
    return res
