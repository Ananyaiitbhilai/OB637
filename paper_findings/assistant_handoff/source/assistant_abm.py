"""
Follow-up study: personal AI assistants, AI coworkers, and fixed teams.

This is a separate model file so the paper's model (culture_abm.py) stays as
it is. The rules for people are the same: practice, misfit exit, hiring,
habits that settle over a working life.

Two kinds of AI
---------------
AI coworker   holds a seat in the firm (as in the paper's model). Everyone can
              pick it as a colleague and fit is judged against it. All AI
              coworkers in one firm share one behaviour, so they share one
              memory. A learning coworker learns from the firm's average.

Personal      every person has their own. It holds no seat. Only its owner
assistant     learns from it: each colleague a person looks at is replaced by
              their own assistant with probability pa_rely. A learning
              assistant learns from its owner only, so its memory is personal.
              pa_base      what a new assistant starts with: "default" (the
                           same everywhere) or "stated" (the firm's stated
                           culture)
              pa_learn     speed at which it moves toward its owner's habit
              pa_forget    speed at which it is pulled back to what it started
                           with
              pa_handover  who owns the assistant:
                           "portable"   the person. It leaves with them, and an
                                        experienced hire arrives with their
                                        assistant and what it learned at the
                                        other firm. Novices get a new one.
                           "fresh"      the firm, which wipes it. Every hire
                                        gets a new assistant.
                           "inherited"  the firm, which keeps it. The
                                        replacement takes over the leaver's
                                        assistant with what it learned.

Assistants arrive at round pa_start and coworkers at round cw_start, so
coworkers can be added to firms that already use assistants.

A change of policy part-way through a run: at round switch_at the settings in
switch_to replace the current ones (for example {"cw_learn": 0.03} makes a
coworker that never learned start learning, and {"pa_rely": 0.0} takes the
assistants away). Off by default.

Fixed teams (off by default)
----------------------------
With team_size > 0 each firm is split into teams. A colleague is drawn from
the person's own team with probability 1 - mix and from the whole firm with
probability mix. AI coworkers are either spread one per team or clustered in a
few teams. Seats keep their team, so a replacement joins the leaver's team.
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
    # personal assistants
    pa_rely: float = 0.0         # 0 = nobody has an assistant
    pa_base: str = "default"
    pa_learn: float = 0.0
    pa_forget: float = 0.0
    pa_handover: str = "portable"
    pa_start: int = 0
    # teams
    team_size: int = 0
    mix: float = 1.0
    cw_layout: str = "spread"    # "spread" or "clustered"
    T: int = 5000
    every: int = 10              # record every this many rounds
    switch_at: int = 0           # round at which the settings in switch_to take over
    switch_to: dict = None       # e.g. {"cw_learn": 0.03}; None = no change
    seed: int = 0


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

    out = {k: [] for k in ("t", "link", "within_sd", "pa_link", "cw_link", "link_near", "link_far")}

    def slope(x):
        return float(np.dot(x - x.mean(), Sc) / np.dot(Sc, Sc))

    for t in range(par.T):
        if par.switch_to and t == par.switch_at:
            par = replace(par, **par.switch_to, switch_to=None)
            pa_adapts = has_pa and (par.pa_learn > 0 or par.pa_forget > 0)
            cw_adapts = bool(n_ai) and (par.cw_learn > 0 or par.cw_forget > 0)
        cw_on = bool(n_ai) and t >= par.cw_start
        pa_on = has_pa and t >= par.pa_start
        lo = 0 if (cw_on or n_ai == 0) else n_ai

        # 1. practice
        idx = rng.integers(lo, n, size=(K, n, par.m))
        if teams:
            u = rng.random((K, n, par.m))
            pick = (u * size[cw_on][None, :, None]).astype(int)
            idx_team = cand[cw_on][np.arange(n)[None, :, None], pick]
            idx = np.where(rng.random((K, n, par.m)) < par.mix, idx, idx_team)
        vals = e[rows[:, :, None], idx]
        if pa_on:
            use_pa = rng.random((K, n, par.m)) < par.pa_rely
            vals = np.where(use_pa, b[:, :, None], vals)
        peers = vals.mean(axis=2)
        step = par.alpha * (peers - e) + rng.normal(0, par.sigma, size=(K, n))
        if par.settle_half:
            step = step * 0.5 ** (age / par.settle_half)
        if cw_adapts and cw_on:
            ai_now = e[:, 0]
            ai_next = (ai_now + par.cw_learn * (e[:, n_ai:].mean(axis=1) - ai_now)
                       + par.cw_forget * (par.a0 - ai_now))
        if pa_adapts and pa_on:
            b = b + par.pa_learn * (e - b) + par.pa_forget * (pa_base - b)
        e = e + human * step
        if cw_adapts and cw_on:
            e[:, :n_ai] = ai_next[:, None]
        e = np.clip(e, 0.0, 1.0)

        # 2. exit
        jw = np.ones((K, n)) if cw_on else human_w
        others = ((e * jw).sum(axis=1, keepdims=True) - e * jw) / (jw.sum(axis=1, keepdims=True) - jw)
        w = np.exp(par.lam * np.abs(e - others))
        w_people = (w * human).sum(axis=1, keepdims=True) / human.sum(axis=1, keepdims=True)
        leave = rng.random((K, n)) < np.minimum(1.0, par.tau * w / w_people) * human

        # 3. hiring
        kk, ii = np.nonzero(leave)
        if kk.size:
            snap, age_snap = e.copy(), age.copy()
            b_snap, base_snap = b.copy(), pa_base.copy()
            experienced = rng.random(kk.size) < par.p
            new_e, new_age = S[kk].copy(), np.zeros(kk.size)
            if experienced.any():
                k_exp = kk[experienced]
                other = (k_exp + rng.integers(1, K, size=k_exp.size)) % K
                who = rng.integers(n_ai, n, size=k_exp.size)
                new_e[experienced] = snap[other, who]
                new_age[experienced] = age_snap[other, who]
            e[kk, ii] = new_e
            age[kk, ii] = new_age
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
            out["t"].append(t)
            out["link"].append(slope(people.mean(axis=1)))
            out["within_sd"].append(float(people.std(axis=1).mean()))
            out["pa_link"].append(slope(b[:, n_ai:].mean(axis=1)) if pa_on else np.nan)
            out["cw_link"].append(slope(e[:, 0]) if cw_on else np.nan)
            if split:
                out["link_near"].append(slope(people[:, near_people].mean(axis=1)))
                out["link_far"].append(slope(people[:, ~near_people].mean(axis=1)))
    return {k: np.array(v) for k, v in out.items() if len(v)}
