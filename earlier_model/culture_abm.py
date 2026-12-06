"""
Stated vs. enacted culture: a minimal agent-based model.

Question
--------
Organizations describe their cultures differently. Can ordinary hiring alone
make them work alike anyway?

The model
---------
K organizations, n people each.

  S[k]     stated culture of organization k (a number in [0, 1]); fixed.
  e[k, i]  enacted habit of person i in organization k (same scale).

Each round:
  1. Practice  Each person moves a step (alpha) toward the average habit of
               m randomly chosen coworkers, plus a little noise (sigma).
  2. Exit      On average a share tau of people leave. Someone whose habit is
               far from their coworkers' is more likely to go (strength lam).
               With lam = 0, exit is purely random.
  3. Hiring    Each leaver is replaced by
                 - an experienced hire (probability p), who arrives with the
                   habit of a random person at another organization, or
                 - a novice, whose habit equals the stated culture S[k].

Nothing in the model pushes organizations to converge or to differ.

Extension: stated culture can change (off by default)
-----------------------------------------------------
  4. Rewriting  Each round the stated culture moves
                  - toward what people in the organization actually do
                    (rationalization, speed delta), and
                  - back toward the organization's founding identity
                    (identity anchor, strength kappa): the pull to keep a
                    distinctive public identity.
With delta = kappa = 0 the stated culture stays fixed, as in the base model.

Extension: committed novices (off by default)
---------------------------------------------
A share (fixed_share) of novices never update: they start at the stated
culture and keep that habit for as long as they stay. This gives three types
of hire: committed novices, adaptable novices, and experienced hires.

Extension: AI employees (off by default)
----------------------------------------
A share (ai_share) of the seats in every organization is held by AI. Every AI
has the same habit (ai_habit) in every organization, because organizations
deploy the same models. AI never updates and never leaves. People work with
AI like any other coworker: they drift toward it and are judged against it.
Experienced hires are people, so they copy the habit of a person elsewhere.

An organization can also tune its AI to its own stated culture (ai_custom):
0 means the AI is the same everywhere, 1 means it follows the organization's
stated culture exactly, and values in between mix the two. Tuned or not, the
AI still never learns from coworkers.

Two switches separate the two ways AI can affect people:
  ai_influence  how much people imitate AI compared with a human coworker
                (1 = the same, 0 = people never copy AI)
  ai_judged     how much AI counts when a person's fit is judged
                (1 = like a human coworker, 0 = fit is judged against people only)

Extension: AI that learns from coworkers (off by default)
---------------------------------------------------------
Tuning gives the AI the organization's stated rules. Learning gives it what
coworkers actually do. Each round the AI in an organization
  - moves toward the average habit of the people there (speed ai_learn), and
  - is pulled back toward the behaviour it was deployed with (speed ai_forget):
    memory resets and model updates wipe out part of what it picked up.
In the long run the AI's behaviour is a mix: a share ai_learn / (ai_learn +
ai_forget) comes from local coworkers and the rest from its deployed default.
The AI still never leaves.

Extension: habits that settle (off by default)
----------------------------------------------
People adapt less the longer they have worked. A person's step toward
coworkers is multiplied by 0.5 ** (clock / settle_half), so adaptation halves
every settle_half rounds. Two clocks:
  "career"  rounds since the person started working. A novice starts at 0;
            an experienced hire arrives with the career age of the person
            they are copied from, so they arrive already partly settled.
  "tenure"  rounds in the current organization. Every hire starts at 0, so
            newcomers adapt and long-serving people do not.

ai_start switches the AI on at a later round, so it can be introduced into
organizations whose people have already settled. Before that round the AI
seats are ignored: nobody copies them or is judged against them.
A learning AI starts
learning only once it is switched on, so it arrives with its deployed behaviour.
"""

from dataclasses import dataclass

import numpy as np

FOUNDER, NOVICE, EXPERIENCED, COMMITTED, AI = 0, 1, 2, 3, 4


@dataclass
class Params:
    K: int = 20            # number of organizations
    n: int = 30            # people per organization
    alpha: float = 0.10    # practice speed (step toward coworkers per round)
    sigma: float = 0.02    # noise in habits per round
    m: int = 3             # coworkers sampled per round
    tau: float = 0.03      # average share of people leaving per round
    p: float = 0.5         # share of hires who are experienced
    lam: float = 0.0       # how strongly misfit raises the chance of exit
    delta: float = 0.0     # rationalization: stated culture drifts toward practice
    kappa: float = 0.0     # identity anchor: stated culture pulled back to founding
    fixed_share: float = 0.0  # share of novices who never update their habit
    spread: float = 0.45   # stated cultures run from 0.5 - spread to 0.5 + spread
    ai_share: float = 0.0  # share of seats held by AI (same in every organization)
    ai_habit: float = 0.5  # the habit every AI has, in every organization
    ai_custom: float = 0.0 # how far AI is tuned to the org's stated culture (0 to 1)
    ai_influence: float = 1.0  # how much people imitate AI (1 = like a coworker)
    ai_judged: float = 1.0     # how much AI counts when fit is judged
    ai_learn: float = 0.0      # speed at which AI moves toward local people's practice
    ai_forget: float = 0.0     # speed at which AI is pulled back to its deployed behaviour
    ai_start: int = 0          # round at which the AI is switched on
    settle_half: float = 0.0   # rounds for a person's adaptation to halve (0 = never settles)
    settle_clock: str = "career"  # "career" (rounds worked anywhere) or "tenure" (rounds here)
    T: int = 2000          # rounds
    burn: int = 1500       # rounds discarded before averaging
    start: str = "stated"  # "stated": habits start at S[k]; "field": at mean(S)
    pool: str = "members"  # experienced hires copy "members" or "leavers" of other orgs,
                           # or all arrive at the "field_mean" (the average habit elsewhere)
    novice_sd: float = 0.0 # spread of novices' starting habits around the stated culture
    seed: int = 0


def stated_cultures(K, spread=0.45):
    """Evenly spread stated cultures, so every run uses the same field."""
    return np.linspace(0.5 - spread, 0.5 + spread, K)


def run(par: Params, record_series=False):
    rng = np.random.default_rng(par.seed)
    K, n = par.K, par.n
    S0 = stated_cultures(K, par.spread)   # founding stated cultures
    S = S0.copy()                  # current stated cultures
    rows = np.arange(K)[:, None]

    if par.start == "stated":
        e = np.repeat(S[:, None], n, axis=1)
    elif par.start == "field":
        e = np.full((K, n), S0.mean())
    else:
        raise ValueError(par.start)

    origin = np.full((K, n), FOUNDER)
    learns = rng.random((K, n)) >= par.fixed_share   # founders count as novices
    tenure = np.zeros((K, n), dtype=int)
    age = np.zeros((K, n))                   # career age: rounds worked anywhere

    n_ai = int(round(par.ai_share * n))      # AI seats per organization
    is_ai = np.zeros((K, n), dtype=bool)
    is_ai[:, :n_ai] = True
    human = ~is_ai
    e[:, :n_ai] = ((1 - par.ai_custom) * par.ai_habit + par.ai_custom * S)[:, None]
    learns[is_ai] = False
    origin[is_ai] = AI
    n_people = n - n_ai
    # chance that a sampled role model is an AI
    q_ai = (par.ai_influence * n_ai / (par.ai_influence * n_ai + n_people)) if n_ai else 0.0
    judge_w = np.where(is_ai, par.ai_judged, 1.0)
    ai_adapts = bool(n_ai) and (par.ai_learn > 0 or par.ai_forget > 0)

    # running totals, collected after the burn-in
    mean_sum = np.zeros(K)
    human_sum = np.zeros(K)
    ai_sum = np.zeros(K)
    stated_sum = np.zeros(K)
    within_sd_sum = 0.0
    n_avg = 0
    exits = np.zeros(5)          # exits by origin
    person_rounds = np.zeros(5)  # exposure by origin
    hazard_top = 0.0             # mean exit chance of the 5% worst-fitting
    hazard_med = 0.0             # mean exit chance of median-fit people
    series = [] if record_series else None
    series_S = [] if record_series else None

    human_w = human.astype(float)
    series_h = [] if record_series else None

    for t in range(par.T):
        ai_on = t >= par.ai_start
        # 1. practice
        if n_ai == 0 or (ai_on and par.ai_influence == 1.0):
            idx = rng.integers(0, n, size=(K, n, par.m))
        elif not ai_on:
            idx = rng.integers(n_ai, n, size=(K, n, par.m))    # AI not yet in use
        else:
            pick_ai = rng.random((K, n, par.m)) < q_ai
            idx = np.where(pick_ai, rng.integers(0, n_ai, size=(K, n, par.m)),
                           rng.integers(n_ai, n, size=(K, n, par.m)))
        peers = e[rows[:, :, None], idx].mean(axis=2)
        step = par.alpha * (peers - e) + rng.normal(0, par.sigma, size=(K, n))
        if par.settle_half:
            clock = age if par.settle_clock == "career" else tenure
            step = step * 0.5 ** (clock / par.settle_half)     # settled people move less
        if ai_adapts and ai_on:
            # AI moves toward what the people around it do, and is pulled back
            # toward the behaviour it was deployed with
            ai_now = e[:, 0]
            ai_base = (1 - par.ai_custom) * par.ai_habit + par.ai_custom * S
            ai_next = (ai_now + par.ai_learn * (e[:, n_ai:].mean(axis=1) - ai_now)
                       + par.ai_forget * (ai_base - ai_now))
        e = e + learns * step          # committed novices and AI do not move here
        if ai_adapts and ai_on:
            e[:, :n_ai] = ai_next[:, None]
        e = np.clip(e, 0.0, 1.0)

        # 2. exit: misfit = distance from the average of one's coworkers
        jw = judge_w if ai_on else human_w
        others_mean = (((e * jw).sum(axis=1, keepdims=True) - e * jw)
                       / (jw.sum(axis=1, keepdims=True) - jw))
        d = np.abs(e - others_mean)
        w = np.exp(par.lam * d)
        w_people = (w * human).sum(axis=1, keepdims=True) / human.sum(axis=1, keepdims=True)
        prob = np.minimum(1.0, par.tau * w / w_people) * human   # AI never leaves
        leave = rng.random((K, n)) < prob

        if t >= par.burn:
            for o in (FOUNDER, NOVICE, EXPERIENCED, COMMITTED):
                mask = origin == o
                person_rounds[o] += mask.sum()
                exits[o] += (leave & mask).sum()
            flat_d, flat_p = d[human], prob[human]
            hi = flat_d >= np.quantile(flat_d, 0.95)
            lo, up = np.quantile(flat_d, [0.45, 0.55])
            mid = (flat_d >= lo) & (flat_d <= up)
            hazard_top += flat_p[hi].mean()
            hazard_med += flat_p[mid].mean()

        # 3. hiring
        snapshot = e.copy()
        age_snap = age.copy()
        kk, ii = np.nonzero(leave)
        if kk.size:
            experienced = rng.random(kk.size) < par.p
            new_e = S[kk].copy()                        # novices
            new_age = np.zeros(kk.size)                 # novices have not worked before
            if par.novice_sd:
                new_e = np.clip(new_e + rng.normal(0, par.novice_sd, size=kk.size), 0.0, 1.0)
            if experienced.any():
                k_exp = kk[experienced]
                if par.pool == "leavers":
                    # copy the habit of someone who just left another org
                    vals = np.empty(k_exp.size)
                    ages = np.empty(k_exp.size)
                    for j, k in enumerate(k_exp):
                        cand = np.nonzero(kk != k)[0]
                        if cand.size:
                            c = rng.choice(cand)
                            src = (kk[c], ii[c])
                        else:
                            ko = (k + rng.integers(1, K)) % K
                            src = (ko, rng.integers(n_ai, n))
                        vals[j], ages[j] = snapshot[src], age_snap[src]
                    new_e[experienced] = vals
                    new_age[experienced] = ages
                elif par.pool == "field_mean":
                    # every experienced hire arrives with the average habit of
                    # people in all other organizations
                    org_sums = snapshot[:, n_ai:].sum(axis=1)
                    new_e[experienced] = ((org_sums.sum() - org_sums[k_exp])
                                          / ((K - 1) * n_people))
                    new_age[experienced] = age_snap[:, n_ai:].mean()
                else:
                    other = (k_exp + rng.integers(1, K, size=k_exp.size)) % K
                    who = rng.integers(n_ai, n, size=k_exp.size)   # a person, not an AI
                    new_e[experienced] = snapshot[other, who]
                    new_age[experienced] = age_snap[other, who]
            committed = ~experienced & (rng.random(kk.size) < par.fixed_share)
            e[kk, ii] = new_e
            learns[kk, ii] = ~committed
            origin[kk, ii] = np.where(experienced, EXPERIENCED,
                                      np.where(committed, COMMITTED, NOVICE))
            tenure[kk, ii] = 0
            age[kk, ii] = new_age
        tenure += 1
        age += 1

        # 4. rewriting the stated culture (extension)
        if par.delta or par.kappa:
            S = S + par.delta * (e.mean(axis=1) - S) + par.kappa * (S0 - S)
            S = np.clip(S, 0.0, 1.0)
            if not ai_adapts:
                e[:, :n_ai] = ((1 - par.ai_custom) * par.ai_habit + par.ai_custom * S)[:, None]

        if t >= par.burn:
            mean_sum += e.mean(axis=1)
            human_sum += e[:, n_ai:].mean(axis=1)
            if n_ai:
                ai_sum += e[:, 0]
            stated_sum += S
            within_sd_sum += e.std(axis=1).mean()
            n_avg += 1
        if record_series:
            series.append(e.mean(axis=1).copy())
            series_S.append(S.copy())
            series_h.append(e[:, n_ai:].mean(axis=1))

    m_k = mean_sum / n_avg
    S_now = stated_sum / n_avg
    Sc = S0 - S0.mean()
    slope = float(np.dot(m_k - m_k.mean(), Sc) / np.dot(Sc, Sc))
    stated_link = float(np.dot(S_now - S_now.mean(), Sc) / np.dot(Sc, Sc))
    h_k = human_sum / n_avg
    human_link = float(np.dot(h_k - h_k.mean(), Sc) / np.dot(Sc, Sc))
    with np.errstate(divide="ignore", invalid="ignore"):
        hz = exits / person_rounds
    out = {
        "S": S0,
        "S_now": S_now,
        "m_k": m_k,
        # slope of practice on founding stated culture across organizations:
        # 1 = every organization works the way it first said; 0 = all work alike
        "slope": slope,
        # slope of current stated culture on founding stated culture:
        # 1 = stated cultures as distinct as at founding; 0 = all say the same
        "stated_link": stated_link,
        # the same two measures for people only (AI seats left out)
        "human_m_k": h_k,
        "human_link": human_link,
        "human_level": float(h_k.mean()),
        "human_gap": float(np.abs(S_now - h_k).mean()),
        # how different the AI's behaviour is across organizations (same scale)
        "ai_link": (float(np.dot(ai_sum / n_avg - (ai_sum / n_avg).mean(), Sc) / np.dot(Sc, Sc))
                    if n_ai else float("nan")),
        "var_ratio": float(m_k.var() / S0.var()),
        "mean_gap": float(np.abs(S_now - m_k).mean()),
        "within_sd": within_sd_sum / n_avg,
        "hazard_novice": float(hz[NOVICE]),
        "hazard_experienced": float(hz[EXPERIENCED]),
        "hazard_committed": float(hz[COMMITTED]),
        "share_committed": float(person_rounds[COMMITTED] / person_rounds.sum()),
        "share_experienced": float(person_rounds[EXPERIENCED] / person_rounds[:4].sum()),
        "misfit_hazard_ratio": hazard_top / hazard_med if hazard_med else np.nan,
    }
    if record_series:
        out["series"] = np.array(series)
        out["series_S"] = np.array(series_S)
        # how different people's practice is across organizations, round by round
        H = np.array(series_h)
        out["series_people_link"] = ((H - H.mean(axis=1, keepdims=True)) @ Sc) / np.dot(Sc, Sc)
    return out


def predicted_stated_link(p, delta, kappa, K=20):
    """Paper prediction with random exit: share of stated distinctiveness kept."""
    shrink = (1 - p) / (1 + p / (K - 1))
    return kappa / (kappa + delta * (1 - shrink))


def predicted_link_three_types(p, fixed_share, alpha, tau):
    """Paper prediction with random exit and committed novices (large K)."""
    f = (1 - p) * fixed_share            # committed novices among hires
    q = (1 - p) * (1 - fixed_share)      # adaptable novices among hires
    return f + ((1 - f) * alpha * f + tau * q) / (alpha * f + tau)


def predicted_with_ai(p, ai_share, ai_habit, alpha, tau, S_mean=0.5, custom=0.0):
    """Paper prediction with random exit and AI seats (large K), people only.

    Returns (link between stated culture and people's practice,
             average practice of people across organizations)."""
    pull = alpha * ai_share
    link = (pull * custom + tau * (1 - p)) / (pull + tau)
    denom = pull + tau * (1 - p)
    level = (pull * ai_habit + tau * (1 - p) * S_mean) / denom if denom else np.nan
    return link, level


def predicted_with_learning_ai(p, ai_share, alpha, tau, ai_learn, ai_forget, custom=0.0):
    """Paper prediction with random exit and AI that learns from coworkers
    (large K), people only: link between stated culture and people's practice.

    g is the share of the AI's behaviour that comes from local coworkers."""
    g = ai_learn / (ai_learn + ai_forget) if (ai_learn + ai_forget) else 0.0
    pull = alpha * ai_share * (1 - g)
    return (pull * custom + tau * (1 - p)) / (pull + tau)


def predicted_means(S, p):
    """Paper prediction without misfit exit (lam = 0), exact for finite K."""
    K = len(S)
    shrink = (1 - p) / (1 + p / (K - 1))
    return S.mean() + shrink * (S - S.mean()), shrink


if __name__ == "__main__":
    for p in (0.0, 0.3, 0.7):
        r = run(Params(p=p))
        _, shrink = predicted_means(r["S"], p)
        print(f"p={p:.1f}  slope: simulated {r['slope']:.3f}  predicted {shrink:.3f}"
              f"   mean gap {r['mean_gap']:.3f}")
