"""
Sanity checks of the model: cases where the right answer is known in advance.

    python3 tests/check_sanity.py        (about two minutes)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from assistant_abm import Params, run   # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'}  {name}  {detail}")


def end(r, key="link", last=1000):
    return float(r[key][r["t"] >= r["t"][-1] - last].mean())


AI = dict(cw_start=2000, pa_start=2000)

# 1. No noise, no experienced hires, no AI: every firm stays exactly where it says.
r = run(Params(sigma=0.0, p=0.0, T=1500))
check("no noise, novices only, no AI: D = 1 and G = 1", abs(end(r) - 1) < 1e-9 and abs(end(r, "gap") - 1) < 1e-9,
      f"D {end(r):.6f}, G {end(r, 'gap'):.6f}")

# 2. An AI assistant given the stated culture cannot move anyone in that world either.
r = run(Params(sigma=0.0, p=0.0, T=3000, pa_rely=0.2, pa_base="stated", **AI))
check("same world with an AI assistant given the stated culture: D = 1", abs(end(r) - 1) < 1e-9, f"D {end(r):.6f}")

# 3. Before the AI arrives, a run with AI is identical to the run without it.
a, b = run(Params(T=2600, seed=4)), run(Params(T=2600, seed=4, pa_rely=0.2, pa_learn=0.03, **AI))
pre = a["t"] < 2000
check("identical to the no-AI run until the AI arrives", np.array_equal(a["link"][pre], b["link"][pre]) and
      not np.array_equal(a["link"][~pre], b["link"][~pre]))

# 4. If the AI assistant never learns, who keeps it cannot matter.
runs = [run(Params(T=3000, seed=2, pa_rely=0.2, pa_handover=h, **AI))["link"] for h in ("inherited", "portable", "fresh")]
check("AI assistant never learns: the three ownership rules give the same run",
      np.array_equal(runs[0], runs[1]) and np.array_equal(runs[1], runs[2]))

# 5. People leave at the stated turnover rate, with and without misfit exit.
for lam in (0.0, 10.0, 20.0):
    r = run(Params(T=3000, lam=lam, seed=1))
    rate = float(r["exit_share"][r["t"] >= 1000].mean())
    check(f"turnover is 3% a round (misfit exit {lam:g})", abs(rate - 0.03) < 0.003, f"{rate:.4f}")

# 6. The scale is symmetric, so a default of 0.2 and a default of 0.8 must give the same D.
lo = np.mean([end(run(Params(a0=0.2, cw_share=0.2, seed=s, **AI))) for s in range(3)])
hi = np.mean([end(run(Params(a0=0.8, cw_share=0.2, seed=s, **AI))) for s in range(3)])
check("AI default at 0.2 and at 0.8 give the same D", abs(lo - hi) < 0.03, f"{lo:.3f} and {hi:.3f}")

# 7. More exposure to an AI that never learns means less difference.
d = [np.mean([end(run(Params(pa_rely=q, seed=s, **AI))) for s in range(2)]) for q in (0.0, 0.1, 0.2, 0.4)]
check("D falls as exposure to a never-learning AI rises", all(d[i] > d[i + 1] for i in range(3)),
      " > ".join(f"{x:.2f}" for x in d))

# 8. Faster learning means more difference kept, for an AI assistant that moves with the person.
d = [np.mean([end(run(Params(pa_rely=0.2, pa_learn=l, seed=s, **AI))) for s in range(2)]) for l in (0.0, 0.01, 0.03, 0.1, 0.3)]
check("D rises with the learning speed of an AI assistant that moves with the person",
      all(d[i] < d[i + 1] for i in range(4)), " < ".join(f"{x:.2f}" for x in d))

# 9. Equation 6 with random exit.
for l, kept in ((0.0, False), (0.03, False), (0.03, True)):
    g = (1.0 if l > 0 else 0.0) if kept else (l / (l + 0.03) if l > 0 else 0.0)
    pred = 0.03 * 0.7 / (0.10 * 0.2 * (1 - g) + 0.03)
    rule = "inherited" if kept else "portable"
    sim = np.mean([end(run(Params(lam=0.0, pa_rely=0.2, pa_learn=l, pa_handover=rule, T=4000, seed=s)), last=1500) for s in range(4)])
    check(f"equation 6, learning speed {l}, {'handed on' if kept else 'moves with the person'}",
          abs(sim - pred) < 0.015, f"simulated {sim:.3f}, predicted {pred:.3f}")

# 10. Habits and outcomes stay in range.
r = run(Params(T=3000, cw_share=0.2, lam=20.0, p=0.7, settle_half=3, **AI))
check("D and G stay between 0 and 1.05", bool((r["link"] > -0.05).all() and (r["link"] < 1.05).all() and (r["gap"] >= 0).all()))

# 11. The size of misfit exit at the baseline.
ratio = np.mean([run(Params(T=3000, seed=s))["misfit_ratio"] for s in range(5)])
check("worst-fitting 5% leave about five times as often as people in the middle", 4.5 <= ratio <= 5.5, f"{ratio:.2f} times")

print("\nAll checks passed." if all(results) else f"\n{results.count(False)} check(s) failed.")
sys.exit(0 if all(results) else 1)
