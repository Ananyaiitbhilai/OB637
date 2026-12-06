"""
Checks that the model still gives the numbers saved from the first runs.

    python3 tests/check_model.py

It re-runs the six conditions of Table 1 for two seeds and compares the
long-run D with first_runs/results_ownership.json. They must match exactly,
because a run is fixed by its seed.
"""

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from assistant_abm import Params, run   # noqa: E402

CONDITIONS = {
    "no AI": dict(),
    "shared, never learns": dict(cw_share=0.2),
    "shared, learns": dict(cw_share=0.2, cw_learn=0.03),
    "personal, never learns": dict(pa_rely=0.2),
    "personal, learns, moves with person": dict(pa_rely=0.2, pa_learn=0.03, pa_handover="portable"),
    "personal, learns, handed on": dict(pa_rely=0.2, pa_learn=0.03, pa_handover="inherited"),
}

saved = json.load(open(os.path.join(ROOT, "first_runs", "results_ownership.json")))["runs"]
ok = True
for name, kw in CONDITIONS.items():
    for seed in (0, 1):
        want = [r["end"] for r in saved if r["part"] == "A" and r["tag"] == [name, 0] and r["seed"] == seed][0]
        r = run(Params(seed=seed, T=5000, every=5, cw_start=2000, pa_start=2000, settle_half=0, **kw))
        got = float(r["link"][r["t"] >= 4000].mean())
        same = abs(got - want) < 1e-12
        ok &= same
        print(f"{'ok ' if same else 'DIFFERENT'}  {name:38s} seed {seed}: {got:.6f} (saved {want:.6f})")
print("All runs match the saved results." if ok else "Some runs differ from the saved results.")
sys.exit(0 if ok else 1)
