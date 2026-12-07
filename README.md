# The Iron Cage Gets an Assistant: AI and Enacted Isomorphism

Code for my final project in OB 637, Modeling Culture (Stanford GSB, autumn 2026).

Twenty firms adopt the same AI. Each firm has a **stated culture** that never moves, and each person has one **enacted habit**. The model asks whether firms that say different things still work differently, and shows that the answer depends on who keeps what the AI learns.

| | |
| --- | --- |
| **Try it in the browser** | **https://ananyaiitbhilai.github.io/OB637/** (the same page is `docs/index.html`) |
| **Notebook** | `iron_cage_model.ipynb`, or [open it in Colab](https://colab.research.google.com/github/Ananyaiitbhilai/OB637/blob/main/iron_cage_model.ipynb) |
| **The model** | `assistant_abm.py` |
| **Every number in the paper** | `python3 reproduce.py`, then read `results/REPORT.md` |

## The model in three lines

- **What** is passed on: one habit per person on a scale from 0 to 1, and one stated culture per firm.
- **How**: people adjust toward colleagues and toward the AI, people who fit least leave most often, and hires bring habits in. Novices start at the firm's stated culture. Experienced hires arrive with a habit from another firm.
- **Who**: everyone in a firm can meet everyone, and firms are linked only by hiring. The AI is either an **AI coworker**, which holds a seat and keeps one memory in the firm, or an **AI assistant**, which belongs to one person. When its owner leaves, an AI assistant is handed on, moves with the person, or is replaced by a new one.

Two outcomes, both for people only:

- **D**: how much of a difference on paper shows up in practice (the slope of firms' average habit on their stated culture).
- **G**: how far apart firms are in what their people do.

## Run it

```sh
pip install -r requirements.txt
```

**In the browser.** Go to https://ananyaiitbhilai.github.io/OB637/ or open `docs/index.html`. The page runs the model in JavaScript, with sliders for every setting, and shows the paper's tables and figures. Nothing needs to be installed.

**In a notebook.**

```sh
jupyter notebook iron_cage_model.ipynb
```

The notebook has sliders for the settings, and rebuilds Table 1, Figure 2, equation 7 and Figure 3 in about two minutes.

**From Python.**

```python
from assistant_abm import Params, run
r = run(Params(pa_rely=0.2, pa_learn=0.03, pa_handover="portable", pa_start=2000))
print(r["link"][r["t"] >= 4000].mean())     # D in the long run, about 0.61
```

## Reproduce the paper

```sh
python3 reproduce.py            # every experiment, about 25 minutes on 8 cores
python3 make_paper_figures.py   # figures/figure2.png, figure3.png, figureA1.png
python3 build_page.py           # puts the results into the web page
python3 make_model_diagram.py   # Figure 1
```

`reproduce.py` writes `results/REPORT.md`, which lists each number in the paper next to the reproduced one. `python3 reproduce.py --quick` does the same with 3 runs per condition in about 5 minutes, and `python3 reproduce.py main coming_back` runs only the named experiments.

| Experiment | In the paper |
| --- | --- |
| `main` | Table 1, Figure 2, the dip when a learning AI arrives |
| `settings` | Table 2, Figure A1, G against D in 21 settings |
| `equation` | Equation 7 against simulation (Tables A2 and A3) |
| `rule_change` | The rule changes at round 4,000 (Figure 3 left) |
| `coming_back` | Firms that do not come back (Figure 3 right) and the lock-in runs |
| `workforces` | The same two tests in nine workforces |
| `other_ais` | Forgetting, an AI assistant given the stated culture, fast learning |
| `teams` | AI coworkers spread across teams or placed in two teams |
| `channels` | Copying and fit switched off in turn |
| `carryover` | Half of what people learn from the AI assistant carries over |
| `novice_start` | Turnover when novices start at the stated culture or at 0.5 |
| `earlier_model` | Who stays, slow learning (Table A4), the size of misfit exit |

## Parameters

| Symbol | Name in the code | Meaning | Baseline |
| --- | --- | --- | --- |
| K, n | `K`, `n` | Firms, seats per firm | 20, 30 |
| S | `spread` | Stated cultures, evenly spaced | 0.05 to 0.95 |
| α | `alpha` | Practice speed | 0.10 |
| σ | `sigma` | Noise | 0.02 |
| τ | `tau` | Share of people leaving per round | 0.03 |
| λ | `lam` | How strongly misfit raises leaving (0 = random exit) | 10 |
| p | `p` | Share of hires who are experienced | 0.30 |
| s | `cw_share` | Share of seats held by AI coworkers | 0.20 |
| q | `pa_rely` | Chance of consulting one's AI assistant | 0.20 |
| a₀ | `a0` | Behaviour every AI arrives with | 0.50 |
| ℓ | `cw_learn`, `pa_learn` | AI learning speed | 0 or 0.03 |
| f | `cw_forget`, `pa_forget` | AI forgetting speed | 0 |
| | `pa_handover` | `"inherited"` handed on, `"portable"` moves with the person, `"fresh"` new one for each hire | |
| | `settle_half` | Habits settle early: practice speed halves every this many rounds | 0 (never) |
| | `novice_alignment` | Where novices start: 1 = stated culture, 0 = 0.5 in every firm | 1 |
| | `switch_at`, `switch_to` | A change of rule part-way through a run | none |

The full list, with the remaining switches, is at the top of `assistant_abm.py`.

## What is in this folder

| Path | Contents |
| --- | --- |
| `assistant_abm.py` | The model |
| `reproduce.py` | Runs every experiment and writes the report |
| `make_paper_figures.py`, `make_model_diagram.py` | The figures |
| `iron_cage_model.ipynb` | The notebook |
| `docs/` | The web page: `index.html`, `model.js` (the model in JavaScript), `data.js` (results for the page) |
| `build_page.py` | Writes `docs/data.js` from `results/` |
| `results/` | Saved results and `REPORT.md` |
| `figures/` | Figures used in the paper |
| `tests/` | Checks that the JavaScript model agrees with the Python model |
| `paper_findings/` | Follow-up experiments with their own notes and saved runs: fit weights, handing on with partial carry-over, and novices who start at 0.5 |
| `first_runs/` | The scripts and saved runs from when each result was first produced. `reproduce.py` repeats all of them |
| `earlier_model/` | An earlier version of the model (`culture_abm.py`), which had AI coworkers only. The paper uses it for two results: who stays, and slow learning (Table A4) |

## Notes

- **Two versions of the model.** The paper says where it uses the earlier version. Both use the same rules for people.
- **Random numbers.** Python runs are fixed by their seed, so `reproduce.py` gives the same numbers every time. The web page uses its own random numbers. Its averages agree with Python to about 0.01 (`node tests/compare_js_python.js`).
- **Requirements.** Python 3.9 or later with NumPy and Matplotlib. The notebook also uses Jupyter and ipywidgets.
- **Use of AI.** I used Claude (Anthropic) to help write and test this code.
