# Code for *The Iron Cage Gets an Assistant*

The model is `assistant_abm.py` in the parent folder. The folders here contain the follow-up experiments, saved runs and commands to reproduce them.

| Finding in the paper | Code |
| --- | --- |
| A learning assistant that leaves with its owner forgets at the turnover rate from the firm's point of view | [Original model](../assistant_abm.py), [ownership experiments](../first_runs/run_ownership.py) and [equation check under random exit](../first_runs/check_equation.py) |
| Table 1 shows how far apart firms stay under each ownership rule | [Table 1 runner](assistant_handoff/benchmark_table1.py) and [table of results](assistant_handoff/table1/table1_convergence.csv). `post_G` measures the spread of average human habits relative to the spread of stated cultures. `post_D` measures how closely the former track the latter. |
| Handing assistants on or removing them lets firm differences recover | [Original recovery experiment](../first_runs/run_recovery.py). The policy changes at round 4,000. |
| Experienced hires rise from 17% to 64% when the AI counts toward fit. Their exit rates cross novices' near nine-tenths of a human colleague's weight. | [Fit experiment](ai_fit_and_retention/run_weights.py), [analysis](ai_fit_and_retention/summarize.py) and [reproduction commands](ai_fit_and_retention/README.txt) |
| With neutral novices, higher turnover brings firms closer | [Neutral-novice experiment](neutral_novice_turnover/run_neutral.py) and [analysis](neutral_novice_turnover/summarize.py). The [handoff and entry experiment](assistant_handoff/run_experiments.py) supplies the comparison with novices who start at the firm's stated culture. |
| Handing on a learning assistant still matters when half of what employees learn from it carries over to work with colleagues | [Handoff experiment](assistant_handoff/run_experiments.py), [analysis](assistant_handoff/analysis.py) and [paired comparisons](assistant_handoff/tables/contrasts.csv) |

To see the fit results from the saved runs, open a terminal in this folder and run the following commands with Python and NumPy.

```sh
cd ai_fit_and_retention
python3 summarize.py runs.csv --window .86 .94
python3 summarize.py long.csv --window .84 .90
```

Each experiment folder includes its own README with the full simulation commands. The turnover and handoff summaries also use SciPy. The plotting scripts use Matplotlib.
