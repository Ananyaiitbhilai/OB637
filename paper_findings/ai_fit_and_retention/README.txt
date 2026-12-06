AI fit weight and employee exits

This test varies the weight given to each AI coworker in the average used to judge a
person's fit. Each human coworker has weight 1. Each firm has six fixed AI seats,
all at 0.5, and 24 human seats. A person's own seat is excluded, so the six AIs
together have weight 6w/(23+6w) in that person's fit benchmark.

All other parameters match the original S5 baseline at p=0.5. Half of incoming
hires are experienced in expectation. Humans learn only from humans. Each novice
starts at the firm's stated culture, an experienced hire brings another firm's
member's habit and career age, and adjustment halves every career round. Firms
start at their own stated cultures. See model/culture_abm.py and model/run_surprising.py.
The original endpoint workforce shares and human-only slopes are checked seed
by seed against the author's archived outputs for the original ten seeds.

Each rate is the group's observed exits divided by that group's occupied
human-seat rounds, across the 20 firms in the final 1000 rounds. The means
give each random seed equal weight. Negative experienced-minus-novice rates
indicate a retention advantage for experienced hires. These are group exit rates,
not directly tracked lifetimes. No finite-horizon simulation establishes an
infinite-time tipping point.

The standard sweep uses ten original seeds across the full range and 40 seeds at
each of eight weights near the crossover. A longer run uses 24 seeds in the
refined range and ten at the outlying weights. Matching seed identifiers across
weights are retained during bootstrap resampling. Crossover estimates linearly
interpolate the first change from positive to negative in the mean exit-rate gap.
The intervals describe Monte Carlo uncertainty under fixed model assumptions.

4,000 rounds: interpolated crossing 0.9010 (95% seed bootstrap interval 0.8781 to 0.9120; 0/10000 draws lacked a crossing).
8,000 rounds: interpolated crossing 0.8725 (95% seed bootstrap interval 0.8661 to 0.8804; 0/10000 draws lacked a crossing).

Files
  runs.csv: 4000 rounds, last 1000 measured
  long.csv: 8000 rounds, last 1000 measured
  by_weight.csv: probability-scale means and number of runs favoring experienced hires
  model/: original model and experiment design plus the 20 archived endpoint
          records used to validate the replication
  run_weights.py, summarize.py: runner and summary analysis

Reproduce in this directory with Python 3 and NumPy. Use a separate output
file for each time horizon; completed weight-seed pairs are skipped.

python run_weights.py --model-dir model --results replication4000.csv --seeds 10 --weights 0 .1 .2 .3 .4 .5 .6 .7 .8 .9 1
python run_weights.py --model-dir model --results replication4000.csv --seeds 40 --weights .86 .87 .88 .89 .90 .91 .92 .94
python run_weights.py --model-dir model --results replication8000.csv --rounds 8000 --burn 7000 --seeds 10 --weights .7 .8 .9 1
python run_weights.py --model-dir model --results replication8000.csv --rounds 8000 --burn 7000 --seeds 24 --weights .84 .86 .87 .88 .89 .90
python summarize.py replication4000.csv --window .86 .94
python summarize.py replication8000.csv --window .84 .90
