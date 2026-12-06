# Do firms’ practices converge when employees take their assistants with them?

This package reproduces Table 1 of *The Iron Cage Gets an Assistant*, measures the actual distance between firm practices in those runs, and adds two experiments in the author's NumPy model. Three original files from OB637 are in `source/`. The new implementation, `assistant_experiments.py`, extends the original `assistant_abm.py`. A line-by-line comparison is in `model_changes.diff`.

## Where to find the results

| File | Contents |
| --- | --- |
| `table1/table1_convergence.csv` | Each of the six original Table 1 conditions, with pre-adoption and final-window values for alignment and distance, averaged over the original 10 seeds |
| `table1/table1_by_seed.csv` | All 60 original runs, their distances, and agreement with the archived slopes and trajectories |
| `tables/conditions.csv` | Human alignment and pairwise distance for each new experimental condition, with 95% Monte Carlo intervals |
| `tables/contrasts.csv` | Differences between policies or entry and turnover settings, paired by seed |
| `raw/seed-*.csv` | Replicate-level summaries from both experiments |
| `raw/curve-*.csv` | Human outcome trajectories. Observations are every five rounds through the first 200 rounds after deployment and every 50 rounds thereafter |
| `figure2.png` | The revised manuscript figure, generated from the new runs |
| `qa_native.txt` | Checks against the unchanged author code and known-outcome cases |

## Reproduction

The experiments ran with Python 3.12.14 and NumPy 2.3.5. The analytical summaries also use SciPy, and the figure uses Matplotlib. Commands below assume the current directory is the unpacked package. Independent run files are written under the directory supplied to each command.

```sh
python3 benchmark_table1.py --source-dir source --output-dir rerun-table1 --workers 2
python3 qa_native.py --original source --extension assistant_experiments.py --archive source/results_ownership.json
python3 run_experiments.py --output-dir rerun --workers 4 --seeds 30
python3 analysis.py --raw-dir rerun --output-dir rerun-tables --expect-seeds 30
python3 figure.py rerun rerun-figure2.png
```

Run `python3 verify_release.py` to check the archived source hashes, the original trajectories, the overlapping original and new runs, and the zero-transfer controls in the distributed data.

The Table 1 benchmark uses the author's original conditions, runs and seeds with an added observation of between-firm distance. It checks all 1,000 saved slope measurements in each archived trajectory after rounding to its four stored decimals. The six conditions include no AI, both coworker designs, a fixed personal assistant and two learning personal assistants. When all assistants are fixed at the common default, the two handoff policies share the same condition.

## Measures and timing

For each recorded round, first take the mean of human peer-facing habits inside each firm. Regress the 20 means on stated culture with an intercept to obtain D. To measure how far apart firms actually are, take the absolute difference between the two means in each of the 190 distinct pairs, then average these differences. A fall in this distance means firms have drawn closer on the modeled habit scale. A positive final distance means differences persist.

The author counts from round 0 and introduces AI at t = 2000, with 5,000 rounds in each run. We use the original Table 1 recording cadence of every five rounds. Within a run, the pre-adoption result averages the 200 observations at t = 1000 through 1995. The long-run result averages the 200 observations at t = 4000 through 4995. The mean across seeds is computed last. AI states never enter the human outcome.

## The two experiments

1. **Transfer from assisted work to interactions with colleagues.** Personal assistants are either handed on or move with the owner. Each owner can adapt fully while using the tool. The fraction of that adjustment carried into interactions with colleagues is 0, 0.5, or 1. No AI supplies a common comparison. AI consultation probability is 0.20 per sampled slot, AI learning speed is 0.03 and nominal turnover is 3% per round.
2. **Novice entry and turnover.** No AI, inherited assistants and portable assistants are crossed with 1% or 6% nominal turnover and two novice starting habits. A novice enters either at the local stated culture or halfway between that culture and the 0.50 field midpoint. Each entry rule applies from round 0. A firm declaring 0.90 therefore receives novices at 0.90 or 0.70. Experienced hires account for 30% in every cell. These runs use full transfer.

Each experiment uses 30 independent seeds numbered 0 through 29. The inherited and portable arms at the same parameter setting have the same pre-adoption state for a given seed. Seeds pair the comparisons. After adoption, changes in who leaves can change the number of random draws made by the original program, so different policies can follow different stochastic paths. The first ten seeds overlap the original archive. The 10-seed reproduction and 30-seed baseline therefore have partially overlapping samples.

## How transfer is implemented

The peer-facing habit H determines what colleagues see, how fit is assessed, and the human outcome scores. For partial transfer the owner also has an AI-facing habit A. The assistant M learns from A. Each sampled human slot supplies its peer-facing habit to both contexts. An AI slot supplies M to A and H + c(M − H) to H. Both contexts use the same innovation and the original bounds from 0 to 1. They start together. In the full-transfer case a single habit suffices and the original update is used directly. Experienced hires carry both habits from the same donor, and portable assistant memory comes from that donor. A novice starts both contexts at the specified entry value.

Zero transfer closes the path from the assistant's behavior to subsequent peer practice. An AI consultation still occupies a sampled slot, so zero transfer and a no-AI run offer different opportunities for peer practice. Full transfer uses the original dynamics. The values of c and the halfway entry rule are experimental assumptions.

The native implementation samples three role models with replacement from all seats within the firm in the unteamed design. Thus the same person can be drawn more than once, and the focal person can be drawn. Original choices for ordering, clipping, fit-weighted exit, hiring and assistant memory are retained. The six shared-coworker seats are reserved even before deployment in the 20% coworker conditions. With a personal assistant all 30 seats are human. For the handoff comparison, exposure, human seat count and learning speed are the same.

## Interpreting uncertainty

Across-seed standard deviations divided by the square root of the seed count give the Monte Carlo standard errors. The intervals use the two-sided Student t critical value with 29 degrees of freedom in the new experiments and 9 in the archive benchmark. For a policy contrast each seed supplies one difference. For the turnover comparison, populations burn in under their assigned entry and turnover rules. Reported uncertainty quantifies variability across simulated replicates under the chosen rules. The experiments concern one modeled human practice. No performance measure is included.
