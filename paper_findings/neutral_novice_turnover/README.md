# Turnover with neutral novices

Every novice starts at 0.50, the same value in all 20 firms. The rule applies from round zero. Founding employees start at their firm's stated culture. Experienced hires still bring practices from another firm and constitute 30% of hires. The code for the ABM is identical to the extended author model from the earlier replication package.

We cross three policies (no AI, a learning assistant handed on, or a learning assistant that leaves with the employee) with turnover of 1% or 6% per round. The six conditions use the same 30 seed IDs as the earlier experiments. AI arrives at round 2,000 in a 5,000-round run. Each replicate's long-run estimate averages the 200 observations recorded every five rounds in the final 1,000 rounds. The pre-adoption window is rounds 1,000 through 1,995, sampled every five rounds.

The gap is the average absolute difference in peer-facing habits between the human means in each of the 190 pairs of firms. D is the regression slope of firm means on stated cultures. A small gap means firms' average practices are close. A slope near zero means firms' declarations give little guidance about which firms practice which habit.

The condition table gives mean outcomes and 95% Monte Carlo intervals across the 30 seeds. The contrast table first subtracts the 1% outcome from the 6% outcome for each seed, then summarizes the 30 differences. Intervals use Student's t distribution with 29 degrees of freedom. They quantify uncertainty in mean simulation results under these model settings.

## Reproduce

Use Python with NumPy for simulations and SciPy to summarize. The distributed raw files and source can be used independently of the earlier archive.

```sh
python3 run_neutral.py --raw-dir rerun --workers 4
python3 summarize.py --raw-dir rerun --tables rerun-tables
```
