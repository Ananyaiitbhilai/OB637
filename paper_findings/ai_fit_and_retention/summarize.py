"""Summarize the original-model runs; negative exit differences favor experienced hires."""

import argparse
import csv
from pathlib import Path

import numpy as np


def read_runs(path):
    groups = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            w, seed = float(r['weight']), int(r['seed'])
            if seed in groups.setdefault(w, {}):
                raise ValueError(f'Duplicate simulation at {w}, seed {seed}')
            groups[w][seed] = np.array([float(r[key]) for key in (
                'novice_exit', 'experienced_exit', 'exit_difference', 'experienced_share')])
    return groups


def first_root(weights, gaps):
    crossings = np.flatnonzero((gaps[:-1] >= 0) & (gaps[1:] < 0))
    if not len(crossings):
        return np.nan
    i = crossings[0]
    return weights[i] + (weights[i+1]-weights[i]) * gaps[i] / (gaps[i]-gaps[i+1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--window', type=float, nargs=2, help='Use common seeds within these weights for bootstrap')
    args = parser.parse_args()
    groups = read_runs(args.file)
    rng = np.random.default_rng(78361)
    print('weight seeds novice% experienced% gap-in-pp gap-95%-MC experienced-share% exp-lower/runs')
    for w in sorted(groups):
        a = np.array([v for _,v in sorted(groups[w].items())])
        n = len(a)
        m = 100*a.mean(axis=0)
        draws = rng.integers(n, size=(5000,n))
        lo,hi = np.percentile(100*a[:,2][draws].mean(axis=1),[2.5,97.5])
        print(f'{w:.4f} {n:3} {m[0]:.3f} {m[1]:.3f} {m[2]:+.3f} [{lo:+.3f},{hi:+.3f}] {m[3]:.3f} {(a[:,2]<0).sum()}/{n}')
    if args.window:
        weights = np.array(sorted(w for w in groups if args.window[0] <= w <= args.window[1]))
        seeds = sorted(set.intersection(*(set(groups[w]) for w in weights)))
        g = np.array([[groups[w][s][2] for s in seeds] for w in weights])
        estimate = first_root(weights, g.mean(axis=1))
        boot = [first_root(weights, g[:,rng.integers(len(seeds),size=len(seeds))].mean(axis=1))
                for _ in range(5000)]
        print(f'First interpolated mean crossing {estimate:.4f}, {len(seeds)} common seeds,')
        print('paired seed bootstrap, 95% Monte Carlo interval:', np.nanpercentile(boot, [2.5,97.5]),
              'draws with no bracket:',np.isnan(boot).sum())
