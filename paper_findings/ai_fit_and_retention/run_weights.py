"""Run the partial-fit-weight experiment using the original S5 model and parameters."""

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path


def load_model(model_dir, rounds=None, burn=None):
    sys.path.insert(0, str(model_dir))
    global abm, design, original, horizon, start_measurement
    import culture_abm as abm
    import run_surprising as design
    horizon = design.T if rounds is None else rounds
    start_measurement = design.BURN if burn is None else burn
    with (model_dir / 'results_surprising.json').open() as f:
        archived = json.load(f)['runs']
    cases = {'AI, ignored entirely': 0, 'AI, nobody copies it': 1}
    original = {(cases[r['case']], r['seed']): r for r in archived
                if r['test'] == 'S5' and r['setting'] == 'Baseline'
                and r['p'] == 0.5 and r['case'] in cases}


def simulate(job):
    weight, seed = job
    par = abm.Params(**design.BASE, **design.S5_BASE, p=0.5,
                     ai_influence=0.0, ai_judged=weight, seed=seed,
                     T=horizon, burn=start_measurement)
    result = abm.run(par)
    if (horizon, start_measurement) == (design.T, design.BURN) and (weight, seed) in original:
        archive = original[weight, seed]
        for key, ref in [('human_link', 'people_link'), ('share_experienced', 'members_experienced')]:
            if abs(result[key] - archive[ref]) > 1e-12:
                raise ValueError(f'Original endpoint mismatch at weight {weight}, seed {seed}')
    novice = result['hazard_novice']
    experienced = result['hazard_experienced']
    return (weight, seed, novice, experienced, experienced - novice,
            result['share_experienced'], result['human_link'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--seeds', type=int, required=True, help='Seeds start at zero')
    parser.add_argument('--weights', type=float, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--rounds', type=int, default=4000)
    parser.add_argument('--burn', type=int, default=3000)
    args = parser.parse_args()
    fields = ['weight','seed','novice_exit','experienced_exit','exit_difference',
              'experienced_share','human_slope']
    previous = {}
    if args.results.exists():
        with args.results.open() as f:
            for row in csv.DictReader(f):
                previous[float(row['weight']), int(row['seed'])] = [row[k] for k in fields]
    jobs = [(w, s) for w in args.weights for s in range(args.seeds) if (w,s) not in previous]
    print(f'Running {len(jobs)} new weight-seed combinations', flush=True)
    if args.burn >= args.rounds:
        parser.error('--burn must be smaller than --rounds')
    with Pool(args.workers, initializer=load_model,
              initargs=(args.model_dir.resolve(), args.rounds, args.burn)) as pool:
        with args.results.open('a', newline='') as f:
            writer = csv.writer(f)
            if not previous:
                writer.writerow(fields)
            for row in pool.imap_unordered(simulate, jobs):
                writer.writerow(row)
                f.flush()
    print('Done.', flush=True)
