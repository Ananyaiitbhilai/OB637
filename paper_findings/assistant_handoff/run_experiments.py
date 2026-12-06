"""Run the two successor-memory experiments using the author's model."""
import argparse
import csv
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from assistant_experiments import Params, run

START,T,EVERY=2000,5000,5
POLICIES = {
    "no_ai": {}, "fixed": {"pa_rely":.2}, "inherited":{"pa_rely":.2,"pa_learn":.03,"pa_handover":"inherited"},
    "portable":{"pa_rely":.2,"pa_learn":.03,"pa_handover":"portable"},
    "fresh":{"pa_rely":.2,"pa_learn":.03,"pa_handover":"fresh"}
}
def design():
    for p in POLICIES:
        experiments = ("baseline","transfer") if p in ("inherited","portable") else ("baseline",)
        yield experiments,p,1.,.03,1.
    for c,p in product((0.,.5),("inherited","portable")):
        yield ("transfer",),p,c,.03,1.
    for tau,w,p in product((.01,.06),(.5,1.),("inherited","portable","no_ai")):
        yield ("entry",),p,1.,tau,w

def one_seed(args):
    seed, directory = args
    directory=Path(directory)
    final=directory/f"seed-{seed}.csv"
    curves=directory/f"curve-{seed}.csv"
    interim=final.with_suffix(".tmp")
    curves_interim=curves.with_suffix(".tmp")
    with interim.open("w", newline="") as f, curves_interim.open("w", newline="") as g:
        out,trajectory=csv.writer(f),csv.writer(g)
        out.writerow("seed,experiment,policy,transfer,turnover,entry_weight,D,gap,pre_D,pre_gap,exit_rate".split(","))
        trajectory.writerow("seed,turnover,entry_weight,fit,policy,transfer,round,D,gap".split(","))
        for experiments,p,c,tau,w in design():
            result=run(Params(seed=seed, T=T, every=EVERY, cw_start=START, pa_start=START,
                              tau=tau, carryover=c, novice_alignment=w, **POLICIES[p]))
            time=result["t"]
            post=(time>=4000)
            pre=(time>=1000)&(time<2000)
            d,gap=result["link"],result["pair_gap"]
            for exp in experiments:
                out.writerow((seed,exp,p,c,tau,w,d[post].mean(),gap[post].mean(),
                              d[pre].mean(),gap[pre].mean(),result["exit_share"][post].mean()))
            keep=(time>=START)&((time<=START+200)|(time%50==0))
            trajectory.writerows((seed,tau,w,10,p,c,int(t),v,h)
                                  for t,v,h in zip(time[keep],d[keep],gap[keep]))
    curves_interim.replace(curves)
    interim.replace(final)
    return seed

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path("raw"))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seeds",type=int,default=30)
    parser.add_argument("--first-seed",type=int,default=0)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    jobs=[(s,args.output_dir) for s in range(args.first_seed,args.first_seed+args.seeds)]
    if args.workers==1:
        for job in jobs: print("Completed seed",one_seed(job),flush=True)
    else:
        with Pool(args.workers) as pool:
            for seed in pool.imap_unordered(one_seed,jobs):print("Completed seed",seed,flush=True)
