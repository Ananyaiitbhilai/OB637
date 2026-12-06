"""Check the extended NumPy model against the author's unchanged simulator and saved runs."""
import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def simulate(module, options):
    return module.run(module.Params(**options))


def agree(left, right, keys):
    for key in keys:
        np.testing.assert_array_equal(left[key], right[key], err_msg=key)


def test(params):
    author = load_module("author_original", params.original / "assistant_abm.py")
    extension = load_module("ob637_extension_under_test", params.extension)
    archive = json.loads(params.archive.read_text())["runs"] if params.archive else None
    conditions = {
        "no AI": {},
        "shared, never learns": {"cw_share": .2},
        "shared, learns": {"cw_share": .2, "cw_learn": .03},
        "personal, never learns": {"pa_rely": .2},
        "personal, learns, moves with person": dict(pa_rely=.2, pa_learn=.03, pa_handover="portable"),
        "personal, learns, handed on": dict(pa_rely=.2, pa_learn=.03, pa_handover="inherited"),
    }
    for name, options in conditions.items():
        options.update(T=5000, every=5, seed=0, cw_start=2000, pa_start=2000)
        native = simulate(author, options)
        ext = simulate(extension, {**options, params.transfer: 1., params.entry: 1.})
        agree(native, ext, native)
        if archive:
            original = next(row for row in archive if row["part"]=="A" and row["tag"]==[name,0] and row["seed"]==0)
            np.testing.assert_array_equal(np.round(ext["link"],4), original["series"])
            np.testing.assert_allclose(ext["link"][ext["t"] >= 4000].mean(), original["end"], atol=5e-15, rtol=0)
        print(f"PASS {name}: all original outputs identical at all 1,000 observations, seed 0",flush=True)
    if archive:
        print("PASS all six trajectories reproduce the author's archive at its saved precision.",flush=True)

    # Every consultation slot is occupied by a fixed neutral AI. No hires or noise.
    # First-round scalar slope comes from S + transfer*alpha*(.5-S), independently of RNG.
    for carry in (0.,.5,1.):
        ext = simulate(extension, dict(K=5,n=6,pa_rely=1.,pa_start=0,alpha=.12,sigma=0.,
                                       tau=0.,T=4,every=1,**{params.transfer:carry}))
        np.testing.assert_allclose(ext["link"][0],1.-carry*.12,rtol=0,atol=1e-13)
    print("PASS 0/0.5/1 spillover against one-step hand calculation",flush=True)

    # Full turnover and no experienced hires: every observed human is a novice.
    for ai_exposure,entry in itertools.product((0.,.2),(0.,.5,1.)):
        ext = simulate(extension, dict(K=8,n=10,p=0.,tau=1.,lam=0.,T=2,every=1,
                                       pa_rely=ai_exposure,**{params.entry:entry}))
        means = .5+entry*(np.linspace(.05,.95,8)-.5)
        gap=sum(abs(x-y) for x,y in itertools.combinations(means,2))/28.
        np.testing.assert_allclose(ext["link"],entry,rtol=0,atol=1e-13)
        np.testing.assert_allclose(ext["pair_gap"],gap,rtol=0,atol=1e-13)
        np.testing.assert_array_equal(ext["exit_share"],1.)
    print("PASS no-AI and assistant entry at alignment 0/0.5/1 and pair gap against the explicit mean over firm pairs",flush=True)

    opts=dict(K=8,n=12,T=360,every=1,seed=493,pa_rely=.25,pa_learn=.05,pa_start=35)
    for carry in (0.,.5,1.):
        inv=simulate(extension,{**opts,params.transfer:carry,"pa_handover":"inherited"})
        port=simulate(extension,{**opts,params.transfer:carry,"pa_handover":"portable"})
        before=inv["t"]<35
        np.testing.assert_array_equal(inv["link"][before],port["link"][before])
        if carry==0:
            np.testing.assert_array_equal(inv["link"],port["link"])
            np.testing.assert_array_equal(inv["within_sd"],port["within_sd"])
            np.testing.assert_array_equal(inv["pair_gap"],port["pair_gap"])
            np.testing.assert_array_equal(inv["exit_share"],port["exit_share"])
            assert np.any(np.abs(inv["pa_link"][~before]-port["pa_link"][~before])>1.e-5)
        for left,right in (("inherited","portable"),("fresh","portable")):
            a=simulate(extension,{**opts,"pa_learn":0.,params.transfer:carry,"pa_handover":left})
            b=simulate(extension,{**opts,"pa_learn":0.,params.transfer:carry,"pa_handover":right})
            agree(a,b,a)
        none=simulate(extension,{**opts,"pa_rely":0,params.transfer:carry})
        agree(simulate(author,{**opts,"pa_rely":0}),none,("t","link","within_sd"))
    print("PASS identical pre-AI paths; zero-spillover human outcomes agree despite different AI memories; fixed and zero-contact controls pass",flush=True)


if __name__=="__main__":
    sys.dont_write_bytecode=True
    parser=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    parser.add_argument("--original", type=Path, default=here/"source",
                        help="directory containing unmodified assistant_abm.py")
    parser.add_argument("--extension", type=Path, default=here/"assistant_experiments.py")
    parser.add_argument("--archive",type=Path,
                        help="optional path to author's saved results_ownership.json")
    parser.set_defaults(transfer="carryover",entry="novice_alignment")
    test(parser.parse_args())
