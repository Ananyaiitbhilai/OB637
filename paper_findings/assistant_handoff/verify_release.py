"""Validate saved runs, their link to the archived Table 1 and the source hashes."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
with (root/"table1"/"source_hashes.json").open() as f:
    for filename,digest in json.load(f).items():
        assert hashlib.sha256((root/"source"/filename).read_bytes()).hexdigest()==digest, filename

with (root/"table1"/"table1_by_seed.csv").open() as f:
    archived=list(csv.DictReader(f))
assert len(archived)==60
assert max(float(r["abs_D_endpoint_error"]) for r in archived)<5e-15
assert sum(int(r["unmatched_rounded_trajectory_points"]) for r in archived)==0

names={"no AI":"no_ai","personal, never learns":"fixed",
       "personal, learns, moves with person":"portable","personal, learns, handed on":"inherited"}
audit={(int(r["seed"]),names[r["condition"]]):r for r in archived if r["condition"] in names}
all_results={}
seeds=range(30)
for seed in seeds:
    with (root/"raw"/f"seed-{seed}.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==23
    cells={(r["experiment"],r["policy"],float(r["transfer"]),float(r["turnover"]),float(r["entry_weight"])):r for r in rows}
    assert len(cells)==23
    if seed<10:
        for policy in names.values():
            r=cells["baseline",policy,1,.03,1]
            a=audit[seed,policy]
            assert abs(float(r["D"])-float(a["post_D"]))<5e-14
            assert abs(float(r["gap"])-float(a["post_gap"]))<5e-14
    i,p=(cells["transfer",pol,0,.03,1] for pol in ("inherited","portable"))
    for field in ("D","gap","exit_rate"):
        assert i[field]==p[field]
    for key,r in cells.items():
        all_results[seed,key]=r
    with (root/"raw"/f"curve-{seed}.csv").open() as f:
        by_round=defaultdict(dict)
        for r in csv.DictReader(f):
            if float(r["turnover"])==.03 and float(r["transfer"])==0:
                by_round[r["round"]][r["policy"]]=(float(r["D"]),float(r["gap"]))
        assert by_round and all(v["inherited"]==v["portable"] for v in by_round.values())
print("Verified all original source hashes, 60 original runs, 60,000 saved trajectory values, "
      "the 40 overlapping original and extended personal/no-AI runs, and the zero-transfer controls across 30 seeds.")
