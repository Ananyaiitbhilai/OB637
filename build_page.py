"""
Puts the reproduced results into the web page.

    python3 reproduce.py      (writes results/)
    python3 build_page.py     (writes docs/data.js, which docs/index.html reads)
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results", "paper_results.json")))
S = json.load(open(os.path.join(HERE, "results", "series.json")))
E = R["experiments"]
BLUE, ORANGE, AQUA, YELLOW, GREY = "--s1", "--s2", "--s3", "--s4", "--neutral"


def cut(t, y, start=1500, step=2):
    """Keep the rounds from `start` on, every `step`-th point."""
    keep = [i for i, x in enumerate(t) if x >= start][::step]
    return [t[i] for i in keep], [round(y[i], 3) for i in keep]


def panel(title, src, lines, marks):
    t = None
    series = []
    for name, key, color in lines:
        t, y = cut(src["t"], src[key])
        series.append({"name": name, "color": color, "y": y})
    return {"title": title, "t": t, "xMin": 1500, "marks": marks, "series": series}


m = E["main"]
cell = lambda c: f"{m[c]['gap|end']:.2f} [{m[c]['link|end']:.2f}]"
page = {
    "table1": {
        "head": ["", "AI coworker", "AI assistant, handed on", "AI assistant, moves with the person"],
        "rows": [["AI never learns", cell("AI coworker, never learns"), cell("AI assistant, never learns"),
                  cell("AI assistant, never learns")],
                 ["AI learns and remembers", cell("AI coworker, learns"), cell("AI assistant, learns, handed on"),
                  cell("AI assistant, learns, moves with the person")]],
        "note": f"Without AI: {cell('no AI')}. Average of {m['no AI']['runs']} runs, last 1,000 rounds.",
    },
    "figure2": [
        panel("The AI never learns", S["figure2"],
              [("No AI", "no AI", GREY), ("AI coworker", "AI coworker, never learns", BLUE),
               ("AI assistant", "AI assistant, never learns", ORANGE)], [[2000, "AI arrives"]]),
        panel("The AI learns and remembers", S["figure2"],
              [("No AI", "no AI", GREY), ("AI coworker", "AI coworker, learns", BLUE),
               ("AI assistant, handed on", "AI assistant, learns, handed on", AQUA),
               ("AI assistant, moves with the person", "AI assistant, learns, moves with the person", ORANGE)],
              [[2000, "AI arrives"]]),
    ],
    "figure3": [
        panel("Baseline: AI assistants that move with the person", S["figure3_left"],
              [("No AI", "no AI", GREY),
               ("Kept as they are", "AI assistant moves with the person, kept", ORANGE),
               ("Handed on from round 4,000", "AI assistant moves with the person -> handed on", AQUA),
               ("Removed at round 4,000", "AI assistant moves with the person -> removed", YELLOW)],
              [[2000, "AI arrives"], [4000, "rule changes"]]),
        panel("70% experienced hires, habits settle early: an AI coworker that never learns", S["figure3_right"],
              [("No AI", "no AI", GREY),
               ("Kept as it is", "AI coworker never learns, kept", BLUE),
               ("Starts to learn", "AI coworker never learns -> starts to learn", AQUA),
               ("No longer counts in fit", "AI coworker never learns -> no longer counts in fit", YELLOW),
               ("Switched off", "AI coworker never learns -> switched off", ORANGE)],
              [[2000, "AI arrives"], [4000, "rule changes"]]),
    ],
    "rows": R["rows"],
}

s = E["settings"]
labels = [("Baseline", "Baseline (30% experienced hires)"), ("Hires: novices only", "Hires: novices only"),
          ("Hires: 50% experienced", "Hires: 50% experienced"), ("Hires: 70% experienced", "Hires: 70% experienced"),
          ("Turnover low (1%)", "Turnover low (1% a round)"), ("Turnover high (6%)", "Turnover high (6% a round)"),
          ("Exit random", "Exit random"), ("Misfit exit strong", "Misfit exit strong"),
          ("Habits settle (every 3 rounds)", "Habits settle early"), ("AI default off-centre (0.8)", "AI default at 0.8")]
cols = ["no AI", "AI coworker, never learns", "AI assistant, never learns",
        "AI assistant, learns, moves with the person", "AI assistant, learns, handed on", "AI coworker, learns"]
page["table2"] = {
    "head": ["Setting", "No AI", "AI coworker, never learns", "AI assistant, never learns",
             "AI assistant learns, moves with the person", "AI assistant learns, handed on", "AI coworker, learns"],
    "rows": [[shown] + [f"{s[f'{key} | {c}']['link|end']:.2f}" for c in cols] for key, shown in labels],
}

with open(os.path.join(HERE, "docs", "data.js"), "w") as f:
    f.write("// Made by build_page.py from results/. Do not edit by hand.\nwindow.PAPER = ")
    json.dump(page, f, separators=(",", ":"))
    f.write(";\n")
print("wrote docs/data.js", os.path.getsize(os.path.join(HERE, "docs", "data.js")) // 1024, "KB")
