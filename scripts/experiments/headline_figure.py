"""Pool sweep winners per budget into one A-vs-B collapse figure (all seeds, no cherry-picking)."""

import json

from rover_sim.data.runs import RUNS_DIR, dumps
from rover_sim.search.experiments import RunOutcome, compare

rows = json.loads((RUNS_DIR / "summaries" / "sweep.json").read_text())
out = {}
for budget in ("small", "default"):
    A, B = [], []
    for r in rows:
        if r["budget"] != budget:
            continue
        A += json.loads((RUNS_DIR / r["run_a"] / "results.json").read_text())["winners"]
        B += json.loads((RUNS_DIR / r["run_b"] / "results.json").read_text())["winners"]
    res = {"sim_budget": rows[[x["budget"] for x in rows].index(budget)]["budget_each"]}
    c = compare(
        RunOutcome("A", RUNS_DIR, A, res),
        RunOutcome("B", RUNS_DIR, B, res),
        RUNS_DIR / "summaries" / f"collapse_pooled_{budget}.png",
    )
    c["seeds"] = [r["seed"] for r in rows if r["budget"] == budget]
    out[budget] = c
    print(budget, {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()})
(RUNS_DIR / "summaries" / "headline_pooled.json").write_text(dumps(out), encoding="utf-8")
