"""Budget x seed sweep of the headline experiment.

python scripts/experiments/sweep.py [mission_id]      -> runs/summaries/sweep[_<mission>].json
"""

import sys

from rover_sim.data.runs import RUNS_DIR, dumps
from rover_sim.search.experiments import ExperimentConfig, compare, run_a, run_b

mission = sys.argv[1] if len(sys.argv) > 1 else "mars_rocky_v1"
suffix = "" if mission == "mars_rocky_v1" else f"_{mission}"
rows = []
for budget, kw in [("small", dict(n_initial=60, rounds=6, per_round=15)), ("default", {})]:
    for seed in range(3):
        cfg = ExperimentConfig(mission=mission, seed=seed, **kw)
        a, b = run_a(cfg), run_b(cfg)
        c = compare(a, b)
        rows.append(
            {"mission": mission, "budget": budget, "seed": seed, **c, "run_a": a.path.name, "run_b": b.path.name}
        )
        print(
            mission,
            budget,
            seed,
            {
                k: round(v, 3) if isinstance(v, float) else v
                for k, v in c.items()
                if k in ("a_true_mean", "b_true_mean", "a_gap", "b_gap", "a_success_rate", "b_success_rate")
            },
            flush=True,
        )
(RUNS_DIR / "summaries" / f"sweep{suffix}.json").write_text(dumps(rows), encoding="utf-8")
