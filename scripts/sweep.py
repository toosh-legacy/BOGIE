"""Budget x seed sweep of the headline experiment. Writes runs/summaries/sweep.json."""
import json
from rover_sim.experiments import ExperimentConfig, compare, run_a, run_b
from rover_sim.runs import RUNS_DIR, dumps

rows = []
for budget, kw in [("small", dict(n_initial=60, rounds=6, per_round=15)), ("default", {})]:
    for seed in range(3):
        cfg = ExperimentConfig(seed=seed, **kw)
        a, b = run_a(cfg), run_b(cfg)
        c = compare(a, b)
        row = {"budget": budget, "seed": seed, **{k: v for k, v in c.items()}, "run_a": a.path.name, "run_b": b.path.name}
        rows.append(row)
        print(budget, seed, {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items() if k in ("a_true_mean", "b_true_mean", "a_gap", "b_gap", "a_success_rate", "b_success_rate", "budget_each")}, flush=True)
(RUNS_DIR / "summaries" / "sweep.json").write_text(dumps(rows), encoding="utf-8")
