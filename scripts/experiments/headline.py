"""Run the headline experiment (Run A vs Run B) at full budget and write the comparison."""

import json
import sys

from rover_sim.data.runs import RUNS_DIR, dumps
from rover_sim.search.experiments import ExperimentConfig, compare, run_a, run_b

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cfg = ExperimentConfig(seed=seed)
a = run_a(cfg)
print("A done", a.path, flush=True)
b = run_b(cfg)
print("B done", b.path, flush=True)
out = RUNS_DIR / "summaries"
out.mkdir(parents=True, exist_ok=True)
c = compare(a, b, out / f"collapse_A_vs_B_seed{seed}.png")
c.update(
    {
        "run_a": a.path.name,
        "run_b": b.path.name,
        "seed": seed,
        "a_surrogate": a.results["surrogate_report"],
        "b_surrogate": b.results["surrogate_report"],
        "b_rounds": b.results["rounds"],
    }
)
(out / f"headline_seed{seed}.json").write_text(dumps(c), encoding="utf-8")
print(json.dumps({k: v for k, v in c.items() if not isinstance(v, (dict, list))}, indent=1))
