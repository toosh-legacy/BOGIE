"""Phase 6 demo: repair crippled Perseverance + a batch of random failed designs."""

import collections

import numpy as np

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data.runs import RUNS_DIR, dumps, new_run
from rover_sim.ml.dataset import sample_valid_designs
from rover_sim.search.fixing import crippled_perseverance, export_repair_gallery, repair_loop
from rover_sim.sim.simulator import simulate_batch

cat, m = experiment_catalog(), load_mission("mars_rocky_v1")
run = new_run("repair", {"budget": 8, "n_random": 200}, catalog_version=cat.version)
demo = repair_loop(crippled_perseverance(cat), cat, m, budget=8)
ds = sample_valid_designs(cat, m, 200, np.random.default_rng(42))
failed = [d for d, r in zip(ds, simulate_batch(ds, m, cat, seed=0)) if r.mode.value != "SUCCESS"]
traces = [repair_loop(d, cat, m, budget=8) for d in failed]
by = collections.defaultdict(lambda: [0, 0])
for t in traces:
    by[t.start_result.mode.value][0] += 1
    by[t.start_result.mode.value][1] += t.final_result.mode.value == "SUCCESS"
fixed = sum(v[1] for v in by.values())
summary = {
    "crippled_demo": demo.to_json(),
    "random_failed": len(traces),
    "repaired_to_success": fixed,
    "rate": fixed / max(len(traces), 1),
    "by_mode": {k: {"n": v[0], "fixed": v[1]} for k, v in by.items()},
    "mean_sims_used": float(np.mean([t.sims_used for t in traces])),
    "run": run.path.name,
}
examples = [("crippled Perseverance", demo)] + [
    (f"random #{i} ({t.start_result.mode.value})", t)
    for i, t in enumerate(traces)
    if t.final_result.mode.value == "SUCCESS"
][:5]
export_repair_gallery(examples, cat, run.path / "gallery")
run.write_json("results.json", summary)
(RUNS_DIR / "summaries" / "repair.json").write_text(dumps(summary), encoding="utf-8")
print({k: v for k, v in summary.items() if k != "crippled_demo"})
print(
    "demo",
    demo.start_result.mode.value,
    "->",
    demo.final_result.mode.value,
    [(s.slot, s.new, s.accepted) for s in demo.steps],
)
