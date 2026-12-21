"""Phase 5 exit experiment: does experience on rocky terrain help search on held-out sandy terrain?

1. Log 1500 random valid designs simulated on mars_rocky_v1 into a fresh experience DB.
2. On mars_sandy_v1 (never in the log), run the GA with the *simulator* as fitness from
   (a) a cold random valid population and (b) a warm population proposed from rocky credit stats.
3. Compare initial population quality and generations to reach a good design, over seeds.
"""

import numpy as np

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data.experience import ExperienceLog, credit_report
from rover_sim.data.runs import dumps, new_run
from rover_sim.ml.dataset import sample_valid_designs
from rover_sim.search.genetic import GAConfig, GeneticSearch
from rover_sim.search.learning import generations_to, learned_rows, warm_start_population
from rover_sim.sim.simulator import simulate_batch
from rover_sim.viz.plots import curve_plot

cat = experiment_catalog()
rocky, sandy = load_mission("mars_rocky_v1"), load_mission("mars_sandy_v1")
run = new_run("transfer", {"n_log": 1500, "pop": 40, "gens": 15, "seeds": 5}, catalog_version=cat.version)
log = ExperienceLog(run.path / "experience.sqlite")
ds = sample_valid_designs(cat, rocky, 1500, np.random.default_rng(0))
log.record(ds, simulate_batch(ds, rocky, cat, seed=0), rocky, cat, run_id=run.path.name)
rows = learned_rows(log, sandy)
(run.path / "credit_report_rocky.txt").write_text(credit_report(rows, cat, "rocky"), encoding="utf-8")


def fit(designs):
    return np.array([r.score for r in simulate_batch(designs, sandy, cat, seed=0)])


THRESH = 0.9
out = {"threshold": THRESH, "seeds": []}
curves = {"cold": [], "warm": []}
for s in range(5):
    rec = {"seed": s}
    for name in ("cold", "warm"):
        rng = np.random.default_rng(100 + s)
        init = (
            sample_valid_designs(cat, sandy, 40, rng)
            if name == "cold"
            else warm_start_population(cat, sandy, rows, 40, rng)
        )
        h = GeneticSearch(cat, sandy, fit, GAConfig(pop=40, generations=15, seed=200 + s), initial=init).run()
        rec[name] = {
            "init_mean": h.mean[0],
            "init_best": h.best[0],
            "final_best": h.best[-1],
            "gens_to_thresh": generations_to(h.best, THRESH),
            "best_curve": h.best,
        }
        curves[name].append(h.best)
    out["seeds"].append(rec)
    print(
        s,
        {
            n: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec[n].items() if k != "best_curve"}
            for n in ("cold", "warm")
        },
        flush=True,
    )

for name in ("cold", "warm"):
    out[f"{name}_init_mean"] = float(np.mean([r[name]["init_mean"] for r in out["seeds"]]))
    out[f"{name}_final_best"] = float(np.mean([r[name]["final_best"] for r in out["seeds"]]))
    g = [r[name]["gens_to_thresh"] for r in out["seeds"]]
    out[f"{name}_gens_to_thresh"] = g
curve_plot(
    run.path / "transfer_curve.png",
    {
        "cold start (mean best)": list(np.mean(curves["cold"], 0)),
        "warm start from rocky experience": list(np.mean(curves["warm"], 0)),
    },
    "Held-out sandy terrain: GA best simulated score",
    "generation",
    "best score",
)
run.write_json("results.json", out)
from rover_sim.data.runs import RUNS_DIR

(RUNS_DIR / "summaries" / "transfer.json").write_text(
    dumps({k: v for k, v in out.items() if k != "seeds"} | {"run": run.path.name}), encoding="utf-8"
)
print({k: v for k, v in out.items() if k != "seeds"})
