"""End-to-end demo: flown-rover gallery, small-budget headline (A vs B), repair demo.

    python scripts/demo.py [--seed N]

Writes everything under runs/ and prints the paths. Takes about a minute on a laptop CPU.
"""

import argparse
import time

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import load_catalog
from rover_sim.data.runs import new_run
from rover_sim.search.fixing import crippled_perseverance, export_repair_gallery, repair_loop
from rover_sim.sim.simulator import simulate_batch
from rover_sim.viz.gallery import GalleryEntry, export_gallery

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
t0 = time.time()
m = load_mission("mars_rocky_v1")

cat = load_catalog()
run = new_run("demo", {"seed": a.seed}, catalog_version=cat.version)
ds = [from_rover(cat, r) for r in cat.rovers]
rs = simulate_batch(ds, m, cat, seed=a.seed)
print("1. flown rovers on", m.id)
for r, x in zip(cat.rovers, rs):
    print(f"   {r:13s} {x.mode.value:13s} score {x.score:.3f}")
g = export_gallery(
    [GalleryEntry(d, r, x.score, x.mode.value) for d, r, x in zip(ds, cat.rovers, rs)],
    cat,
    run.path / "gallery",
    title="Flown rovers on Mars rocky v1",
    png=True,
)
print("   gallery:", g)

cat2 = experiment_catalog()
t = repair_loop(crippled_perseverance(cat2), cat2, m, budget=8, seed=a.seed)
print(
    f"2. repair: crippled Perseverance {t.start_result.mode.value} -> {t.final_result.mode.value} in {t.sims_used} sims"
)
print("   gallery:", export_repair_gallery([("crippled Perseverance", t)], cat2, run.path / "repair") / "index.html")

try:
    from rover_sim.search.experiments import ExperimentConfig, compare, run_a, run_b
except ImportError:
    print("3. headline skipped: install the [ml] extra (torch)")
else:
    cfg = ExperimentConfig(seed=a.seed, n_initial=60, rounds=6, per_round=15)
    A, B = run_a(cfg), run_b(cfg)
    c = compare(A, B, run.path / "collapse_A_vs_B.png")
    print(
        f"3. headline at {c['budget_each']} sims: A predicted {c['a_pred_mean']:.3f} / true {c['a_true_mean']:.3f};"
        f" B predicted {c['b_pred_mean']:.3f} / true {c['b_true_mean']:.3f}"
    )
    print("   plot:", run.path / "collapse_A_vs_B.png")
print(f"done in {time.time() - t0:.0f} s -> {run.path}")
