"""Seed the run database with a few complete mission runs and export the static snapshot.

Each run is what the web app's Mission view does live (`rover-sim serve`, POST /api/runs): a
random design, then up to 10 rounds of surrogate vs critic part swaps, each design simulated on
3 terrain seeds and driven in MuJoCo for the animation. Runs go to runs/studio.sqlite; a
read-only copy (decimated trajectories) goes to web/public/data/runs_snapshot/ so the site works
without the server.

Usage:
    python scripts/web/seed_runs.py                               # 4 missions x seeds 0, 1
    python scripts/web/seed_runs.py --missions titan_dunes_v1 --seeds 3 --no-drives
    python scripts/web/seed_runs.py --export-only                 # re-export the snapshot
"""

from __future__ import annotations

import argparse
import time

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.data.run_store import DEFAULT_DB, RunStore, export_snapshot
from rover_sim.paths import WEB_DIR
from rover_sim.search.iterate import load_models
from rover_sim.server import _missions, execute_run
from rover_sim.sim.simulator import SCORE_VERSION

DEFAULT_MISSIONS = ["mars_jezero_real_v1", "lunar_south_pole_v1", "titan_dunes_v1", "europa_ice_v1"]
OUT = WEB_DIR / "public" / "data" / "runs_snapshot"


def main() -> None:
    """Run the seeds, then export the snapshot."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--missions", nargs="+", default=DEFAULT_MISSIONS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--no-drives", action="store_true")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stride", type=int, default=2, help="keep every Nth trajectory frame in the snapshot")
    ap.add_argument("--export-only", action="store_true")
    a = ap.parse_args()

    from rover_sim.catalog.mission import load_mission
    from rover_sim.sim.terrain_classes import suspects

    store = RunStore(a.db)
    missions = []
    for m in _missions():
        sp = suspects(load_mission(m["id"]))
        store.set_suspects(m["id"], sp)
        missions.append({**m, "suspects": sp})
    if not a.export_only:
        cat = experiment_catalog()
        models = load_models(cat)
        print("models:", "; ".join(models.notes))
        for mid in a.missions:
            for seed in a.seeds:
                t0 = time.time()
                rid = store.create_run(mid, seed, a.max_iter, 3, cat.version, SCORE_VERSION)
                execute_run(store, rid, mid, cat, models, seed, a.max_iter, 3, not a.no_drives)
                run = store.get_run(rid)
                print(
                    f"{mid} seed {seed}: {run['n_iterations']} iterations, {run['stop_reason']}, "
                    f"score {run['start_score']:.3f} -> {run['best_score']:.3f} ({time.time() - t0:.0f} s)"
                )
    info = export_snapshot(store, a.out, missions, a.stride)
    print(f"snapshot: {info['files']} files, {info['bytes'] / 1e6:.2f} MB in {a.out}")


if __name__ == "__main__":
    main()
