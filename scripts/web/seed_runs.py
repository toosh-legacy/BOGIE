"""Seed the run database with complete mission runs and export the static snapshot.

Each run is what the web app's Mission view does live (`rover-sim serve`, POST /api/runs): a
random design, then up to 10 rounds of surrogate vs critic proposals (one to three changes each),
each design simulated on 3 terrain seeds and driven in MuJoCo for the animation. Runs go to
runs/studio.sqlite (an earlier run of the same mission and seed is replaced); a read-only copy
(decimated trajectories) goes to web/public/data/runs_snapshot/ so the site works without the
server.

Usage:
    python scripts/web/seed_runs.py                               # all 14 missions x seeds 0-2 (~45 min)
    python scripts/web/seed_runs.py --missions titan_dunes_v1 --seeds 3 --no-drives
    python scripts/web/seed_runs.py --export-only --stride 3      # re-export the snapshot
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.data.run_store import DEFAULT_DB, RunStore, export_snapshot
from rover_sim.paths import WEB_DIR
from rover_sim.search.iterate import load_models
from rover_sim.server import _missions, execute_run
from rover_sim.sim.simulator import SCORE_VERSION

OUT = WEB_DIR / "public" / "data" / "runs_snapshot"


def main() -> None:
    """Run the seeds, then export the snapshot."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--missions", nargs="+", default=None, help="default: every mission")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--max-iter", type=int, default=10)
    ap.add_argument("--no-drives", action="store_true")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stride", type=int, default=3, help="keep every Nth trajectory frame in the snapshot")
    ap.add_argument("--workers", type=int, default=4, help="MuJoCo drive processes (memory: keep it small)")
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
        pool = None if a.no_drives else ProcessPoolExecutor(max(1, min(a.workers, 4)))
        try:
            for mid in a.missions or [m["id"] for m in missions]:
                for seed in a.seeds:
                    for old in store.list_runs(mission=mid):
                        if old["seed"] == seed:
                            store.delete_run(old["id"])
                    t0 = time.time()
                    rid = store.create_run(mid, seed, a.max_iter, 3, cat.version, SCORE_VERSION)
                    execute_run(store, rid, mid, cat, models, seed, a.max_iter, 3, not a.no_drives, pool=pool)
                    run = store.get_run(rid)
                    print(
                        f"{mid} seed {seed}: {run['n_iterations']} iterations, {run['stop_reason']}, "
                        f"score {run['start_score']:.3f} -> {run['best_score']:.3f} ({time.time() - t0:.0f} s)",
                        flush=True,
                    )
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
    from rover_sim.viz.studio import schematic_payload

    scat = experiment_catalog()
    info = export_snapshot(
        store, a.out, missions, a.stride, schematic=lambda d, kept: schematic_payload(d, scat, top=kept)
    )
    print(f"snapshot: {info['files']} files, {info['bytes'] / 1e6:.2f} MB in {a.out}")


if __name__ == "__main__":
    main()
