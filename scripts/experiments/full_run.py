"""Full-extent headline experiment: missions x budgets x seeds, in parallel, with MuJoCo re-check.

    python scripts/experiments/full_run.py [--workers 8] [--seeds 10] [--no-mujoco]

Appends one JSON line per (mission, budget, seed) to runs/summaries/full_run.jsonl (resumable),
then `python scripts/experiments/full_run_report.py` aggregates with confidence intervals.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

MISSIONS = ["mars_rocky_v1", "mars_jezero_delta_v1", "mars_dust_season_v1", "mars_global_storm_v1", "mars_long_haul_v1"]
BUDGETS = {  # name -> ExperimentConfig overrides; total sims = n_initial + rounds*per_round + top_k(16)
    "b104": dict(n_initial=40, rounds=4, per_round=12),
    "b166": dict(n_initial=60, rounds=6, per_round=15),
    "b286": dict(n_initial=150, rounds=6, per_round=20),
    "b566": dict(),
}


def one(mission, budget, seed, mujoco, root):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from rover_sim.catalog.design import Design
    from rover_sim.catalog.experiment import experiment_catalog
    from rover_sim.catalog.mission import load_mission
    from rover_sim.search.experiments import ExperimentConfig, compare, run_a, run_b

    cfg = ExperimentConfig(mission=mission, seed=seed, **BUDGETS[budget])
    a, b = run_a(cfg, root=root), run_b(cfg, root=root)
    row = {
        "mission": mission,
        "budget": budget,
        "seed": seed,
        **compare(a, b),
        "run_a": str(a.path),
        "run_b": str(b.path),
    }
    if mujoco:
        from rover_sim.fidelity.verify import verify_many

        cat, m = experiment_catalog(), load_mission(mission)
        for tag, run in (("a", a), ("b", b)):
            top = [Design.model_validate(w["design"]) for w in sorted(run.winners, key=lambda w: -w["true"])[:3]]
            ch = verify_many(top, cat, m, terrain_seed=cfg.terrain_seed)
            row[f"{tag}_mujoco_pass"] = sum(c.passed for c in ch) / len(ch)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--no-mujoco", action="store_true")
    ap.add_argument("--missions", nargs="*", default=MISSIONS)
    args = ap.parse_args()
    from rover_sim.data.runs import RUNS_DIR

    out = RUNS_DIR / "summaries" / "full_run.jsonl"
    root = RUNS_DIR / "full_run"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["mission"], r["budget"], r["seed"]))
    jobs = [(m, b, s) for m in args.missions for b in BUDGETS for s in range(args.seeds) if (m, b, s) not in done]
    print(f"{len(jobs)} jobs, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, m, b, s, not args.no_mujoco, root): (m, b, s) for m, b, s in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:  # keep going; record the failure
                print("FAILED", futs[f], repr(e), flush=True)
                continue
            with out.open("a") as fh:
                fh.write(json.dumps(r, default=float) + "\n")
            print(
                f"[{i}/{len(jobs)}] {r['mission']} {r['budget']} s{r['seed']} A {r['a_pred_mean']:.3f}->{r['a_true_mean']:.3f} "
                f"B {r['b_pred_mean']:.3f}->{r['b_true_mean']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
