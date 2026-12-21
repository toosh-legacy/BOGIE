"""Fast-sim-only closed loop vs multi-fidelity loop (fast sim -> surrogate -> MuJoCo).

For each mission x seed (multifidelity.run_loop):
  * both arms share one screen: n_screen random designs fast-simulated, surrogate fit,
    GA on the surrogate, top GA candidates fast-simulated (equal fast-sim budget);
  * baseline picks the top-k by fast-sim score;
  * multi-fidelity drives the top of the ranking in MuJoCo over the route's hardest
    12 m window (<= verify_budget drives), learns a pass/fail correction, and picks the
    top-k MuJoCo passes;
  * every pick then drives the hardest window of held-out terrain seeds in MuJoCo.

Writes runs/summaries/multifidelity.json and .png.
Usage: python scripts/physics/multifidelity_run.py [--quick]
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.fidelity.multifidelity import LoopConfig, run_loop  # noqa: E402

OUT = ROOT / "runs" / "summaries"
MISSIONS = ("mars_rocky_v1", "lunar_south_pole_v1")
SEEDS = (0, 1, 2)


def main() -> None:
    quick = "--quick" in sys.argv
    try:
        cat = load_catalog()
    except FileNotFoundError:  # catalog migration in progress
        cat = load_catalog("v1")
    cfg = LoopConfig()
    if quick:
        cfg = replace(cfg, n_screen=80, ga_generations=4, n_candidates=10, verify_budget=3, holdout_seeds=(101,))
    runs = []
    t0 = time.time()
    for mid in MISSIONS[: 1 if quick else None]:
        mission = load_mission(mid)
        for seed in SEEDS[: 1 if quick else None]:
            print(f"[{time.time() - t0:6.0f}s] {mid} seed {seed}", flush=True)
            r = run_loop(cat, mission, seed, cfg)
            b, m = r["baseline"], r["multifidelity"]
            print(
                f"    baseline: {r['baseline_fail_in_mujoco']}/{b['n']} fail MuJoCo on the search route; held-out pass "
                f"{b['heldout_mujoco_pass_rate']:.2f}  | MF: held-out pass {m.get('heldout_mujoco_pass_rate', float('nan')):.2f} "
                f"(verify {r['verify_drives']} drives, {r['verify_s']:.0f} s)",
                flush=True,
            )
            runs.append(r)

    def agg(key: str, arm: str) -> float:
        v = [r[arm][key] for r in runs if r[arm].get("n")]
        return float(np.mean(v)) if v else float("nan")

    summary = {
        "runs": len(runs),
        "picks_per_arm": cfg.k,
        "baseline_winners_failing_mujoco": int(sum(r["baseline_fail_in_mujoco"] for r in runs)),
        "baseline_winners_total": int(sum(r["baseline"]["n"] for r in runs)),
        "heldout_mujoco_pass_rate": {
            "baseline": agg("heldout_mujoco_pass_rate", "baseline"),
            "multifidelity": agg("heldout_mujoco_pass_rate", "multifidelity"),
        },
        "robust_fraction": {
            "baseline": agg("robust_fraction", "baseline"),
            "multifidelity": agg("robust_fraction", "multifidelity"),
        },
        "fast_score_mean": {
            "baseline": agg("fast_score_mean", "baseline"),
            "multifidelity": agg("fast_score_mean", "multifidelity"),
        },
        "heldout_fast_score_mean": {
            "baseline": agg("heldout_fast_score_mean", "baseline"),
            "multifidelity": agg("heldout_fast_score_mean", "multifidelity"),
        },
        "mean_screen_s": float(np.mean([r["screen_s"] for r in runs])),
        "mean_verify_s": float(np.mean([r["verify_s"] for r in runs])),
        "mean_verify_drives": float(np.mean([r["verify_drives"] for r in runs])),
        "mf_runs_short_of_k": int(sum(r["multifidelity"].get("n", 0) < cfg.k for r in runs)),
        "budget_note": "Both arms share the same fast-sim screen (equal fast-sim budget). The multi-fidelity arm "
        "adds mean_verify_s of MuJoCo wall-clock; fast sims cost ~1e-4 s each, so the baseline "
        "could not buy robustness with that time - its ranking has no rigid-body signal at all.",
        "total_s": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    name = "multifidelity_quick" if quick else "multifidelity"
    (OUT / f"{name}.json").write_text(
        json.dumps(
            {"config": asdict(cfg), "missions": MISSIONS, "seeds": SEEDS, "summary": summary, "runs": runs}, indent=2
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    labels = [f"{r['mission'].split('_v')[0]}\nseed {r['seed']}" for r in runs]
    x = np.arange(len(runs))
    for ax, key, title in (
        (axes[0], "heldout_mujoco_pass_rate", "Held-out MuJoCo pass rate of picks"),
        (axes[1], "heldout_fast_score_mean", "Held-out fast-sim score of picks"),
    ):
        ax.bar(x - 0.2, [r["baseline"].get(key, np.nan) for r in runs], 0.4, label="fast-sim only", color="#4C78A8")
        ax.bar(
            x + 0.2, [r["multifidelity"].get(key, np.nan) for r in runs], 0.4, label="multi-fidelity", color="#F58518"
        )
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    ax = axes[2]
    ax.bar(x, [r["baseline_fail_in_mujoco"] for r in runs], color="#E45756")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, cfg.k + 0.5)
    ax.set_title(f"Fast-sim top-{cfg.k} that fail the MuJoCo drive")
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Fast-sim-only vs multi-fidelity selection (equal fast-sim budget)")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=130)
    print(f"wrote {OUT / name}.json/.png ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
