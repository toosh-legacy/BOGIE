"""Single-change vs multi-change proposals in mission runs: stuck seeds and a small ablation.

    python scripts/experiments/multichange.py               # 4 missions x seeds 0-4, both modes (~10 min)
    python scripts/experiments/multichange.py --seeds 0 1   # quicker

Each run is `search.run_loop.run_iterations` exactly as the server runs it (random start, up to 10
rounds, fast simulator on 3 terrain seeds, surrogate with the three-seed calibration), without the
MuJoCo drives (they do not affect decisions). The only difference between the arms is
`max_changes`: 1 (each proposer makes one change per round, the original loop) or 3 (surrogate
beam over combinations; critic bundles coupled repairs and escalates when stalled).

Reported per arm: final best score (mean over the 3 seeds), share of runs whose best design
finishes every seed, iterations used, iterations to converge (converged runs), fast-simulator
evaluations used (designs x seeds), stop reasons, and paired wins. The two stuck seeds from the
original snapshot (Europa ice seed 0, lunar south pole seed 0) are listed separately, with the
snapshot's numbers when the old snapshot is still on disk.

Outputs runs/summaries/multichange.{json,png}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim.catalog.experiment import experiment_catalog  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.paths import RUNS_DIR, WEB_DIR  # noqa: E402
from rover_sim.search.iterate import load_models  # noqa: E402
from rover_sim.search.run_loop import run_iterations  # noqa: E402

MISSIONS = ["mars_jezero_real_v1", "lunar_south_pole_v1", "titan_dunes_v1", "europa_ice_v1"]
STUCK = [("europa_ice_v1", 0), ("lunar_south_pole_v1", 0)]
OUT = RUNS_DIR / "summaries"
SNAP = WEB_DIR / "public" / "data" / "runs_snapshot" / "index.json"


def one_run(mission_id: str, seed: int, cat, models, max_changes: int) -> dict:
    t0 = time.time()
    its, done = [], None
    for rec in run_iterations(
        load_mission(mission_id), cat, seed, 10, 3, models=models, max_changes=max_changes, play=False
    ):
        if rec.get("done"):
            done = rec
        else:
            its.append(rec)
    start = its[0]["entries"][0]["sim"]
    rounds = its[1:]
    kept_multi = sum(1 for it in rounds for e in it["entries"] if e["kept"] and e["n_changes"] > 1)
    return {
        "mission": mission_id,
        "seed": seed,
        "max_changes": max_changes,
        "start_score": start["score"],
        "best_score": done["best_score"],
        "best_robust": done["best_mode"] == "SUCCESS",  # the worst seed's mode: SUCCESS = every seed
        "best_mode": done["best_mode"],
        "n_iterations": done["n_iterations"],
        "stop_reason": done["stop_reason"],
        "converge_iter": done["n_iterations"] if done["stop_reason"] == "converged" else None,
        "n_sims": done["n_sims"],
        "won": {r: sum(1 for it in rounds if it["winner"] == r) for r in ("surrogate", "critic", "tie")},
        "kept_multi": kept_multi,
        "proposals_multi": sum(1 for it in rounds for e in it["entries"] if e["n_changes"] > 1),
        "proposals": sum(len(it["entries"]) for it in rounds),
        "trajectory": [it["current_score"] for it in its],
        "kept_labels": [e["label"] for it in rounds for e in it["entries"] if e["kept"]],
        "seconds": round(time.time() - t0, 1),
    }


def arm_summary(rows: list[dict]) -> dict:
    conv = [r["converge_iter"] for r in rows if r["converge_iter"] is not None]
    stops = {}
    for r in rows:
        stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
    return {
        "runs": len(rows),
        "mean_best_score": float(np.mean([r["best_score"] for r in rows])),
        "median_best_score": float(np.median([r["best_score"] for r in rows])),
        "robust_share": float(np.mean([r["best_robust"] for r in rows])),
        "mean_iterations": float(np.mean([r["n_iterations"] for r in rows])),
        "converged": len(conv),
        "mean_converge_iter": float(np.mean(conv)) if conv else None,
        "mean_sims": float(np.mean([r["n_sims"] for r in rows])),
        "stop_reasons": stops,
        "kept_multi_changes": int(sum(r["kept_multi"] for r in rows)),
        "multi_change_proposals": int(sum(r["proposals_multi"] for r in rows)),
        "proposals": int(sum(r["proposals"] for r in rows)),
    }


def snapshot_before() -> dict:
    """The stuck seeds as the previous snapshot recorded them (if still on disk)."""
    if not SNAP.exists():
        return {}
    s = json.loads(SNAP.read_text(encoding="utf-8"))
    out = {}
    for mid, seed in STUCK:
        r = next((r for r in s["runs"] if r["mission"] == mid and r["seed"] == seed), None)
        if r is not None:
            out[f"{mid}:{seed}"] = {
                k: r[k] for k in ("start_score", "best_score", "n_iterations", "stop_reason", "best_mode")
            }
    return out


def plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    single = {(r["mission"], r["seed"]): r for r in res["runs"] if r["max_changes"] == 1}
    multi = {(r["mission"], r["seed"]): r for r in res["runs"] if r["max_changes"] > 1}
    keys = sorted(single.keys() & multi.keys())
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    colors = {m: c for m, c in zip(MISSIONS, ("#b5522b", "#5b6b8c", "#c49a2c", "#2f6f5e"))}
    for k in keys:
        ax[0].scatter(single[k]["best_score"], multi[k]["best_score"], color=colors.get(k[0], "k"), s=28)
    ax[0].plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    ax[0].set_xlabel("best score, single change")
    ax[0].set_ylabel("best score, multi-change")
    ax[0].set_xlim(-0.02, 1.02)
    ax[0].set_ylim(-0.02, 1.02)
    for m, c in colors.items():
        ax[0].scatter([], [], color=c, label=m.replace("_v1", "").replace("_", " "), s=20)
    ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    a1, a2 = res["arms"]["single"], res["arms"]["multi"]
    lab = ["mean best\nscore", "robust\nshare", "converged\nshare"]
    v1 = [a1["mean_best_score"], a1["robust_share"], a1["converged"] / a1["runs"]]
    v2 = [a2["mean_best_score"], a2["robust_share"], a2["converged"] / a2["runs"]]
    x = np.arange(3)
    ax[1].bar(x - 0.18, v1, 0.36, color="#9a9a9a", label="single change")
    ax[1].bar(x + 0.18, v2, 0.36, color="#2f6f5e", label="multi-change")
    ax[1].set_xticks(x, lab)
    ax[1].set_ylim(0, 1)
    ax[1].legend(fontsize=8, frameon=False)
    ax[2].bar([0, 1], [a1["mean_iterations"], a2["mean_iterations"]], color=["#9a9a9a", "#2f6f5e"])
    ax2 = ax[2].twinx()
    ax2.plot([0, 1], [a1["mean_sims"], a2["mean_sims"]], "ko-", ms=5)
    ax[2].set_xticks([0, 1], ["single", "multi"])
    ax[2].set_ylabel("iterations per run (bars)")
    ax2.set_ylabel("simulator evaluations per run (dots)")
    for a in (*ax, ax2):
        a.spines[["top"]].set_visible(False)
    fig.suptitle(f"Mission runs, single vs multi-change proposals ({len(keys)} paired runs)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--missions", nargs="+", default=MISSIONS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    before = snapshot_before()
    cat = experiment_catalog()
    models = load_models(cat)
    print("models:", "; ".join(models.notes))
    rows = []
    for mid in a.missions:
        for seed in a.seeds:
            for mc in (1, 3):
                r = one_run(mid, seed, cat, models, mc)
                rows.append(r)
                print(
                    f"{mid:22s} seed {seed} max_changes {mc}: {r['start_score']:.3f} -> {r['best_score']:.3f}"
                    f" ({r['stop_reason']}, {r['n_iterations']} it, {r['n_sims']} sims, {r['kept_multi']} multi kept)"
                )
    for mid, seed in STUCK:
        if not any(r["mission"] == mid and r["seed"] == seed for r in rows):
            rows += [one_run(mid, seed, cat, models, mc) for mc in (1, 3)]
    single = [r for r in rows if r["max_changes"] == 1 and r["mission"] in a.missions and r["seed"] in a.seeds]
    multi = [r for r in rows if r["max_changes"] == 3 and r["mission"] in a.missions and r["seed"] in a.seeds]
    pairs = {(r["mission"], r["seed"]): r for r in single}
    better = sum(1 for r in multi if r["best_score"] > pairs[(r["mission"], r["seed"])]["best_score"] + 1e-3)
    worse = sum(1 for r in multi if r["best_score"] < pairs[(r["mission"], r["seed"])]["best_score"] - 1e-3)
    per_mission = {
        mid: {
            "single": arm_summary([r for r in single if r["mission"] == mid]),
            "multi": arm_summary([r for r in multi if r["mission"] == mid]),
        }
        for mid in a.missions
    }
    stuck = {
        f"{mid}:{seed}": {
            "snapshot_before": before.get(f"{mid}:{seed}"),
            **{
                ("single" if r["max_changes"] == 1 else "multi"): {
                    k: r[k]
                    for k in (
                        "start_score",
                        "best_score",
                        "best_mode",
                        "n_iterations",
                        "stop_reason",
                        "n_sims",
                        "kept_labels",
                    )
                }
                for r in rows
                if r["mission"] == mid and r["seed"] == seed
            },
        }
        for mid, seed in STUCK
    }
    res = {
        "missions": a.missions,
        "seeds": a.seeds,
        "max_iter": 10,
        "n_terrain_seeds": 3,
        "surrogate_notes": models.notes,
        "arms": {"single": arm_summary(single), "multi": arm_summary(multi)},
        "paired": {"multi_better": better, "multi_worse": worse, "same": len(multi) - better - worse},
        "per_mission": per_mission,
        "stuck_seeds": stuck,
        "runs": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "multichange.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot(res, OUT / "multichange.png")
    print(json.dumps({k: res[k] for k in ("arms", "paired")}, indent=1))
    print(json.dumps(stuck, indent=1))


if __name__ == "__main__":
    main()
