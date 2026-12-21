"""Generate -> CAD -> MuJoCo: how many generated designs survive every fidelity tier?

    python scripts/ml/generative_cad_eval.py             # 3 missions x 40 designs x 3 arms (~15-40 min)
    python scripts/ml/generative_cad_eval.py --quick     # smoke run (8 designs, 2 drives per arm)

Arms, each `--n` designs per mission, every design simulated on terrain seeds 0,1,2:
  random              uniform random valid designs (rejection sampling)
  cvae_guided         latest cVAE, 8x pool ranked by surrogate mean - 1*std (as `rover-sim generate --guided`)
  cvae_guided+cad     the same, with the exact CAD-feasibility check as a reject-and-resample filter

Per design: fast simulator -> OpenCascade B-rep + geometry.cad.feasibility -> MuJoCo drive of the
CAD-built rover over the route's hardest 12 m window (only fast-sim robust successes that passed
CAD, at most `--max-drives` per arm) -> STEP/GLB of survivors (run folder).

Also fits the cheap layout-feature CAD classifier (fidelity.design_pipeline.LearnedCadFilter)
leave-one-mission-out on the random + cvae_guided verdicts and reports what it would have kept.

Writes runs/summaries/generative_cad.{json,png}; per-design reports and CAD files go to
runs/<ts>-generative_cad-<hash>/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data.runs import new_run
from rover_sim.fidelity.design_pipeline import CadFeasibilityFilter, LearnedCadFilter, run_pipeline
from rover_sim.ml import generative as G
from rover_sim.ml.dataset import sample_valid_designs
from rover_sim.ml.surrogate import Ensemble
from rover_sim.paths import RUNS_DIR
from rover_sim.viz.webexport import generator_status

MISSIONS = ["mars_jezero_real_v1", "mars_steep_traverse_v1", "lunar_south_pole_v1"]
ARMS = ["random", "cvae_guided", "cvae_guided+cad"]
SEEDS = (0, 1, 2)


def propose(arm: str, gen, guide, cat, m, n: int, seed: int) -> tuple[list, dict, dict | None, float]:
    """Designs for one arm, generation metrics, CAD-filter stats and wall time."""
    t = time.perf_counter()
    if arm == "random":
        # a different random set per mission (CAD feasibility does not depend on the mission)
        ds = sample_valid_designs(cat, m, n, np.random.default_rng([seed, 7, sum(map(ord, m.id))]))
        return ds, {}, None, time.perf_counter() - t
    filt = CadFeasibilityFilter() if arm.endswith("+cad") else None
    r = G.generate(gen, m, n, cat, guidance=guide, seed=seed, verify_seeds=(0,), accept=filt)
    return r.designs, r.metrics, (filt.stats() if filt else None), time.perf_counter() - t


def classifier_study(verdicts: dict[str, list], cat) -> dict:
    """Leave-one-mission-out: fit the layout-feature classifier on two missions, screen the third."""
    out = {}
    for held in verdicts:
        train = [(d, ok) for mid, rows in verdicts.items() if mid != held for d, ok in rows]
        if not train:
            continue
        f = LearnedCadFilter().fit([d for d, _ in train], cat, [ok for _, ok in train])
        test = verdicts[held]
        y = np.array([ok for _, ok in test], bool)
        keep = f([d for d, _ in test], cat)
        out[held] = {
            "n_test": len(test),
            "raw_feasible_rate": round(float(y.mean()), 4),
            "kept_frac": round(float(keep.mean()), 4),
            "feasible_rate_after_filter": round(float(y[keep].mean()), 4) if keep.any() else None,
            "feasible_recall": round(float(keep[y].mean()), 4) if y.any() else None,
            "infeasible_rejected": round(float((~keep[~y]).mean()), 4) if (~y).any() else None,
            "n_train_failures": int(sum(not ok for _, ok in train)),
        }
    return out


def plot(summary: dict, path: Path) -> None:
    """Stage pass rates per mission and arm, plus CAD failure modes."""
    import matplotlib.pyplot as plt

    from rover_sim.viz import plots as P

    colors = [P.BASALT, P.OCHRE, P.RUST]
    mids = list(summary["missions"])
    keys = [
        ("fast_robust_rate", "Fast simulator: robust success"),
        ("cad_feasible_rate", "CAD feasible (OpenCascade checks)"),
        ("mujoco_pass_rate", "MuJoCo drive pass (hardest window)"),
        ("survival_rate", "End-to-end survival"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.4), facecolor=P.PAPER)
    x = np.arange(len(mids))
    w = 0.8 / len(ARMS)
    for ax, (key, title) in zip(axes, keys):
        for j, (arm, c) in enumerate(zip(ARMS, colors)):
            v = [summary["missions"][mid][arm]["pipeline"][key] for mid in mids]
            ax.bar(x + (j - 1) * w, [np.nan if a is None else a for a in v], w, color=c, label=arm)
        ax.set_xticks(x, [mid.replace("_v1", "") for mid in mids], rotation=15, fontsize=8)
        ax.set_ylim(0, 1.05)
        P._style(ax, title, "", "fraction of designs" if key == "fast_robust_rate" else "")
    axes[1].legend(fontsize=7, frameon=False, loc="lower left")
    ax = axes[4]
    modes = summary["pooled"]["cad_failure_modes"]
    names = sorted({k for arm in modes.values() for k in arm})
    for j, (arm, c) in enumerate(zip(ARMS, colors)):
        ax.barh(np.arange(len(names)) + (j - 1) * w, [modes[arm].get(k, 0) for k in names], w, color=c, label=arm)
    ax.set_yticks(np.arange(len(names)), names, fontsize=8)
    P._style(ax, "CAD failure modes (all missions)", "designs", "")
    fig.suptitle(
        f"Generate -> CAD -> MuJoCo: {summary['n_per_arm']} designs per arm and mission",
        color=P.INK,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor=P.PAPER)
    plt.close(fig)


def main() -> int:
    """Run the three arms on each mission, write the summary JSON and figure."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-drives", type=int, default=15, help="MuJoCo drives per arm and mission")
    ap.add_argument("--missions", nargs="+", default=MISSIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n, a.max_drives = 8, 2
    cat = experiment_catalog()
    st = generator_status(cat)
    if st["status"] != "ok":
        raise SystemExit(f"no compatible generator ({st}); run scripts/ml/generative_eval.py first")
    path = Path(st["path"])
    gen = G.DesignGenerator.load(path, cat)
    sur = sorted(path.glob("surrogate*/model.json"))
    if not sur:
        raise SystemExit(f"guided generation needs a surrogate under {path}/surrogate*/")
    guide = G.SurrogateGuidance(Ensemble.load(sur[0].parent), cat, k=1.0)
    cfg = {"n": a.n, "max_drives": a.max_drives, "missions": a.missions, "seed": a.seed, "sim_seeds": SEEDS}
    run = new_run("generative_cad", cfg, catalog_version=cat.version, model_version=gen.version)
    print(f"generator {gen.version}  run {run.path}")
    t_all = time.perf_counter()
    missions: dict = {}
    verdicts: dict[str, list] = {}
    for mid in a.missions:
        m = load_mission(mid)
        missions[mid] = {}
        verdicts[mid] = []
        for arm in ARMS:
            designs, gm, fstats, gen_s = propose(arm, gen, guide, cat, m, a.n, a.seed)
            print(f"\n{mid} / {arm}: {len(designs)} designs ({gen_s:.1f} s to propose)")
            rep = run_pipeline(
                designs,
                m,
                cat,
                sim_seeds=SEEDS,
                cad=True,
                mujoco=True,
                out_dir=run.sub(f"{mid}/{arm.replace('+', '_')}"),
                max_drives=a.max_drives,
                log=print,
            )
            s = rep.summary()
            run.write_json(f"{mid}/{arm.replace('+', '_')}/report.json", rep.to_json())
            missions[mid][arm] = {
                "propose_s": round(gen_s, 2),
                "generation": {k: gm[k] for k in ("raw_valid_frac", "accept_checked", "accept_pass_frac") if k in gm},
                "cad_filter": fstats,
                "pipeline": s,
            }
            if arm != "cvae_guided+cad":
                verdicts[mid] += [(designs[i], r.cad["passed"]) for i, r in enumerate(rep.designs)]
            print(
                f"  fast robust {s['fast_robust_rate']:.0%}  CAD ok {s['cad_feasible_rate']:.0%}  "
                f"MuJoCo pass {s['mujoco_pass_rate'] if s['mujoco_pass_rate'] is not None else 'n/a'} of {s['n_driven']}  "
                f"survive {s['survival_rate']:.0%}  modes {s['cad_failure_modes']}"
            )
    pooled: dict = {"cad_failure_modes": {}, "arms": {}}
    for arm in ARMS:
        rows = [missions[mid][arm]["pipeline"] for mid in a.missions]
        n = sum(r["n"] for r in rows)
        driven = sum(r["n_driven"] for r in rows)
        modes: dict[str, int] = {}
        for r in rows:
            for k, v in r["cad_failure_modes"].items():
                modes[k] = modes.get(k, 0) + v
        pooled["cad_failure_modes"][arm] = modes

        def wmean(key: str, weight: str = "n", rows=rows) -> float | None:
            pairs = [(r[key], r[weight]) for r in rows if r[key] is not None and r[weight]]
            return round(sum(v * k for v, k in pairs) / sum(k for _, k in pairs), 4) if pairs else None

        fast_cad_fail = [
            (r["cad_fail_given_fast_pass"], round(r["fast_robust_rate"] * r["n"]))
            for r in rows
            if r["cad_fail_given_fast_pass"] is not None
        ]
        pooled["arms"][arm] = {
            "n": n,
            "fast_robust_rate": wmean("fast_robust_rate"),
            "cad_feasible_rate": wmean("cad_feasible_rate"),
            "cad_fail_given_fast_pass": round(
                sum(v * k for v, k in fast_cad_fail) / max(sum(k for _, k in fast_cad_fail), 1), 4
            ),
            "n_driven": driven,
            "mujoco_pass_rate": wmean("mujoco_pass_rate", "n_driven"),
            "survival_rate": wmean("survival_rate"),
            "mean_stage_s": {
                st: round(float(np.mean([r["mean_stage_s"][st] for r in rows if r["mean_stage_s"][st] is not None])), 3)
                if any(r["mean_stage_s"][st] is not None for r in rows)
                else None
                for st in ("sim", "cad", "drive", "export")
            },
        }
    filt = [missions[mid]["cvae_guided+cad"]["cad_filter"] for mid in a.missions]
    pooled["cad_filter"] = {
        "checked": sum(f["checked"] for f in filt),
        "pass_frac_before_filter": round(
            sum(f["pass_frac"] * f["checked"] for f in filt) / max(sum(f["checked"] for f in filt), 1), 4
        ),
        "feasible_after_filter": pooled["arms"]["cvae_guided+cad"]["cad_feasible_rate"],
        "checks_per_accepted_design": round(sum(f["checked"] for f in filt) / max(a.n * len(a.missions), 1), 3),
    }
    summary = {
        "generator": gen.version,
        "catalog_version": cat.version,
        "n_per_arm": a.n,
        "sim_seeds": list(SEEDS),
        "max_drives_per_arm": a.max_drives,
        "drive": {"section_m": 12.0, "window": "mixed (rocks, climbs, side slope)", "terrain_seed": 0},
        "missions": missions,
        "pooled": pooled,
        "learned_cad_classifier": classifier_study(verdicts, cat),
        "wall_s": round(time.perf_counter() - t_all, 1),
        "run": run.path.relative_to(RUNS_DIR.parent).as_posix(),
    }
    out = RUNS_DIR / "summaries" / ("generative_cad_quick.json" if a.quick else "generative_cad.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    plot(summary, out.with_suffix(".png"))
    print(f"\nwrote {out} and {out.with_suffix('.png')} ({summary['wall_s'] / 60:.1f} min)")
    print(json.dumps(pooled, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
