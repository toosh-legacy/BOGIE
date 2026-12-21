"""Cross-check the fast simulator against MuJoCo rigid-body sims.

Part 1, static checks (`--static`), primitive MJCF (mujoco_check.py), Mars gravity:
  * step height climbed     vs physics.rock_limit_m
  * side-slope tip angle    vs physics.critical_side_slope_deg
  * steepest ramp climbed   vs physics.max_climbable_slope_deg (soil_slip=0; report only)
  -> runs/summaries/physics_validation.json ("rovers") and physics_validation.png

Part 2, dynamic route drives (`--drives`, default), CAD-built articulated MJCF
(mujoco_rover.py): every flown rover drives the steepest / rockiest / most
side-sloped 12 m window of several mission routes under motor control; the fast
simulator judges the same window (multifidelity.fast_section). Reports pass/fail
and failure-class agreement and the tractive energy ratio MuJoCo / fast sim.
  -> physics_validation.json ("route_drives") and physics_validation_drives.png

Usage: python scripts/physics/validate_physics.py [--static] [--drives]
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.fidelity import mujoco_check as mc  # noqa: E402
from rover_sim.sim import physics as ph  # noqa: E402

G_MARS = 3.71
OUT = ROOT / "runs" / "summaries"

METRICS = [
    ("step_m", "Step height climbed (m)"),
    ("tip_deg", "Side-slope tip angle (deg)"),
    ("ramp_deg", "Max ramp climbed (deg)"),
]


def rel(a: float, b: float) -> float:
    return (b - a) / a if a else float("nan")


def static_checks() -> None:
    cat = _catalog()
    mission = load_mission("mars_rocky_v1").model_copy(update={"gravity_mps2": G_MARS})
    rows = []
    t0 = time.time()
    for rid in cat.rovers:
        d = from_rover(cat, rid)
        p = ph.design_params([d], cat, mission)
        grip = float(p.grip[0])
        row = {
            "rover": rid,
            "suspension": mc.layout(d, cat).suspension_kind,
            "wheel_d_m": float(p.wheel_d[0]),
            "grip": grip,
            "analytic": {
                "step_m": float(ph.rock_limit_m(p)[0]),
                "tip_deg": float(ph.critical_side_slope_deg(p)[0]),
                "ramp_deg": float(ph.max_climbable_slope_deg(p, 0.0)[0]),
                "ramp_coulomb_deg": math.degrees(math.atan(grip)),
                "pitch_deg": float(ph.critical_pitch_deg(p)[0]),
            },
            "mujoco": {
                "step_m": mc.max_step_height(d, cat, G_MARS),
                "step_mu1_m": mc.max_step_height(d, cat, G_MARS, wheel_mu=1.0),
                "tip_deg": mc.tip_side_slope_deg(d, cat, G_MARS),
                "ramp_deg": mc.max_ramp_deg(d, cat, G_MARS),
            },
        }
        row["rel_err"] = {k: rel(row["analytic"][k], row["mujoco"][k]) for k, _ in METRICS}
        rows.append(row)
        print(f"  {rid:<13} done ({time.time() - t0:5.1f} s)", flush=True)

    notes = [
        "Step: MuJoCo uses Coulomb friction at the wheel grip (no grousers, rigid ground) and a "
        "full-width step; a rocker-bogie then climbs ~0.6-0.9 wheel radius, far below the analytic "
        "'~1 wheel diameter'. With mu=1.0 (grouser-like interlock) it climbs more (step_mu1_m). "
        "The analytic rocker-bogie rock limit is optimistic for low-friction contact.",
        "Tip: analytic CoM-over-track-line geometry agrees with the rigid-body sweep within a few "
        "degrees; MuJoCo is slightly lower (suspension/body compliance, dynamic sweep at 5 deg/s, "
        "and 'uphill wheels < 2% load' trigger).",
        "Ramp: MuJoCo has no rolling resistance; its limit sits a little below atan(mu) because "
        "of soft-contact creep and drive-torque reaction unloading wheels. Report only.",
        "Simplifications: rocker/bogie links do not collide; slopes via rotated gravity; no sinkage.",
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    out = _load_out()
    out.update({"gravity_mps2": G_MARS, "timestep_s": mc.TIMESTEP, "rovers": rows, "notes": notes})
    (OUT / "physics_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- table
    hdr = f"{'rover':<13}" + "".join(f"{k:>26}" for k, _ in METRICS) + f"{'step mu=1':>11}"
    print("\n" + hdr)
    print(" " * 13 + "".join(f"{'analytic / mujoco (err)':>26}" for _ in METRICS))
    for r in rows:
        cells = "".join(
            f"{r['analytic'][k]:>9.3g} / {r['mujoco'][k]:<7.3g}({r['rel_err'][k]:+5.0%})" for k, _ in METRICS
        )
        print(f"{r['rover']:<13}{cells}{r['mujoco']['step_mu1_m']:>10.3g}")
    for k, _ in METRICS:
        e = np.array([abs(r["rel_err"][k]) for r in rows])
        print(f"mean |rel err| {k:<9}: {e.mean():.0%}  (max {e.max():.0%})")
    print("\nNotes:")
    for n in notes:
        print(" -", n)

    # ---------------------------------------------------------------- plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["rover"] for r in rows]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (k, title) in zip(axes, METRICS):
        a = [r["analytic"][k] for r in rows]
        m = [r["mujoco"][k] for r in rows]
        ax.bar(x - 0.2, a, 0.4, label="analytic", color="#4C78A8")
        ax.bar(x + 0.2, m, 0.4, label="MuJoCo", color="#F58518")
        if k == "step_m":
            ax.scatter(
                x + 0.2,
                [r["mujoco"]["step_mu1_m"] for r in rows],
                marker="_",
                s=200,
                color="k",
                label="MuJoCo, mu=1.0",
                zorder=3,
            )
        ax.set_xticks(x, names, rotation=35, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Analytic model vs MuJoCo rigid-body cross-check (g = {G_MARS} m/s$^2$)")
    fig.tight_layout()
    fig.savefig(OUT / "physics_validation.png", dpi=130)
    print(f"\nwrote {OUT / 'physics_validation.json'} and .png ({time.time() - t0:.1f} s)")


# ============================================================================ dynamic route drives

DRIVE_MISSIONS = ("mars_rocky_v1", "mars_jezero_delta_v1", "lunar_south_pole_v1")
WINDOW_KINDS = ("slope", "rock", "side")
SECTION_M = 12.0
# fast-sim failure class -> the MuJoCo outcomes that count as the same class
CLASS_MATCH = {"pass": {"pass"}, "stall": {"stall"}, "rock": {"stall", "high_centre"}, "tip": {"tip"}}


def _catalog():
    try:
        return load_catalog()
    except FileNotFoundError:  # catalog migration in progress
        return load_catalog("v1")


def _load_out() -> dict:
    f = OUT / "physics_validation.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def route_drives() -> None:
    from rover_sim.fidelity import mujoco_rover as mr
    from rover_sim.fidelity.multifidelity import fast_section
    from rover_sim.sim.terrain import generate_terrain

    cat = _catalog()
    designs = [from_rover(cat, rid) for rid in cat.rovers]
    rows = []
    t0 = time.time()
    for mid in DRIVE_MISSIONS:
        mission = load_mission(mid)
        terrain = generate_terrain(mission.terrain, 0)
        for kind in WINDOW_KINDS:
            st = mr.hardest_start(terrain, SECTION_M, kind)
            fast = fast_section(designs, cat, mission, terrain, st, SECTION_M)
            for rid, d, f in zip(cat.rovers, designs, fast):
                r = mr.drive_route(d, cat, mission, terrain, SECTION_M, seed=0, start_m=st)
                sec = mr.route_section(terrain, st, SECTION_M, mc.layout(d, cat).track_width_m, 0).summary()
                row = {
                    "mission": mid,
                    "window": kind,
                    "rover": rid,
                    "start_m": st,
                    "section": sec,
                    "fast": f,
                    "mujoco": r.to_json(),
                }
                row["agree_pass"] = (f["outcome"] == "pass") == (r.outcome == "pass")
                row["agree_class"] = r.outcome in CLASS_MATCH.get(f["outcome"], set())
                both = f["outcome"] == "pass" and r.outcome == "pass"
                row["energy_ratio"] = (
                    (r.energy_j_per_m / f["energy_j_per_m"]) if both and f["energy_j_per_m"] > 0 else None
                )
                rows.append(row)
                print(
                    f"  {mid:<22}{kind:<6}{rid:<13} fast={f['outcome']:<6} mujoco={r.outcome:<12}"
                    f"E={row['energy_ratio'] if row['energy_ratio'] is None else round(row['energy_ratio'], 2)!s:<6}"
                    f"wall={r.wall_s:5.1f}s",
                    flush=True,
                )
    n = len(rows)
    ratios = np.array([r["energy_ratio"] for r in rows if r["energy_ratio"] is not None])
    walls = np.array([r["mujoco"]["wall_s"] for r in rows])
    conf: dict[str, dict[str, int]] = {}
    for r in rows:
        conf.setdefault(r["fast"]["outcome"], {}).setdefault(r["mujoco"]["outcome"], 0)
        conf[r["fast"]["outcome"]][r["mujoco"]["outcome"]] += 1
    summary = {
        "drives": n,
        "pass_fail_agreement": float(np.mean([r["agree_pass"] for r in rows])),
        "class_agreement": float(np.mean([r["agree_class"] for r in rows])),
        "confusion_fast_to_mujoco": conf,
        "energy_ratio_median": float(np.median(ratios)) if len(ratios) else None,
        "energy_ratio_iqr": [float(np.percentile(ratios, 25)), float(np.percentile(ratios, 75))]
        if len(ratios)
        else None,
        "energy_ratio_n": int(len(ratios)),
        "wall_s_median": float(np.median(walls)),
        "wall_s_max": float(walls.max()),
        "section_m": SECTION_M,
        "timestep_s": mr.TIMESTEP,
        "total_s": round(time.time() - t0, 1),
    }
    out = _load_out()
    out["route_drives"] = {
        "summary": summary,
        "rows": rows,
        "notes": [
            "MuJoCo: CAD-derived articulated rover on a rigid heightfield of the route section; friction = grip x (1 - soil slip)"
            " per segment; no sinkage, so terramechanics-only failures (soft-soil stall) can only show up in the fast sim.",
            "Fast sim: first fatal hazard in the section's segments (simulator.segment_hazards); energy excludes idle draw.",
            "Oversize isolated rocks are removed before the MuJoCo drive (planner detour), as in the fast simulator.",
        ],
    }
    (OUT / "physics_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    classes = ["pass", "stall", "rock", "tip"]
    mclasses = ["pass", "stall", "high_centre", "tip"]
    M = np.array([[conf.get(a, {}).get(b, 0) for b in mclasses] for a in classes])
    ax = axes[0]
    ax.imshow(M, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(mclasses)):
            ax.text(j, i, str(M[i, j]), ha="center", va="center", color="k" if M[i, j] < M.max() / 2 else "w")
    ax.set_xticks(range(len(mclasses)), mclasses)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("MuJoCo drive outcome")
    ax.set_ylabel("fast simulator outcome")
    ax.set_title(
        f"Outcome agreement: pass/fail {summary['pass_fail_agreement']:.0%}, class {summary['class_agreement']:.0%}"
    )
    ax = axes[1]
    e = [(r["fast"]["energy_j_per_m"], r["mujoco"]["energy_j_per_m"]) for r in rows if r["energy_ratio"] is not None]
    if e:
        a = np.array(e)
        ax.loglog(a[:, 0], a[:, 1], "o", alpha=0.7, color="#4C78A8")
        lim = [a.min() * 0.7, a.max() * 1.4]
        ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("fast sim tractive energy (J/m)")
    ax.set_ylabel("MuJoCo tractive energy (J/m)")
    ax.set_title(f"Energy per metre (median ratio {summary['energy_ratio_median'] or float('nan'):.2f})")
    ax.grid(alpha=0.3, which="both")
    ax = axes[2]
    ax.hist(walls, bins=15, color="#F58518")
    ax.set_xlabel("wall time per 12 m drive (s)")
    ax.set_title(f"MuJoCo cost: median {summary['wall_s_median']:.1f} s, max {summary['wall_s_max']:.1f} s")
    fig.suptitle("Fast simulator vs CAD-driven MuJoCo drives on the same route sections")
    fig.tight_layout()
    fig.savefig(OUT / "physics_validation_drives.png", dpi=130)
    print(f"wrote {OUT / 'physics_validation_drives.png'}")


def main() -> None:
    args = set(sys.argv[1:])
    if "--static" in args:
        static_checks()
    if "--drives" in args or not args:
        route_drives()


if __name__ == "__main__":
    main()
