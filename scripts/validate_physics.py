"""Cross-check the analytic mobility model against MuJoCo rigid-body sims.

For each flown rover in the catalog (Mars gravity 3.71 m/s^2):
  * step height climbed     vs physics.rock_limit_m
  * side-slope tip angle    vs physics.critical_side_slope_deg
  * steepest ramp climbed   vs physics.max_climbable_slope_deg (soil_slip=0; report only)

Writes runs/summaries/physics_validation.json and .png, prints a table.
Usage: python scripts/validate_physics.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim import mujoco_check as mc  # noqa: E402
from rover_sim import physics as ph  # noqa: E402
from rover_sim.design import from_rover  # noqa: E402
from rover_sim.mission import load_mission  # noqa: E402
from rover_sim.parts import load_catalog  # noqa: E402

G_MARS = 3.71
OUT = ROOT / "runs" / "summaries"

METRICS = [
    ("step_m", "Step height climbed (m)"),
    ("tip_deg", "Side-slope tip angle (deg)"),
    ("ramp_deg", "Max ramp climbed (deg)"),
]


def rel(a: float, b: float) -> float:
    return (b - a) / a if a else float("nan")


def main() -> None:
    cat = load_catalog()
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
    out = {"gravity_mps2": G_MARS, "timestep_s": mc.TIMESTEP, "rovers": rows, "notes": notes}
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
            ax.scatter(x + 0.2, [r["mujoco"]["step_mu1_m"] for r in rows], marker="_", s=200,
                       color="k", label="MuJoCo, mu=1.0", zorder=3)
        ax.set_xticks(x, names, rotation=35, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Analytic model vs MuJoCo rigid-body cross-check (g = {G_MARS} m/s$^2$)")
    fig.tight_layout()
    fig.savefig(OUT / "physics_validation.png", dpi=130)
    print(f"\nwrote {OUT / 'physics_validation.json'} and .png ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
