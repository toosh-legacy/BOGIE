"""Multi-fidelity verification: re-check fast-simulator winners in MuJoCo.

The fast simulator is the search's ground truth; MuJoCo is a slower, more
literal rigid-body tier. For each design we take the worst features of its
actual route and ask MuJoCo directly:

    rock   largest rock it must climb (a segment with >= ROCK_BLOCK_COUNT
           oversize-for-detour rocks cannot be routed around)
    ramp   steepest uphill segment, with friction reduced by that segment's soil slip
    tip    steepest side slope vs MuJoCo's static tip angle

A design that passes the fast simulator but fails here is a *fidelity gap*:
the cheap model trusted something the expensive one does not. Same idea as the
surrogate-vs-simulator check, one level up.

`mujoco_verify` uses the primitive MJCF of mujoco_check.py (static, one hazard at a
time). `drive_verify` is the dynamic tier: the CAD-built articulated rover drives the
route's worst windows under motor control (mujoco_rover.drive_route), meeting slope,
side slope and rocks together. multifidelity.py builds the selection loop on it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.sim.simulator import ROCK_BLOCK_COUNT
from rover_sim.sim.terrain import Terrain, generate_terrain


@dataclass
class FidelityCheck:
    """MuJoCo verdicts for a design's worst rock, steepest ramp and steepest side slope on its route."""

    design_hash: str
    must_climb_rock_m: float
    rock_ok: bool
    max_uphill_deg: float
    ramp_ok: bool
    max_side_deg: float
    tip_deg: float
    tip_ok: bool

    @property
    def passed(self) -> bool:
        """True when rock, ramp and tip checks all pass."""
        return self.rock_ok and self.ramp_ok and self.tip_ok

    def to_json(self) -> dict:
        """All fields plus ``passed``, JSON-ready."""
        return {**asdict(self), "passed": self.passed}


def route_extremes(terrain: Terrain) -> dict:
    """Worst features of a traverse: largest unavoidable rock, steepest uphill (with its slip), steepest side slope."""
    counts = np.bincount(terrain.rock_seg, minlength=terrain.n_segments)
    forced = counts[terrain.rock_seg] >= ROCK_BLOCK_COUNT
    rock = float(terrain.rock_size_m[forced].max()) if forced.any() else 0.0
    up = int(np.argmax(terrain.slope_deg))
    return {
        "must_climb_rock_m": rock,
        "max_uphill_deg": float(terrain.slope_deg[up]),
        "uphill_slip": float(terrain.slip[up]),
        "max_side_deg": float(np.abs(terrain.side_slope_deg).max()),
    }


def mujoco_verify(
    design: Design, cat: Catalog, mission: Mission, terrain_seed: int = 0, terrain: Terrain | None = None
) -> FidelityCheck:
    """Ask MuJoCo whether the design survives its route's worst rock, ramp and side slope."""
    from rover_sim.catalog.compat import resolve
    from rover_sim.fidelity import mujoco_check as mj

    terrain = terrain or generate_terrain(mission.terrain, terrain_seed)
    ex = route_extremes(terrain)
    g = mission.gravity_mps2
    grip = resolve(cat, design.parts)["wheel"].grip
    rock_ok = ex["must_climb_rock_m"] <= 0 or mj.climbs_rock(design, cat, g, ex["must_climb_rock_m"])
    ramp_ok = ex["max_uphill_deg"] <= 0 or mj.climbs_ramp(
        design, cat, g, ex["max_uphill_deg"], mu=grip * (1 - ex["uphill_slip"])
    )
    tip = mj.tip_side_slope_deg(design, cat, g)
    return FidelityCheck(
        design.hash,
        ex["must_climb_rock_m"],
        bool(rock_ok),
        ex["max_uphill_deg"],
        bool(ramp_ok),
        ex["max_side_deg"],
        float(tip),
        bool(tip > ex["max_side_deg"]),
    )


def verify_many(designs: list[Design], cat: Catalog, mission: Mission, terrain_seed: int = 0) -> list[FidelityCheck]:
    """``mujoco_verify`` for several designs on one shared terrain."""
    terrain = generate_terrain(mission.terrain, terrain_seed)
    return [mujoco_verify(d, cat, mission, terrain=terrain) for d in designs]


def drive_verify(
    design: Design,
    cat: Catalog,
    mission: Mission,
    terrain_seed: int = 0,
    terrain: Terrain | None = None,
    section_m: float = 12.0,
    windows: tuple[str, ...] = ("mixed",),
) -> dict:
    """Dynamic MuJoCo drive over the route's hardest window(s); passed = every window passed."""
    from rover_sim.fidelity.mujoco_rover import drive_route, hardest_start

    terrain = terrain or generate_terrain(mission.terrain, terrain_seed)
    drives = {}
    for w in windows:
        st = hardest_start(terrain, section_m, w)
        drives[w] = drive_route(design, cat, mission, terrain, section_m, seed=terrain_seed, start_m=st).to_json()
    return {
        "design_hash": design.hash,
        "passed": all(d["outcome"] == "pass" for d in drives.values()),
        "drives": drives,
    }
