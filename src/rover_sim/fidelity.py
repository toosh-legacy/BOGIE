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
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .design import Design
from .mission import Mission
from .parts import Catalog
from .simulator import ROCK_BLOCK_COUNT
from .terrain import Terrain, generate_terrain


@dataclass
class FidelityCheck:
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
        return self.rock_ok and self.ramp_ok and self.tip_ok

    def to_json(self) -> dict:
        return {**asdict(self), "passed": self.passed}


def route_extremes(terrain: Terrain) -> dict:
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


def mujoco_verify(design: Design, cat: Catalog, mission: Mission, terrain_seed: int = 0, terrain: Terrain | None = None) -> FidelityCheck:
    from . import mujoco_check as mj
    from .compat import resolve

    terrain = terrain or generate_terrain(mission.terrain, terrain_seed)
    ex = route_extremes(terrain)
    g = mission.gravity_mps2
    grip = resolve(cat, design.parts)["wheel"].grip
    rock_ok = ex["must_climb_rock_m"] <= 0 or mj.climbs_rock(design, cat, g, ex["must_climb_rock_m"])
    ramp_ok = ex["max_uphill_deg"] <= 0 or mj.climbs_ramp(design, cat, g, ex["max_uphill_deg"], mu=grip * (1 - ex["uphill_slip"]))
    tip = mj.tip_side_slope_deg(design, cat, g)
    return FidelityCheck(design.hash, ex["must_climb_rock_m"], bool(rock_ok), ex["max_uphill_deg"], bool(ramp_ok),
                         ex["max_side_deg"], float(tip), bool(tip > ex["max_side_deg"]))


def verify_many(designs: list[Design], cat: Catalog, mission: Mission, terrain_seed: int = 0) -> list[FidelityCheck]:
    terrain = generate_terrain(mission.terrain, terrain_seed)
    return [mujoco_verify(d, cat, mission, terrain=terrain) for d in designs]
