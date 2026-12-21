"""Terrain classes along a route: the "suspects" a mission can throw at a rover.

Each route segment is tagged with every class whose condition holds there, derived from the
fields `sim.terrain.generate_terrain` already produces (nothing new is simulated):

    soft_sand     soft-soil patch (drift sand / ice-regolith mix), not a ripple field
    ripples       aeolian ripple or TAR crossing (`bump_m > 0`)
    rock_field    inside a dense rock field (`rock_field`)
    steep_slope   |longitudinal slope| >= STEEP_DEG
    cross_slope   |side slope| >= CROSS_DEG
    crater_rim    on a crossed or skirted small-crater rim (`Terrain.crater`)
    shadow        in terrain shadow, no sunlight (`simulator.shadow_mask`, lunar polar routes)
    ice           the ground is water ice (base soil or soft-patch soil named *ice*)

The thresholds are presentation choices for filtering run logs, not physics: the simulator
uses the continuous fields. A failure is attributed to the classes present at the segment
where the rover stopped (`classes_at`), which says *where* it failed, not *why*: the
diagnosis in `search.fixing` does that.
"""

from __future__ import annotations

import numpy as np

from rover_sim.catalog.mission import Mission
from rover_sim.sim.terrain import Terrain, generate_terrain

STEEP_DEG = 15.0
CROSS_DEG = 10.0

LABELS: dict[str, str] = {
    "soft_sand": "Soft sand",
    "ripples": "Ripples",
    "rock_field": "Rock field",
    "steep_slope": "Steep slope",
    "cross_slope": "Cross-slope",
    "crater_rim": "Crater rim",
    "shadow": "Shadow",
    "ice": "Ice",
}
CLASSES = tuple(LABELS)
OPEN_GROUND = "open_ground"  # a failure on a segment with none of the classes above
LABELS[OPEN_GROUND] = "Open ground"


def segment_classes(mission: Mission, terrain: Terrain) -> dict[str, np.ndarray]:
    """Per class, a bool mask over the route's segments (S,)."""
    from rover_sim.sim.simulator import shadow_mask

    n = terrain.n_segments
    z = np.zeros(n, bool)
    rip = (terrain.bump_m > 0) if terrain.bump_m is not None else z
    soft = terrain.soft if terrain.soft is not None else z
    cfg = terrain.config
    ice_base, ice_soft = "ice" in cfg.soil, "ice" in cfg.soft_soil
    ice = np.ones(n, bool) if ice_base else (soft.copy() if ice_soft else z)
    return {
        "soft_sand": soft & ~rip,
        "ripples": rip.copy(),
        "rock_field": terrain.rock_field.astype(bool),
        "steep_slope": np.abs(terrain.slope_deg) >= STEEP_DEG,
        "cross_slope": np.abs(terrain.side_slope_deg) >= CROSS_DEG,
        "crater_rim": terrain.crater.copy() if terrain.crater is not None else z,
        "shadow": shadow_mask(mission, terrain),
        "ice": ice,
    }


def suspects(mission: Mission, seed: int = 0, terrain: Terrain | None = None) -> list[dict]:
    """Classes present on the route with their share of it, largest first."""
    t = terrain if terrain is not None else generate_terrain(mission.terrain, seed)
    out = []
    for c, m in segment_classes(mission, t).items():
        share = float(m.mean()) if m.size else 0.0
        if share > 0:
            out.append({"cls": c, "label": LABELS[c], "share": round(share, 4)})
    out.sort(key=lambda r: -r["share"])
    return out


def classes_at(mission: Mission, terrain: Terrain, x_m: float | None) -> list[str]:
    """Classes at the segment containing route position `x_m`; [OPEN_GROUND] when none apply,
    [] when `x_m` is None (no failure)."""
    if x_m is None:
        return []
    i = min(max(int(x_m // terrain.segment_m), 0), terrain.n_segments - 1)
    return [c for c, m in segment_classes(mission, terrain).items() if m[i]] or [OPEN_GROUND]


__all__ = ["CLASSES", "LABELS", "STEEP_DEG", "CROSS_DEG", "OPEN_GROUND", "segment_classes", "suspects", "classes_at"]
