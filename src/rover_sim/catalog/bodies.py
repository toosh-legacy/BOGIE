"""Planetary body catalog (`catalog/bodies/<id>.yaml`).

A body bundles the planet-level facts a mission would otherwise repeat:
gravity, day length, sunlight, atmosphere, surface temperatures, surface
radiation dose rate and a default soil. Every value carries a citation in
``sources``. A mission that sets ``body_ref: <id>`` takes any of these it does
not specify itself (see ``Mission._fill_from_body``); missions without
``body_ref`` are unaffected.

``convection_multiplier`` scales the warm-electronics-box conductance
(physics.THERMAL_CONDUCTANCE_W_PER_K_M2, calibrated for thin-atmosphere Mars and
vacuum) to account for convective heat loss in a dense atmosphere: ~1 for
vacuum / Mars, 1.5 for 1-bar Earth air, 3 for Titan's 1.5-bar 94 K nitrogen.
These multipliers are engineering estimates, not measurements.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from rover_sim.paths import CATALOG_DIR

BODY_DIR = CATALOG_DIR / "bodies"


class Body(BaseModel):
    """Planet-level facts for one body (gravity, day, sunlight, atmosphere, temperatures, radiation), each cited."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    gravity_mps2: float = Field(gt=0)
    sol_length_h: float = Field(gt=0, description="Mean solar day.")
    daylight_hours: float = Field(gt=0)
    solar_irradiance_w_m2: float = Field(gt=0, description="Top of atmosphere at the body's mean distance.")
    atmosphere: Literal["none", "thin", "thick"]
    atmos_transmission: float = Field(gt=0, le=1, description="Fraction of sunlight reaching the surface.")
    surface_pressure_bar: float = Field(ge=0)
    surface_temp_day_c: float
    surface_temp_night_c: float
    radiation_dose_rad_per_day: float = Field(
        ge=0, description="Surface dose rate behind 100 mil (0.69 g/cm2) Al, rad(Si)/Earth day."
    )
    convection_multiplier: float = Field(default=1.0, ge=1.0)
    default_soil: str
    sources: dict[str, str]


@cache
def load_body(body_id: str, root: Path | None = None) -> Body:
    """Load ``catalog/bodies/<body_id>.yaml``; raises ``ValueError`` for an unknown id."""
    path = (root or BODY_DIR) / f"{body_id}.yaml"
    if not path.exists():
        raise ValueError(f"unknown body {body_id!r}; known: {sorted(BODY_IDS)}")
    return Body.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


BODY_IDS: tuple[str, ...] = tuple(sorted(p.stem for p in BODY_DIR.glob("*.yaml")))

# Mission fields a body supplies when the mission leaves them out.
BODY_TO_MISSION: dict[str, str] = {
    "gravity_mps2": "gravity_mps2",
    "solar_irradiance_w_m2": "solar_irradiance_w_m2",
    "atmos_transmission": "atmos_transmission",
    "sol_length_h": "sol_length_h",
    "daylight_hours": "daylight_hours",
    "surface_temp_day_c": "ambient_day_c",
    "surface_temp_night_c": "ambient_night_c",
    "radiation_dose_rad_per_day": "radiation_dose_rad_per_day",
    "convection_multiplier": "convection_multiplier",
}
