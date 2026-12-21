"""Mission specification and the shared power/energy helpers.

A mission is configuration, not code: `catalog/missions/<id>.yaml`. The
canonical v1 mission is a Mars-style rocky traverse; the spec explicitly says
the final mission may change, so nothing about it is hard-coded here.

Power model used by both the compatibility checker and the simulator (kept in
one place so the two never disagree):

* Solar, diurnal profile: instantaneous power
  ``P(t) = I * T * dust * A * eff * max(0, cos(zenith(t))) * tilt_gain``
  with the sun at local noon overhead-ish; the daily mean of ``max(0, cos)``
  over daylight hours is ``2/pi``.
* Solar, constant profile (lunar daytime traverse window): sun at a fixed
  elevation, ``P = I * T * dust * A * eff * sin(elev) * tilt_gain``.
* RTG: constant electrical output.

Bodies (phase 9): ``body_ref: <id>`` pulls any planet-level field the mission
leaves out from ``catalog/bodies/<id>.yaml`` (bodies.py). The hazard fields
below (overheat, radiation, comms blackouts, hard motor failure, terrain
shadowing) all default to "off", so missions that do not set them behave
exactly as before.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rover_sim.paths import CATALOG_DIR

if TYPE_CHECKING:
    from rover_sim.sim.environment import EnvironmentConfig

MISSION_DIR = CATALOG_DIR / "missions"


class TerrainConfig(BaseModel):
    """Procedural traverse parameters (see terrain.py)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str = "rocky"
    distance_m: float = Field(gt=0)
    segment_m: float = Field(default=5.0, gt=0)
    slope_mean_deg: float = 0.0
    slope_std_deg: float = Field(default=5.0, ge=0)
    slope_max_deg: float = Field(default=25.0, gt=0)
    slope_corr_m: float = Field(default=50.0, gt=0)
    side_slope_std_deg: float = Field(default=4.0, ge=0)
    side_slope_max_deg: float = Field(default=20.0, gt=0)
    rock_density_per_100m: float = Field(default=5.0, ge=0)
    rock_size_scale_m: float = Field(default=0.12, gt=0)
    rock_size_max_m: float = Field(default=0.8, gt=0)
    rock_field_fraction: float = Field(
        default=0.3, ge=0, le=1, description="Fraction of segments inside dense rock fields."
    )
    rock_field_multiplier: float = Field(default=4.0, ge=1)
    soil_slip_mean: float = Field(default=0.10, ge=0, lt=1)
    soil_slip_std: float = Field(default=0.05, ge=0)
    soil_slip_max: float = Field(default=0.6, ge=0, lt=1)
    science_stops: int = Field(default=4, ge=0)
    stop_duration_h: float = Field(default=2.0, ge=0)
    soil: str = Field(default="mars_regolith_nominal", description="Base soil (terramechanics.SOILS).")
    soft_soil: str = Field(default="mars_drift_sand", description="Soil inside soft patches.")
    soft_patch_fraction: float = Field(default=0.0, ge=0, le=1, description="Fraction of segments in soft patches.")
    soft_patch_corr_m: float = Field(default=60.0, gt=0)
    soft_slope_max_deg: float = Field(default=8.0, gt=0, description="Planners keep the path through sand gentle.")
    # --- phase 10 terrain realism (every default = off, so older missions are unchanged) ---
    rock_model: Literal["exponential", "golombek_rapp"] = Field(
        default="exponential",
        description="golombek_rapp: size-frequency from cumulative fractional area k (Golombek & Rapp 1997).",
    )
    rock_k: float = Field(
        default=0.0,
        ge=0,
        le=0.5,
        description="Golombek-Rapp rock abundance k outside rock fields (Mars landing sites 0.02-0.2).",
    )
    rock_band_m: float = Field(
        default=2.0, gt=0, description="Half-width of the swept band in which rocks are placed laterally."
    )
    ground_avoid_fraction: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Share of wheel-hazard rocks the ground team plans around from navcam images (physics v2; onboard navigation handles the rest).",
    )
    ripple_fraction: float = Field(
        default=0.0, ge=0, le=1, description="Fraction of the route crossing aeolian ripples / TARs."
    )
    ripple_height_m: float = Field(default=0.3, ge=0, description="Ripple crest height.")
    ripple_wavelength_m: float = Field(default=4.0, gt=0, description="Crest-to-crest spacing.")
    crater_per_km: float = Field(
        default=0.0, ge=0, description="Small craters whose rims the route crosses or skirts, per km."
    )
    crater_d_mean_m: float = Field(default=20.0, gt=0, description="Mean crater diameter (exponential, >= 5 m).")
    heading_change_std_deg: float = Field(
        default=0.0, ge=0, description="Std of the heading change per segment (turns)."
    )
    route: str | None = Field(
        default=None, description="Real route profile id in catalog/routes/ (slopes/side slopes/heading from a DTM)."
    )


class Mission(BaseModel):
    """A mission specification loaded from ``catalog/missions/<id>.yaml``: body, route, terrain, schedule, hazards."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    body: str = Field(description="Body id: mars | moon | earth or any catalog/bodies id.")
    body_ref: str | None = Field(
        default=None, description="Fill unspecified planet fields from catalog/bodies/<id>.yaml."
    )
    gravity_mps2: float = Field(gt=0)
    solar_irradiance_w_m2: float = Field(gt=0, description="Top-of-atmosphere at the body's distance.")
    atmos_transmission: float = Field(gt=0, le=1)
    dust_factor: float = Field(default=1.0, gt=0, le=1, description="Array cleanliness multiplier.")
    sol_length_h: float = Field(gt=0)
    daylight_hours: float = Field(gt=0)
    sun_profile: Literal["diurnal", "constant"] = "diurnal"
    constant_sun_elevation_deg: float = Field(default=30.0, gt=0, le=90)
    comm_hours_per_sol: float = Field(default=2.0, ge=0)
    heater_night_duty: float = Field(default=0.5, ge=0, le=1)
    sleep_avionics_fraction: float = Field(default=0.1, ge=0, le=1)
    battery_dod: float = Field(default=0.8, gt=0, le=1, description="Usable depth of discharge.")
    ambient_day_c: float = -20.0
    ambient_night_c: float = -80.0
    electronics_min_c: float = -40.0
    mass_cap_kg: float = Field(gt=0)
    design_slope_deg: float = Field(default=20.0, gt=0, lt=90)
    max_drive_hours_per_sol: float = Field(default=6.0, gt=0)
    max_sols: float = Field(default=30.0, gt=0)
    drive_model: Literal["empirical", "terramechanics"] = Field(
        default="empirical",
        description="empirical: grip x soil-slip traction; terramechanics: Bekker-Wong wheel-soil model.",
    )
    environment_preset: str = Field(default="benign", description="environment.ENV_PRESETS key.")
    environment: dict = Field(default_factory=dict, description="Overrides on top of the preset.")
    terrain: TerrainConfig
    physics: Literal["v1", "v2"] = Field(
        default="v1",
        description=(
            "v2 (phase 10, needs drive_model terramechanics): suspension load sharing, geometric step climb, "
            "grousers and wheel material, temperature-dependent ice friction, slip-sinkage, steering costs, "
            "autonomous navigation, lateral rock contact and dynamic tipping."
        ),
    )
    # --- phase 9 hazards (all off by default) -------------------------------
    convection_multiplier: float = Field(
        default=1.0, gt=0, description="Warm-box conductance multiplier (thick atmospheres)."
    )
    electronics_max_c: float = Field(default=1000.0, description="Hot-case electronics limit; OVERHEAT above it.")
    radiation_dose_rad_per_day: float = Field(
        default=0.0, ge=0, description="Dose rate behind 100 mil Al, rad/Earth day."
    )
    radiation_tolerance_krad: float | None = Field(default=None, gt=0, description="Total-dose tolerance; None = off.")
    comms_blackout_sols: list[tuple[float, float]] = Field(
        default_factory=list, description="[start, end) sols in safe mode."
    )
    comms_min_kbps: float | None = Field(
        default=None, gt=0, description="Link rate needed to command the rover; None = off."
    )
    motor_failure_threshold: float = Field(
        default=0.0, ge=0, lt=1, description="Hard actuator failure below this motor factor; 0 = off."
    )
    shadow_fraction: float = Field(
        default=0.0, ge=0, le=1, description="Fraction of the route in terrain shadow (no sun)."
    )
    shadow_corr_m: float = Field(default=100.0, gt=0, description="Typical length of a shadowed stretch.")

    @model_validator(mode="before")
    @classmethod
    def _fill_from_body(cls, data):
        if not isinstance(data, dict) or not data.get("body_ref"):
            return data
        from rover_sim.catalog.bodies import BODY_TO_MISSION, load_body

        b = load_body(data["body_ref"])
        data = dict(data)
        data.setdefault("body", b.id)
        for bf, mf in BODY_TO_MISSION.items():
            data.setdefault(mf, getattr(b, bf))
        terrain = dict(data.get("terrain") or {})
        terrain.setdefault("soil", b.default_soil)
        terrain.setdefault("soft_soil", terrain["soil"])
        data["terrain"] = terrain
        return data

    @model_validator(mode="after")
    def _v2_needs_terramechanics(self):
        if self.physics == "v2" and self.drive_model != "terramechanics":
            raise ValueError("physics v2 builds on the terramechanics drive model; set drive_model: terramechanics")
        return self

    @field_validator("body")
    @classmethod
    def _known_body(cls, v: str) -> str:
        from rover_sim.catalog.bodies import BODY_IDS

        if v not in {"mars", "moon", "earth", *BODY_IDS}:
            raise ValueError(f"unknown body {v!r}")
        return v

    def env_config(self) -> EnvironmentConfig:
        """Environment config: the named preset with this mission's overrides applied."""
        from rover_sim.sim.environment import ENV_PRESETS

        base = ENV_PRESETS[self.environment_preset]
        return base.model_copy(update=self.environment) if self.environment else base

    @property
    def night_hours(self) -> float:
        """Hours of darkness per sol."""
        return max(self.sol_length_h - self.daylight_hours, 0.0)


def load_mission(mission_id: str, root: Path | None = None) -> Mission:
    """Load and validate ``catalog/missions/<mission_id>.yaml``."""
    path = (root or MISSION_DIR) / f"{mission_id}.yaml"
    return Mission.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def tilt_gain(tilt_deg: float, mission: Mission) -> float:
    """Multiplier from tilting the array toward the sun.

    Diurnal profile: tilting toward the equator-facing sun helps a little at
    mid-latitudes (modest gain, peak at ~25 deg), loses when overdone.
    Constant profile: the sun sits at a fixed elevation, so tilting the panel
    toward it trades cosine loss directly.
    Returned relative to a flat panel.
    """
    t = math.radians(tilt_deg)
    if mission.sun_profile == "constant":
        elev = math.radians(mission.constant_sun_elevation_deg)
        flat = math.sin(elev)
        return max(math.cos(math.pi / 2 - elev - t), 0.0) / flat
    best = math.radians(25.0)
    return 1.0 + 0.12 * (1 - ((t - best) / best) ** 2) if tilt_deg <= 50 else 0.85


def solar_peak_w(area_m2: float, efficiency: float, mission: Mission, tilt_deg: float = 0.0) -> float:
    """Array output at peak sun (noon for diurnal, fixed sun for constant)."""
    base = mission.solar_irradiance_w_m2 * mission.atmos_transmission * mission.dust_factor
    geom = 1.0 if mission.sun_profile == "diurnal" else math.sin(math.radians(mission.constant_sun_elevation_deg))
    return base * area_m2 * efficiency * geom * tilt_gain(tilt_deg, mission)


def solar_daily_wh(area_m2: float, efficiency: float, mission: Mission, tilt_deg: float = 0.0) -> float:
    """Solar energy per sol in Wh: peak power x profile shape factor (2/pi diurnal, 1 constant) x daylight hours."""
    peak = solar_peak_w(area_m2, efficiency, mission, tilt_deg)
    shape = 2.0 / math.pi if mission.sun_profile == "diurnal" else 1.0
    return peak * shape * mission.daylight_hours
