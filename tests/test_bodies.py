"""Body catalog (catalog/bodies) and Mission.body_ref defaulting."""

import pytest

from rover_sim.catalog.bodies import BODY_IDS, load_body
from rover_sim.catalog.mission import MISSION_DIR, Mission, load_mission
from rover_sim.sim.terramechanics import SOILS

REQUIRED = {"mars", "moon", "europa", "titan", "earth"}
OLD = [
    "mars_rocky_v1",
    "mars_sandy_v1",
    "lunar_daylight_v1",
    "mars_jezero_delta_v1",
    "mars_dust_season_v1",
    "mars_global_storm_v1",
    "mars_long_haul_v1",
]


def test_catalog_has_required_bodies():
    assert REQUIRED <= set(BODY_IDS)


@pytest.mark.parametrize("bid", sorted(REQUIRED))
def test_body_fields_sane_and_cited(bid):
    b = load_body(bid)
    assert b.id == bid and b.gravity_mps2 > 0 and 0 < b.daylight_hours <= b.sol_length_h
    assert b.surface_temp_night_c <= b.surface_temp_day_c
    assert b.default_soil in SOILS
    assert b.convection_multiplier >= 1.0
    for key in ("gravity", "temperature", "radiation", "irradiance"):
        assert b.sources.get(key), f"{bid} missing citation for {key}"


def test_known_values():
    assert load_body("mars").gravity_mps2 == pytest.approx(3.71, abs=0.01)
    assert load_body("titan").atmosphere == "thick" and load_body("titan").surface_pressure_bar > 1.4
    assert load_body("europa").radiation_dose_rad_per_day > 100 * load_body("mars").radiation_dose_rad_per_day
    assert load_body("moon").atmosphere == "none"


def test_body_ref_fills_unspecified_fields():
    m = Mission.model_validate(
        {
            "id": "t",
            "name": "t",
            "body_ref": "titan",
            "mass_cap_kg": 1000,
            "max_sols": 5,
            "terrain": {"distance_m": 100},
        }
    )
    t = load_body("titan")
    assert m.body == "titan" and m.gravity_mps2 == t.gravity_mps2
    assert m.ambient_night_c == t.surface_temp_night_c and m.convection_multiplier == t.convection_multiplier
    assert m.terrain.soil == t.default_soil


def test_body_ref_explicit_overrides_win():
    m = Mission.model_validate(
        {
            "id": "t",
            "name": "t",
            "body_ref": "earth",
            "gravity_mps2": 5.0,
            "ambient_day_c": 41.0,
            "mass_cap_kg": 1000,
            "terrain": {"distance_m": 100, "soil": "dry_sand"},
        }
    )
    assert m.gravity_mps2 == 5.0 and m.ambient_day_c == 41.0 and m.terrain.soil == "dry_sand"


def test_unknown_body_rejected():
    with pytest.raises(ValueError):
        Mission.model_validate(
            {"id": "t", "name": "t", "body_ref": "vulcan", "mass_cap_kg": 1, "terrain": {"distance_m": 1}}
        )
    with pytest.raises(ValueError):
        Mission.model_validate(
            {
                "id": "t",
                "name": "t",
                "body": "vulcan",
                "gravity_mps2": 1,
                "solar_irradiance_w_m2": 1,
                "atmos_transmission": 1,
                "sol_length_h": 1,
                "daylight_hours": 1,
                "mass_cap_kg": 1,
                "terrain": {"distance_m": 1},
            }
        )


@pytest.mark.parametrize("mid", OLD)
def test_old_missions_keep_defaults(mid):
    m = load_mission(mid)
    assert m.body_ref is None and m.convection_multiplier == 1.0
    assert m.radiation_tolerance_krad is None and m.comms_blackout_sols == [] and m.motor_failure_threshold == 0.0
    assert m.electronics_max_c >= 500 and m.shadow_fraction == 0.0


def test_all_mission_yamls_load():
    for p in MISSION_DIR.glob("*.yaml"):
        load_mission(p.stem)
