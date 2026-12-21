"""F1.1 part schemas: validation, unit sanity, JSON round-trip."""

import pytest
from pydantic import ValidationError

from rover_sim.catalog.parts import (
    SLOTS,
    Arm,
    Avionics,
    Battery,
    Chassis,
    Comms,
    Heater,
    Mast,
    Motor,
    Navigation,
    PartAdapter,
    RockerBogie,
    SolarArray,
    Steering,
    Wheel,
)

COMMON = dict(source_rover="Test", source="unit test", estimated=True, notes="")


def sample_parts():
    return [
        Wheel(id="w", name="w", mass_kg=7.0, diameter_m=0.525, width_m=0.4, grip=0.6, **COMMON),
        Chassis(id="c", name="c", mass_kg=600, length_m=2.2, width_m=1.5, height_m=0.8, avionics_power_w=60, **COMMON),
        RockerBogie(
            id="rb",
            name="rb",
            mass_kg=60,
            kind="rocker_bogie",
            wheel_count=6,
            wheelbase_m=2.7,
            track_width_m=2.3,
            ground_clearance_m=0.6,
            rated_mass_kg=1100,
            **COMMON,
        ),
        Motor(id="m", name="m", mass_kg=3, stall_torque_nm=250, power_w=40, max_speed_mps=0.042, **COMMON),
        Battery(id="b", name="b", mass_kg=50, capacity_wh=2400, rechargeable=True, **COMMON),
        SolarArray(id="s", name="s", mass_kg=45, kind="rtg", area_m2=0, efficiency=0, rtg_power_w=110, **COMMON),
        SolarArray(id="s2", name="s2", mass_kg=15, kind="solar", area_m2=1.3, efficiency=0.25, **COMMON),
        Mast(id="ma", name="ma", mass_kg=40, height_m=2.2, camera_power_w=15, **COMMON),
        Arm(id="a", name="a", mass_kg=80, reach_m=2.1, power_w=40, **COMMON),
        Heater(id="h", name="h", mass_kg=15, power_w=30, rhu_thermal_w=0, **COMMON),
        Comms(id="co", name="co", mass_kg=30, power_w=30, data_rate_kbps=2, **COMMON),
        Avionics(id="av", name="av", mass_kg=10, power_w=25, compute_mips=400, **COMMON),
        Navigation(
            id="nv",
            name="nv",
            mass_kg=5,
            kind="stereo",
            power_w=15,
            hazard_range_m=6,
            avoid_fraction=0.8,
            processing_s=30,
            **COMMON,
        ),
        Steering(
            id="st", name="st", mass_kg=8, kind="explicit", steered_wheels=4, power_w=10, turn_rate_deg_s=1, **COMMON
        ),
    ]


def test_slots_cover_all_part_types():
    assert set(SLOTS) == {
        "wheel",
        "chassis",
        "suspension",
        "motor",
        "battery",
        "power",
        "mast",
        "arm",
        "heater",
        "comms",
        "avionics",
        "navigation",
        "steering",  # phase 10
    }


def test_valid_parts_construct():
    parts = sample_parts()
    assert {p.slot for p in parts} == set(SLOTS)


@pytest.mark.parametrize("bad_mass", [0, -1.0])
def test_mass_must_be_positive(bad_mass):
    with pytest.raises(ValidationError):
        Wheel(id="w", name="w", mass_kg=bad_mass, diameter_m=0.5, width_m=0.4, grip=0.6, **COMMON)


def test_dimension_must_be_positive():
    with pytest.raises(ValidationError):
        Wheel(id="w", name="w", mass_kg=1, diameter_m=-0.5, width_m=0.4, grip=0.6, **COMMON)


def test_grip_bounded():
    with pytest.raises(ValidationError):
        Wheel(id="w", name="w", mass_kg=1, diameter_m=0.5, width_m=0.4, grip=1.5, **COMMON)


def test_wheel_count_restricted():
    with pytest.raises(ValidationError):
        RockerBogie(
            id="rb",
            name="rb",
            mass_kg=1,
            kind="rocker_bogie",
            wheel_count=5,
            wheelbase_m=1,
            track_width_m=1,
            ground_clearance_m=0.2,
            rated_mass_kg=100,
            **COMMON,
        )


def test_solar_needs_area_and_rtg_needs_power():
    with pytest.raises(ValidationError):
        SolarArray(id="s", name="s", mass_kg=1, kind="solar", area_m2=0, efficiency=0.2, **COMMON)
    with pytest.raises(ValidationError):
        SolarArray(id="s", name="s", mass_kg=1, kind="rtg", area_m2=0, efficiency=0, rtg_power_w=0, **COMMON)


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Wheel(id="w", name="w", mass_kg=1, diameter_m=0.5, width_m=0.4, grip=0.6, colour="red", **COMMON)


@pytest.mark.parametrize("part", sample_parts(), ids=lambda p: p.id)
def test_json_round_trip(part):
    data = part.model_dump_json()
    back = PartAdapter.validate_json(data)
    assert type(back) is type(part)
    assert back == part
