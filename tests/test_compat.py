"""F1.4 compatibility rules: violations list with codes, not a bool."""

import pytest

from rover_sim.catalog.compat import ViolationCode as V
from rover_sim.catalog.compat import check_compatibility, resolve, total_mass
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import load_catalog


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


@pytest.fixture(scope="module")
def moon():
    return load_mission("lunar_daylight_v1")


def rover_parts(cat, rid, **swap):
    sel = dict(cat.rovers[rid].parts)
    sel.update(swap)
    return resolve(cat, sel)


def codes(viol):
    return {v.code for v in viol}


@pytest.mark.parametrize("rid", ["perseverance", "curiosity", "mer", "sojourner"])
def test_mars_rovers_pass_mars_mission(cat, mars, rid):
    assert check_compatibility(rover_parts(cat, rid), mars) == []


@pytest.mark.parametrize("rid", ["lunokhod1", "yutu2", "pragyan"])
def test_lunar_rovers_pass_lunar_mission(cat, moon, rid):
    assert check_compatibility(rover_parts(cat, rid), moon) == []


def test_total_mass_counts_per_wheel_parts(cat):
    parts = rover_parts(cat, "perseverance")
    assert total_mass(parts) == pytest.approx(1025, rel=0.01)


def test_mass_cap(cat, mars):
    tight = mars.model_copy(update={"mass_cap_kg": 500})
    assert V.MASS_CAP in codes(check_compatibility(rover_parts(cat, "perseverance"), tight))


def test_suspension_overload(cat, mars):
    # Sojourner's linkage under a Curiosity-class body
    parts = rover_parts(cat, "curiosity", suspension="susp_sojourner")
    assert V.SUSPENSION_OVERLOAD in codes(check_compatibility(parts, mars))


def test_array_bigger_than_footprint(cat, mars):
    parts = rover_parts(cat, "sojourner", power="power_lunokhod1_lid")
    assert V.ARRAY_FOOTPRINT in codes(check_compatibility(parts, mars))


def test_wheel_vs_clearance(cat, mars):
    # Tiny Sojourner wheels on Perseverance's 60 cm clearance linkage
    parts = rover_parts(cat, "perseverance", wheel="wheel_sojourner")
    assert V.WHEEL_CLEARANCE in codes(check_compatibility(parts, mars))


def test_wheels_too_big_for_wheelbase(cat, mars):
    parts = rover_parts(cat, "sojourner", wheel="wheel_perseverance")
    assert V.WHEEL_SPACING in codes(check_compatibility(parts, mars))


def test_motor_torque(cat, mars):
    parts = rover_parts(cat, "perseverance", motor="motor_sojourner")
    assert V.MOTOR_TORQUE in codes(check_compatibility(parts, mars))


def test_power_budget(cat, mars):
    # Perseverance loads on Sojourner's 16 W array
    parts = rover_parts(cat, "perseverance", power="power_sojourner_array")
    assert V.POWER_BUDGET in codes(check_compatibility(parts, mars))


def test_battery_reserve(cat, mars):
    # MER night loads on Pragyan's 100 Wh battery
    parts = rover_parts(cat, "mer", battery="batt_pragyan", heater="heater_lunokhod1")
    assert V.BATTERY_RESERVE in codes(check_compatibility(parts, mars))


def test_violation_carries_value_and_limit(cat, mars):
    tight = mars.model_copy(update={"mass_cap_kg": 500})
    v = next(x for x in check_compatibility(rover_parts(cat, "perseverance"), tight) if x.code == V.MASS_CAP)
    assert v.value > v.limit
    assert "kg" in v.message


def test_resolve_rejects_missing_slot(cat):
    sel = dict(cat.rovers["mer"].parts)
    del sel["arm"]
    with pytest.raises(ValueError):
        resolve(cat, sel)


def test_resolve_rejects_wrong_slot(cat):
    sel = dict(cat.rovers["mer"].parts)
    sel["arm"] = "wheel_mer"
    with pytest.raises(ValueError):
        resolve(cat, sel)
