"""F3.2 drive model: torque vs slope, slip, climb limits, rock limits, speed."""

import numpy as np
import pytest

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import load_catalog
from rover_sim.sim.physics import design_params, drive_segments, max_climbable_slope_deg, rock_limit_m


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def P(cat, mars, *rids, **knobs):
    return design_params([from_rover(cat, r, **knobs) for r in rids], cat, mars)


def test_perseverance_climbs_half_metre_rocks_sojourner_does_not(cat, mars):
    p = P(cat, mars, "perseverance", "curiosity", "sojourner", "mer")
    lim = rock_limit_m(p)
    assert lim[0] >= 0.5 and lim[1] >= 0.5
    assert lim[2] < 0.5 and lim[3] < 0.5


def test_rocker_bogie_beats_independent_at_same_wheel(cat, mars):
    p = P(cat, mars, "lunokhod1", "perseverance")
    # Lunokhod wheel 0.51 m ~ Perseverance 0.525 m, but no bogie lever
    assert rock_limit_m(p)[0] < rock_limit_m(p)[1]


def test_flat_terrain_no_stall(cat, mars):
    p = P(cat, mars, *cat.rovers)
    S = 50
    d = drive_segments(p, np.zeros(S), np.full(S, 0.05), mars)
    assert not d.stall.any()
    assert (d.v_mps > 0).all()


def test_speed_never_exceeds_commanded(cat, mars):
    p = P(cat, mars, *cat.rovers, drive_speed_frac=0.6)
    d = drive_segments(p, np.zeros(1), np.zeros(1), mars)
    assert (d.v_mps[:, 0] <= p.max_speed * 0.6 + 1e-12).all()


def test_steeper_is_slower_and_hungrier(cat, mars):
    p = P(cat, mars, "perseverance")
    d = drive_segments(p, np.array([0.0, 10.0, 20.0]), np.full(3, 0.1), mars)
    assert d.v_mps[0, 0] >= d.v_mps[0, 1] >= d.v_mps[0, 2]
    assert d.power_w[0, 0] < d.power_w[0, 1] < d.power_w[0, 2]


def test_slope_stall_past_climb_limit(cat, mars):
    p = P(cat, mars, "perseverance")
    lim = max_climbable_slope_deg(p, soil_slip=0.1)[0]
    assert 15 < lim < 35
    d = drive_segments(p, np.array([lim - 2, lim + 2]), np.full(2, 0.1), mars)
    assert not d.stall[0, 0] and d.stall[0, 1]


def test_loose_soil_lowers_climb_limit(cat, mars):
    p = P(cat, mars, "mer")
    assert max_climbable_slope_deg(p, 0.4)[0] < max_climbable_slope_deg(p, 0.05)[0]


def test_weak_motor_stalls_on_torque(cat, mars):
    from rover_sim.catalog.design import Design

    d0 = from_rover(cat, "perseverance")
    weak = Design(parts={**d0.parts, "motor": "motor_mer"})
    p = design_params([d0, weak], cat, mars)
    d = drive_segments(p, np.array([15.0]), np.array([0.05]), mars)
    assert not d.stall[0, 0] and d.stall[1, 0]
    assert d.stall_reason[1, 0] == "torque"


def test_slip_reduces_progress(cat, mars):
    p = P(cat, mars, "mer")
    d = drive_segments(p, np.array([5.0, 5.0]), np.array([0.05, 0.4]), mars)
    assert d.v_mps[0, 1] < d.v_mps[0, 0]
    assert d.slip[0, 1] > d.slip[0, 0]
