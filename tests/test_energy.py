"""F3.3 energy model: solar over the sol, loads, battery SoC."""

import dataclasses

import numpy as np
import pytest

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import load_catalog
from rover_sim.sim.physics import (
    base_loads_w,
    design_params,
    energy_step,
    solar_cumulative_wh,
    solar_power_w,
)


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def params(cat, m, *rids):
    return design_params([from_rover(cat, r) for r in rids], cat, m)


def test_solar_cumulative_matches_numeric_integral(cat, mars):
    p = params(cat, mars, "mer")
    t = np.linspace(0, 3 * mars.sol_length_h, 200001)
    num = np.trapezoid(solar_power_w(p, mars, t[:, None])[:, 0], t)
    assert solar_cumulative_wh(p, mars, t[-1])[0] == pytest.approx(num, rel=1e-4)


def test_solar_zero_at_night(cat, mars):
    p = params(cat, mars, "mer")
    assert solar_power_w(p, mars, np.array([mars.daylight_hours + 1.0]))[0] == 0


def test_rtg_rover_has_no_solar(cat, mars):
    p = params(cat, mars, "perseverance")
    assert solar_cumulative_wh(p, mars, 100.0)[0] == 0


@pytest.mark.parametrize("rid", ["mer", "perseverance", "sojourner"])
def test_energy_conservation(cat, mars, rid):
    p = params(cat, mars, rid)
    soc0 = p.batt_wh * 0.5
    for t0, t1, extra in [(0.0, 5.0, 30.0), (5.0, 20.0, 0.0), (20.0, 40.0, 10.0)]:
        soc1, led = energy_step(p, mars, soc0, np.array([t0]), np.array([t1]), np.array([extra]))
        assert soc1 - soc0 == pytest.approx(led.solar_in_wh + led.rtg_in_wh - led.load_wh - led.wasted_wh, abs=1e-9)
        soc0 = soc1


def test_bigger_array_monotonically_helps(cat, mars):
    p = params(cat, mars, "mer")
    socs = []
    for scale in (0.5, 1.0, 1.5, 2.0, 3.0):
        q = dataclasses.replace(p, solar_peak_w=p.solar_peak_w * scale)
        soc, _ = energy_step(q, mars, q.batt_wh * 0.3, np.array([0.0]), np.array([mars.sol_length_h]), np.array([20.0]))
        socs.append(soc[0])
    assert all(b >= a - 1e-9 for a, b in zip(socs, socs[1:]))
    assert socs[-1] > socs[0]


def test_night_drains_battery(cat, mars):
    p = params(cat, mars, "mer")
    t0 = mars.daylight_hours + 0.5
    t1 = mars.sol_length_h - 0.5
    soc0 = p.batt_wh * 0.9
    soc1, led = energy_step(p, mars, soc0, np.array([t0]), np.array([t1]), np.array([0.0]))
    _, night = base_loads_w(p, mars)
    assert soc1[0] < soc0[0]
    assert soc0[0] - soc1[0] == pytest.approx(night[0] * (t1 - t0), rel=1e-6)
    assert led.solar_in_wh[0] == 0


def test_night_traverse_drains_faster(cat, mars):
    p = params(cat, mars, "mer")
    t0, t1 = np.array([mars.daylight_hours + 0.5]), np.array([mars.daylight_hours + 3.5])
    idle, _ = energy_step(p, mars, p.batt_wh * 0.9, t0, t1, np.array([0.0]))
    drive, _ = energy_step(p, mars, p.batt_wh * 0.9, t0, t1, np.array([40.0]))
    assert drive[0] < idle[0]


def test_battery_clipped_to_capacity(cat, mars):
    p = params(cat, mars, "mer")
    soc, led = energy_step(p, mars, p.batt_wh.copy(), np.array([2.0]), np.array([8.0]), np.array([0.0]))
    assert soc[0] <= p.batt_wh[0] + 1e-9
    assert led.wasted_wh[0] > 0


def test_primary_battery_never_recharges(cat, mars):
    p = params(cat, mars, "sojourner")
    soc0 = p.batt_wh * 0.5
    soc1, _ = energy_step(p, mars, soc0, np.array([3.0]), np.array([9.0]), np.array([0.0]))
    assert soc1[0] <= soc0[0] + 1e-9
