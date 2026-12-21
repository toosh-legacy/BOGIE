"""F3.4 stability + thermal margins."""

import numpy as np
import pytest

from rover_sim.catalog.design import Design, from_rover
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import Mast, load_catalog
from rover_sim.sim.physics import (
    critical_side_slope_deg,
    design_params,
    heater_draw_w,
    thermal_margin_w,
    tip_margin_deg,
)


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def test_taller_mast_reduces_tip_margin(cat, mars):
    base = cat.get("mast_mer")
    tall = Mast(**{**base.model_dump(), "id": "mast_tall", "height_m": 3.5, "mass_kg": 25})
    c2 = cat.with_parts([tall], "tallmast")
    d0 = from_rover(c2, "mer")
    d1 = Design(parts={**d0.parts, "mast": "mast_tall"})
    p = design_params([d0, d1], c2, mars)
    assert p.com_h[1] > p.com_h[0]
    m = tip_margin_deg(p, np.array([10.0]), np.array([0.0]))
    assert m[1, 0] < m[0, 0]


def test_margin_sign_flips_past_critical_slope(cat, mars):
    p = design_params([from_rover(cat, "perseverance")], cat, mars)
    crit = critical_side_slope_deg(p)[0]
    m = tip_margin_deg(p, np.array([crit - 1, crit + 1]), np.zeros(2))
    assert m[0, 0] > 0 > m[0, 1]
    assert m[0, 0] == pytest.approx(1.0, abs=1e-6)


def test_rock_adds_roll(cat, mars):
    p = design_params([from_rover(cat, "mer")], cat, mars)
    flat = tip_margin_deg(p, np.array([5.0]), np.zeros(1), rock_m=np.array([0.0]))
    rocky = tip_margin_deg(p, np.array([5.0]), np.zeros(1), rock_m=np.array([0.25]))
    assert rocky[0, 0] < flat[0, 0]


def test_rtg_waste_heat_covers_night(cat, mars):
    p = design_params([from_rover(cat, "perseverance")], cat, mars)
    assert heater_draw_w(p, mars)[0] == 0
    assert thermal_margin_w(p, mars)[0] > 0


def test_no_rhu_rover_cold_soaks_on_mars(cat, mars):
    # Pragyan was never designed to survive a night; on Mars it cold-soaks.
    p = design_params([from_rover(cat, "pragyan")], cat, mars)
    assert thermal_margin_w(p, mars)[0] < 0


def test_colder_night_needs_more_heat(cat, mars):
    p = design_params([from_rover(cat, "mer")], cat, mars)
    colder = mars.model_copy(update={"ambient_night_c": -100})
    assert heater_draw_w(p, colder)[0] > heater_draw_w(p, mars)[0]
