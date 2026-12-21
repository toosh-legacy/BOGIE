"""Multi-fidelity tier: MuJoCo re-check of fast-simulator results."""

import pytest

pytest.importorskip("mujoco")

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.fidelity import mujoco_check as mj  # noqa: E402
from rover_sim.fidelity.verify import mujoco_verify, route_extremes  # noqa: E402
from rover_sim.sim.terrain import generate_terrain  # noqa: E402


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


def test_single_rock_easier_than_full_step(cat):
    d = from_rover(cat, "curiosity")
    h = 0.3
    assert mj.climbs_rock(d, cat, 3.71, h)
    assert not mj.climbs_step(d, cat, 3.71, h)


def test_rock_monotone_in_wheel_size(cat):
    assert mj.climbs_rock(from_rover(cat, "curiosity"), cat, 3.71, 0.45)
    assert not mj.climbs_rock(from_rover(cat, "sojourner"), cat, 3.71, 0.45)


def test_route_extremes(cat):
    m = load_mission("mars_rocky_v1")
    ex = route_extremes(generate_terrain(m.terrain, 0))
    assert 0 < ex["must_climb_rock_m"] <= m.terrain.rock_size_max_m
    assert ex["max_uphill_deg"] <= m.terrain.slope_max_deg + 1e-9


def test_agrees_with_fast_sim_on_flown_rovers(cat):
    m = load_mission("mars_rocky_v1")
    assert mujoco_verify(from_rover(cat, "curiosity"), cat, m).passed
    soj = mujoco_verify(from_rover(cat, "sojourner"), cat, m)
    assert not soj.rock_ok  # fast sim: ROCK_BLOCK
