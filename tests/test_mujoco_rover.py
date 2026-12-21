"""CAD-driven articulated MuJoCo rover driving a route section (mujoco_rover.py)."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("build123d")

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.fidelity import mujoco_rover as mr  # noqa: E402
from rover_sim.geometry.cad import build_rover_solid, part_mass_properties  # noqa: E402
from rover_sim.geometry.layout import layout  # noqa: E402
from rover_sim.sim.terrain import generate_terrain  # noqa: E402


@pytest.fixture(scope="module")
def cat():
    try:
        return load_catalog()
    except FileNotFoundError:  # catalog migration in progress: fall back to v1
        return load_catalog("v1")


@pytest.fixture(scope="module")
def mission():
    return load_mission("mars_rocky_v1")


def test_part_inertia_from_opencascade_matches_cylinder_formula(cat):
    cad = build_rover_solid(from_rover(cat, "curiosity"), cat)
    props = part_mass_properties(cad)
    w = props["wheel_L0"]
    r, width = cad.geo.wheel_radius_m, cad.geo.wheel_width_m
    m = w["mass_kg"]
    # axle is y: I_yy = m r^2 / 2, I_xx = m (3 r^2 + w^2) / 12 (tessellation-free, exact B-rep)
    assert w["inertia"][1][1] == pytest.approx(m * r * r / 2, rel=1e-3)
    assert w["inertia"][0][0] == pytest.approx(m * (3 * r * r + width * width) / 12, rel=1e-3)
    assert sum(p["mass_kg"] for p in props.values()) == pytest.approx(cad.geo.total_mass_kg, rel=1e-6)


@pytest.mark.parametrize("rid", ["curiosity", "lunokhod1", "sojourner"])
def test_model_compiles_mass_and_joints(cat, mission, rid):
    d = from_rover(cat, rid)
    geo = layout(d, cat)
    built = mr.build_model(d, cat, mission, terrain=None)
    m = built.model
    assert m.nu == geo.wheel_count
    assert m.body_mass.sum() == pytest.approx(geo.total_mass_kg, rel=1e-3)
    assert m.opt.gravity[2] == pytest.approx(-mission.gravity_mps2)
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)}
    if geo.suspension_kind == "rocker_bogie":
        assert {"rocker_L", "rocker_R"} <= names and m.neq == 1  # differential
    else:
        assert sum(n.startswith("strut") for n in names) == geo.wheel_count
    # torque limit = motor stall torque
    from rover_sim.catalog.compat import resolve

    stall = resolve(cat, d.parts)["motor"].stall_torque_nm
    assert np.allclose(m.actuator_forcerange[:, 1], stall)


def test_heightfield_follows_route_profile(cat, mission):
    terrain = generate_terrain(mission.terrain, 0)
    sec = mr.route_section(terrain, start_m=100.0, section_m=15.0, track_m=2.0, seed=0)
    built = mr.build_model(from_rover(cat, "curiosity"), cat, mission, terrain=sec)
    d = mujoco.MjData(built.model)
    mujoco.mj_forward(built.model, d)
    for x, y in ((2.0, 0.0), (8.0, 0.6), (12.0, -0.6)):
        z_ray = mr.ground_height(built.model, d, x, y)
        assert z_ray == pytest.approx(sec.height(x, y), abs=0.03)


def test_flat_drive_completes_and_reports(cat, mission):
    flat = mr.flat_section(8.0)
    res = mr.drive_route(from_rover(cat, "curiosity"), cat, mission, flat, seed=0)
    assert res.completed and not res.tipped and not res.stuck
    assert res.distance_m == pytest.approx(8.0, abs=0.3)
    assert abs(res.max_roll_deg) < 3 and abs(res.max_pitch_deg) < 3
    shares = np.array(list(res.wheel_load_share.values()))
    assert shares.sum() == pytest.approx(1.0, abs=1e-4) and shares.min() > 0.05
    assert res.energy_wh > 0 and res.wall_s < 30


def test_deterministic(cat, mission):
    flat = mr.flat_section(1.5)
    a = mr.drive_route(from_rover(cat, "sojourner"), cat, mission, flat, seed=1)
    b = mr.drive_route(from_rover(cat, "sojourner"), cat, mission, flat, seed=1)
    assert a.distance_m == b.distance_m and a.energy_wh == b.energy_wh


def test_wall_stops_rover(cat, mission):
    # a rock far taller than the wheel, dead ahead of both wheel lines -> not completed
    sec = mr.flat_section(6.0, rocks=[(2.5, 0.0, 1.5)])
    res = mr.drive_route(from_rover(cat, "sojourner"), cat, mission, sec, seed=0)
    assert not res.completed and (res.stuck or res.tipped)
