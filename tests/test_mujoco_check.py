import pytest

mujoco = pytest.importorskip("mujoco")

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.fidelity import mujoco_check as mc  # noqa: E402
from rover_sim.sim import physics as ph  # noqa: E402

G = 3.71


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


def test_mjcf_compiles_for_all_flown_rovers(cat):
    assert len(cat.rovers) == 7
    for rid in cat.rovers:
        d = from_rover(cat, rid)
        for terrain in ({"kind": "flat"}, {"kind": "step", "height_m": 0.1}, {"kind": "tilt", "tilt_deg": 10}):
            m = mujoco.MjModel.from_xml_string(mc.build_mjcf(d, cat, G, terrain))
            assert m.nu == mc.layout(d, cat).wheel_count
        # total mass preserved (within link bookkeeping slack)
        assert abs(m.body_mass.sum() - mc.layout(d, cat).total_mass_kg) < 0.02 * mc.layout(d, cat).total_mass_kg


def test_flat_ground_upright_and_drives_forward(cat):
    for rid in ("curiosity", "lunokhod1"):
        res = mc.drive_flat(from_rover(cat, rid), cat, G, seconds=2.0)
        assert res["up_z"] > 0.99
        assert res["progress_m"] > 0.5 * res["commanded_m"]


def test_tip_slope_matches_analytic_for_curiosity(cat):
    d = from_rover(cat, "curiosity")
    mission = load_mission("mars_rocky_v1").model_copy(update={"gravity_mps2": G})
    analytic = float(ph.critical_side_slope_deg(ph.design_params([d], cat, mission))[0])
    sim = mc.tip_side_slope_deg(d, cat, G)
    assert abs(sim - analytic) / analytic < 0.35


def test_step_height_monotone_in_wheel_size(cat):
    small = mc.max_step_height(from_rover(cat, "sojourner"), cat, G, n_iter=5)
    big = mc.max_step_height(from_rover(cat, "curiosity"), cat, G, n_iter=5)
    assert 0 < small < big
