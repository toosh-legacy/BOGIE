"""Integration of terramechanics, weather/ageing and wheel wear into the simulator."""

import numpy as np
import pytest

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.sim.physics import design_params, drive_segments
from rover_sim.sim.simulator import FailureMode, simulate_batch
from rover_sim.sim.terrain import generate_terrain

TOUGH = ["mars_jezero_delta_v1", "mars_dust_season_v1", "mars_global_storm_v1", "mars_long_haul_v1"]


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


def test_old_missions_untouched(cat):
    m = load_mission("mars_rocky_v1")
    assert m.drive_model == "empirical" and m.environment_preset == "benign"
    t = generate_terrain(m.terrain, 0)
    assert not t.soft.any()


@pytest.mark.parametrize("mid", TOUGH)
def test_tough_missions_load_and_discriminate(cat, mid):
    m = load_mission(mid)
    rs = simulate_batch([from_rover(cat, r) for r in cat.rovers], m, cat, seed=0)
    modes = {r.mode for r in rs}
    assert FailureMode.SUCCESS in modes and len(modes) >= 3  # hard, not impossible


def test_soft_soil_slips_more_than_firm(cat):
    m = load_mission("mars_jezero_delta_v1")
    p = design_params([from_rover(cat, "curiosity")], cat, m)
    slope = np.full(4, 5.0)
    firm = drive_segments(p, slope, np.zeros(4), m, np.zeros(4, bool))
    soft = drive_segments(p, slope, np.zeros(4), m, np.ones(4, bool))
    assert (soft.slip > firm.slip).all() and (soft.v_mps < firm.v_mps).all()


def test_soft_patch_slopes_capped(cat):
    m = load_mission("mars_dust_season_v1")
    t = generate_terrain(m.terrain, 1)
    assert t.soft.any() and np.abs(t.slope_deg[t.soft]).max() <= m.terrain.soft_slope_max_deg + 1e-9


def test_global_storm_kills_solar_spares_rtg(cat):
    m = load_mission("mars_global_storm_v1")
    yutu, perse = simulate_batch([from_rover(cat, "yutu2"), from_rover(cat, "perseverance")], m, cat, seed=0)
    assert yutu.mode == FailureMode.ENERGY_DEATH
    assert perse.mode == FailureMode.SUCCESS


def test_storm_mission_harsher_than_clear(cat):
    storm = load_mission("mars_global_storm_v1")
    clear = storm.model_copy(update={"environment_preset": "mars_nominal", "environment": {}})
    d = [from_rover(cat, "yutu2")]
    a, b = simulate_batch(d, clear, cat, seed=0)[0], simulate_batch(d, storm, cat, seed=0)[0]
    assert b.progress < a.progress or b.score < a.score


def test_wheel_failure_occurs_on_long_haul(cat):
    from rover_sim.ml.dataset import sample_valid_designs

    m = load_mission("mars_long_haul_v1")
    ds = sample_valid_designs(cat, m, 300, np.random.default_rng(0))
    modes = [r.mode for r in simulate_batch(ds, m, cat, seed=0)]
    assert FailureMode.WHEEL_FAILURE in modes


def test_deterministic(cat):
    m = load_mission("mars_dust_season_v1")
    d = [from_rover(cat, r) for r in ("mer", "curiosity")]
    a = [r.score for r in simulate_batch(d, m, cat, seed=3)]
    b = [r.score for r in simulate_batch(d, m, cat, seed=3)]
    assert a == b
