"""Phase 9 hazards: new soils, thick-atmosphere thermal, OVERHEAT, RADIATION_DOSE,
COMMS_LOSS, MOTOR_FAILURE, terrain shadowing, and the four off-Mars missions."""

import math

import numpy as np
import pytest

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.sim.physics import (
    design_params,
    radiation_shielding_factor,
    shielding_areal_density_g_cm2,
    thermal_margin_w,
)
from rover_sim.sim.simulator import FailureMode, simulate, simulate_batch
from rover_sim.sim.terramechanics import SOILS, sinkage_m

NEW = ["lunar_south_pole_v1", "europa_ice_v1", "titan_dunes_v1", "earth_atacama_analog_v1"]


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


def _rovers(cat):
    return [from_rover(cat, r) for r in cat.rovers]


# ----------------------------------------------------------------------------- enum
def test_failure_mode_codes_stable():
    names = [m.value for m in FailureMode]
    assert names[:8] == [
        "SUCCESS",
        "ENERGY_DEATH",
        "SLOPE_STALL",
        "ROCK_BLOCK",
        "TIP_OVER",
        "COLD_SOAK",
        "TIMEOUT",
        "WHEEL_FAILURE",
    ]
    assert names[8:] == ["OVERHEAT", "RADIATION_DOSE", "COMMS_LOSS", "MOTOR_FAILURE"]


# ----------------------------------------------------------------------------- soils
NEW_SOILS = ["lunar_polar_regolith", "water_ice", "titan_organic_sand", "ice_regolith_mix"]


@pytest.mark.parametrize("name", NEW_SOILS)
def test_new_soils_cited(name):
    assert len(SOILS[name].citation) > 40


def test_ice_is_slippery_and_stiff():
    ice = SOILS["water_ice"]
    assert 0.1 <= math.tan(math.radians(ice.friction_deg)) <= 0.3
    z_ice = sinkage_m(500.0, 0.5, 0.2, ice)
    z_reg = sinkage_m(500.0, 0.5, 0.2, SOILS["lunar_regolith"])
    assert z_ice < 0.05 * z_reg


def test_polar_regolith_looser_than_mare():
    assert sinkage_m(300.0, 0.5, 0.2, SOILS["lunar_polar_regolith"]) > sinkage_m(
        300.0, 0.5, 0.2, SOILS["lunar_regolith"]
    )


def test_mix_between_ice_and_regolith():
    mu = {k: math.tan(math.radians(SOILS[k].friction_deg)) for k in ("water_ice", "ice_regolith_mix", "lunar_regolith")}
    assert mu["water_ice"] < mu["ice_regolith_mix"] < mu["lunar_regolith"]


# ----------------------------------------------------------------------------- thermal
def test_thick_atmosphere_raises_heat_loss(cat):
    m = load_mission("mars_rocky_v1")
    d = [from_rover(cat, "mer")]
    thin = thermal_margin_w(design_params(d, cat, m), m)
    thick = thermal_margin_w(design_params(d, cat, m.model_copy(update={"convection_multiplier": 3.0})), m)
    assert thick[0] < thin[0]


def test_overheat_opt_in(cat):
    m = load_mission("earth_atacama_analog_v1")
    rs = simulate_batch(_rovers(cat), m, cat, seed=0)
    hot = m.model_copy(update={"electronics_max_c": m.ambient_day_c + 0.5})
    rs_hot = simulate_batch(_rovers(cat), hot, cat, seed=0)
    assert any(r.mode == FailureMode.OVERHEAT for r in rs_hot)
    assert sum(r.mode == FailureMode.OVERHEAT for r in rs_hot) >= sum(r.mode == FailureMode.OVERHEAT for r in rs)


# ----------------------------------------------------------------------------- radiation
def test_shielding_monotone(cat):
    ds = _rovers(cat)
    areal = shielding_areal_density_g_cm2(ds, cat)
    f = radiation_shielding_factor(areal)
    assert (areal > 0).all() and (f > 0).all()
    order = np.argsort(areal)
    assert np.all(np.diff(f[order]) <= 1e-12)


def test_radiation_dose_opt_in(cat):
    m = load_mission("europa_ice_v1")
    off = m.model_copy(update={"radiation_tolerance_krad": None})
    assert all(r.mode != FailureMode.RADIATION_DOSE for r in simulate_batch(_rovers(cat), off, cat, seed=0))
    tiny = m.model_copy(update={"radiation_tolerance_krad": 1e-3})
    assert all(r.mode == FailureMode.RADIATION_DOSE for r in simulate_batch(_rovers(cat), tiny, cat, seed=0))


# ----------------------------------------------------------------------------- comms
def test_full_blackout_means_no_driving(cat):
    m = load_mission("mars_rocky_v1")
    m2 = m.model_copy(update={"comms_blackout_sols": [[0.0, m.max_sols + 1]]})
    r = simulate(from_rover(cat, "perseverance"), m2, cat, seed=0)
    assert r.distance_m == 0 and r.mode in (FailureMode.TIMEOUT, FailureMode.ENERGY_DEATH, FailureMode.COLD_SOAK)


def test_blackout_delays(cat):
    m = load_mission("mars_rocky_v1")
    d = from_rover(cat, "perseverance")
    a = simulate(d, m, cat, seed=0)
    b = simulate(d, m.model_copy(update={"comms_blackout_sols": [[1.0, 4.0]]}), cat, seed=0)
    assert a.completed and b.time_h > a.time_h + 2 * m.sol_length_h


def test_comms_rate_requirement(cat):
    m = load_mission("mars_rocky_v1").model_copy(update={"comms_min_kbps": 1e9})
    assert simulate(from_rover(cat, "mer"), m, cat, seed=0).mode == FailureMode.COMMS_LOSS


# ----------------------------------------------------------------------------- motors
def test_motor_failure_opt_in_and_batch_invariant(cat):
    m = load_mission("mars_long_haul_v1")
    hard = m.model_copy(
        update={"motor_failure_threshold": 0.999, "environment": {**m.environment, "motor_degradation_per_km": 0.05}}
    )
    ds = _rovers(cat)
    rs = simulate_batch(ds, hard, cat, seed=0)
    assert any(r.mode == FailureMode.MOTOR_FAILURE for r in rs)
    solo = simulate(ds[2], hard, cat, seed=0)
    assert solo.summary() == rs[2].summary()
    assert all(r.mode != FailureMode.MOTOR_FAILURE for r in simulate_batch(ds, m, cat, seed=0))


# ----------------------------------------------------------------------------- shadow
def test_full_shadow_kills_solar(cat):
    m = load_mission("lunar_daylight_v1")
    r0 = simulate(from_rover(cat, "yutu2"), m, cat, seed=0)
    r1 = simulate(from_rover(cat, "yutu2"), m.model_copy(update={"shadow_fraction": 1.0}), cat, seed=0)
    assert r0.solar_in_wh > 0 and r1.solar_in_wh == 0


# ----------------------------------------------------------------------------- missions
@pytest.mark.parametrize("mid", NEW)
def test_new_missions_discriminate(cat, mid):
    m = load_mission(mid)
    assert m.drive_model == "terramechanics" and m.body_ref
    modes = {r.mode for r in simulate_batch(_rovers(cat), m, cat, seed=0)}
    assert len(modes) >= 2


@pytest.mark.parametrize("mid", NEW)
def test_new_missions_random_designs_hard_not_impossible(cat, mid):
    from rover_sim.ml.dataset import sample_valid_designs

    m = load_mission(mid)
    ds = sample_valid_designs(cat, m, 150, np.random.default_rng(0))
    ok = np.mean([r.completed for r in simulate_batch(ds, m, cat, seed=0)])
    assert 0.02 <= ok <= 0.6, ok
