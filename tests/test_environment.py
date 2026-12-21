"""Tests for seeded per-sol environment time series (rover_sim.sim.environment)."""

import numpy as np
import pytest
from pydantic import ValidationError

from rover_sim.sim.environment import (
    ENV_PRESETS,
    PU238_HALF_LIFE_YEARS,
    SOURCES,
    EnvironmentConfig,
    generate_environment,
)

FIELDS = (
    "tau",
    "solar_transmission_factor",
    "dust_factor",
    "storm",
    "ambient_day_delta_c",
    "ambient_night_delta_c",
    "rtg_factor",
)


def test_benign_default_is_neutral():
    env = generate_environment(EnvironmentConfig(), sols=200, seed=3)
    for f in FIELDS:
        assert len(getattr(env, f)) == 200
    assert np.all(env.solar_transmission_factor == 1.0)
    assert np.all(env.dust_factor == 1.0)
    assert np.all(env.rtg_factor == 1.0)
    assert not env.storm.any()
    assert np.all(env.ambient_day_delta_c == 0.0)
    assert np.all(env.ambient_night_delta_c == 0.0)
    assert env.battery_capacity_factor(5000) == 1.0
    assert env.wheel_integrity(50.0, 1.0) == 1.0
    assert env.motor_factor(50.0) == 1.0
    assert ENV_PRESETS["benign"] == EnvironmentConfig()


def test_config_frozen_and_strict():
    cfg = EnvironmentConfig()
    with pytest.raises(ValidationError):
        EnvironmentConfig(bogus=1.0)
    with pytest.raises(ValidationError):
        cfg.tau_base = 2.0


@pytest.mark.parametrize("name", list(ENV_PRESETS))
def test_determinism_per_seed(name):
    cfg = ENV_PRESETS[name]
    a = generate_environment(cfg, 300, seed=11)
    b = generate_environment(cfg, 300, seed=11)
    for f in FIELDS:
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    assert np.all((a.dust_factor >= 0.05) & (a.dust_factor <= 1.0))
    assert np.all(a.solar_transmission_factor > 0)


def test_seed_changes_stochastic_output():
    cfg = ENV_PRESETS["mars_dust_season"]
    a = generate_environment(cfg, 400, seed=1)
    b = generate_environment(cfg, 400, seed=2)
    assert not np.array_equal(a.tau, b.tau) or not np.array_equal(a.dust_factor, b.dust_factor)


def test_global_storm_drops_and_recovers():
    cfg = ENV_PRESETS["mars_global_storm"]
    env = generate_environment(cfg, 120, seed=0)
    s0, dur = cfg.forced_storm_start_sol, cfg.forced_storm_duration_sols
    assert not env.storm[:s0].any()
    assert env.storm[s0 + 5 : s0 + dur - 5].all()
    mid = s0 + dur // 2
    assert env.tau[mid] > 7.0
    assert env.solar_transmission_factor[mid] < 0.2
    assert env.solar_transmission_factor[:s0].min() > 0.8
    after = env.solar_transmission_factor[s0 + dur + 15 :]
    assert not env.storm[s0 + dur + 15 :].any()
    assert after.min() > 0.8
    # storms suppress daytime max and raise nighttime min
    assert env.ambient_day_delta_c[mid] < env.ambient_day_delta_c[0]
    assert env.ambient_night_delta_c[mid] > env.ambient_night_delta_c[0]


def test_dust_factor_monotone_between_cleanings():
    cfg = EnvironmentConfig(
        dust_deposition_per_sol=0.0025, cleaning_event_rate_per_sol=0.02, cleaning_recovery_frac=0.4
    )
    env = generate_environment(cfg, 2000, seed=5)
    d = env.dust_factor
    assert np.all((d >= 0.05) & (d <= 1.0))
    diffs = np.diff(d)
    rises = diffs > 0
    assert np.all(env.cleaning_event[1:][rises])  # increases only on cleaning sols
    assert np.all(diffs[~env.cleaning_event[1:]] <= 0)
    assert rises.any()


def test_dust_without_cleaning_hits_floor():
    cfg = EnvironmentConfig(dust_deposition_per_sol=0.01)
    d = generate_environment(cfg, 1000, seed=0).dust_factor
    assert np.all(np.diff(d) <= 0)
    assert d[-1] == pytest.approx(0.05)


def test_rtg_half_life():
    cfg = EnvironmentConfig(rtg_half_life_years=PU238_HALF_LIFE_YEARS)
    env = generate_environment(cfg, 10, seed=0, mission_start_years=PU238_HALF_LIFE_YEARS)
    assert env.rtg_factor[0] == pytest.approx(0.5, rel=1e-4)
    assert np.all(np.diff(env.rtg_factor) < 0)


def test_aging_rtg_preset_lower_than_fresh():
    aged = generate_environment(ENV_PRESETS["aging_rtg"], 10, seed=0)
    assert 0.5 < aged.rtg_factor[0] < 0.75


def test_battery_fade_monotone():
    env = generate_environment(ENV_PRESETS["mars_nominal"], 5, seed=0)
    c = np.array([env.battery_capacity_factor(n) for n in (0, 100, 1000, 5000)])
    assert c[0] == 1.0
    assert np.all(np.diff(c) < 0)
    assert np.all(c >= 0)


def test_wheel_integrity_and_motor():
    env = generate_environment(ENV_PRESETS["mars_nominal"], 5, seed=0)
    km = np.array([0.0, 1.0, 5.0, 10.0])
    rocky = env.wheel_integrity(km, 1.0)
    smooth = env.wheel_integrity(km, 0.0)
    assert rocky[0] == 1.0
    assert np.all(np.diff(rocky) < 0)
    assert np.all(rocky[1:] < smooth[1:])
    m = env.motor_factor(km)
    assert np.all(np.diff(m) < 0) and m[0] == 1.0


def test_lunar():
    env = generate_environment(ENV_PRESETS["lunar"], 100, seed=0)
    assert np.all(env.tau == 0.0)
    assert np.all(env.dust_factor == 1.0)
    assert not env.storm.any()
    assert np.all(env.solar_transmission_factor == 1.0)
    assert env.ambient_day_delta_c.min() > 0 and env.ambient_night_delta_c.max() < 0


def test_mars_nominal_and_dust_season():
    nom = generate_environment(ENV_PRESETS["mars_nominal"], 300, seed=0)
    assert not nom.storm.any()
    assert nom.dust_factor[-1] < 1.0
    ds = generate_environment(ENV_PRESETS["mars_dust_season"], 300, seed=0)
    assert ds.storm.any()
    assert ds.tau.mean() > nom.tau.mean()


def test_sources_present():
    for key in ("tau", "global_storm_2018", "rtg", "wheels", "dust_deposition", "battery"):
        assert key in SOURCES and SOURCES[key]
