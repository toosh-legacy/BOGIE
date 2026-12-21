"""F3.1 procedural traverse."""

import numpy as np
import pytest

from rover_sim.catalog.mission import load_mission
from rover_sim.sim.terrain import generate_terrain


@pytest.fixture(scope="module")
def cfg():
    return load_mission("mars_rocky_v1").terrain


def test_deterministic(cfg):
    a, b = generate_terrain(cfg, seed=3), generate_terrain(cfg, seed=3)
    for f in ("slope_deg", "side_slope_deg", "slip", "elevation_m", "rock_seg", "rock_size_m", "stop_seg"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f


def test_seed_changes_terrain(cfg):
    assert not np.array_equal(generate_terrain(cfg, 1).slope_deg, generate_terrain(cfg, 2).slope_deg)


def test_shapes(cfg):
    t = generate_terrain(cfg, 0)
    n = int(round(cfg.distance_m / cfg.segment_m))
    assert t.n_segments == n
    assert t.slope_deg.shape == t.side_slope_deg.shape == t.slip.shape == (n,)
    assert t.elevation_m.shape == (n + 1,)
    assert t.x_m[-1] == pytest.approx(cfg.distance_m)


def test_slopes_within_configured_bounds(cfg):
    for s in range(5):
        t = generate_terrain(cfg, s)
        assert np.abs(t.slope_deg).max() <= cfg.slope_max_deg + 1e-9
        assert np.abs(t.side_slope_deg).max() <= cfg.side_slope_max_deg + 1e-9


def test_slope_stats_near_config(cfg):
    sl = np.concatenate([generate_terrain(cfg, s).slope_deg for s in range(20)])
    assert abs(sl.mean() - cfg.slope_mean_deg) < 1.5
    assert 0.6 * cfg.slope_std_deg < sl.std() < 1.2 * cfg.slope_std_deg


def test_slope_is_spatially_correlated(cfg):
    sl = generate_terrain(cfg, 0).slope_deg
    lag1 = np.corrcoef(sl[:-1], sl[1:])[0, 1]
    assert lag1 > 0.5


def test_rocks_within_bounds_and_density(cfg):
    counts, sizes = [], []
    for s in range(20):
        t = generate_terrain(cfg, s)
        assert (t.rock_size_m > 0).all() and (t.rock_size_m <= cfg.rock_size_max_m).all()
        assert (t.rock_seg >= 0).all() and (t.rock_seg < t.n_segments).all()
        counts.append(len(t.rock_size_m))
        sizes.append(t.rock_size_m)
    expected = (
        cfg.rock_density_per_100m
        * cfg.distance_m
        / 100
        * (1 - cfg.rock_field_fraction + cfg.rock_field_fraction * cfg.rock_field_multiplier)
    )
    assert 0.7 * expected < np.mean(counts) < 1.3 * expected
    assert np.concatenate(sizes).mean() == pytest.approx(cfg.rock_size_scale_m, rel=0.25)


def test_slip_bounds(cfg):
    t = generate_terrain(cfg, 0)
    assert (t.slip >= 0).all() and (t.slip <= cfg.soil_slip_max).all()


def test_science_stops(cfg):
    t = generate_terrain(cfg, 0)
    assert len(t.stop_seg) == cfg.science_stops
    assert np.all(np.diff(t.stop_seg) > 0)


def test_max_rock_per_segment(cfg):
    t = generate_terrain(cfg, 0)
    mr = t.max_rock_per_segment()
    assert mr.shape == (t.n_segments,)
    assert mr.max() == pytest.approx(t.rock_size_m.max())


def test_elevation_consistent_with_slope(cfg):
    t = generate_terrain(cfg, 0)
    dz = np.diff(t.elevation_m)
    assert np.allclose(dz, np.tan(np.radians(t.slope_deg)) * cfg.segment_m)
