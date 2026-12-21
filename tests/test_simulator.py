"""F3.5 mission runner + scoring, batch mode."""

import time

import numpy as np
import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.design import Design, from_rover, random_design
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import load_catalog
from rover_sim.catalog.synthetic import generate_variants
from rover_sim.sim.simulator import FailureMode as F
from rover_sim.sim.simulator import simulate, simulate_batch


@pytest.fixture(scope="module")
def cat():
    base = load_catalog()
    return base.with_parts(generate_variants(base, 15, seed=0), "syn0")


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def test_perseverance_completes_canonical_mission(cat, mars):
    for seed in range(3):
        r = simulate(from_rover(cat, "perseverance"), mars, cat, seed=seed)
        assert r.mode == F.SUCCESS, (seed, r.mode, r.progress)
        assert r.completed and r.progress == pytest.approx(1.0)
        assert r.stops_reached == mars.terrain.science_stops
        assert r.score > 0.5


def test_sojourner_struggles(cat, mars):
    res = [simulate(from_rover(cat, "sojourner"), mars, cat, seed=s) for s in range(3)]
    persy = [simulate(from_rover(cat, "perseverance"), mars, cat, seed=s) for s in range(3)]
    assert sum(r.mode != F.SUCCESS for r in res) >= 2
    assert np.mean([r.score for r in res]) < np.mean([r.score for r in persy])


def test_batch_equals_loop(cat, mars):
    rng = np.random.default_rng(0)
    designs = [from_rover(cat, r) for r in cat.rovers] + [random_design(cat, rng) for _ in range(13)]
    batch = simulate_batch(designs, mars, cat, seed=4)
    for d, b in zip(designs, batch):
        s = simulate(d, mars, cat, seed=4)
        assert s.mode == b.mode
        assert s.score == pytest.approx(b.score, abs=1e-12)
        assert s.time_h == pytest.approx(b.time_h, abs=1e-9)
        assert np.allclose(s.soc_trace, b.soc_trace)


def test_reproducible(cat, mars):
    d = from_rover(cat, "mer")
    a, b = simulate(d, mars, cat, seed=9), simulate(d, mars, cat, seed=9)
    assert a.score == b.score and a.mode == b.mode


def base(cat):
    return from_rover(cat, "perseverance")


def test_energy_death(cat, mars):
    # Perseverance body on MER's small array and battery: cannot feed 100 W avionics
    d = Design(parts={**base(cat).parts, "power": "power_mer_array", "battery": "batt_mer"})
    assert simulate(d, mars, cat, seed=0).mode == F.ENERGY_DEATH


def test_rock_block(cat, mars):
    rocky = mars.model_copy(
        update={"terrain": mars.terrain.model_copy(update={"rock_density_per_100m": 25, "rock_size_scale_m": 0.3})}
    )
    assert simulate(from_rover(cat, "sojourner"), rocky, cat, seed=0).mode == F.ROCK_BLOCK


def test_slope_stall(cat, mars):
    steep = mars.model_copy(
        update={
            "terrain": mars.terrain.model_copy(update={"slope_mean_deg": 26, "slope_std_deg": 1, "slope_max_deg": 30})
        }
    )
    assert simulate(base(cat), steep, cat, seed=0).mode == F.SLOPE_STALL


def test_tip_over(cat, mars):
    tilted = mars.model_copy(
        update={"terrain": mars.terrain.model_copy(update={"side_slope_std_deg": 40, "side_slope_max_deg": 60})}
    )
    assert simulate(from_rover(cat, "yutu2"), tilted, cat, seed=0).mode == F.TIP_OVER


def test_timeout(cat, mars):
    short = mars.model_copy(update={"max_sols": 0.5})
    assert simulate(base(cat), short, cat, seed=0).mode == F.TIMEOUT


def test_cold_soak(cat, mars):
    assert simulate(from_rover(cat, "pragyan"), mars, cat, seed=0).mode == F.COLD_SOAK


def test_failure_has_position_and_partial_score(cat, mars):
    r = simulate(from_rover(cat, "sojourner"), mars, cat, seed=0)
    if r.mode != F.SUCCESS:
        assert 0 <= r.progress < 1
        assert r.score < 0.5
        assert r.fail_x_m == pytest.approx(r.progress * mars.terrain.distance_m, abs=mars.terrain.segment_m + 1e-6)


def test_soc_trace_shape(cat, mars):
    r = simulate(from_rover(cat, "mer"), mars, cat, seed=0)
    assert r.soc_trace.ndim == 2 and r.soc_trace.shape[1] == 3  # t_h, x_m, soc_frac
    assert np.all(np.diff(r.soc_trace[:, 0]) >= 0)
    assert (r.soc_trace[:, 2] <= 1 + 1e-9).all()


def test_1000_design_batch_is_fast(cat, mars):
    rng = np.random.default_rng(1)
    designs = []
    while len(designs) < 1000:
        d = random_design(cat, rng)
        if is_compatible(resolve(cat, d.parts), mars):
            designs.append(d)
    t0 = time.perf_counter()
    res = simulate_batch(designs, mars, cat, seed=0)
    dt = time.perf_counter() - t0
    assert len(res) == 1000
    assert dt < 20, dt
    modes = {r.mode for r in res}
    assert len(modes) >= 3  # the canonical mission separates designs
