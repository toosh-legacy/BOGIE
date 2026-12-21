"""F5.3 warm-start proposals from experience, F5.4 active learning."""

import numpy as np
import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data.experience import ExperienceLog
from rover_sim.ml.dataset import sample_valid_designs
from rover_sim.search.learning import generations_to, learned_rows, warm_start_population
from rover_sim.sim.simulator import simulate_batch


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def rocky():
    return load_mission("mars_rocky_v1")


@pytest.fixture(scope="module")
def sandy():
    return load_mission("mars_sandy_v1")


@pytest.fixture(scope="module")
def log(tmp_path_factory, cat, rocky, sandy):
    lg = ExperienceLog(tmp_path_factory.mktemp("x") / "exp.sqlite")
    ds = sample_valid_designs(cat, rocky, 600, np.random.default_rng(0))
    lg.record(ds, simulate_batch(ds, rocky, cat, seed=0), rocky, cat)
    # a few sandy records exist too - they must NOT leak into sandy proposals
    ds2 = sample_valid_designs(cat, sandy, 40, np.random.default_rng(1))
    lg.record(ds2, simulate_batch(ds2, sandy, cat, seed=0), sandy, cat)
    return lg


def test_no_leakage_of_target_terrain(log, sandy):
    rows = learned_rows(log, sandy)
    assert rows
    assert all(r["mission_id"] != sandy.id and r["terrain_kind"] != sandy.terrain.kind for r in rows)


def test_warm_population_valid_and_deterministic(log, cat, sandy):
    rows = learned_rows(log, sandy)
    a = warm_start_population(cat, sandy, rows, 40, np.random.default_rng(3))
    b = warm_start_population(cat, sandy, rows, 40, np.random.default_rng(3))
    assert [d.hash for d in a] == [d.hash for d in b]
    assert all(is_compatible(resolve(cat, d.parts), sandy, d.array_tilt_deg) for d in a)


def test_warm_start_beats_cold_start_on_held_out_terrain(log, cat, sandy):
    rows = learned_rows(log, sandy)
    warm, cold = [], []
    for s in range(3):
        w = warm_start_population(cat, sandy, rows, 60, np.random.default_rng(10 + s))
        c = sample_valid_designs(cat, sandy, 60, np.random.default_rng(10 + s))
        warm.append(np.mean([r.score for r in simulate_batch(w, sandy, cat, seed=0)]))
        cold.append(np.mean([r.score for r in simulate_batch(c, sandy, cat, seed=0)]))
    assert np.mean(warm) >= np.mean(cold), (warm, cold)


def test_generations_to_threshold():
    assert generations_to([0.1, 0.5, 0.8, 0.9], 0.75) == 2
    assert generations_to([0.1, 0.2], 0.75) is None


# ------------------------------------------------------------------ F5.4


def test_active_learning_reduces_uncertainty_where_queried(cat, rocky):
    pytest.importorskip("torch")
    from rover_sim.ml.dataset import generate_dataset
    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig
    from rover_sim.search.learning import active_learning_round

    cfg = SurrogateConfig(members=5, epochs=60, hidden=64, seed=0)
    data = generate_dataset(cat, rocky, 150, seed=3)
    ens = Ensemble.fit(data, cfg)
    out = active_learning_round(
        ens, data, cat, rocky, pool=400, batch=30, beta=2.0, cfg=cfg, rng=np.random.default_rng(0)
    )
    assert len(out.queried) == 30
    assert len(out.data) == 180
    assert out.std_after < out.std_before, (out.std_before, out.std_after)
