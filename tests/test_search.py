"""F4.3 genetic search over part slots + knobs."""

import numpy as np
import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.design import DesignEncoder, from_rover
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.search.genetic import GAConfig, GeneticSearch, repair


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def toy_fitness(cat):
    enc = DesignEncoder(cat)
    target = enc.encode(from_rover(cat, "perseverance", array_tilt_deg=20, drive_speed_frac=0.7))

    def f(designs):
        X = enc.encode_many(designs)
        return -np.abs(X - target).sum(1)

    return f


def test_fitness_improves_on_toy_landscape(cat, mars):
    ga = GeneticSearch(cat, mars, toy_fitness(cat), GAConfig(pop=48, generations=25, seed=0))
    hist = ga.run()
    assert len(hist.best) == 26
    assert hist.best[-1] > hist.best[0]
    assert hist.mean[-1] > hist.mean[0]
    assert all(b >= a - 1e-12 for a, b in zip(hist.best, hist.best[1:]))  # elitism


def test_offspring_always_valid(cat, mars):
    ga = GeneticSearch(cat, mars, toy_fitness(cat), GAConfig(pop=40, generations=8, seed=1))
    ga.run()
    for gen in ga.history.populations:
        for d in gen:
            assert is_compatible(resolve(cat, d.parts), mars, d.array_tilt_deg)


def test_repair_fixes_invalid_design(cat, mars):
    d = from_rover(cat, "perseverance").with_part("motor", "motor_sojourner")
    assert not is_compatible(resolve(cat, d.parts), mars)
    fixed, swaps = repair(d, cat, mars, np.random.default_rng(0))
    assert is_compatible(resolve(cat, fixed.parts), mars, fixed.array_tilt_deg)
    assert swaps >= 1


def test_deterministic(cat, mars):
    a = GeneticSearch(cat, mars, toy_fitness(cat), GAConfig(pop=30, generations=5, seed=4)).run()
    b = GeneticSearch(cat, mars, toy_fitness(cat), GAConfig(pop=30, generations=5, seed=4)).run()
    assert a.best == b.best
    assert [d.hash for d in a.final] == [d.hash for d in b.final]


def test_initial_population_override(cat, mars):
    seeds = [from_rover(cat, "perseverance"), from_rover(cat, "curiosity")]
    ga = GeneticSearch(cat, mars, toy_fitness(cat), GAConfig(pop=20, generations=1, seed=0), initial=seeds)
    ga.run()
    hashes = {d.hash for d in ga.history.populations[0]}
    assert seeds[0].hash in hashes and seeds[1].hash in hashes
