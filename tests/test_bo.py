"""F4.6 BoTorch Bayesian optimisation over continuous knobs (part combo fixed)."""

import pytest

pytest.importorskip("botorch")

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.experiment import experiment_catalog  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.search.bo import optimize_knobs, random_knobs  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    return experiment_catalog(), load_mission("mars_rocky_v1")


def test_bo_runs_within_budget_and_improves(setup):
    cat, mars = setup
    base = from_rover(cat, "mer")
    res = optimize_knobs(base, cat, mars, n_init=4, n_iter=8, seed=0)
    assert len(res.scores) == 12
    assert res.best_score >= max(res.scores[:4])
    assert 0 <= res.best_design.array_tilt_deg <= 45
    assert res.best_design.parts == base.parts


def test_bo_deterministic(setup):
    cat, mars = setup
    base = from_rover(cat, "yutu2")
    a = optimize_knobs(base, cat, mars, n_init=3, n_iter=3, seed=1)
    b = optimize_knobs(base, cat, mars, n_init=3, n_iter=3, seed=1)
    assert a.scores == pytest.approx(b.scores)


def test_random_baseline_same_budget(setup):
    cat, mars = setup
    r = random_knobs(from_rover(cat, "mer"), cat, mars, n=10, seed=0)
    assert len(r.scores) == 10
