"""F4.4 Run A (naive) and F4.5 Run B (closed loop): small-budget end-to-end."""

import json

import pytest

pytest.importorskip("torch")

from rover_sim.ml.surrogate import SurrogateConfig  # noqa: E402
from rover_sim.search.experiments import ExperimentConfig, compare, run_a, run_b  # noqa: E402

SMALL = ExperimentConfig(
    n_initial=150,
    rounds=2,
    per_round=10,
    pop=32,
    generations=6,
    top_k=6,
    kappa=1.0,
    surrogate=SurrogateConfig(members=5, epochs=25, hidden=64, seed=0),
    seed=0,
)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    a = run_a(SMALL, root=root)
    b = run_b(SMALL, root=root)
    return a, b, root


def test_run_a_end_to_end(runs):
    a, _, _ = runs
    assert len(a.winners) == SMALL.top_k
    for w in a.winners:
        assert 0 <= w["predicted"] <= 1 and 0 <= w["true"] <= 1
        assert w["mode"]
        assert w["distance_slots"] >= 0
    assert (a.path / "collapse.png").stat().st_size > 5_000
    res = json.loads((a.path / "results.json").read_text())
    assert res["sim_budget"] == SMALL.n_initial + SMALL.rounds * SMALL.per_round + SMALL.top_k
    assert "surrogate_report" in res and res["model_version"]


def test_run_b_end_to_end(runs):
    _, b, _ = runs
    assert len(b.winners) == SMALL.top_k
    res = json.loads((b.path / "results.json").read_text())
    assert res["sim_budget"] == SMALL.n_initial + SMALL.rounds * SMALL.per_round + SMALL.top_k
    assert len(res["rounds"]) == SMALL.rounds
    for r in res["rounds"]:
        assert "validated" in r and "mae_on_validated" in r


def test_compare_is_honest(runs):
    a, b, _ = runs
    c = compare(a, b)
    for k in ("a_true_mean", "b_true_mean", "a_pred_mean", "b_pred_mean", "a_gap", "b_gap", "b_beats_a"):
        assert k in c
    assert c["a_gap"] == pytest.approx(c["a_pred_mean"] - c["a_true_mean"])


def test_reproducible(tmp_path):
    cfg = SMALL.model_copy(update={"rounds": 1, "generations": 3, "n_initial": 80})
    a1 = run_a(cfg, root=tmp_path / "1")
    a2 = run_a(cfg, root=tmp_path / "2")
    assert [w["hash"] for w in a1.winners] == [w["hash"] for w in a2.winners]
    assert [w["true"] for w in a1.winners] == [w["true"] for w in a2.winners]
