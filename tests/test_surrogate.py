"""F4.2 surrogate ensemble: beats baseline, uncertainty grows out of distribution."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rover_sim.catalog.experiment import experiment_catalog  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.ml.dataset import Dataset, generate_dataset  # noqa: E402
from rover_sim.ml.surrogate import Ensemble, SurrogateConfig, evaluate  # noqa: E402
from rover_sim.sim.simulator import MODES  # noqa: E402

CFG = SurrogateConfig(members=5, epochs=150, hidden=64, seed=0)


@pytest.fixture(scope="module")
def setup():
    cat = experiment_catalog()
    mars = load_mission("mars_rocky_v1")
    data = generate_dataset(cat, mars, n=1500, seed=11)
    return cat, mars, data


def split(data: Dataset, idx):
    return Dataset(
        data.X[idx],
        data.score[idx],
        data.mode[idx],
        data.margins[idx],
        [data.hashes[i] for i in idx],
        [data.designs[i] for i in idx],
        data.meta,
    )


def test_member_count_and_shapes(setup):
    _, _, data = setup
    ens = Ensemble.fit(split(data, np.arange(300)), SurrogateConfig(members=5, epochs=20, seed=0))
    assert len(ens.models) >= 5
    pred = ens.predict(data.X[:7])
    assert pred.score_mean.shape == (7,) and pred.score_std.shape == (7,)
    assert pred.mode_probs.shape == (7, len(MODES))
    assert np.allclose(pred.mode_probs.sum(1), 1, atol=1e-5)
    assert pred.margins_mean.shape == (7, 3)


def test_beats_mean_baseline(setup):
    _, _, data = setup
    tr, te = np.arange(1200), np.arange(1200, 1500)
    ens = Ensemble.fit(split(data, tr), CFG)
    rep = evaluate(ens, split(data, te), baseline_mean=float(data.score[tr].mean()))
    assert rep["mae"] < 0.75 * rep["baseline_mae"], rep
    assert 0 <= rep["coverage_2sigma"] <= 1
    assert rep["mode_accuracy"] > max(rep["mode_majority_rate"], 0.5) - 1e-9 or rep["mode_accuracy"] > 0.6


def test_disagreement_higher_out_of_distribution(setup):
    """Ensemble spread must grow off the training manifold.

    Inputs are pushed far outside the training support (every feature scaled
    4x): members agree where they were fitted and diverge where they
    extrapolate. (Compat-violating designs used to serve as the OOD set, but
    with catalog v2's 13 slots they overlap the training region too much.)"""
    _, _, data = setup
    ens = Ensemble.fit(split(data, np.arange(1200)), CFG)
    held = data.X[1200:]
    id_std = ens.predict(held).score_std.mean()
    ood_std = ens.predict(held * 4.0).score_std.mean()
    assert ood_std > id_std, (ood_std, id_std)


def test_deterministic_training(setup):
    _, _, data = setup
    sub = split(data, np.arange(200))
    a = Ensemble.fit(sub, SurrogateConfig(members=5, epochs=15, seed=3))
    b = Ensemble.fit(sub, SurrogateConfig(members=5, epochs=15, seed=3))
    assert np.allclose(a.predict(data.X[:20]).score_mean, b.predict(data.X[:20]).score_mean)
    assert a.version == b.version


def test_save_load(setup, tmp_path):
    _, _, data = setup
    ens = Ensemble.fit(split(data, np.arange(200)), SurrogateConfig(members=5, epochs=10, seed=0))
    ens.save(tmp_path / "m")
    back = Ensemble.load(tmp_path / "m")
    assert back.version == ens.version
    assert np.allclose(back.predict(data.X[:5]).score_mean, ens.predict(data.X[:5]).score_mean)


def test_speedup_reported(setup):
    cat, mars, data = setup
    ens = Ensemble.fit(split(data, np.arange(300)), SurrogateConfig(members=5, epochs=10, seed=0))
    rep = evaluate(ens, split(data, np.arange(300, 600)), baseline_mean=0.3, cat=cat, mission=mars)
    assert rep["speedup_vs_simulator"] > 1
