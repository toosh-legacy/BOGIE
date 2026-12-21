"""F4.1 dataset generation + run folders."""

import json

import numpy as np
import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.design import DesignEncoder
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data.runs import new_run
from rover_sim.ml.dataset import Dataset, generate_dataset, mission_features, sample_valid_designs
from rover_sim.sim.simulator import MODES


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def test_sampled_designs_all_valid(cat, mars):
    ds = sample_valid_designs(cat, mars, 200, np.random.default_rng(0))
    assert len(ds) == 200
    assert len({d.hash for d in ds}) == 200
    assert all(is_compatible(resolve(cat, d.parts), mars, d.array_tilt_deg) for d in ds)


def test_dataset_shapes_and_balance(cat, mars):
    data = generate_dataset(cat, mars, n=300, seed=1)
    enc = DesignEncoder(cat)
    assert data.X.shape == (300, enc.dim + len(mission_features(mars)))
    assert data.score.shape == (300,)
    assert data.mode.shape == (300,)
    assert data.margins.shape == (300, 3)
    bal = data.class_balance()
    assert set(bal) == {m.value for m in MODES}
    assert sum(bal.values()) == 300
    assert sum(v > 0 for v in bal.values()) >= 3


def test_dataset_deterministic(cat, mars):
    a = generate_dataset(cat, mars, n=80, seed=5)
    b = generate_dataset(cat, mars, n=80, seed=5)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.score, b.score)


def test_dataset_save_load(cat, mars, tmp_path):
    data = generate_dataset(cat, mars, n=50, seed=2)
    data.save(tmp_path / "ds")
    back = Dataset.load(tmp_path / "ds")
    assert np.array_equal(back.X, data.X) and back.hashes == data.hashes
    meta = json.loads((tmp_path / "ds" / "meta.json").read_text())
    assert meta["catalog_version"] == cat.version and meta["seed"] == 2


def test_run_folder_records_versions(tmp_path):
    run = new_run("unit", {"seed": 3, "n": 10}, root=tmp_path, catalog_version="v1@abc")
    cfg = json.loads((run.path / "config.json").read_text())
    assert cfg["config"]["seed"] == 3 and cfg["catalog_version"] == "v1@abc"
    assert "git_commit" in cfg and "created" in cfg
    assert run.path.parent == tmp_path and run.path.name.endswith(run.config_hash)
    run.write_json("results.json", {"ok": True})
    assert json.loads((run.path / "results.json").read_text())["ok"]
