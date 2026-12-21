"""Pre-subpackage module paths keep working: old imports and old pickles."""

import importlib
import inspect
import pickle
import warnings
from pathlib import Path

import pytest

import rover_sim.catalog.parts as parts
from rover_sim._legacy import _SUBPACKAGES, LEGACY_MODULES
from rover_sim.catalog.parts import load_catalog
from rover_sim.data.datagen import CORPUS_ROOT, corpus_catalog


def test_old_module_path_is_the_new_module():
    with pytest.warns(DeprecationWarning, match="rover_sim.catalog.parts"):
        old = importlib.import_module("rover_sim.parts")
    assert old is parts
    assert old.__spec__.name == "rover_sim.catalog.parts"


@pytest.mark.parametrize(
    "old",
    sorted(
        set(LEGACY_MODULES)
        - _SUBPACKAGES
        - {
            "cad",
            "mujoco_check",
            "mujoco_rover",
            "multifidelity",
            "fidelity",
            "jax_physics",
            "surrogate",
            "gnn",
            "generative",
            "bo",
        }
    ),
)
def test_every_numpy_only_alias_resolves(old):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        mod = importlib.import_module(f"rover_sim.{old}")
    assert mod is importlib.import_module(f"rover_sim.{LEGACY_MODULES[old]}")


def test_catalog_pickled_under_old_module_path_loads(monkeypatch, tmp_path: Path):
    cat = load_catalog()
    for _, cls in inspect.getmembers(parts, inspect.isclass):
        if cls.__module__ == "rover_sim.catalog.parts":
            monkeypatch.setattr(cls, "__module__", "rover_sim.parts")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        blob = pickle.dumps(cat)
    monkeypatch.undo()
    assert b"rover_sim.parts" in blob and b"rover_sim.catalog.parts" not in blob

    version = tmp_path / "old"
    version.mkdir()
    (version / "catalog.pkl").write_bytes(blob)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        back = corpus_catalog("old", root=tmp_path)
    assert type(back) is parts.Catalog
    assert back.version == cat.version
    assert {s: [q.id for q in ps] for s, ps in back.by_slot.items()} == {
        s: [q.id for q in ps] for s, ps in cat.by_slot.items()
    }
    assert sorted(back.rovers) == sorted(cat.rovers)


@pytest.mark.skipif(not (Path(CORPUS_ROOT) / "c2" / "catalog.pkl").exists(), reason="corpus c2 not built locally")
def test_real_corpus_catalog_loads():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cat = corpus_catalog("c2")
    assert type(cat) is parts.Catalog
