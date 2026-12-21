"""F8.1 CLI: rover-sim catalog|simulate|search|repair|report, --seed everywhere."""

import json

import pytest

from rover_sim.cli import main


def run(capsys, *args):
    code = main(list(args))
    out = capsys.readouterr().out
    return code, out


def test_catalog(capsys):
    code, out = run(capsys, "catalog")
    assert code == 0 and "wheel_perseverance" in out and "perseverance" in out


def test_simulate_rover_json(capsys):
    code, out = run(capsys, "simulate", "--rover", "perseverance", "--seed", "0", "--json")
    assert code == 0
    d = json.loads(out)
    assert d[0]["mode"] == "SUCCESS" and d[0]["name"] == "perseverance"


def test_simulate_all_rovers(capsys):
    code, out = run(capsys, "simulate", "--seed", "1")
    assert code == 0 and "sojourner" in out and "pragyan" in out


def test_search_small(capsys, tmp_path):
    code, out = run(capsys, "search", "--pop", "16", "--generations", "3", "--seed", "0", "--out", str(tmp_path))
    assert code == 0 and "best" in out
    assert list(tmp_path.glob("*search*/results.json"))


def test_repair_crippled(capsys, tmp_path):
    code, out = run(capsys, "repair", "--crippled", "--budget", "8", "--seed", "0", "--out", str(tmp_path))
    assert code == 0 and "ENERGY_DEATH" in out and "SUCCESS" in out
    assert list(tmp_path.glob("*repair*/gallery/index.html"))


def test_report_credit(capsys, tmp_path):
    db = tmp_path / "x.sqlite"
    run(capsys, "simulate", "--seed", "0", "--log", str(db))
    code, out = run(capsys, "report", "--db", str(db))
    assert code == 0 and "Part credit report" in out


def test_unknown_rover_errors(capsys):
    with pytest.raises(SystemExit):
        main(["simulate", "--rover", "nope"])


def test_generate_with_tiny_model(capsys, tmp_path):
    from rover_sim.catalog.experiment import experiment_catalog
    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml import generative as G
    from rover_sim.ml.dataset import generate_dataset

    cat = experiment_catalog()
    ds = generate_dataset(cat, load_mission("mars_rocky_v1"), 128, seed=2)
    path = G.DesignGenerator.fit(ds, cat, G.CVAEConfig(latent=4, hidden=16, epochs=2, batch=64, device="cpu")).save(
        tmp_path
    )
    code, out = run(capsys, "generate", "--model", str(path), "--n", "6", "--verify-seeds", "1", "--json")
    d = json.loads(out)
    assert code == 0 and d["model"] == path.name and len(d["top"]) == 5
    assert 0 <= d["metrics"]["success_rate"] <= 1
