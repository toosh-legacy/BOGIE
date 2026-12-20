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
