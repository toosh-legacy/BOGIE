"""F5.1 experience log (SQLite, append-only) and F5.2 part credit stats."""

import sqlite3

import numpy as np
import pytest

from rover_sim.catalog.design import Design, from_rover
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data.experience import ExperienceLog, credit_stats, pair_stats
from rover_sim.sim.simulator import simulate_batch


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


@pytest.fixture
def log(tmp_path):
    return ExperienceLog(tmp_path / "exp.sqlite")


def test_insert_and_query(log, cat, mars):
    ds = [from_rover(cat, r) for r in ("perseverance", "mer", "sojourner")]
    res = simulate_batch(ds, mars, cat, seed=0)
    n = log.record(ds, res, mars, cat, run_id="t1")
    assert n == 3
    rows = log.query(mission_id=mars.id)
    assert len(rows) == 3
    assert {r["design_hash"] for r in rows} == {d.hash for d in ds}
    r0 = next(r for r in rows if r["design_hash"] == ds[0].hash)
    assert r0["mode"] == res[0].mode.value and r0["score"] == pytest.approx(res[0].score)
    assert r0["p_wheel"] == ds[0].parts["wheel"]
    assert r0["terrain_kind"] == mars.terrain.kind
    assert r0["catalog_version"] == cat.version and r0["score_version"]
    assert Design.model_validate_json(r0["design_json"]) == ds[0]


def test_duplicate_design_mission_deduped(log, cat, mars):
    d = [from_rover(cat, "mer")]
    r = simulate_batch(d, mars, cat, seed=0)
    assert log.record(d, r, mars, cat) == 1
    assert log.record(d, r, mars, cat) == 0
    assert log.count() == 1


def test_different_terrain_seed_is_new_experience(log, cat, mars):
    d = [from_rover(cat, "mer")]
    log.record(d, simulate_batch(d, mars, cat, seed=0), mars, cat, terrain_seed=0)
    log.record(d, simulate_batch(d, mars, cat, seed=1), mars, cat, terrain_seed=1)
    assert log.count() == 2


def test_append_only(log, cat, mars):
    d = [from_rover(cat, "mer")]
    log.record(d, simulate_batch(d, mars, cat, seed=0), mars, cat)
    with pytest.raises(sqlite3.DatabaseError):
        log.conn.execute("UPDATE sims SET score = 0")
    with pytest.raises(sqlite3.DatabaseError):
        log.conn.execute("DELETE FROM sims")


# ------------------------------------------------------------------ F5.2 credit stats


def fixture_rows():
    # hand-built log: wheel A succeeds 2/3, wheel B 0/2; rocky vs sandy terrain
    base = {
        f"p_{s}": "x" for s in ("chassis", "suspension", "motor", "battery", "power", "mast", "arm", "heater", "comms")
    }
    rows = []
    for wheel, mode, score, energy, terrain in [
        ("A", "SUCCESS", 0.9, 0.5, "rocky"),
        ("A", "SUCCESS", 0.8, 0.3, "rocky"),
        ("A", "ROCK_BLOCK", 0.2, 0.9, "rocky"),
        ("B", "ENERGY_DEATH", 0.1, 0.0, "rocky"),
        ("B", "SLOPE_STALL", 0.3, 0.6, "sandy"),
    ]:
        rows.append(
            {
                **base,
                "p_wheel": wheel,
                "mode": mode,
                "score": score,
                "energy_margin": energy,
                "stability_margin_deg": 10.0,
                "terrain_kind": terrain,
                "mission_id": f"m_{terrain}",
            }
        )
    return rows


def test_credit_stats_match_hand_computation():
    st = credit_stats(fixture_rows())
    a = st[("rocky", "wheel", "A")]
    assert a["n"] == 3
    assert a["success_rate"] == pytest.approx(2 / 3)
    assert a["mean_score"] == pytest.approx((0.9 + 0.8 + 0.2) / 3)
    assert a["mean_energy_margin"] == pytest.approx((0.5 + 0.3 + 0.9) / 3)
    b = st[("rocky", "wheel", "B")]
    assert b["n"] == 1 and b["success_rate"] == 0
    assert st[("sandy", "wheel", "B")]["n"] == 1
    assert st[("all", "wheel", "B")]["n"] == 2
    assert st[("all", "wheel", "A")]["failure_modes"] == {"SUCCESS": 2, "ROCK_BLOCK": 1}


def test_pair_stats():
    ps = pair_stats(fixture_rows(), slots=("wheel", "chassis"))
    k = ("all", ("chassis", "x"), ("wheel", "A"))
    assert ps[k]["n"] == 3 and ps[k]["success_rate"] == pytest.approx(2 / 3)


def test_stats_from_real_log(log, cat, mars):
    rng = np.random.default_rng(0)
    from rover_sim.ml.dataset import sample_valid_designs

    ds = sample_valid_designs(cat, mars, 120, rng)
    log.record(ds, simulate_batch(ds, mars, cat, seed=0), mars, cat)
    st = credit_stats(log.query())
    total = sum(v["n"] for (t, s, _), v in st.items() if t == "all" and s == "wheel")
    assert total == 120
