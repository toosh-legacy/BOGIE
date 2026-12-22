"""Full-route playthrough records for the web player (`search.playthrough`)."""

import json

import numpy as np
import pytest

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.search.playthrough import MAX_POINTS, explain, playthrough, route_track
from rover_sim.search.run_loop import random_start, run_iterations
from rover_sim.sim.simulator import simulate
from rover_sim.sim.terrain import generate_terrain


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


def _case(cat, mid, seed=0):
    m = load_mission(mid)
    t = generate_terrain(m.terrain, seed)
    d = random_start(cat, m, seed)
    return m, t, d, simulate(d, m, cat, seed, t)


def test_act_trace_matches_soc_trace(cat):
    m, t, d, r = _case(cat, "mars_rocky_v1")
    assert r.act_trace is not None and len(r.act_trace) == len(r.soc_trace)
    x = r.soc_trace[:, 1]
    moved = np.diff(x) > 0
    assert np.all(r.act_trace[1:][moved] == 1)  # chainage grows only on drive steps
    assert set(np.unique(r.act_trace)) <= {0, 1, 2}


@pytest.mark.parametrize("mid", ["mars_rocky_v1", "mars_jezero_real_v1", "lunar_daylight_v1"])
def test_playthrough_record(cat, mid):
    m, t, d, r = _case(cat, mid)
    p = playthrough(d, r, t, cat, m)
    json.dumps(p)  # JSON-ready
    n = len(p["t"])
    assert n == len(p["x"]) == len(p["s"]) == len(p["a"]) <= MAX_POINTS
    assert p["t"] == sorted(p["t"]) and p["x"] == sorted(p["x"])
    assert p["x"][-1] == round(r.distance_m)
    assert p["events"][0]["k"] == "start"
    last = p["events"][-1]["k"]
    if r.completed:
        assert p["fail"] is None and last == "finish"
    else:
        f = p["fail"]
        assert last == "fail" and f["mode"] == r.mode.value and f["x_m"] == round(r.fail_x_m, 1)
        assert f["why"] and f["what"] and f["parts"]
        assert any(w["bad"] for w in f["why"])


def test_rock_block_explained_with_climb_limit(cat):
    m, t, d, r = _case(cat, "lunar_daylight_v1")
    assert r.mode.value == "ROCK_BLOCK"
    f = explain(d, r, t, cat, m)
    big = next(w for w in f["why"] if w["label"] == "Largest rock")
    assert big["value"] > big["limit"]  # the rock is taller than the rover can climb
    n = next(w for w in f["why"] if w["label"] == "Rocks over the limit")
    assert n["value"] >= n["limit"]


def test_v2_slope_stall_limit_below_slope(cat):
    m, t, d, r = _case(cat, "mars_jezero_real_v1")
    assert r.mode.value == "SLOPE_STALL"
    w = explain(d, r, t, cat, m)["why"][0]
    assert w["label"] == "Slope" and w["value"] > w["limit"]


def test_route_track(cat):
    m = load_mission("lunar_south_pole_v1")
    t = generate_terrain(m.terrain, 0)
    tr = route_track(m, t)
    assert tr["length_m"] == pytest.approx(t.n_segments * t.segment_m)
    assert {"shadow", "rock_field"} <= set(tr["bands"])
    assert all(a < b for a, b in tr["bands"]["shadow"])
    assert len(tr["rocks"]) <= 80 and tr["x_m"][0] == 0


def test_run_loop_attaches_play_per_seed(cat):
    recs = list(run_iterations(load_mission("mars_rocky_v1"), cat, 0, 1, predict=None))
    e = recs[0]["entries"][0]
    assert [p["seed"] for p in e["play"]] == [0, 1, 2]
    assert [p["mode"] for p in e["play"]] == [s["mode"] for s in e["sim"]["per_seed"]]
    recs = list(run_iterations(load_mission("mars_rocky_v1"), cat, 0, 0, predict=None, play=False))
    assert "play" not in recs[0]["entries"][0]
