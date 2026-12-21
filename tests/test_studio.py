"""Design Studio: iteration sequences, the trajectory recorder and the live server."""

import json
import threading
import urllib.request

import pytest

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.search.iterate import (
    StudioModels,
    change_label,
    diagnose_any,
    iterate_design,
    single_swaps,
    start_design,
)
from rover_sim.sim.simulator import simulate


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mission():
    return load_mission("mars_rocky_v1")


def test_crippled_start_fails_and_repair_proposer_fixes_it(cat, mission):
    d0 = start_design("crippled", cat, mission)
    steps = iterate_design(mission, d0, cat, steps=6, models=StudioModels())
    assert steps[0].phase == "start" and steps[0].change is None
    assert steps[0].result["mode"] != "SUCCESS"
    scores = [s.result["score"] for s in steps]
    assert all(b > a for a, b in zip(scores, scores[1:])), "every accepted change is a verified improvement"
    for prev, s in zip(steps, steps[1:]):
        diff = [k for k in s.design.parts if s.design.parts[k] != prev.design.parts[k]]
        knob = (
            s.design.drive_speed_frac != prev.design.drive_speed_frac
            or s.design.array_tilt_deg != prev.design.array_tilt_deg
        )
        assert len(diff) + knob == 1, "one change per step"
        assert s.proposer == "repair"
        assert s.rationale and change_label(s.change) in s.rationale
        assert s.considered and any(c["sim"] for c in s.considered)
    assert steps[-1].result["mode"] == "SUCCESS"
    js = steps[1].to_json(cat)
    json.dumps(js)
    assert js["change"]["kind"] == "part" and js["part_names"]["battery"]
    assert js["trace"] and len(js["trace"][0]) == 3


def test_diagnose_any_covers_phase9_modes(cat, mission):
    d = start_design("crippled", cat, mission)
    r = simulate(d, mission, cat)
    r.mode = type(r.mode)("OVERHEAT")
    dg = diagnose_any(d, r, cat, mission)
    assert dg.mode == "OVERHEAT" and "avionics" in dg.subsystems


def test_single_swaps_are_compatible_and_single(cat, mission):
    from rover_sim.catalog.compat import is_compatible, resolve

    d = start_design("crippled", cat, mission)
    sw = single_swaps(d, cat, mission)
    assert len(sw) > 20
    for nd, ch in sw[:40]:
        assert is_compatible(resolve(cat, nd.parts), mission, nd.array_tilt_deg)
        assert ch["kind"] in ("part", "knob")


def test_random_start_is_failing(cat, mission):
    d = start_design("random", cat, mission, seed=1)
    assert simulate(d, mission, cat, seed=1).mode.value != "SUCCESS"


def test_trajectory_recorder_short_window(cat, mission):
    pytest.importorskip("mujoco")
    pytest.importorskip("build123d")
    from rover_sim.catalog.design import from_rover
    from rover_sim.fidelity.trajectory import record_drive

    tr = record_drive(from_rover(cat, "mer"), cat, mission, start_m=0.0, length_m=3.0, frame_dt=0.2)
    assert len(tr.t) == len(tr.pose) == len(tr.q) > 5
    assert all(len(q) == len(tr.joints) for q in tr.q)
    assert any(j.startswith("wheel") for j in tr.joints) and any(j.startswith("rocker") for j in tr.joints)
    assert tr.rig[0]["name"] == "chassis" and tr.rig[0]["joint"] == "free"
    assert tr.pose[-1][0] > tr.pose[0][0]  # drove forward
    t = tr.terrain
    assert len(t["z_mm"]) == t["nx"] * t["ny"]
    js = tr.to_json()
    assert js["result"]["outcome"] in ("pass", "stall", "tip", "high_centre")
    json.dumps(js)


def test_server_streams_sse_steps():
    from rover_sim.server import make_server

    srv = make_server("127.0.0.1", 0, load_models=False)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/missions", timeout=10) as r:
            assert any(m["id"] == "mars_rocky_v1" for m in json.load(r)["missions"])
        url = f"http://127.0.0.1:{port}/api/iterate?mission=mars_rocky_v1&scenario=crippled&steps=2&drives=0"
        req = urllib.request.Request(url, headers={"Origin": "http://localhost:5173"})
        events = []
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.headers["Content-Type"] == "text/event-stream"
            assert r.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
            name = None
            for raw in r:
                line = raw.decode().strip()
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    events.append((name, json.loads(line[5:])))
                    if len([e for e in events if e[0] == "step"]) >= 2:
                        break
        assert events[0][0] == "header" and events[0][1]["route"]["length_m"] > 0
        steps = [e[1] for e in events if e[0] == "step"]
        assert steps[0]["index"] == 0 and steps[1]["index"] == 1 and steps[1]["change"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_refuses_remote_bind():
    from rover_sim.server import make_server

    with pytest.raises(ValueError):
        make_server("0.0.0.0", 0, load_models=False)
