"""Mission runs: terrain suspects, the surrogate-vs-critic loop, the SQLite store and the server."""

import json
import threading
import time
import urllib.request

import pytest

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data.run_store import RunStore, pack_drive, unpack_drive
from rover_sim.search.run_loop import (
    MAX_CHANGES,
    MAX_ITER,
    STOP_REASONS,
    critic_pick,
    random_start,
    run_iterations,
    surrogate_pick,
)
from rover_sim.sim.simulator import simulate
from rover_sim.sim.terrain import generate_terrain
from rover_sim.sim.terrain_classes import CLASSES, LABELS, OPEN_GROUND, classes_at, segment_classes, suspects


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mission():
    return load_mission("mars_rocky_v1")


def fake_predict(cat):
    """A stand-in surrogate: bigger wheels and batteries look better (deterministic, fast)."""

    def predict(designs):
        out = []
        for d in designs:
            w = cat.get(d.parts["wheel"]).diameter_m
            b = cat.get(d.parts["battery"]).capacity_wh
            m = min(0.2 + 0.5 * w + b / 20000, 1.0)
            out.append({"mean": m, "lo": m - 0.1, "hi": m + 0.1, "p_success": m, "calibrated": False})
        return out

    return predict


def strip(rec):
    return {k: v for k, v in rec.items() if k != "_designs"}


# ----------------------------------------------------------------------------- terrain classes
def test_suspects_cover_mission_terrain_features():
    sp = {s["cls"]: s["share"] for s in suspects(load_mission("lunar_south_pole_v1"))}
    assert {"shadow", "crater_rim", "rock_field"} <= set(sp)
    assert abs(sp["shadow"] - 0.35) < 0.02  # mission shadow_fraction
    assert suspects(load_mission("europa_ice_v1"))[0]["cls"] == "ice"  # the whole route is ice
    assert all(0 < v <= 1 for v in sp.values())
    assert set(CLASSES) <= set(LABELS)


def test_classes_at_failure_point(mission):
    t = generate_terrain(mission.terrain, 0)
    masks = segment_classes(mission, t)
    i = int(masks["rock_field"].argmax())
    assert "rock_field" in classes_at(mission, t, i * t.segment_m + 0.1)
    assert classes_at(mission, t, None) == []
    benign = next(k for k in range(t.n_segments) if not any(m[k] for m in masks.values()))
    assert classes_at(mission, t, benign * t.segment_m) == [OPEN_GROUND]


# ----------------------------------------------------------------------------- run loop
def test_run_loop_head_to_head(cat, mission):
    recs = [strip(r) for r in run_iterations(mission, cat, seed=0, max_iter=6, predict=fake_predict(cat))]
    done = recs[-1]
    its = recs[:-1]
    assert done["done"] and done["stop_reason"] in STOP_REASONS
    assert its[0]["idx"] == 0 and [e["role"] for e in its[0]["entries"]] == ["start"]
    assert its[0]["entries"][0]["source"] == "random"
    assert len(its) - 1 == done["n_iterations"] <= 6
    cur = its[0]["entries"][0]
    for it in its[1:]:
        roles = [e["role"] for e in it["entries"]]
        assert set(roles) <= {"surrogate", "critic"} and roles
        if len(roles) == 2:
            assert it["entries"][0]["hash"] != it["entries"][1]["hash"], "the two proposals differ"
        for e in it["entries"]:
            diff = [s for s in e["design"]["parts"] if e["design"]["parts"][s] != cur["design"]["parts"][s]]
            knob = any(e["design"][k] != cur["design"][k] for k in ("array_tilt_deg", "drive_speed_frac"))
            assert 1 <= len(diff) + knob == e["n_changes"] == len(e["changes"]) <= MAX_CHANGES
            assert e["change"] == e["changes"][0]
            assert {c.get("slot") for c in e["changes"] if c["kind"] == "part"} == set(diff)
            assert e["label"].count(" · ") == e["n_changes"] - 1
            assert len(e["sim"]["per_seed"]) == 3
            assert e["pred"] is not None
        winners = [e for e in it["entries"] if e["won"]]
        best = max(it["entries"], key=lambda e: e["sim"]["score"])
        assert it["winner"] in ("surrogate", "critic", "tie")
        if it["winner"] != "tie":
            assert winners == [best]
        if it["kept"]:
            kept = next(e for e in it["entries"] if e["kept"])
            assert kept["sim"]["score"] > cur["sim"]["score"]
            cur = kept
    json.dumps(recs)
    if done["stop_reason"] == "converged":
        last = its[-1]
        assert last["kept"] is None and cur["sim"]["robust_success"]


def test_run_loop_without_surrogate_runs_critic_only(cat, mission):
    recs = list(run_iterations(mission, cat, seed=3, max_iter=2))
    for it in recs[1:-1]:
        assert [e["role"] for e in it["entries"]] == ["critic"]
        assert it["entries"][0]["pred"] is None


def test_run_loop_respects_cap(cat, mission):
    recs = list(run_iterations(mission, cat, seed=0, max_iter=50, predict=fake_predict(cat)))
    assert recs[-1]["n_iterations"] <= MAX_ITER


def test_critic_targets_diagnosis(cat):
    m = load_mission("mars_rocky_v1")
    d = random_start(cat, m, 0)
    crippled = d.with_part("battery", "batt_sojourner") if "batt_sojourner" in cat.slot_ids("battery") else d
    r = simulate(crippled, m, cat)
    pick = critic_pick(crippled, r, cat, m, {crippled.hash})
    assert pick is not None
    nd, chs, why, source = pick
    assert source == "rule" and why and len(chs) == 1
    if r.mode.value == "ENERGY_DEATH":
        assert chs[0]["slot"] in ("power", "battery", "heater")


def test_single_change_mode_is_one_change_per_proposal(cat, mission):
    recs = [
        strip(r) for r in run_iterations(mission, cat, seed=1, max_iter=4, predict=fake_predict(cat), max_changes=1)
    ]
    for it in recs[1:-1]:
        assert all(e["n_changes"] == 1 for e in it["entries"])
    assert recs[-1]["max_changes"] == 1 and recs[-1]["n_sims"] == 3 * sum(len(it["entries"]) for it in recs[:-1])


def combo_predict(cat, gain=0.3, start=None, mission=None):
    """Only a big wheel AND a big battery together look good: a coupled fix. 'Big' = the largest
    reachable from `start` by a single compatible swap (catalog-wide largest without one)."""
    from rover_sim.search.iterate import single_swaps

    if start is not None:
        sw = single_swaps(start, cat, mission, knobs=False)
        wheels = [d.parts["wheel"] for d, ch in sw if ch["slot"] == "wheel"] or [start.parts["wheel"]]
        batts = [d.parts["battery"] for d, ch in sw if ch["slot"] == "battery"] or [start.parts["battery"]]
    else:
        wheels, batts = cat.slot_ids("wheel"), cat.slot_ids("battery")
    wmax = max(cat.get(p).diameter_m for p in wheels)
    bmax = max(cat.get(p).capacity_wh for p in batts)

    def predict(designs):
        out = []
        for d in designs:
            w = cat.get(d.parts["wheel"]).diameter_m >= wmax - 1e-9
            b = cat.get(d.parts["battery"]).capacity_wh >= bmax - 1e-9
            m = 0.2 + 0.005 * (w + b) + (gain if w and b else 0.0)
            out.append({"mean": m, "lo": m - 0.1, "hi": m + 0.1, "p_success": m, "calibrated": False})
        return out

    return predict


def test_surrogate_beam_finds_a_coupled_combination(cat, mission):
    d = random_start(cat, mission, 0)
    pred = combo_predict(cat, start=d, mission=mission)
    if max(p["mean"] for p in pred([d])) > 0.2:
        pytest.skip("start already has the big parts")
    d1, chs1, _ = surrogate_pick(d, cat, mission, pred, {d.hash}, max_changes=1)
    assert len(chs1) == 1
    d3, chs3, why = surrogate_pick(d, cat, mission, pred, {d.hash}, max_changes=3)
    slots = {c.get("slot") for c in chs3}
    assert {"wheel", "battery"} <= slots and len(chs3) == 2, "the combo, and no extra change"
    assert "changes" in why
    # a gain smaller than the per-change penalty is not worth a second change
    _, chs_small, _ = surrogate_pick(
        d, cat, mission, combo_predict(cat, gain=0.0, start=d, mission=mission), {d.hash}, max_changes=3
    )
    assert len(chs_small) == 1


def test_critic_bundles_coupled_fix_when_stalled(cat):
    m = load_mission("mars_rocky_v1")
    d = random_start(cat, m, 0)
    crippled = d.with_part("battery", "batt_sojourner") if "batt_sojourner" in cat.slot_ids("battery") else d
    r = simulate(crippled, m, cat)
    if r.mode.value == "SUCCESS":
        pytest.skip("design succeeds")
    one = critic_pick(crippled, r, cat, m, {crippled.hash}, max_changes=3, stall=0)
    two = critic_pick(crippled, r, cat, m, {crippled.hash}, max_changes=3, stall=2)
    three = critic_pick(crippled, r, cat, m, {crippled.hash}, max_changes=3, stall=4)
    single = critic_pick(crippled, r, cat, m, {crippled.hash}, max_changes=1, stall=4)
    assert len(single[1]) == 1
    assert len(two[1]) == 2 and len({c["slot"] for c in two[1]}) == 2
    assert len(three[1]) >= 2 and "bundle" in two[2].lower()
    assert len(one[1]) in (1, 2)  # 2 only when the diagnosis itself is coupled
    for nd, chs, *_ in (two, three):
        for c in chs:
            assert nd.parts[c["slot"]] == c["new"] and crippled.parts[c["slot"]] == c["old"]


def test_llm_critic_suggestion_is_checked(cat, mission):
    d = random_start(cat, mission, 0)
    r = simulate(d, mission, cat)
    if r.mode.value == "SUCCESS":
        pytest.skip("start succeeds on seed 0")
    part = next(p for p in cat.slot_ids("wheel") if p != d.parts["wheel"])

    class Fake:
        name = "fake-llm"

        def suggest(self, ctx):
            return json.dumps({"swaps": [{"slot": "nope", "part": "x"}, {"slot": "wheel", "part": part, "why": "w"}]})

    pick = critic_pick(d, r, cat, mission, {d.hash}, llm=Fake())
    assert pick is not None
    if pick[3] == "fake-llm":
        assert pick[0].parts["wheel"] == part


# ----------------------------------------------------------------------------- store
@pytest.fixture(scope="module")
def filled(cat, tmp_path_factory):
    st = RunStore(tmp_path_factory.mktemp("db") / "studio.sqlite")
    ids = []
    for mid, seed in (("mars_rocky_v1", 0), ("titan_dunes_v1", 1)):
        rid = st.create_run(mid, seed, 6, 3, cat.version, "v2-mass")
        st.set_header(rid, {"mission": {"id": mid}})
        st.set_suspects(mid, suspects(load_mission(mid)))
        for rec in run_iterations(load_mission(mid), cat, seed, 6, predict=fake_predict(cat)):
            if rec.get("done"):
                st.finish_run(rid, rec)
            else:
                st.add_iteration(rid, strip(rec))
        ids.append(rid)
    return st, ids


def test_store_roundtrip(filled):
    st, ids = filled
    run = st.get_run(ids[0])
    assert run["status"] == "done" and run["stop_reason"] in STOP_REASONS
    assert run["iterations"][0]["entries"][0]["role"] == "start"
    assert len(run["iterations"]) == run["n_iterations"] + 1
    assert run["header"]["mission"]["id"] == "mars_rocky_v1"
    st.set_drive(ids[0], 0, "start", {"t": [0, 1]})
    assert st.get_drive(ids[0], 0, "start") == {"t": [0, 1]}
    assert unpack_drive(pack_drive({"a": 1})) == {"a": 1}
    assert st.suspects("mars_rocky_v1")["mars_rocky_v1"][0]["share"] > 0


def test_store_filters(filled):
    st, ids = filled
    assert [r["id"] for r in st.list_runs(mission="titan_dunes_v1")] == [ids[1]]
    rows = st.query_iterations()
    assert rows and {"mission", "fail_terrain", "won", "kept"} <= set(rows[0])
    part = rows[0]["design"]["parts"]["wheel"]
    used = st.query_iterations(part=part, used="true")
    unused = st.query_iterations(part=part, used="false")
    assert used and all(r["design"]["parts"]["wheel"] == part for r in used)
    assert all(r["design"]["parts"]["wheel"] != part for r in unused)
    assert len(used) + len(unused) == len(rows)
    failed = [r for r in rows if r["fail_terrain"]]
    if failed:
        cls = failed[0]["fail_terrain"][0]
        hits = st.query_iterations(suspect=cls)
        assert hits and all(cls in r["fail_terrain"] for r in hits)
        assert failed[0]["run_id"] in {r["id"] for r in st.list_runs(suspect=cls)}
    for pw in ("surrogate", "critic"):
        assert all(r["role"] == pw and r["won"] for r in st.query_iterations(proposer_won=pw))
    s = st.win_stats()
    assert s["rounds"] == s["surrogate"] + s["critic"] + s["tie"] > 0
    assert st.list_runs(mode="NO_SUCH_MODE") == []


def test_store_multi_change_rows_and_filter(filled, cat, mission):
    st, _ = filled
    rid = st.create_run("mars_rocky_v1", 9, 3, 3, cat.version, "v2-mass")
    for rec in run_iterations(mission, cat, 0, 3, predict=combo_predict(cat)):
        if rec.get("done"):
            st.finish_run(rid, rec)
        else:
            st.add_iteration(rid, strip(rec))
    rows = st.query_iterations(run_id=rid)
    assert any(r["n_changes"] >= 2 for r in rows), "the combo predictor yields a multi-change proposal"
    for r in rows:
        assert len(r["changes"]) == r["n_changes"]
        assert (r["n_changes"] == 0) == (r["idx"] == 0)
        if r["n_changes"] >= 2:
            assert r["change_label"].count(" · ") == r["n_changes"] - 1
            assert r["change_slot"] == (r["changes"][0].get("slot") or r["changes"][0].get("name"))
    multi = st.query_iterations(run_id=rid, changes="multi")
    assert multi and all(r["n_changes"] >= 2 for r in multi)
    assert all(r["n_changes"] == 1 for r in st.query_iterations(run_id=rid, changes="single"))
    run = st.get_run(rid)
    e = next(e for it in run["iterations"] for e in it["entries"] if e.get("n_changes", 0) >= 2)
    assert len(e["changes"]) == e["n_changes"]


def test_store_migrates_v1_file(tmp_path):
    import sqlite3

    from rover_sim.data.run_store import SCHEMA

    old = "\n".join(ln for ln in SCHEMA.splitlines() if "changes" not in ln)
    p = tmp_path / "v1.sqlite"
    con = sqlite3.connect(p)
    con.executescript(old)
    con.execute("INSERT INTO schema_version VALUES (1)")
    con.execute(
        "INSERT INTO runs (id, mission, seed, max_iter, n_seeds, created_at, status) VALUES ('r', 'm', 0, 3, 3, 't', 'done')"
    )
    ch = {"kind": "part", "slot": "wheel", "old": "a", "new": "b", "old_name": "A", "new_name": "B"}
    for idx, role, c in ((0, "start", None), (1, "surrogate", ch)):
        con.execute(
            "INSERT INTO iterations (run_id, idx, role, won, kept, design_hash, design, change_slot, sim_mode, score,"
            " robust_success, payload) VALUES ('r', ?, ?, 0, 0, 'h', '{\"parts\": {}}', ?, 'SUCCESS', 0.5, 1, ?)",
            (idx, role, c and "wheel", json.dumps({"change": c})),
        )
    con.commit()
    con.close()
    st = RunStore(p)
    rows = {r["idx"]: r for r in st.query_iterations()}
    assert rows[0]["n_changes"] == 0 and rows[0]["changes"] == []
    assert rows[1]["n_changes"] == 1 and rows[1]["changes"] == [ch]
    assert st.con.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] == 2
    st.close()


# ----------------------------------------------------------------------------- server
def _sse(url, until="done", timeout=120):
    req = urllib.request.Request(url, headers={"Origin": "http://localhost:5173"})
    events, name = [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        assert r.headers["Content-Type"] == "text/event-stream"
        assert r.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                events.append((name, json.loads(line[5:])))
                if name in (until, "error"):
                    break
    return events


def test_server_run_post_stream_and_filters(tmp_path):
    from rover_sim.server import make_server

    srv = make_server("127.0.0.1", 0, load_models=False, db_path=tmp_path / "s.sqlite", drives=False)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/api/missions", timeout=30) as r:
            ms = {m["id"]: m for m in json.load(r)["missions"]}
        assert ms["lunar_south_pole_v1"]["suspects"][0]["cls"] == "shadow"
        body = json.dumps({"mission": "mars_rocky_v1", "seed": 2, "max_iter": 3}).encode()
        req = urllib.request.Request(
            f"{base}/api/runs",
            data=body,
            headers={"Content-Type": "application/json", "Origin": "http://localhost:5173"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.status == 201
            rid = json.load(r)["id"]
        ev = _sse(f"{base}/api/runs/{rid}/stream")
        kinds = [k for k, _ in ev]
        assert kinds[0] == "header" and kinds[-1] == "done" and "summary" in kinds
        assert ev[0][1]["run_id"] == rid and ev[0][1]["suspects"]
        its = [o for k, o in ev if k == "iteration"]
        assert its[0]["idx"] == 0 and its[0]["entries"][0]["geometry"]["wheelbase_m"] > 0
        assert len(its) <= 4
        # the full playthrough streams too: per-seed tracks in the header, per-seed traces per design
        assert [t["seed"] for t in ev[0][1]["tracks"]] == ev[0][1]["seeds"]
        assert [p["seed"] for p in its[0]["entries"][0]["play"]] == ev[0][1]["seeds"]
        with urllib.request.urlopen(f"{base}/api/runs/{rid}/schematic/0/start", timeout=60) as r:
            sv = json.load(r)
        assert sv["side"].startswith("<svg") and sv["top"].startswith("<svg")
        time.sleep(0.2)
        # a finished run replays from the database
        ev2 = _sse(f"{base}/api/runs/{rid}/stream")
        assert [k for k, _ in ev2 if k == "iteration"] == [k for k in kinds if k == "iteration"]
        with urllib.request.urlopen(f"{base}/api/runs?mission=mars_rocky_v1", timeout=30) as r:
            lst = json.load(r)
        assert [x["id"] for x in lst["runs"]] == [rid] and lst["runs"][0]["status"] == "done"
        assert lst["iterations"] and "rounds" in lst["stats"]
        with urllib.request.urlopen(f"{base}/api/runs?mission=titan_dunes_v1", timeout=30) as r:
            assert json.load(r)["runs"] == []
        with urllib.request.urlopen(f"{base}/api/runs/{rid}", timeout=30) as r:
            assert json.load(r)["iterations"][0]["entries"][0]["role"] == "start"
        bad = urllib.request.Request(f"{base}/api/runs", data=b'{"mission":"nope"}')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad, timeout=10)
        assert e.value.code == 400
        evil = urllib.request.Request(f"{base}/api/runs", data=body, headers={"Origin": "https://evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(evil, timeout=10)
        assert e.value.code == 403
    finally:
        srv.shutdown()
        srv.server_close()


# ----------------------------------------------------------------------------- run status lifecycle
def test_status_searching_recording_done_and_incomplete(tmp_path, monkeypatch, cat):
    """Status is 'searching' until the summary, 'recording' until the last drive, then 'done';
    runs a stopped server left unfinished become 'incomplete' at the next start."""
    import rover_sim.viz.studio as studio
    from rover_sim.server import execute_run, make_server

    final = {"done": True, "stop_reason": "converged", "n_iterations": 0, "best_score": 0.5}
    entry = {
        "role": "start",
        "hash": "h0",
        "design": {"parts": {"wheel": "w"}},
        "sim": {"mode": "SUCCESS", "score": 0.5},
        "kept": True,
        "won": True,
    }

    def fake_stream(*a, **k):
        yield "header", {"mission": {"id": "mars_rocky_v1"}}
        yield "iteration", {"idx": 0, "entries": [entry]}
        yield "summary", final
        yield "drive", {"idx": 0, "role": "start", "drive": {"t": [0, 1]}}
        yield "done", final

    monkeypatch.setattr(studio, "stream_run", fake_stream)
    st = RunStore(tmp_path / "s.sqlite")
    rid = st.create_run("mars_rocky_v1", 0, 3, 3)
    seen = []
    execute_run(
        st, rid, "mars_rocky_v1", cat, None, 0, 3, 3, True, lambda k, o: seen.append((k, st.get_run(rid)["status"]))
    )
    assert seen == [
        ("header", "searching"),
        ("iteration", "searching"),
        ("summary", "recording"),
        ("drive", "recording"),
        ("done", "done"),
    ]
    assert st.get_drive(rid, 0, "start") == {"t": [0, 1]}
    # without drives the summary finishes the run
    rid2 = st.create_run("mars_rocky_v1", 0, 3, 3)
    st.finish_search(rid2, final, recording=False)
    assert st.get_run(rid2)["status"] == "done"
    # a run left recording by a server that stopped
    rid3 = st.create_run("mars_rocky_v1", 0, 3, 3)
    st.finish_search(rid3, final, recording=True)
    st.close()
    srv = make_server("127.0.0.1", 0, load_models=False, db_path=tmp_path / "s.sqlite", drives=False)
    try:
        st2 = RunStore(tmp_path / "s.sqlite")
        assert {r["id"]: r["status"] for r in st2.list_runs()} == {rid: "done", rid2: "done", rid3: "incomplete"}
        st2.close()
    finally:
        srv.server_close()


@pytest.mark.slow
def test_stream_run_records_drives_in_parallel(cat):
    """Every simulated design gets a drive (recorded on a pool, sent as each finishes), and
    'done' comes last."""
    from rover_sim.viz.studio import stream_run

    ev = list(
        stream_run(load_mission("titan_dunes_v1"), cat, _no_models(), seed=3, max_iter=1, predict=fake_predict(cat))
    )
    kinds = [k for k, _ in ev]
    assert kinds[0] == "header" and kinds[-1] == "done" and "summary" in kinds
    entries = {(o["idx"], e["role"]) for k, o in ev if k == "iteration" for e in o["entries"]}
    drives = {(o["idx"], o["role"]) for k, o in ev if k in ("drive", "drive_error")}
    assert drives == entries
    assert all(o["drive"]["t"] for k, o in ev if k == "drive")


def _no_models():
    from rover_sim.search.iterate import StudioModels

    return StudioModels(notes=["test"])
