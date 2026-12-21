"""F7.1 proposer interface, F7.2 failure-log critic, F7.3 explanation generator. No real network."""

import json

import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.search.fixing import crippled_perseverance, diagnose, repair_loop
from rover_sim.search.llm import (
    APIProposer,
    NullProposer,
    OllamaProposer,
    critic_suggestions,
    explain,
    llm_repair_loop,
    parse_swaps,
)
from rover_sim.sim.simulator import simulate


class Fake:
    name = "fake"

    def __init__(self, text):
        self.text = text
        self.calls = 0

    def suggest(self, context):
        self.calls += 1
        return self.text


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


@pytest.fixture(scope="module")
def crippled(cat, mars):
    d = crippled_perseverance(cat)
    r = simulate(d, mars, cat, seed=0)
    return d, r, diagnose(d, r, cat, mars)


def _swaps(*items):
    return json.dumps({"swaps": [dict(slot=s, part=p, why="w") for s, p in items]})


def test_null_parity(cat, mars):
    d = crippled_perseverance(cat)
    a = repair_loop(d, cat, mars, budget=1, seed=0)
    b = llm_repair_loop(d, cat, mars, NullProposer(), budget=1, seed=0)
    assert b.final.hash == a.final.hash
    assert b.sims_used == a.sims_used
    assert b.final_result.score == a.final_result.score
    assert len(b.steps) == len(a.steps)


def _incompatible_swap(cat, mars, d):
    for s in ("suspension", "wheel", "motor", "power", "chassis"):
        for pid in cat.slot_ids(s):
            nd = d.with_part(s, pid)
            if not is_compatible(resolve(cat, nd.parts), mars, nd.array_tilt_deg):
                return s, pid
    pytest.skip("no incompatible single swap found")


@pytest.mark.parametrize("text", ["", "garbage", "{not json", "[1,2]", '{"swaps": "x"}', '{"swaps": [1, null]}'])
def test_malformed_rejected(cat, mars, crippled, text):
    d, r, dg = crippled
    sug, rej = critic_suggestions(Fake(text), d, r, dg, None, cat, mars)
    assert sug == []


def test_unknown_slot_part_incompatible_rejected(cat, mars, crippled):
    d, r, dg = crippled
    bad_s, bad_p = _incompatible_swap(cat, mars, d)
    text = _swaps(("warp_drive", "x"), ("battery", "batt_unobtainium"), (bad_s, bad_p))
    sug, rej = critic_suggestions(Fake(text), d, r, dg, None, cat, mars)
    assert sug == []
    reasons = " ".join(x["reason"] for x in rej)
    assert "unknown slot" in reasons and "unknown part" in reasons and "incompatible" in reasons


def test_cap_at_five(cat, mars, crippled):
    d, r, dg = crippled
    ids = [p for p in cat.slot_ids("battery") if p != d.parts["battery"]]
    text = "Sure! here: " + _swaps(*[("battery", p) for p in ids[:9]]) + " trailing"
    sug, rej = critic_suggestions(Fake(text), d, r, dg, None, cat, mars)
    assert 0 < len(sug) <= 5


def test_parse_extracts_first_object():
    assert parse_swaps('blah {"swaps":[{"slot":"a","part":"b"}]} {"x":1}') == [{"slot": "a", "part": "b"}]
    assert parse_swaps("nope") == []


def test_valid_suggestion_flows_through_simulation(cat, mars):
    d = crippled_perseverance(cat)
    fake = Fake(_swaps(("battery", "batt_perseverance")))
    t = llm_repair_loop(d, cat, mars, fake, budget=0, seed=0, llm_budget=3)
    assert fake.calls >= 1
    assert t.final.parts["battery"] == "batt_perseverance"
    assert t.final_result.mode.value == "SUCCESS"
    assert t.sims_used <= 3
    assert any(s.why.startswith("llm") for s in t.steps)


def test_ollama_unreachable_pipeline_completes(cat, mars):
    p = OllamaProposer(host="http://127.0.0.1:9", timeout=1.0)
    assert p.suggest({"prompt": "x"}) == ""
    assert p.last_error
    d = crippled_perseverance(cat)
    t = llm_repair_loop(d, cat, mars, p, budget=1, seed=0, llm_budget=2)
    assert t.final is not None


def test_api_without_key_is_null(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    p = APIProposer()
    assert p.suggest({"prompt": "x"}) == ""
    assert "ANTHROPIC_API_KEY" in p.last_error


def test_api_with_mocked_http(monkeypatch):
    import io

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["headers"] = dict(req.header_items())
        seen["body"] = json.loads(req.data)
        return io.BytesIO(json.dumps({"content": [{"type": "text", "text": "hello"}]}).encode())

    monkeypatch.setattr("rover_sim.search.llm.urllib.request.urlopen", fake_urlopen)
    p = APIProposer()
    assert p.suggest({"prompt": "x"}) == "hello"
    assert seen["body"]["model"] == "claude-haiku-5-5"
    assert "test-key" not in repr(p)


def test_explain_deterministic(cat, mars, crippled):
    d, r, dg = crippled
    a, b = explain(d, r, dg, cat=cat), explain(d, r, dg, cat=cat)
    assert a == b
    assert r.mode.value in a and "LLM" not in a
    c = explain(d, r, dg, proposer=Fake("It ran out of power."), cat=cat)
    assert "LLM draft (unreviewed" in c and "It ran out of power." in c
    assert explain(d, r, dg, proposer=NullProposer(), cat=cat) == a
