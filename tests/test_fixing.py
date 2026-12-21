"""F6.1 diagnosis, F6.2 repair operators, F6.3 repair loop, F6.4 repair gallery."""

import json

import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.design import from_rover
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.search.fixing import (
    CRIPPLED,
    crippled_perseverance,
    design_diff,
    diagnose,
    export_repair_gallery,
    propose_repairs,
    repair_loop,
)
from rover_sim.sim.simulator import FailureMode, simulate


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def _fake(mode, **kw):
    from types import SimpleNamespace

    base = dict(
        mode=mode,
        energy_margin=0.5,
        stability_margin_deg=10.0,
        thermal_margin_w=5.0,
        progress=0.4,
        fail_x_m=800.0,
        score=0.2,
    )
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize(
    "mode,first",
    [
        (FailureMode.ENERGY_DEATH, "power"),
        (FailureMode.COLD_SOAK, "heater"),
        (FailureMode.SLOPE_STALL, "motor"),
        (FailureMode.ROCK_BLOCK, "wheel"),
        (FailureMode.TIP_OVER, "mast"),
        (FailureMode.TIMEOUT, "motor"),
    ],
)
def test_crafted_failures_diagnosed(cat, mars, mode, first):
    d = from_rover(cat, "perseverance")
    dg = diagnose(d, _fake(mode), cat, mars)
    assert dg.subsystems[0] == first
    assert dg.evidence and dg.mode == mode.value


def test_energy_death_with_big_array_blames_battery(cat, mars):
    d = from_rover(cat, "perseverance")  # RTG: plenty of steady power, so storage is the gap
    dg = diagnose(d, _fake(FailureMode.ENERGY_DEATH, energy_margin=0.0), cat, mars)
    assert "battery" in dg.subsystems[:2]


def test_success_has_no_diagnosis(cat, mars):
    d = from_rover(cat, "perseverance")
    assert diagnose(d, simulate(d, mars, cat, seed=0), cat, mars) is None


def test_repairs_valid_and_single_swap(cat, mars):
    d = crippled_perseverance(cat)
    r = simulate(d, mars, cat, seed=0)
    assert r.mode != FailureMode.SUCCESS
    reps = propose_repairs(d, diagnose(d, r, cat, mars), cat, mars, k=10)
    assert reps
    for rp in reps:
        assert is_compatible(resolve(cat, rp.design.parts), mars, rp.design.array_tilt_deg)
        diff = design_diff(d, rp.design)
        assert len(diff["parts"]) == 1 and rp.slot in diff["parts"]
    costs = [rp.rank_key for rp in reps]
    assert costs == sorted(costs)


def test_repair_loop_fixes_crippled_perseverance(cat, mars):
    d = crippled_perseverance(cat)
    trace = repair_loop(d, cat, mars, budget=8, seed=0)
    assert trace.final_result.mode == FailureMode.SUCCESS
    assert trace.sims_used <= 8
    assert trace.steps[0].before_mode != "SUCCESS"
    assert all(s.diagnosis for s in trace.steps)


def test_repair_loop_terminates_on_budget(cat, mars):
    d = crippled_perseverance(cat)
    trace = repair_loop(d, cat, mars, budget=1, seed=0)
    assert trace.sims_used <= 1


def test_repair_gallery(cat, mars, tmp_path):
    d = crippled_perseverance(cat)
    trace = repair_loop(d, cat, mars, budget=8, seed=0)
    out = export_repair_gallery([("crippled Perseverance", trace)], cat, tmp_path)
    data = json.loads((out / "repairs.json").read_text())
    rec = data[0]
    assert rec["before"]["hash"] == d.hash and rec["after"]["mode"] == "SUCCESS"
    assert rec["diff"]["parts"] == design_diff(d, trace.final)["parts"]
    for k in ("before", "after"):
        assert (out / "svg" / f"{rec[k]['hash']}-side.svg").exists()
    assert "crippled Perseverance" in (out / "index.html").read_text(encoding="utf-8")
    assert CRIPPLED  # documented crippling
