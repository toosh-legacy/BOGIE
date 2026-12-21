"""Fast simulator <-> MuJoCo section comparison and the multi-fidelity selection loop."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("build123d")

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.fidelity import multifidelity as mf  # noqa: E402
from rover_sim.sim.terrain import generate_terrain  # noqa: E402


@pytest.fixture(scope="module")
def cat():
    try:
        return load_catalog()
    except FileNotFoundError:
        return load_catalog("v1")


@pytest.fixture(scope="module")
def mission():
    return load_mission("mars_rocky_v1")


def test_fast_section_outcome_matches_simulator_hazards(cat, mission):
    terrain = generate_terrain(mission.terrain, 0)
    out = mf.fast_section(
        [from_rover(cat, "curiosity"), from_rover(cat, "sojourner")], cat, mission, terrain, 0.0, 20.0
    )
    assert len(out) == 2
    for o in out:
        assert o["outcome"] in {"pass", "stall", "tip", "rock"}
        if o["outcome"] == "pass":
            assert o["energy_j_per_m"] > 0


def test_fidelity_correction_learns_offset():
    corr = mf.FidelityCorrection()
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    corr.update(X, np.array([True, True, False, False]))
    p = corr.p_pass(np.array([[0.0], [3.0]]))
    assert p[0] > p[1]
    # with no data it is neutral
    assert mf.FidelityCorrection().p_pass(np.zeros((2, 1))).tolist() == [1.0, 1.0]


def test_select_robust_rejects_high_fidelity_failures(cat, mission):
    designs = [from_rover(cat, r) for r in ("curiosity", "sojourner", "lunokhod1")]
    fast_scores = np.array([0.9, 0.8, 0.7])
    verdicts = {designs[0].hash: False, designs[1].hash: True, designs[2].hash: True}
    picked = mf.select_robust(designs, fast_scores, verdicts, k=2)
    assert [d.hash for d in picked] == [designs[1].hash, designs[2].hash]


def test_drive_verify_on_flown_rover(cat, mission):
    from rover_sim.fidelity.verify import drive_verify

    out = drive_verify(from_rover(cat, "lunokhod1"), cat, mission, terrain_seed=0, section_m=6.0)
    assert set(out) == {"design_hash", "passed", "drives"}
    assert out["drives"]["mixed"]["outcome"] in {"pass", "stall", "tip", "high_centre"}
