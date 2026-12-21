"""Generate -> CAD -> MuJoCo pipeline: CAD feasibility checks, reports, filters and the CLI."""

import json

import numpy as np
import pytest

pytest.importorskip("build123d")

from build123d import Pos  # noqa: E402

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.experiment import experiment_catalog  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.fidelity import design_pipeline as P  # noqa: E402
from rover_sim.geometry.cad import build_rover_solid, feasibility  # noqa: E402
from rover_sim.ml.dataset import sample_valid_designs  # noqa: E402

CAT = experiment_catalog()
M = load_mission("mars_rocky_v1")


@pytest.fixture(scope="module")
def designs():
    return sample_valid_designs(CAT, M, 8, np.random.default_rng(3))


def test_flown_rovers_are_cad_feasible():
    for rid in CAT.rovers:
        f = feasibility(build_rover_solid(from_rover(CAT, rid), CAT))
        assert f["passed"], (rid, f["failures"])
        assert f["articulation"]["free_deg"] is None or f["articulation"]["free_deg"] >= 5


def test_wheel_pushed_into_body_fails():
    cad = build_rover_solid(from_rover(CAT, "perseverance"), CAT)
    w = cad.part("wheel_L0")
    w.solid = Pos(0, -cad.geo.track_width_m / 2, cad.geo.clearance_m) * w.solid  # into the chassis
    f = feasibility(cad)
    assert not f["passed"] and "wheel_collision" in f["failures"]


def test_part_below_ground_fails():
    cad = build_rover_solid(from_rover(CAT, "curiosity"), CAT)
    arm = cad.part("arm_lower")
    arm.solid = Pos(0, 0, -1.0) * arm.solid
    assert "ground_contact" in feasibility(cad)["failures"]


def test_pipeline_report_and_exports(designs, tmp_path):
    rep = P.run_pipeline(designs, M, CAT, sim_seeds=(0,), cad=True, mujoco=False, out_dir=tmp_path)
    s = rep.summary()
    assert s["n"] == len(designs) and s["n_driven"] == 0 and s["mujoco_pass_rate"] is None
    assert 0 <= s["cad_feasible_rate"] <= 1 and s["mean_stage_s"]["cad"] > 0
    for r in rep.designs:
        assert r.cad is not None and set(r.cad) >= {"passed", "failures", "warnings"}
        assert r.survived == (r.sim["robust_success"] and r.cad["passed"])
        if r.survived:
            assert (tmp_path / f"{r.design_hash}.step").exists() and (tmp_path / f"{r.design_hash}.glb").exists()
        else:
            assert not r.files
    json.dumps(rep.to_json())


def test_learned_filter_fits_cad_verdicts(designs):
    verdicts = [feasibility(build_rover_solid(d, CAT))["passed"] for d in designs]
    X = P.cad_features(designs, CAT)
    assert X.shape == (len(designs), len(P.CAD_FEATURES)) and np.isfinite(X).all()
    f = P.LearnedCadFilter().fit(designs, CAT, verdicts)
    p = f.p_feasible(designs, CAT)
    assert p.shape == (len(designs),) and ((0 <= p) & (p <= 1)).all()
    assert f(designs, CAT).dtype == bool


def test_generate_with_cad_filter_returns_feasible_designs():
    from rover_sim.ml import generative as G
    from rover_sim.ml.dataset import generate_dataset

    ds = generate_dataset(CAT, M, 128, seed=2)
    gen = G.DesignGenerator.fit(ds, CAT, G.CVAEConfig(latent=4, hidden=16, epochs=2, batch=64, device="cpu"))
    filt = P.CadFeasibilityFilter()
    r = G.generate(gen, M, 5, CAT, seed=0, accept=filt)
    assert len(r.designs) == 5
    assert all(filt.verdicts[d.hash]["passed"] for d in r.designs)
    assert r.metrics["accept_checked"] == filt.stats()["checked"] >= 5
    assert r.metrics["accept_rejected"] == filt.stats()["checked"] - round(
        filt.stats()["pass_frac"] * filt.stats()["checked"]
    )


def test_cli_generate_cad_writes_report(tmp_path, capsys):
    from rover_sim.cli import main
    from rover_sim.ml import generative as G
    from rover_sim.ml.dataset import generate_dataset

    ds = generate_dataset(CAT, M, 128, seed=2)
    path = G.DesignGenerator.fit(ds, CAT, G.CVAEConfig(latent=4, hidden=16, epochs=2, batch=64, device="cpu")).save(
        tmp_path / "models"
    )
    out = tmp_path / "gen"
    code = main(["generate", "--model", str(path), "--n", "3", "--verify-seeds", "1", "--cad", "--out", str(out)])
    assert code == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["summary"]["n"] == 3 and len(rep["designs"]) == 3
    for d in rep["designs"]:
        if d["survived"]:
            assert (out / f"{d['design_hash']}.step").exists()
    assert "CAD" in capsys.readouterr().out


def test_mujoco_drive_stage(designs):
    pytest.importorskip("mujoco")
    from rover_sim.sim.terrain import generate_terrain

    d = from_rover(CAT, "perseverance")
    out = P.drive_check(d, CAT, M, generate_terrain(M.terrain, 0), section_m=4.0)
    assert out["outcome"] in {"pass", "stall", "tip", "high_centre"} and out["distance_m"] >= 0
    assert out["passed"] == (out["outcome"] == "pass")


def test_compact_glb_is_valid_and_small(tmp_path):
    import struct

    from rover_sim.geometry.cad import export_glb_compact

    cad = build_rover_solid(from_rover(CAT, "perseverance"), CAT)
    path = export_glb_compact(cad, tmp_path / "r.glb")
    b = path.read_bytes()
    magic, version, total = struct.unpack("<III", b[:12])
    assert magic == 0x46546C67 and version == 2 and total == len(b) and len(b) < 80_000
    n, kind = struct.unpack("<II", b[12:20])
    doc = json.loads(b[20 : 20 + n])
    assert kind == 0x4E4F534A and len(doc["nodes"]) == len(cad.parts)
    ys = [a["max"][1] for a in doc["accessors"] if "max" in a]
    assert max(ys) == pytest.approx(cad.compound.bounding_box().max.Z, abs=0.02)  # z-up -> y-up
