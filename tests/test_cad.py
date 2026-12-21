import pytest

pytest.importorskip("build123d")

from build123d import Cylinder, Pos, Rot  # noqa: E402

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.geometry.cad import (  # noqa: E402
    bbox_check,
    build_rover_solid,
    clearance_check,
    export_glb_file,
    export_step_file,
    interference,
    mass_properties,
    reimport_step_solids,
)

CAT = load_catalog()


@pytest.fixture(scope="module")
def cads():
    return {r: build_rover_solid(from_rover(CAT, r), CAT) for r in CAT.rovers}


def test_builds_all_flown_rovers(cads):
    assert len(cads) == 7
    for rid, cad in cads.items():
        names = [p.name for p in cad.parts]
        assert len(names) == len(set(names)), rid
        assert "chassis" in names and any(n.startswith("wheel_") for n in names)
        assert sum(n.startswith("wheel_") for n in names) == cad.geo.wheel_count
        assert all(p.solid.volume > 0 for p in cad.parts), rid


def test_bbox_matches_layout_extents(cads):
    for rid, cad in cads.items():
        err = bbox_check(cad)["span_rel_err"]
        assert all(abs(v) <= 0.10 for v in err.values()), (rid, err)


def test_step_roundtrip_and_glb(cads, tmp_path):
    cad = cads["curiosity"]
    step = export_step_file(cad, tmp_path / "c.step")
    assert reimport_step_solids(step) == len(cad.compound.solids())
    glb = export_glb_file(cad, tmp_path / "c.glb")
    assert glb.read_bytes()[:4] == b"glTF"


def test_curiosity_com_matches_layout(cads):
    m = mass_properties(cads["curiosity"])
    assert m["mass_kg"] == pytest.approx(m["layout_mass_kg"])
    assert m["com_delta_m"] < 0.05, m


def test_flown_rovers_have_no_wheel_collisions(cads):
    for rid, cad in cads.items():
        c = clearance_check(cad)
        assert not c["collides"], rid
        assert c["body_ground_m"] == pytest.approx(cad.geo.clearance_m, abs=1e-3)


def test_short_wheelbase_8_wheeler_collides():
    base = CAT.get("susp_lunokhod1")
    short = base.model_copy(update={"id": "susp_short8_test", "wheelbase_m": 1.0})
    cat = CAT.with_parts([short], "cadtest")
    d = from_rover(cat, "lunokhod1").with_part("suspension", "susp_short8_test")
    c = clearance_check(build_rover_solid(d, cat))
    assert c["collides"]
    assert c["min_wheel_gap_m"] == 0.0
    assert len(c["wheel_wheel_interference"]) == 6  # 3 adjacent pairs per side


def test_interference_on_synthetic_cylinders():
    a = Pos(0, 0, 0.25) * Rot(90, 0, 0) * Cylinder(0.25, 0.2)
    b = Pos(0.4, 0, 0.25) * Rot(90, 0, 0) * Cylinder(0.25, 0.2)
    c = Pos(1.0, 0, 0.25) * Rot(90, 0, 0) * Cylinder(0.25, 0.2)
    hits = interference([("a", a), ("b", b), ("c", c)])
    assert [(h["a"], h["b"]) for h in hits] == [("a", "b")]
    assert hits[0]["overlap_m3"] > 0
