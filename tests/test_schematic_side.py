"""F2.1 side-view SVG schematic."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.parts import load_catalog
from rover_sim.geometry.layout import layout
from rover_sim.geometry.schematic import render_side

SNAP = Path(__file__).parent / "snapshots"
NS = {"svg": "http://www.w3.org/2000/svg"}


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


def parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def by_class(root, cls):
    return [e for e in root.iter() if cls in (e.get("class") or "").split()]


@pytest.mark.parametrize(
    "rid", sorted(["perseverance", "mer", "sojourner", "lunokhod1", "yutu2", "pragyan", "curiosity"])
)
def test_parses_as_xml(cat, rid):
    root = parse(render_side(from_rover(cat, rid), cat))
    assert root.tag.endswith("svg")


@pytest.mark.parametrize("rid", ["perseverance", "lunokhod1", "sojourner"])
def test_wheel_count_and_diameter_match_design(cat, rid):
    d = from_rover(cat, rid)
    geo = layout(d, cat)
    root = parse(render_side(d, cat))
    wheels = by_class(root, "wheel")
    assert len(wheels) == geo.wheel_count // 2  # near side only
    for w in wheels:
        assert float(w.get("data-diameter-m")) == pytest.approx(geo.wheel_diameter_m)
        # drawn radius in px equals diameter/2 * scale
        assert float(w.get("r")) == pytest.approx(geo.wheel_diameter_m / 2 * float(root.get("data-scale")), rel=1e-3)


def test_required_elements_present(cat):
    root = parse(render_side(from_rover(cat, "perseverance"), cat))
    for cls in [
        "ground",
        "chassis",
        "suspension-link",
        "mast",
        "camera-head",
        "power",
        "arm-envelope",
        "dim-clearance",
    ]:
        assert by_class(root, cls), cls


def test_independent_suspension_has_struts_not_bogies(cat):
    root = parse(render_side(from_rover(cat, "lunokhod1"), cat))
    assert by_class(root, "strut")
    assert not by_class(root, "bogie")


def test_array_tilt_drawn(cat):
    flat = parse(render_side(from_rover(cat, "mer", array_tilt_deg=0), cat))
    tilted = parse(render_side(from_rover(cat, "mer", array_tilt_deg=30), cat))
    f = by_class(flat, "solar-array")[0]
    t = by_class(tilted, "solar-array")[0]
    assert float(f.get("data-tilt-deg")) == 0
    assert float(t.get("data-tilt-deg")) == 30
    assert f.get("points") != t.get("points")


def test_clearance_label_matches_part(cat):
    svg = render_side(from_rover(cat, "perseverance"), cat)
    assert "0.60 m" in svg


def test_snapshot_perseverance(cat):
    svg = render_side(from_rover(cat, "perseverance"), cat)
    path = SNAP / "perseverance_side.svg"
    if os.environ.get("UPDATE_SNAPSHOTS") or not path.exists():
        SNAP.mkdir(exist_ok=True)
        path.write_text(svg, encoding="utf-8", newline="\n")
    assert svg == path.read_text(encoding="utf-8")
