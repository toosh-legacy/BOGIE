"""F2.2 top-view SVG: footprint, track width, array outline, CoM marker."""

import xml.etree.ElementTree as ET

import pytest

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.parts import load_catalog
from rover_sim.geometry.layout import layout
from rover_sim.geometry.schematic import render_side, render_top


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


def by_class(root, cls):
    return [e for e in root.iter() if cls in (e.get("class") or "").split()]


@pytest.mark.parametrize("rid", ["perseverance", "mer", "lunokhod1", "sojourner"])
def test_com_marker_matches_computed_com(cat, rid):
    d = from_rover(cat, rid)
    geo = layout(d, cat)
    root = ET.fromstring(render_top(d, cat))
    com = by_class(root, "com")[0]
    assert float(com.get("data-x-m")) == pytest.approx(geo.com[0], abs=1e-6)
    assert float(com.get("data-y-m")) == pytest.approx(geo.com[1], abs=1e-6)
    s = float(root.get("data-scale"))
    ox, oy = float(root.get("data-origin-x")), float(root.get("data-origin-y"))
    assert float(com.get("data-cx")) == pytest.approx(ox + geo.com[0] * s, abs=0.01)
    assert float(com.get("data-cy")) == pytest.approx(oy - geo.com[1] * s, abs=0.01)


@pytest.mark.parametrize("rid", ["perseverance", "lunokhod1"])
def test_all_wheels_drawn(cat, rid):
    d = from_rover(cat, rid)
    root = ET.fromstring(render_top(d, cat))
    assert len(by_class(root, "wheel-top")) == layout(d, cat).wheel_count


def test_footprint_track_and_array(cat):
    d = from_rover(cat, "mer")
    root = ET.fromstring(render_top(d, cat))
    assert by_class(root, "chassis")
    assert by_class(root, "dim-track")
    outline = by_class(root, "array-outline")[0]
    area = float(outline.get("data-length-m")) * float(outline.get("data-width-m"))
    assert area == pytest.approx(cat.get("power_mer_array").area_m2, rel=1e-6)


def test_rtg_rover_has_rtg_not_array(cat):
    root = ET.fromstring(render_top(from_rover(cat, "curiosity"), cat))
    assert by_class(root, "rtg") and not by_class(root, "array-outline")


def test_track_label(cat):
    assert "2.30 m" in render_top(from_rover(cat, "perseverance"), cat)


def test_com_y_offcentre_only_from_comms(cat):
    geo = layout(from_rover(cat, "perseverance"), cat)
    assert abs(geo.com[1]) < 0.05  # near-symmetric rover


def test_shared_scale_option(cat):
    a = ET.fromstring(render_top(from_rover(cat, "mer"), cat, scale=100))
    b = ET.fromstring(render_side(from_rover(cat, "mer"), cat, scale=100))
    assert a.get("data-scale") == b.get("data-scale") == "100"
