"""F2.3 gallery export: N designs -> manifest JSON + HTML contact sheet (+ PNG)."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.design import from_rover, random_design
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import load_catalog
from rover_sim.catalog.synthetic import generate_variants
from rover_sim.viz.gallery import GalleryEntry, export_gallery


@pytest.fixture(scope="module")
def cat():
    base = load_catalog()
    return base.with_parts(generate_variants(base, 10, seed=0), "syn0")


def twelve(cat):
    mars = load_mission("mars_rocky_v1")
    designs = [from_rover(cat, r) for r in ["perseverance", "curiosity", "mer", "sojourner"]]
    rng = np.random.default_rng(0)
    while len(designs) < 12:
        d = random_design(cat, rng)
        if is_compatible(resolve(cat, d.parts), mars):
            designs.append(d)
    return designs


def test_gallery_of_12(cat, tmp_path):
    designs = twelve(cat)
    entries = [
        GalleryEntry(design=d, label=f"cand {i}", score=0.1 * i if i % 2 else None) for i, d in enumerate(designs)
    ]
    out = export_gallery(entries, cat, tmp_path, title="Test gallery", png=False)
    manifest = json.loads((tmp_path / "gallery.json").read_text(encoding="utf-8"))
    assert len(manifest["entries"]) == 12
    assert manifest["catalog_version"] == cat.version
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    for d in designs:
        assert d.hash in html
        assert (tmp_path / "svg" / f"{d.hash}-side.svg").exists()
        assert (tmp_path / "svg" / f"{d.hash}-top.svg").exists()
    assert "score 0.100" in html
    assert out == tmp_path / "index.html"


def test_svg_files_parse(cat, tmp_path):
    entries = [GalleryEntry(design=d) for d in twelve(cat)[:3]]
    export_gallery(entries, cat, tmp_path, png=False)
    for f in (tmp_path / "svg").glob("*.svg"):
        ET.fromstring(f.read_text(encoding="utf-8"))


def test_manifest_labels(cat, tmp_path):
    d = from_rover(cat, "mer")
    export_gallery([GalleryEntry(design=d, label="MER", score=0.42, failure_mode="SUCCESS")], cat, tmp_path, png=False)
    e = json.loads((tmp_path / "gallery.json").read_text())["entries"][0]
    assert e["hash"] == d.hash and e["label"] == "MER" and e["score"] == 0.42
    assert e["failure_mode"] == "SUCCESS"
    assert e["mass_kg"] == pytest.approx(174, rel=0.01)


def test_png_contact_sheet(cat, tmp_path):
    pytest.importorskip("resvg_py")
    pytest.importorskip("PIL")
    entries = [GalleryEntry(design=d) for d in twelve(cat)]
    export_gallery(entries, cat, tmp_path, png=True)
    assert (tmp_path / "contact-sheet.png").stat().st_size > 10_000
