"""External real-world data: manifest, PDS3 DTM parser, DTM -> Terrain, guarded fetch."""

import hashlib
import json

import numpy as np
import pytest

from rover_sim.catalog.mission import load_mission
from rover_sim.data import external_data as ex
from rover_sim.sim.terrain import Terrain

LABEL = """PDS_VERSION_ID            = PDS3
/* synthetic HiRISE-style DTM for tests */
RECORD_TYPE               = FIXED_LENGTH
RECORD_BYTES              = {rb}
FILE_RECORDS              = {fr}
^IMAGE                    = {ptr}
OBJECT = IMAGE
  LINES            = {lines}
  LINE_SAMPLES     = {samples}
  BANDS            = 1
  OFFSET           = 0.0
  SCALING_FACTOR   = 1.0
  DESCRIPTION      = "A multi-line
                      description with = signs."
  SAMPLE_BITS      = 32
  SAMPLE_TYPE      = PC_REAL
  MISSING_CONSTANT = 16#FF7FFFFB#
END_OBJECT = IMAGE
OBJECT = IMAGE_MAP_PROJECTION
  MAP_PROJECTION_TYPE          = "EQUIRECTANGULAR"
  CENTER_LATITUDE              = 18.4 <DEG>
  CENTER_LONGITUDE             = 77.5 <DEG>
  MAP_SCALE                    = {scale} <METERS/PIXEL>
END_OBJECT = IMAGE_MAP_PROJECTION
END
"""


def _plane(lines, samples, scale, gx, gy):
    """Elevation z = gx * x_east + gy * y_south (metres)."""
    yy, xx = np.mgrid[0:lines, 0:samples].astype(np.float64) * scale
    return (gx * xx + gy * yy - 2500.0).astype(np.float32)


def write_attached(path, z, scale=1.0, missing_at=None):
    lines, samples = z.shape
    rb = samples * 4
    z = z.copy()
    if missing_at is not None:
        z[missing_at] = np.frombuffer(bytes.fromhex("FF7FFFFB")[::-1], "<f4")[0]
    nlab = -(-1200 // rb)  # label records (label text < 1200 bytes)
    lab = (
        LABEL.format(rb=rb, fr=lines + nlab, lines=lines, samples=samples, scale=scale, ptr=nlab + 1)
        .replace("\n", "\r\n")
        .encode()
    )
    assert len(lab) <= nlab * rb
    path.write_bytes(lab.ljust(nlab * rb, b" ") + z.astype("<f4").tobytes())
    return path


def test_label_parser_handles_comments_strings_units_hex():
    lab = ex.parse_pds3_label(LABEL.format(rb=400, fr=11, lines=10, samples=100, scale=1.0, ptr=2))
    assert lab["RECORD_BYTES"] == 400 and lab["^IMAGE"] == 2
    img = lab["IMAGE"]
    assert img["LINES"] == 10 and img["SAMPLE_TYPE"] == "PC_REAL"
    assert "= signs" in img["DESCRIPTION"]
    assert img["MISSING_CONSTANT"] == "16#FF7FFFFB#"
    assert lab["IMAGE_MAP_PROJECTION"]["MAP_SCALE"] == (1.0, "METERS/PIXEL")


def test_read_attached_dtm_with_missing(tmp_path):
    z = _plane(40, 30, 1.0, 0.1, 0.0)
    p = write_attached(tmp_path / "DTEEC_TEST.IMG", z, missing_at=(3, 4))
    dtm = ex.read_dtm(p)
    assert dtm.elevation.shape == (40, 30)
    assert np.isnan(dtm.elevation[3, 4])
    assert np.allclose(np.nan_to_num(dtm.elevation)[10, 10], z[10, 10])
    assert dtm.scale_m == 1.0 and dtm.center_lat == pytest.approx(18.4)


def test_read_detached_integer_dtm_with_scaling(tmp_path):
    z = (np.arange(12).reshape(3, 4) - 6).astype(">i2")
    (tmp_path / "megt.img").write_bytes(z.tobytes())
    (tmp_path / "megt.lbl").write_text(
        'PDS_VERSION_ID = PDS3\nRECORD_TYPE = FIXED_LENGTH\nRECORD_BYTES = 8\nFILE_RECORDS = 3\n^IMAGE = "MEGT.IMG"\n'
        "OBJECT = IMAGE\n LINES = 3\n LINE_SAMPLES = 4\n SAMPLE_TYPE = MSB_INTEGER\n SAMPLE_BITS = 16\n"
        " SCALING_FACTOR = 2.0\n OFFSET = 100.0\nEND_OBJECT = IMAGE\nOBJECT = IMAGE_MAP_PROJECTION\n"
        " MAP_SCALE = 14.8 <KM/PIXEL>\nEND_OBJECT = IMAGE_MAP_PROJECTION\nEND\n"
    )
    dtm = ex.read_dtm(tmp_path / "megt.lbl")
    assert np.allclose(dtm.elevation, z.astype(float) * 2.0 + 100.0)
    assert dtm.scale_m == pytest.approx(14800.0)


def test_dtm_to_terrain_recovers_plane_slopes(tmp_path):
    # rises 10% to the east, 5% to the south
    dtm = ex.read_dtm(write_attached(tmp_path / "p.IMG", _plane(200, 300, 1.0, 0.10, 0.05)))
    cfg = load_mission("mars_rocky_v1").terrain
    path = np.array([[20.0, 100.0], [270.0, 100.0]])  # 250 m due east (x east, y south, metres)
    t = ex.dtm_to_terrain(dtm, path, segment_m=5.0, config=cfg, seed=3)
    assert isinstance(t, Terrain) and t.n_segments == 50
    assert np.allclose(t.slope_deg, np.degrees(np.arctan(0.10)), atol=0.05)
    # heading east, ground rises to the right (south): positive roll by our convention, magnitude atan(0.05)
    assert np.allclose(np.abs(t.side_slope_deg), np.degrees(np.arctan(0.05)), atol=0.05)
    assert t.elevation_m[0] == 0 and t.elevation_m[-1] == pytest.approx(25.0, abs=0.1)
    assert t.config.distance_m == pytest.approx(250.0) and t.rock_seg.size > 0  # rocks stay procedural
    back = ex.dtm_to_terrain(dtm, path[::-1], segment_m=5.0, config=cfg, seed=3)
    assert np.allclose(back.slope_deg, -t.slope_deg, atol=0.05)
    assert np.allclose(back.side_slope_deg, -t.side_slope_deg, atol=0.05)


def test_terrain_from_dtm_runs_in_simulator(tmp_path):
    from rover_sim.catalog.design import from_rover
    from rover_sim.catalog.parts import load_catalog
    from rover_sim.sim.simulator import simulate

    dtm = ex.read_dtm(write_attached(tmp_path / "p.IMG", _plane(100, 400, 1.0, 0.03, 0.0)))
    m = load_mission("mars_rocky_v1")
    t = ex.dtm_to_terrain(dtm, np.array([[10.0, 50.0], [210.0, 50.0], [390.0, 80.0]]), segment_m=5.0, config=m.terrain)
    cat = load_catalog()
    r = simulate(from_rover(cat, next(iter(cat.rovers))), m, cat, terrain=t)
    assert 0 <= r.progress <= 1


def test_manifest_entries_complete():
    entries = ex.load_manifest()
    assert len(entries) >= 4
    ids = [e.id for e in entries]
    assert len(set(ids)) == len(ids)
    for e in entries:
        assert e.url.startswith("https://") and e.parser in ex.PARSERS
        assert e.expected_size_bytes > 0 and e.license and e.description


def test_fetch_requires_yes_and_verifies_checksum(tmp_path, monkeypatch):
    payload = b"hello mars" * 10
    e = ex.ExternalDataset(
        id="tiny",
        description="t",
        url="https://example.invalid/tiny.bin",
        expected_size_bytes=len(payload),
        license="public domain",
        parser="geojson_traverse",
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setattr(ex, "_http_get", lambda url, dest: dest.write_bytes(payload))
    with pytest.raises(PermissionError):
        ex.fetch(e, cache=tmp_path, yes=False)
    p = ex.fetch(e, cache=tmp_path, yes=True)
    assert p.read_bytes() == payload and json.loads((p.parent / "fetch.json").read_text())["sha256"] == e.sha256
    bad = ex.ExternalDataset(**{**e.__dict__, "id": "bad", "sha256": "0" * 64})
    with pytest.raises(ValueError):
        ex.fetch(bad, cache=tmp_path, yes=True)


def test_geojson_traverse_parser(tmp_path):
    gj = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"sol": 1}, "geometry": {"type": "Point", "coordinates": [77.45, 18.44]}},
            {
                "type": "Feature",
                "properties": {"sol": 2},
                "geometry": {"type": "Point", "coordinates": [77.451, 18.441]},
            },
            {
                "type": "Feature",
                "properties": {"sol": 3},
                "geometry": {"type": "LineString", "coordinates": [[77.451, 18.441], [77.452, 18.442]]},
            },
        ],
    }
    (tmp_path / "w.json").write_text(json.dumps(gj))
    tr = ex.read_traverse_geojson(tmp_path / "w.json")
    assert tr["lonlat"].shape == (4, 2) and tr["sol"][0] == 1
    xy = ex.lonlat_to_local_m(tr["lonlat"])
    assert xy[0].tolist() == [0.0, 0.0] and 50 < np.hypot(*xy[1]) < 250


MOLA = ex.CACHE / "mola_megdr_4ppd_topo" / "megt90n000cb.lbl"


@pytest.mark.skipif(
    not MOLA.exists(),
    reason="real MOLA 4ppd sample not fetched (scripts/data/fetch_external.py --ids mola_megdr_4ppd_topo --yes)",
)
def test_real_mola_megdr_sample():
    d = ex.read_dtm(MOLA)
    z = d.elevation
    assert z.shape == (720, 1440) and d.scale_m == pytest.approx(14818, rel=0.01)
    assert -8300 < np.nanmin(z) < -7900 and 21000 < np.nanmax(z) < 21300  # Hellas floor .. Olympus Mons
    assert z[int((90 - 18.65) * 4), int(226.2 * 4)] > 18000  # Olympus Mons summit region
