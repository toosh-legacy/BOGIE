"""Real-world data importers: manifest, guarded downloads, PDS3 DTM reader, DTM -> Terrain.

Nothing here downloads on import or by default. `fetch` refuses unless called with
`yes=True` (the CLI, `scripts/data/fetch_external.py`, lists files and sizes first and needs
`--yes`). Files are cached under runs/external/<id>/ with a fetch.json recording the
URL, size and SHA-256 (verified against the manifest when it gives one).

DTM -> Terrain (`dtm_to_terrain`): elevation is bilinearly sampled along a path
polyline every `segment_m`; longitudinal slope comes from the elevation change per
segment, side slope from two probes `side_baseline_m` apart perpendicular to the
heading (positive = ground rises to the rover's right). Rocks, soil slip, soft
patches and science stops are still procedural (from the mission's TerrainConfig and
the seed): a 1 m/pixel HiRISE DTM resolves slopes, not the 10-50 cm rocks that block wheels.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from rover_sim.catalog.mission import TerrainConfig
from rover_sim.paths import REPO_ROOT, RUNS_DIR
from rover_sim.sim.terrain import Terrain, generate_terrain

MANIFEST = REPO_ROOT / "catalog" / "external" / "manifest.yaml"
CACHE = RUNS_DIR / "external"
PARSERS = ("pds3_dtm", "pds3_label", "geojson_traverse")
MARS_RADIUS_M = 3_396_190.0


# ----------------------------------------------------------------------------- manifest
@dataclass
class ExternalDataset:
    """One manifest entry: what a dataset is, where it comes from, its size, licence and parser."""

    id: str
    description: str
    url: str
    expected_size_bytes: int
    license: str
    parser: str
    sha256: str | None = None
    label_url: str | None = None
    site: str | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)


def load_manifest(path: Path | str = MANIFEST) -> list[ExternalDataset]:
    """Read ``catalog/external/manifest.yaml`` into ``ExternalDataset`` entries."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    known = set(ExternalDataset.__dataclass_fields__)
    out = []
    for d in raw["datasets"]:
        extra = {k: v for k, v in d.items() if k not in known}
        out.append(ExternalDataset(**{k: v for k, v in d.items() if k in known}, extra=extra))
    return out


def head_size(url: str, timeout: float = 20.0) -> int | None:
    """Content-Length from an HTTP HEAD request (no body is transferred)."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "rover-sim-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        n = r.headers.get("Content-Length")
        return int(n) if n else None


def _http_get(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "rover-sim-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(e: ExternalDataset, cache: Path | str = CACHE, yes: bool = False) -> Path:
    """Download `e` (and its detached label) into cache/<id>/. Requires explicit approval (`yes=True`)."""
    d = Path(cache) / e.id
    dest = d / e.url.rsplit("/", 1)[-1]
    if dest.exists() and (d / "fetch.json").exists():
        rec = json.loads((d / "fetch.json").read_text())
        if e.sha256 is None or rec.get("sha256") == e.sha256:
            return dest
    if not yes:
        raise PermissionError(
            f"{e.id}: {e.expected_size_bytes / 1e6:.1f} MB from {e.url} needs explicit approval (yes=True / --yes)"
        )
    d.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    _http_get(e.url, tmp)
    digest = _sha256(tmp)
    if e.sha256 and digest != e.sha256.lower():
        tmp.unlink()
        raise ValueError(f"{e.id}: checksum mismatch (got {digest}, manifest {e.sha256})")
    tmp.replace(dest)
    if e.label_url:
        _http_get(e.label_url, d / e.label_url.rsplit("/", 1)[-1])
    (d / "fetch.json").write_text(
        json.dumps(
            {"id": e.id, "url": e.url, "bytes": dest.stat().st_size, "sha256": digest, "verified": bool(e.sha256)},
            indent=2,
        )
    )
    return dest


# ----------------------------------------------------------------------------- PDS3 labels
_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _value(v: str):
    v = v.strip()
    if v.startswith('"') and v.endswith('"'):
        return " ".join(v[1:-1].split())
    unit = None
    m = re.match(r"^(.*?)\s*<([^>]*)>$", v)
    if m:
        v, unit = m.group(1).strip(), m.group(2).strip()
    if re.match(r"^[+-]?\d+$", v):
        out = int(v)
    elif _NUM.match(v):
        out = float(v)
    else:
        out = v.strip("'")
    return (out, unit) if unit else out


def parse_pds3_label(text: str) -> dict:
    """PDS3 ODL label -> nested dict. OBJECT/GROUP blocks become sub-dicts keyed by name
    (repeated names get suffixes _2, _3 ...). Comments, multi-line quoted strings,
    `<unit>` suffixes (-> (value, unit)), and `(a, b)` lists are handled; `16#..#` stays a string."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    root: dict = {}
    stack = [root]
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line == "END":
            break
        if "=" not in line:
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        while val.count('"') % 2 == 1 and i < len(lines):  # multi-line string
            val += " " + lines[i].strip()
            i += 1
        if val.startswith("(") and not val.endswith(")"):
            while i < len(lines) and not val.endswith(")"):
                val += " " + lines[i].strip()
                i += 1
        if key in ("OBJECT", "GROUP"):
            new: dict = {}
            name = val
            n, k = 2, name
            while k in stack[-1]:
                k, n = f"{name}_{n}", n + 1
            stack[-1][k] = new
            stack.append(new)
        elif key in ("END_OBJECT", "END_GROUP"):
            if len(stack) > 1:
                stack.pop()
        elif val.startswith("(") and val.endswith(")"):
            stack[-1][key] = [_value(x) for x in _split_list(val[1:-1])]
        else:
            stack[-1][key] = _value(val)
    return root


def _split_list(s: str) -> list[str]:
    out, cur, q = [], "", False
    for ch in s:
        if ch == '"':
            q = not q
        if ch == "," and not q:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + ([cur] if cur.strip() else [])


def read_pds3_label(path: Path | str) -> tuple[dict, Path, int]:
    """-> (label, data file, byte offset of the IMAGE object). Accepts an attached-label .IMG or a detached .LBL."""
    p = Path(path)
    with open(p, "rb") as fh:
        head = fh.read(1 << 16)
    m = re.search(rb"\r?\nEND\s*(\r?\n|$)", head)
    text = (head[: m.end()] if m else head).decode("latin-1")
    lab = parse_pds3_label(text)
    ptr = lab.get("^IMAGE")
    data, offset = p, 0
    rb = int(lab.get("RECORD_BYTES", 1))
    if isinstance(ptr, int):
        offset = (ptr - 1) * rb
    elif isinstance(ptr, tuple) and ptr[1] == "BYTES":
        offset = int(ptr[0]) - 1
    elif isinstance(ptr, str):
        data = _find_case(p.parent, ptr)
    elif isinstance(ptr, list):
        data = _find_case(p.parent, str(ptr[0]))
        if len(ptr) > 1:
            off = ptr[1]
            offset = (int(off[0]) - 1) if isinstance(off, tuple) else (int(off) - 1) * rb
    return lab, data, offset


def _find_case(folder: Path, name: str) -> Path:
    for c in folder.iterdir():
        if c.name.lower() == name.lower():
            return c
    raise FileNotFoundError(f"{name} (referenced by label) not found in {folder}")


_DTYPES = {
    ("PC_REAL", 32): "<f4",
    ("PC_REAL", 64): "<f8",
    ("IEEE_REAL", 32): ">f4",
    ("IEEE_REAL", 64): ">f8",
    ("MAC_REAL", 32): ">f4",
    ("REAL", 32): ">f4",
    ("FLOAT", 32): ">f4",
    ("MSB_INTEGER", 16): ">i2",
    ("MSB_INTEGER", 32): ">i4",
    ("INTEGER", 16): ">i2",
    ("INTEGER", 32): ">i4",
    ("SUN_INTEGER", 16): ">i2",
    ("MAC_INTEGER", 16): ">i2",
    ("LSB_INTEGER", 16): "<i2",
    ("LSB_INTEGER", 32): "<i4",
    ("PC_INTEGER", 16): "<i2",
    ("PC_INTEGER", 32): "<i4",
    ("VAX_INTEGER", 16): "<i2",
    ("MSB_UNSIGNED_INTEGER", 8): "u1",
    ("UNSIGNED_INTEGER", 8): "u1",
    ("MSB_UNSIGNED_INTEGER", 16): ">u2",
    ("LSB_UNSIGNED_INTEGER", 16): "<u2",
    ("PC_UNSIGNED_INTEGER", 16): "<u2",
}


def _missing(v, dtype: np.dtype) -> float | None:
    if v is None:
        return None
    if isinstance(v, tuple):
        v = v[0]
    if isinstance(v, str) and v.startswith("16#"):
        bits = int(v.strip("16#").rstrip("#"), 16)
        if dtype.kind == "f":
            return (
                float(struct.unpack(">f", bits.to_bytes(4, "big"))[0])
                if dtype.itemsize == 4
                else float(struct.unpack(">d", bits.to_bytes(8, "big"))[0])
            )
        return float(bits)
    return float(v)


@dataclass
class DTM:
    """A digital terrain model: elevation grid in metres, pixel scale and the PDS label it came from."""

    elevation: np.ndarray  # (lines, samples) metres, NaN where missing; row 0 = north edge
    scale_m: float  # metres per pixel
    center_lat: float | None
    center_lon: float | None
    label: dict
    path: Path

    @property
    def shape(self) -> tuple[int, int]:
        """Elevation grid shape (lines, samples)."""
        return self.elevation.shape

    def sample(self, xy_m: np.ndarray) -> np.ndarray:
        """Bilinear elevation at (x east, y south) metres from the top-left pixel centre. NaN outside."""
        xy = np.asarray(xy_m, dtype=np.float64) / self.scale_m
        x, y = xy[..., 0], xy[..., 1]
        H, W = self.shape
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < W) & (y0 + 1 < H)
        x0c, y0c = np.clip(x0, 0, W - 2), np.clip(y0, 0, H - 2)
        fx, fy = x - x0c, y - y0c
        z = self.elevation
        v = (
            z[y0c, x0c] * (1 - fx) * (1 - fy)
            + z[y0c, x0c + 1] * fx * (1 - fy)
            + z[y0c + 1, x0c] * (1 - fx) * fy
            + z[y0c + 1, x0c + 1] * fx * fy
        )
        return np.where(ok, v, np.nan)


def read_dtm(path: Path | str, memmap: bool = True) -> DTM:
    """Read a PDS3 DTM/elevation image (HiRISE DTEEC *.IMG, MOLA MEGDR *.LBL/*.IMG) as metres."""
    lab, data, offset = read_pds3_label(path)
    img = lab["IMAGE"]
    lines, samples = int(img["LINES"]), int(img["LINE_SAMPLES"])
    key = (str(img["SAMPLE_TYPE"]).upper(), int(img["SAMPLE_BITS"]))
    if key not in _DTYPES:
        raise ValueError(f"unsupported SAMPLE_TYPE/BITS {key}")
    dt = np.dtype(_DTYPES[key])
    prefix = int(img.get("LINE_PREFIX_BYTES", 0))
    suffix = int(img.get("LINE_SUFFIX_BYTES", 0))
    row_bytes = prefix + samples * dt.itemsize + suffix
    if memmap:
        raw = np.memmap(data, dtype=np.uint8, mode="r", offset=offset, shape=(lines, row_bytes))
    else:
        raw = np.fromfile(data, dtype=np.uint8, count=lines * row_bytes, offset=offset).reshape(lines, row_bytes)
    arr = raw[:, prefix : prefix + samples * dt.itemsize].view(dt).reshape(lines, samples)
    miss = _missing(img.get("MISSING_CONSTANT", img.get("MISSING")), dt)
    z = arr.astype(np.float32)
    bad = np.zeros(z.shape, bool)
    if miss is not None:
        bad |= arr == np.array(miss, dtype=dt) if dt.kind == "f" else arr == miss
    for k, cmp in (("VALID_MINIMUM", np.less), ("VALID_MAXIMUM", np.greater)):
        if isinstance(img.get(k), (int, float)) and dt.kind == "f":
            bad |= cmp(z, img[k])
    if dt.kind == "f":
        bad |= ~np.isfinite(z) | (z < -1e30)
    sf = float(_num(img.get("SCALING_FACTOR", 1.0)))
    off = float(_num(img.get("OFFSET", 0.0)))
    z = z * sf + off
    z[bad] = np.nan
    proj = lab.get("IMAGE_MAP_PROJECTION", {})
    scale = proj.get("MAP_SCALE")
    if isinstance(scale, tuple):
        scale = scale[0] * (1000.0 if "KM" in scale[1].upper() else 1.0)
    elif scale is None and "MAP_RESOLUTION" in proj:
        scale = 2 * np.pi * MARS_RADIUS_M / 360.0 / float(_num(proj["MAP_RESOLUTION"]))
    return DTM(
        z, float(scale or 1.0), _opt(proj.get("CENTER_LATITUDE")), _opt(proj.get("CENTER_LONGITUDE")), lab, Path(path)
    )


def _num(v):
    return v[0] if isinstance(v, tuple) else v


def _opt(v):
    return None if v is None else float(_num(v))


# ----------------------------------------------------------------------------- DTM -> Terrain
def resample_polyline(path_xy_m: np.ndarray, step_m: float) -> np.ndarray:
    """Points every `step_m` along a polyline (the last partial step is dropped)."""
    p = np.asarray(path_xy_m, dtype=np.float64)
    seg = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(np.floor(s[-1] / step_m + 1e-9))
    t = np.arange(n + 1) * step_m
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def _fill_nan(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    if ok.all():
        return v
    if not ok.any():
        raise ValueError("path lies entirely outside the DTM's valid data")
    i = np.arange(len(v))
    return np.interp(i, i[ok], v[ok])


def dtm_to_terrain(
    dtm: DTM,
    path_polyline: np.ndarray,
    segment_m: float,
    config: TerrainConfig | None = None,
    seed: int = 0,
    side_baseline_m: float = 2.0,
    clip_to_config: bool = False,
) -> Terrain:
    """Terrain whose slope / side slope / elevation come from `dtm` along `path_polyline`
    ((x east, y south) metres from the DTM's top-left pixel), split into `segment_m` segments.
    Rocks, slip, soft patches and science stops stay procedural from `config` + `seed`."""
    cfg = config or TerrainConfig(distance_m=1000.0)
    pts = resample_polyline(path_polyline, segment_m)
    n = len(pts) - 1
    if n < 1:
        raise ValueError("path shorter than one segment")
    z = _fill_nan(dtm.sample(pts))
    d = np.diff(pts, axis=0)
    h = d / np.hypot(*d.T)[:, None]
    right = np.stack([-h[:, 1], h[:, 0]], 1)  # (x east, y south) frame
    mid = 0.5 * (pts[:-1] + pts[1:])
    zr = _fill_nan(dtm.sample(mid + right * side_baseline_m / 2))
    zl = _fill_nan(dtm.sample(mid - right * side_baseline_m / 2))
    slope = np.degrees(np.arctan(np.diff(z) / segment_m))
    side = np.degrees(np.arctan((zr - zl) / side_baseline_m))
    cfg2 = cfg.model_copy(update={"distance_m": n * segment_m, "segment_m": segment_m})
    base = generate_terrain(cfg2, seed)
    if base.n_segments != n:  # rounding guard
        raise RuntimeError(f"segment count mismatch {base.n_segments} != {n}")
    if clip_to_config:
        slope = np.clip(slope, -cfg.slope_max_deg, cfg.slope_max_deg)
        side = np.clip(side, -cfg.side_slope_max_deg, cfg.side_slope_max_deg)
    head = np.degrees(np.arctan2(h[:, 1], h[:, 0]))
    dpsi = np.concatenate([[0.0], (np.diff(head) + 180.0) % 360.0 - 180.0])
    return replace(base, slope_deg=slope, side_slope_deg=side, elevation_m=z - z[0], heading_change_deg=dpsi)


def lonlat_to_dtm_xy(dtm: DTM, lonlat: np.ndarray) -> np.ndarray:
    """Planetocentric (lon E, lat) degrees -> (x east, y south) metres from the DTM's top-left pixel
    centre, for EQUIRECTANGULAR / SIMPLE CYLINDRICAL PDS3 products (PDS map-projection formulas:
    sample = SAMPLE_PROJECTION_OFFSET + R (lon - lon0) cos(lat0) / scale, line = LINE_PROJECTION_OFFSET
    - R lat / scale, both 1-based)."""
    proj = dtm.label["IMAGE_MAP_PROJECTION"]
    kind = str(proj.get("MAP_PROJECTION_TYPE", "")).upper()
    if kind not in ("EQUIRECTANGULAR", "SIMPLE CYLINDRICAL"):
        raise ValueError(f"unsupported projection {kind!r}")
    radius = float(_num(proj["A_AXIS_RADIUS"])) * 1000.0
    lat0 = float(_num(proj.get("CENTER_LATITUDE", 0.0)))
    lon0 = float(_num(proj.get("CENTER_LONGITUDE", 0.0)))
    s0, l0 = float(_num(proj["SAMPLE_PROJECTION_OFFSET"])), float(_num(proj["LINE_PROJECTION_OFFSET"]))
    ll = np.asarray(lonlat, dtype=np.float64)
    k = np.pi / 180.0 * radius / dtm.scale_m
    dlon = (ll[:, 0] - lon0 + 180.0) % 360.0 - 180.0
    sample = s0 + dlon * k * np.cos(np.radians(lat0))
    line = l0 - ll[:, 1] * k
    return np.stack([(sample - 1.0) * dtm.scale_m, (line - 1.0) * dtm.scale_m], 1)


def ordered_traverse(trav: dict) -> np.ndarray:
    """Traverse points in drive order: stable sort by sol when sols are known, else file order."""
    ll, sol = trav["lonlat"], trav["sol"]
    if (sol >= 0).any():
        return ll[np.argsort(sol, kind="stable")]
    return ll


def dtm_route_profile(
    dtm: DTM, path_xy_m: np.ndarray, segment_m: float, side_baseline_m: float = 2.0, max_segments: int | None = None
) -> dict:
    """Longest stretch of `path_xy_m` inside the DTM's valid data, resampled to `segment_m`:
    per-segment slope, side slope, heading change and elevation (the small, cacheable part)."""
    pts = resample_polyline(path_xy_m, segment_m)
    z = dtm.sample(pts)
    ok = np.isfinite(z)
    best, cur, start = (0, 0), 0, 0
    for i, v in enumerate(ok):
        cur = cur + 1 if v else 0
        if cur == 1:
            start = i
        if cur > best[1] - best[0]:
            best = (start, i + 1)
    a, b = best
    if max_segments is not None:
        b = min(b, a + max_segments + 1)
    pts = pts[a:b]
    if len(pts) < 3:
        raise ValueError("path does not overlap the DTM")
    z = dtm.sample(pts)
    d = np.diff(pts, axis=0)
    h = d / np.hypot(*d.T)[:, None]
    right = np.stack([-h[:, 1], h[:, 0]], 1)
    mid = 0.5 * (pts[:-1] + pts[1:])
    zr = _fill_nan(dtm.sample(mid + right * side_baseline_m / 2))
    zl = _fill_nan(dtm.sample(mid - right * side_baseline_m / 2))
    head = np.degrees(np.arctan2(h[:, 1], h[:, 0]))
    return {
        "segment_m": segment_m,
        "slope_deg": np.degrees(np.arctan(np.diff(z) / segment_m)),
        "side_slope_deg": np.degrees(np.arctan((zr - zl) / side_baseline_m)),
        "heading_deg": np.concatenate([[0.0], (np.diff(head) + 180.0) % 360.0 - 180.0]),
        "elevation_m": z,
        "start_index": a,
    }


def dtm_path_stats(t: Terrain) -> dict:
    """Summary to compare a real path with a mission's procedural TerrainConfig."""
    return {
        "distance_m": float(t.x_m[-1]),
        "slope_mean_deg": float(t.slope_deg.mean()),
        "slope_std_deg": float(t.slope_deg.std()),
        "slope_max_abs_deg": float(np.abs(t.slope_deg).max()),
        "side_slope_std_deg": float(t.side_slope_deg.std()),
        "relief_m": float(t.elevation_m.max() - t.elevation_m.min()),
    }


# ----------------------------------------------------------------------------- traverses
def read_traverse_geojson(path: Path | str) -> dict:
    """Rover waypoints/traverse GeoJSON (e.g. the MMGIS M20/MSL layers) -> {'lonlat': (n,2), 'sol': (n,)}."""
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    pts, sols = [], []
    for f in gj.get("features", []):
        g, props = f.get("geometry") or {}, f.get("properties") or {}
        sol = props.get("sol", props.get("Sol", -1))
        t, c0 = g.get("type"), g.get("coordinates") or []
        coords = (
            [c0]
            if t == "Point"
            else c0
            if t == "LineString"
            else [c for line in c0 for c in line]
            if t == "MultiLineString"
            else []
        )
        for c in coords:
            if c:
                pts.append(c[:2])
                sols.append(int(sol) if str(sol).lstrip("-").isdigit() else -1)
    return {"lonlat": np.asarray(pts, dtype=np.float64).reshape(-1, 2), "sol": np.asarray(sols)}


def lonlat_to_local_m(
    lonlat: np.ndarray, origin: tuple[float, float] | None = None, radius_m: float = MARS_RADIUS_M
) -> np.ndarray:
    """Equirectangular local tangent plane: (x east, y south) metres from `origin` (default: first point)."""
    ll = np.asarray(lonlat, dtype=np.float64)
    lon0, lat0 = origin if origin is not None else ll[0]
    k = np.pi / 180.0 * radius_m
    return np.stack([(ll[:, 0] - lon0) * k * np.cos(np.radians(lat0)), -(ll[:, 1] - lat0) * k], 1)


# ----------------------------------------------------------------------------- cached real routes
ROUTE_SLOPE_CLIP_DEG = 30.0  # DTM/traverse misregistration can put a 5 m segment on a scarp edge


def build_route_file(
    route_id: str,
    dtm_path: Path | str,
    traverse_path: Path | str,
    out_dir: Path | str,
    segment_m: float = 5.0,
    max_segments: int = 600,
    provenance: dict | None = None,
) -> Path:
    """Drive the real rover path over the DTM and cache the small per-segment profile as JSON.

    The DTM (hundreds of MB) and traverse stay in runs/external/ (gitignored); only this profile
    (a few kB) is committed, so missions using it run in CI without the big files.
    """
    from rover_sim.sim.terrain import profile_stats

    dtm = read_dtm(dtm_path)
    ll = ordered_traverse(read_traverse_geojson(traverse_path))
    xy = lonlat_to_dtm_xy(dtm, ll)
    keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 1e-6])
    prof = dtm_route_profile(dtm, xy[keep], segment_m, max_segments=max_segments)
    raw_max = float(np.abs(prof["slope_deg"]).max()), float(np.abs(prof["side_slope_deg"]).max())
    clip = ROUTE_SLOPE_CLIP_DEG
    slope = np.clip(prof["slope_deg"], -clip, clip)
    side = np.clip(prof["side_slope_deg"], -clip, clip)
    rec = {
        "id": route_id,
        "segment_m": segment_m,
        "n_segments": int(len(slope)),
        "provenance": {
            **(provenance or {}),
            "dtm_file": Path(dtm_path).name,
            "dtm_sha256": _sha256(Path(dtm_path)),
            "traverse_file": Path(traverse_path).name,
            "traverse_sha256": _sha256(Path(traverse_path)),
            "path_start_segment": int(prof["start_index"]),
            "method": (
                "traverse lon/lat -> DTM pixels (PDS equirectangular formulas), resampled every segment_m, "
                "bilinear elevation; side slope across a 2 m baseline; slopes clipped to +-30 deg "
                "(raw max |slope| {:.1f}, |side| {:.1f} deg)".format(*raw_max)
            ),
        },
        "stats": {
            **profile_stats(slope, segment_m),
            "side_slope_std_deg": float(np.std(side)),
            "relief_m": float(np.ptp(prof["elevation_m"])),
        },
        "slope_deg": [round(float(v), 3) for v in slope],
        "side_slope_deg": [round(float(v), 3) for v in side],
        "heading_deg": [round(float(v), 2) for v in prof["heading_deg"]],
        "elevation_m": [round(float(v), 3) for v in prof["elevation_m"]],
    }
    out = Path(out_dir) / f"{route_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return out
