"""Procedural traverse generation (F3.1).

A traverse is a 1D path split into fixed-length segments. Per segment:

* `slope_deg`       longitudinal slope along the planned path (+ uphill). AR(1)
                    process with correlation length `slope_corr_m`, so hills are
                    hills and not white noise; clipped to `slope_max_deg`.
* `side_slope_deg`  cross slope the rover sees (roll), AR(1), clipped.
* `slip`            soil slip factor in [0, slip_max): fraction of wheel travel
                    lost in loose soil before any load-induced slip.
* rocks             a flat list (segment index, size). Density is per 100 m,
                    multiplied inside contiguous "rock fields"; sizes are
                    exponential with mean `rock_size_scale_m`, truncated at
                    `rock_size_max_m`. Only rocks that matter (>= 5 cm) exist.
* science stops     segment indices where the rover must stop and deploy its arm.

The path is assumed already planned around anything a human planner would
refuse; what remains is what the rover's own mobility has to handle.

Phase 10 realism (each feature off unless the mission's TerrainConfig asks for it,
and each draws from its own seeded stream, so older terrains are unchanged):

* `rock_y_m`         lateral position of every rock across the swept band (always
                     generated, own stream). Physics v2 uses it to decide whether a
                     rock passes under the belly, under one wheel line, or misses.
* Golombek-Rapp rocks (``rock_model: golombek_rapp``): cumulative fractional area
                     covered by rocks of diameter >= D is F_k(D) = k exp(-q D),
                     q = 1.79 + 0.152 / k (Golombek & Rapp 1997, JGR 102(E2):4117;
                     Golombek et al. 2003, JGR 108(E12):8086). Number density follows
                     from dN = -4 dF / (pi D^2); rock height = 0.5 D (Golombek et al.
                     2003). Inside rock fields k is multiplied by rock_field_multiplier.
* ripples            aeolian ripple / TAR fields: drift-sand soil plus a stoss-flank
                     climb (`bump_slope_deg`) and a bump height (`bump_m`).
* craters            small fresh craters, rim height 0.036 D (Pike 1977, Impact and
                     Explosion Cratering): the route either crosses the rim (pitch
                     bump up then down) or skirts it (side slope along the flank).
* heading changes    `heading_change_deg` per segment (turning costs, physics v2).
* real routes        ``route: <id>`` takes slope / side slope / elevation / heading
                     from a cached DTM profile in catalog/routes/<id>.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from rover_sim.catalog.mission import TerrainConfig
from rover_sim.paths import CATALOG_DIR

MIN_ROCK_M = 0.05
ROUTE_DIR = CATALOG_DIR / "routes"
ROCK_HEIGHT_PER_DIAMETER = 0.5  # Golombek et al. 2003
CRATER_RIM_PER_D = 0.036  # Pike 1977, fresh simple craters
CRATER_FLANK_PER_D = 0.3  # outer rim flank length / crater diameter (estimate)
CRATER_MIN_D_M = 5.0


@dataclass(frozen=True)
class Terrain:
    """A seeded traverse: per-segment slopes, soil slip, soft-soil flags and rocks."""

    config: TerrainConfig
    seed: int
    x_m: np.ndarray  # segment end positions, (S,)
    slope_deg: np.ndarray
    side_slope_deg: np.ndarray
    slip: np.ndarray
    elevation_m: np.ndarray  # (S+1,)
    rock_field: np.ndarray  # bool (S,)
    rock_seg: np.ndarray  # int (R,)
    rock_size_m: np.ndarray  # float (R,)
    stop_seg: np.ndarray  # int (K,)
    soft: np.ndarray | None = None  # bool (S,): segment lies in a soft-soil patch
    # phase 10 (None on terrains built by older code paths)
    rock_y_m: np.ndarray | None = None  # float (R,): lateral offset from the path centreline, + = left
    heading_change_deg: np.ndarray | None = None  # (S,)
    bump_m: np.ndarray | None = None  # (S,) ripple / rim bump height felt by the wheels
    bump_slope_deg: np.ndarray | None = None  # (S,) extra climb on bump flanks (not net elevation)
    bump_len_m: np.ndarray | None = None  # (S,) horizontal length of one bump flank
    route_id: str | None = None
    crater: np.ndarray | None = None  # bool (S,): segment on a crossed or skirted crater rim (Phase 10)

    @property
    def n_segments(self) -> int:
        """Number of segments."""
        return len(self.slope_deg)

    @property
    def segment_m(self) -> float:
        """Segment length in m."""
        return self.config.segment_m

    def max_rock_per_segment(self) -> np.ndarray:
        """Largest rock diameter in each segment (0 where none)."""
        out = np.zeros(self.n_segments)
        np.maximum.at(out, self.rock_seg, self.rock_size_m)
        return out


def golombek_q(k: float) -> float:
    """Golombek-Rapp rock-abundance exponent q(k) = 1.79 + 0.152/k for rock coverage k."""
    return 1.79 + 0.152 / k


def golombek_density_per_m2(k: float, d_min: float, d_max: float, n_grid: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """(diameter grid, cumulative number density N(>= D) per m2) for rock abundance k on [d_min, d_max]."""
    d = np.geomspace(d_min, d_max, n_grid)
    if k <= 0:
        return d, np.zeros_like(d)
    q = golombek_q(k)
    dens = 4.0 * k * q * np.exp(-q * d) / (np.pi * d**2)  # -dN/dD
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(d))])
    return d, cum[-1] - cum  # N(>= D)


def _golombek_rocks(rng, cfg: TerrainConfig, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rock (segment, height) from the Golombek-Rapp law, heights in [MIN_ROCK_M, rock_size_max_m]."""
    area = cfg.segment_m * 2 * cfg.rock_band_m
    segs, sizes = [], []
    for in_field, k in ((False, cfg.rock_k), (True, min(cfg.rock_k * cfg.rock_field_multiplier, 0.5))):
        idx = np.nonzero(field == in_field)[0]
        if k <= 0 or idx.size == 0:
            continue
        d, n_ge = golombek_density_per_m2(
            k, MIN_ROCK_M / ROCK_HEIGHT_PER_DIAMETER, cfg.rock_size_max_m / ROCK_HEIGHT_PER_DIAMETER
        )
        counts = rng.poisson(n_ge[0] * area, idx.size)
        seg = np.repeat(idx, counts)
        u = rng.random(seg.size) * n_ge[0]  # inverse CDF on the cumulative curve
        diam = np.interp(u, n_ge[::-1], d[::-1])
        segs.append(seg)
        sizes.append(diam * ROCK_HEIGHT_PER_DIAMETER)
    if not segs:
        return np.zeros(0, int), np.zeros(0)
    seg, size = np.concatenate(segs), np.concatenate(sizes)
    order = np.argsort(seg, kind="stable")
    return seg[order], size[order]


@lru_cache(maxsize=16)
def load_route(route_id: str, root: str | None = None) -> dict:
    """Cached real-route profile (catalog/routes/<id>.json): segment_m, slope_deg, side_slope_deg,
    elevation_m, heading_deg plus provenance."""
    path = Path(root or ROUTE_DIR) / f"{route_id}.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    for k in ("slope_deg", "side_slope_deg", "elevation_m", "heading_deg"):
        d[k] = np.asarray(d[k], dtype=float)
    return d


def _ar1(rng: np.random.Generator, n: int, mean: float, std: float, corr_steps: float, clip: float) -> np.ndarray:
    phi = float(np.exp(-1.0 / max(corr_steps, 1e-9)))
    eps = rng.normal(0.0, std * np.sqrt(1 - phi**2), n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, std)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return np.clip(mean + x, -clip, clip)


def _rock_fields(rng: np.random.Generator, n: int, fraction: float, mean_len: int = 20) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    target = int(round(fraction * n))
    while mask.sum() < target:
        length = max(1, int(rng.exponential(mean_len)))
        start = int(rng.integers(0, n))
        mask[start : start + length] = True
    return mask


def generate_terrain(cfg: TerrainConfig, seed: int = 0) -> Terrain:
    """Generate a seeded traverse from a terrain config, or load a real route if it names one."""
    rng = np.random.default_rng(seed)
    n = int(round(cfg.distance_m / cfg.segment_m))
    corr = cfg.slope_corr_m / cfg.segment_m
    slope = _ar1(rng, n, cfg.slope_mean_deg, cfg.slope_std_deg, corr, cfg.slope_max_deg)
    side = _ar1(rng, n, 0.0, cfg.side_slope_std_deg, corr, cfg.side_slope_max_deg)
    slip = np.clip(_ar1(rng, n, cfg.soil_slip_mean, cfg.soil_slip_std, corr / 2, 1.0), 0.0, cfg.soil_slip_max)

    field = _rock_fields(rng, n, cfg.rock_field_fraction)
    lam = cfg.rock_density_per_100m * cfg.segment_m / 100.0 * np.where(field, cfg.rock_field_multiplier, 1.0)
    counts = rng.poisson(lam)
    rock_seg = np.repeat(np.arange(n), counts)
    # truncated exponential above MIN_ROCK_M with mean ~= rock_size_scale_m
    scale = max(cfg.rock_size_scale_m - MIN_ROCK_M, 1e-3)
    sizes = MIN_ROCK_M + rng.exponential(scale, rock_seg.size)
    over = sizes > cfg.rock_size_max_m
    while over.any():
        sizes[over] = MIN_ROCK_M + rng.exponential(scale, over.sum())
        over = sizes > cfg.rock_size_max_m

    k = cfg.science_stops
    if k:
        base = np.linspace(0, n, k + 2)[1:-1]
        jitter = rng.uniform(-0.3, 0.3, k) * n / (k + 1)
        stops = np.unique(np.clip(np.round(base + jitter), 1, n - 1).astype(int))
        while len(stops) < k:  # extremely unlikely collision; spread deterministically
            stops = np.unique(np.concatenate([stops, [int(rng.integers(1, n - 1))]]))
    else:
        stops = np.zeros(0, dtype=int)

    soft = np.zeros(n, dtype=bool)
    if cfg.soft_patch_fraction > 0:  # separate stream so older terrains are unchanged
        rs = np.random.default_rng([seed, 7_001])
        z = _ar1(rs, n, 0.0, 1.0, cfg.soft_patch_corr_m / cfg.segment_m, 10.0)
        soft = z > np.quantile(z, 1 - cfg.soft_patch_fraction)
        slope = np.where(soft, np.clip(slope, -cfg.soft_slope_max_deg, cfg.soft_slope_max_deg), slope)
    elev = np.concatenate([[0.0], np.cumsum(np.tan(np.radians(slope)) * cfg.segment_m)])
    x = np.arange(1, n + 1) * cfg.segment_m
    t = Terrain(cfg, seed, x, slope, side, slip, elev, field, rock_seg, sizes, np.sort(stops), soft)
    return _phase10(t, cfg, seed)


def _phase10(t: Terrain, cfg: TerrainConfig, seed: int) -> Terrain:
    """Add the phase-10 fields. Every feature uses its own seeded stream; with all
    features off only `rock_y_m` and zero arrays are added, old fields untouched."""
    n = t.n_segments
    slope, side, elev, soft = t.slope_deg, t.side_slope_deg, t.elevation_m, t.soft
    rock_seg, sizes = t.rock_seg, t.rock_size_m
    heading = np.zeros(n)
    bump = np.zeros(n)
    bump_slope = np.zeros(n)
    bump_len = np.ones(n)
    crater = np.zeros(n, bool)
    changed = False
    if cfg.route:
        r = load_route(cfg.route)
        if len(r["slope_deg"]) != n or abs(float(r["segment_m"]) - cfg.segment_m) > 1e-9:
            raise ValueError(
                f"route {cfg.route}: {len(r['slope_deg'])} x {r['segment_m']} m segments, config wants {n} x {cfg.segment_m} m"
            )
        slope, side, heading = r["slope_deg"].copy(), r["side_slope_deg"].copy(), r["heading_deg"].copy()
        elev = r["elevation_m"] - r["elevation_m"][0]
        changed = True
    elif cfg.heading_change_std_deg > 0:
        rh = np.random.default_rng([seed, 10_003])
        heading = rh.normal(0.0, cfg.heading_change_std_deg, n)
    if cfg.rock_model == "golombek_rapp":
        rock_seg, sizes = _golombek_rocks(np.random.default_rng([seed, 10_001]), cfg, t.rock_field)
        changed = True
    if cfg.crater_per_km > 0:
        rc = np.random.default_rng([seed, 10_004])
        slope, side = slope.copy(), side.copy()
        for _ in range(rc.poisson(cfg.crater_per_km * n * cfg.segment_m / 1000.0)):
            dia = CRATER_MIN_D_M + rc.exponential(max(cfg.crater_d_mean_m - CRATER_MIN_D_M, 1e-3))
            rim = CRATER_RIM_PER_D * dia
            flank = CRATER_FLANK_PER_D * dia
            k = max(int(round(flank / cfg.segment_m)), 1)
            ang = float(np.degrees(np.arctan(rim / max(k * cfg.segment_m, 1e-9))))
            i0 = int(rc.integers(0, n))
            if rc.random() < 0.5:  # cross the rim: up the outer flank, down the inner wall
                slope[i0 : i0 + k] += ang
                slope[i0 + k : i0 + 2 * k] -= 2 * ang  # inner wall ~2x steeper
                crater[i0 : i0 + 2 * k] = True
            else:  # skirt along the upper rim with the crater on one side
                side[i0 : i0 + 2 * k] += np.sign(rc.random() - 0.5) * 2 * ang
                crater[i0 : i0 + 2 * k] = True
        slope = np.clip(slope, -cfg.slope_max_deg, cfg.slope_max_deg)
        side = np.clip(side, -cfg.side_slope_max_deg, cfg.side_slope_max_deg)
        changed = True
    if cfg.ripple_fraction > 0:
        rr = np.random.default_rng([seed, 10_005])
        z = _ar1(rr, n, 0.0, 1.0, 40.0 / cfg.segment_m, 10.0)
        # planners cross ripple fields only where the underlying ground is gentle
        rip = (z > np.quantile(z, 1 - cfg.ripple_fraction)) & (np.abs(slope) <= cfg.soft_slope_max_deg)
        flank = cfg.ripple_wavelength_m / 2
        bump = np.where(rip, cfg.ripple_height_m, 0.0)
        bump_slope = np.where(rip, np.degrees(np.arctan(cfg.ripple_height_m / flank)), 0.0)
        bump_len = np.where(rip, flank, 1.0)
        soft = rip if soft is None else (soft | rip)
        changed = True
    if changed and not cfg.route:
        elev = np.concatenate([[0.0], np.cumsum(np.tan(np.radians(slope)) * cfg.segment_m)])
    rock_y = np.random.default_rng([seed, 10_002]).uniform(-cfg.rock_band_m, cfg.rock_band_m, rock_seg.size)
    return replace(
        t,
        slope_deg=slope,
        side_slope_deg=side,
        elevation_m=elev,
        soft=soft,
        rock_seg=rock_seg,
        rock_size_m=sizes,
        rock_y_m=rock_y,
        heading_change_deg=heading,
        bump_m=bump,
        bump_slope_deg=bump_slope,
        bump_len_m=bump_len,
        route_id=cfg.route,
        crater=crater,
    )


def profile_stats(slope_deg: np.ndarray, segment_m: float) -> dict:
    """Slope statistics of a profile: mean, std and correlation length (lag where the
    autocorrelation first drops below 1/e), to compare procedural AR(1) terrain with a DTM."""
    x = np.asarray(slope_deg, float) - np.mean(slope_deg)
    var = float(np.dot(x, x)) / max(len(x), 1)
    corr_m = segment_m
    if var > 0:
        for lag in range(1, min(len(x) // 2, 400)):
            if float(np.dot(x[:-lag], x[lag:])) / (len(x) - lag) / var < np.exp(-1):
                break
            corr_m = (lag + 1) * segment_m
    return {
        "slope_mean_deg": float(np.mean(slope_deg)),
        "slope_std_deg": float(np.std(slope_deg)),
        "slope_corr_m": float(corr_m),
    }
