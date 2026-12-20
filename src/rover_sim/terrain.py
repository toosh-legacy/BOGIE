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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mission import TerrainConfig

MIN_ROCK_M = 0.05


@dataclass(frozen=True)
class Terrain:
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

    @property
    def n_segments(self) -> int:
        return len(self.slope_deg)

    @property
    def segment_m(self) -> float:
        return self.config.segment_m

    def max_rock_per_segment(self) -> np.ndarray:
        out = np.zeros(self.n_segments)
        np.maximum.at(out, self.rock_seg, self.rock_size_m)
        return out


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
    return Terrain(cfg, seed, x, slope, side, slip, elev, field, rock_seg, sizes, np.sort(stops), soft)
