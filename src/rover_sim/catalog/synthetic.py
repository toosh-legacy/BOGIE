"""Synthetic part variants around real anchors (F1.3).

A variant is made by picking two real parts of the same slot (and same `kind`
where the slot has kinds), interpolating every numeric field between them in
log space (sizes and masses scale multiplicatively), then applying a small
multiplicative jitter. Every field is clipped to the envelope of the real
anchors widened by `margin` (default 10%), so variants never leave the range
of hardware that actually flew by more than that.

Discrete fields (wheel count, suspension kind, rechargeable) are inherited
from the nearer parent.
"""

from __future__ import annotations

import math

import numpy as np

from rover_sim.catalog.parts import Catalog, PartBase

NUMERIC_FIELDS: dict[str, tuple[str, ...]] = {
    "wheel": ("mass_kg", "diameter_m", "width_m", "grip"),
    "chassis": ("mass_kg", "length_m", "width_m", "height_m", "avionics_power_w"),
    "suspension": ("mass_kg", "wheelbase_m", "track_width_m", "ground_clearance_m", "rated_mass_kg"),
    "motor": ("mass_kg", "stall_torque_nm", "power_w", "max_speed_mps"),
    "battery": ("mass_kg", "capacity_wh"),
    "power": ("mass_kg", "area_m2", "efficiency", "rtg_power_w"),
    "mast": ("mass_kg", "height_m", "camera_power_w"),
    "arm": ("mass_kg", "reach_m", "power_w"),
    "heater": ("mass_kg", "power_w", "rhu_thermal_w"),
    "comms": ("mass_kg", "power_w", "data_rate_kbps"),
    # phase 10 (catalog v2)
    "avionics": ("mass_kg", "power_w", "compute_mips"),
    "navigation": ("mass_kg", "power_w", "hazard_range_m", "avoid_fraction", "processing_s"),
    "steering": ("mass_kg", "steered_wheels", "power_w", "turn_rate_deg_s"),
}

HARD_CAPS = {"grip": 1.0, "efficiency": 0.95, "avoid_fraction": 1.0}
INT_FIELDS = frozenset({"steered_wheels"})


def _anchors(cat: Catalog, slot: str, group: str | None) -> list[PartBase]:
    real = cat.real(slot)
    if group is not None:
        real = [p for p in real if getattr(p, "kind", None) == group]
    return real


def field_bounds(
    cat: Catalog, slot: str, group: str | None = None, margin: float = 0.10
) -> dict[str, tuple[float, float]]:
    """Allowed [lo, hi] per numeric field: real-anchor envelope widened by `margin`."""
    anchors = _anchors(cat, slot, group)
    out = {}
    for f in NUMERIC_FIELDS[slot]:
        vals = [float(getattr(p, f)) for p in anchors]
        lo, hi = min(vals) * (1 - margin), max(vals) * (1 + margin)
        if f in HARD_CAPS:
            hi = min(hi, HARD_CAPS[f])
        out[f] = (lo, hi)
    return out


def _interp(a: float, b: float, t: float) -> float:
    if a > 0 and b > 0:
        return math.exp((1 - t) * math.log(a) + t * math.log(b))
    return (1 - t) * a + t * b


def generate_variants(
    cat: Catalog, n_per_slot: int = 20, seed: int = 0, jitter: float = 0.08, margin: float = 0.10
) -> list[PartBase]:
    """Return `n_per_slot` synthetic parts for every slot, deterministic in `seed`."""
    rng = np.random.default_rng(seed)
    out: list[PartBase] = []
    for slot, fields in NUMERIC_FIELDS.items():
        real = cat.real(slot)
        for i in range(n_per_slot):
            a = real[int(rng.integers(len(real)))]
            group = getattr(a, "kind", None)
            pool = _anchors(cat, slot, group)
            b = pool[int(rng.integers(len(pool)))]
            t = float(rng.uniform())
            near = a if t < 0.5 else b
            bounds = field_bounds(cat, slot, group, margin)
            data = near.model_dump()
            for f in fields:
                v = _interp(float(getattr(a, f)), float(getattr(b, f)), t)
                v *= float(np.exp(rng.normal(0.0, jitter)))
                lo, hi = bounds[f]
                data[f] = float(min(max(v, lo), hi))
                if f in INT_FIELDS:
                    data[f] = int(round(data[f]))
            parents = (a.id,) if a.id == b.id else (a.id, b.id)
            data.update(
                id=f"{slot}_syn{seed}_{i:03d}",
                name=f"Synthetic {slot} {i} ({' x '.join(parents)}, t={t:.2f})",
                source_rover="synthetic",
                source=f"synthetic: log-interpolated between {' and '.join(parents)} at t={t:.3f}, seed={seed}",
                estimated=True,
                notes="Generated variant; fields interpolated from real anchors, jittered, clipped to anchor envelope +/-10%.",
                synthetic=True,
                parents=parents,
            )
            out.append(type(a).model_validate(data))
    return out
