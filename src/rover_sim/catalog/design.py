"""Design object (F1.5): one part per slot plus continuous knobs.

    Design = {slot: part_id} + knobs (array tilt, drive speed target)

ML encoding, bound to a catalog by `DesignEncoder`:

    [ one-hot(chassis) | one-hot(suspension) | ... | one-hot(comms) | knobs in [0,1] ]

Slots follow `parts.SLOTS` order; part order within a slot follows catalog
order. Decoding takes the argmax of each slot block, so a soft vector from an
optimizer or a noisy surrogate gradient still decodes to a valid selection.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rover_sim.catalog.parts import NEW_SLOTS, SLOTS, Catalog, none_part_id


@dataclass(frozen=True)
class Knob:
    """A continuous design setting with its bounds, unit and meaning."""

    name: str
    lo: float
    hi: float
    unit: str
    doc: str


KNOBS: tuple[Knob, ...] = (
    Knob("array_tilt_deg", 0.0, 45.0, "deg", "Solar array tilt toward the sun."),
    Knob("drive_speed_frac", 0.2, 1.0, "-", "Commanded speed as a fraction of motor max speed."),
)


class Design(BaseModel):
    """One part id per slot plus the continuous knobs; immutable and hashable via ``hash``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parts: dict[str, str]
    array_tilt_deg: float = Field(default=0.0, ge=KNOBS[0].lo, le=KNOBS[0].hi)
    drive_speed_frac: float = Field(default=0.8, ge=KNOBS[1].lo, le=KNOBS[1].hi)

    @model_validator(mode="before")
    @classmethod
    def _fill_new_slots(cls, data):
        """Designs written before catalog v2 have no avionics/navigation/steering: give them
        the neutral placeholder so they still resolve against a v1 catalog."""
        if isinstance(data, dict) and isinstance(data.get("parts"), dict):
            parts = dict(data["parts"])
            for s in NEW_SLOTS:
                parts.setdefault(s, none_part_id(s))
            data = {**data, "parts": parts}
        return data

    def canonical(self) -> dict:
        # Neutral placeholders are left out, so a v1 design hashes exactly as it did before v2.
        """Hashable form: non-placeholder parts sorted by slot, knobs rounded to 1e-6."""
        return {
            "parts": {s: self.parts[s] for s in sorted(self.parts) if self.parts[s] != none_part_id(s)},
            "knobs": {k.name: round(float(getattr(self, k.name)), 6) for k in KNOBS},
        }

    @property
    def hash(self) -> str:
        """16-hex-digit SHA-256 of the canonical form; identical designs share it."""
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def with_part(self, slot: str, part_id: str) -> Design:
        """Copy with one slot's part replaced."""
        return self.model_copy(update={"parts": {**self.parts, slot: part_id}})

    def with_knobs(self, **knobs: float) -> Design:
        """Copy with the given knobs set, clipped to their bounds."""
        clipped = {}
        for k in KNOBS:
            if k.name in knobs:
                clipped[k.name] = float(min(max(knobs[k.name], k.lo), k.hi))
        return self.model_copy(update=clipped)

    def __hash__(self) -> int:  # allow use in sets
        return hash(self.hash)


class DesignEncoder:
    """Vectorises designs against a fixed catalog (catalog order = feature order)."""

    def __init__(self, cat: Catalog):
        self.catalog_version = cat.version
        self.slot_ids: dict[str, list[str]] = {s: cat.slot_ids(s) for s in SLOTS}
        self.index: dict[str, dict[str, int]] = {
            s: {pid: i for i, pid in enumerate(ids)} for s, ids in self.slot_ids.items()
        }
        self.slot_slices: dict[str, slice] = {}
        off = 0
        for s in SLOTS:
            n = len(self.slot_ids[s])
            self.slot_slices[s] = slice(off, off + n)
            off += n
        self.knob_slice = slice(off, off + len(KNOBS))
        self.dim = off + len(KNOBS)

    def encode(self, d: Design) -> np.ndarray:
        """One-hot per slot followed by knobs scaled to [0, 1]."""
        v = np.zeros(self.dim, dtype=np.float64)
        for s in SLOTS:
            v[self.slot_slices[s].start + self.index[s][d.parts[s]]] = 1.0
        for j, k in enumerate(KNOBS):
            v[self.knob_slice.start + j] = (getattr(d, k.name) - k.lo) / (k.hi - k.lo)
        return v

    def encode_many(self, designs: Iterable[Design]) -> np.ndarray:
        """Stack ``encode`` over designs into an (n, dim) array."""
        return np.stack([self.encode(d) for d in designs])

    def decode(self, v: np.ndarray) -> Design:
        """Argmax per slot block and unscaled knobs; any real vector decodes to a valid selection."""
        v = np.asarray(v, dtype=np.float64)
        parts = {s: self.slot_ids[s][int(np.argmax(v[self.slot_slices[s]]))] for s in SLOTS}
        knobs = {}
        for j, k in enumerate(KNOBS):
            u = float(np.clip(v[self.knob_slice.start + j], 0.0, 1.0))
            knobs[k.name] = k.lo + u * (k.hi - k.lo)
        return Design(parts=parts, **knobs)


def random_design(cat: Catalog, rng: np.random.Generator) -> Design:
    """Uniformly random part per slot and knob values; may be incompatible (callers filter)."""
    parts = {s: cat.slot_ids(s)[int(rng.integers(len(cat.by_slot[s])))] for s in SLOTS}
    knobs = {k.name: float(rng.uniform(k.lo, k.hi)) for k in KNOBS}
    return Design(parts=parts, **knobs)


def dedupe(designs: Iterable[Design]) -> list[Design]:
    """Drop designs with a repeated ``hash``, keeping first occurrences in order."""
    seen: set[str] = set()
    out = []
    for d in designs:
        if d.hash not in seen:
            seen.add(d.hash)
            out.append(d)
    return out


def from_rover(cat: Catalog, rover_id: str, **knobs: float) -> Design:
    """Design that reproduces a flown rover reconstruction from the catalog."""
    return Design(parts=dict(cat.rovers[rover_id].parts), **knobs)
