"""Dataset generation (F4.1): sample valid designs, simulate in batch, save with versions."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rover_sim.catalog.compat import check_compatibility, resolve
from rover_sim.catalog.design import Design, DesignEncoder, random_design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.sim.simulator import MODES, Result, simulate_batch

MODE_INDEX = {m: i for i, m in enumerate(MODES)}


def mission_features(m: Mission) -> np.ndarray:
    """Fixed-scale numeric description of a mission, appended to the design vector so
    one surrogate can, in principle, span missions (Phase 5)."""
    t = m.terrain
    return np.array(
        [
            m.gravity_mps2 / 3.71,
            m.solar_irradiance_w_m2 * m.atmos_transmission * m.dust_factor / 600.0,
            m.daylight_hours / m.sol_length_h,
            m.ambient_night_c / 100.0,
            t.distance_m / 2000.0,
            t.slope_mean_deg / 10.0,
            t.slope_std_deg / 10.0,
            t.slope_max_deg / 30.0,
            t.side_slope_std_deg / 10.0,
            t.rock_density_per_100m
            * (1 - t.rock_field_fraction + t.rock_field_fraction * t.rock_field_multiplier)
            / 10.0,
            t.rock_size_scale_m / 0.2,
            t.soil_slip_mean / 0.3,
        ],
        dtype=np.float64,
    )


def sample_valid_designs(
    cat: Catalog, mission: Mission, n: int, rng: np.random.Generator, max_tries: int = 500_000
) -> list[Design]:
    """Rejection-sample `n` unique designs that pass every compatibility rule."""
    out: list[Design] = []
    seen: set[str] = set()
    for _ in range(max_tries):
        d = random_design(cat, rng)
        if d.hash in seen:
            continue
        if not check_compatibility(resolve(cat, d.parts), mission, d.array_tilt_deg):
            out.append(d)
            seen.add(d.hash)
            if len(out) == n:
                return out
    raise RuntimeError(f"only {len(out)} valid designs in {max_tries} tries")


def encode_inputs(designs: list[Design], enc: DesignEncoder, mission: Mission) -> np.ndarray:
    """Model inputs: design encoding with the mission feature vector appended to every row."""
    mf = mission_features(mission)
    return np.hstack([enc.encode_many(designs), np.tile(mf, (len(designs), 1))])


def targets_from_results(results: list[Result]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training targets from simulator results: score, failure-mode index, margins."""
    score = np.array([r.score for r in results])
    mode = np.array([MODE_INDEX[r.mode] for r in results])
    margins = np.array([[r.energy_margin, np.clip(r.stability_margin_deg / 30.0, -1, 2), r.progress] for r in results])
    return score, mode, margins


@dataclass
class Dataset:
    """Encoded designs with their simulated targets, hashes and provenance metadata."""

    X: np.ndarray
    score: np.ndarray
    mode: np.ndarray  # int index into MODES
    margins: np.ndarray  # (n, 3): energy margin, stability margin / 30 deg, progress
    hashes: list[str]
    designs: list[Design]
    meta: dict

    def __len__(self) -> int:
        return len(self.score)

    def class_balance(self) -> dict[str, int]:
        """Row count per failure mode."""
        c = Counter(int(i) for i in self.mode)
        return {m.value: c.get(i, 0) for i, m in enumerate(MODES)}

    def extend(self, other: Dataset) -> Dataset:
        """New dataset with ``other``'s rows appended."""
        return Dataset(
            np.vstack([self.X, other.X]),
            np.concatenate([self.score, other.score]),
            np.concatenate([self.mode, other.mode]),
            np.vstack([self.margins, other.margins]),
            self.hashes + other.hashes,
            self.designs + other.designs,
            {**self.meta, "extended": True},
        )

    def save(self, path: Path | str) -> Path:
        """Write arrays (npz), designs and metadata (JSON) to a folder."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p / "data.npz", X=self.X, score=self.score, mode=self.mode, margins=self.margins)
        (p / "designs.json").write_text(json.dumps([d.model_dump() for d in self.designs]), encoding="utf-8")
        (p / "meta.json").write_text(
            json.dumps({**self.meta, "class_balance": self.class_balance()}, indent=2), encoding="utf-8"
        )
        return p

    @classmethod
    def load(cls, path: Path | str) -> Dataset:
        """Read a dataset written by ``save``."""
        p = Path(path)
        z = np.load(p / "data.npz")
        designs = [Design.model_validate(d) for d in json.loads((p / "designs.json").read_text(encoding="utf-8"))]
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        return cls(z["X"], z["score"], z["mode"], z["margins"], [d.hash for d in designs], designs, meta)


def build_dataset(designs: list[Design], results: list[Result], cat: Catalog, mission: Mission, meta: dict) -> Dataset:
    """Assemble a ``Dataset`` from designs and their simulator results."""
    enc = DesignEncoder(cat)
    score, mode, margins = targets_from_results(results)
    return Dataset(encode_inputs(designs, enc, mission), score, mode, margins, [d.hash for d in designs], designs, meta)


def generate_dataset(cat: Catalog, mission: Mission, n: int, seed: int = 0, terrain_seed: int = 0) -> Dataset:
    """Sample ``n`` valid designs, simulate them on one terrain seed and return the dataset."""
    rng = np.random.default_rng(seed)
    designs = sample_valid_designs(cat, mission, n, rng)
    results = simulate_batch(designs, mission, cat, seed=terrain_seed)
    meta = {"catalog_version": cat.version, "mission": mission.id, "seed": seed, "terrain_seed": terrain_seed, "n": n}
    return build_dataset(designs, results, cat, mission, meta)
