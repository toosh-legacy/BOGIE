"""Shared experiment setup: the fixed catalog every search/surrogate run uses."""

from __future__ import annotations

from functools import lru_cache

from rover_sim.catalog.parts import Catalog, load_catalog
from rover_sim.catalog.synthetic import generate_variants

EXPERIMENT_VARIANTS_PER_SLOT = 15
EXPERIMENT_CATALOG_SEED = 0


@lru_cache(maxsize=4)
def experiment_catalog(n_per_slot: int = EXPERIMENT_VARIANTS_PER_SLOT, seed: int = EXPERIMENT_CATALOG_SEED) -> Catalog:
    """Real parts + seeded synthetic variants. Version string records both."""
    base = load_catalog()
    return base.with_parts(generate_variants(base, n_per_slot, seed=seed), f"syn{n_per_slot}s{seed}")
