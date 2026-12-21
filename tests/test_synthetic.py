"""F1.3 synthetic variants around real anchors."""

import pytest

from rover_sim.catalog.parts import SLOTS, load_catalog
from rover_sim.catalog.synthetic import NUMERIC_FIELDS, field_bounds, generate_variants


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


def test_deterministic_under_seed(cat):
    a = generate_variants(cat, n_per_slot=5, seed=7)
    b = generate_variants(cat, n_per_slot=5, seed=7)
    assert [p.model_dump() for p in a] == [p.model_dump() for p in b]


def test_different_seed_differs(cat):
    a = generate_variants(cat, n_per_slot=5, seed=1)
    b = generate_variants(cat, n_per_slot=5, seed=2)
    assert [p.model_dump() for p in a] != [p.model_dump() for p in b]


def test_count_and_tags(cat):
    vs = generate_variants(cat, n_per_slot=4, seed=0)
    assert len(vs) == 4 * len(SLOTS)
    real_ids = {p.id for p in cat.parts}
    for v in vs:
        assert v.synthetic
        assert v.parents and set(v.parents) <= real_ids
        assert v.id not in real_ids
        assert v.source.startswith("synthetic")


def test_variants_within_physical_bounds(cat):
    vs = generate_variants(cat, n_per_slot=30, seed=3)
    for v in vs:
        group = getattr(v, "kind", None)
        bounds = field_bounds(cat, v.slot, group)
        for f in NUMERIC_FIELDS[v.slot]:
            lo, hi = bounds[f]
            val = getattr(v, f)
            assert lo - 1e-9 <= val <= hi + 1e-9, (v.id, f, val, lo, hi)
        assert v.mass_kg > 0


def test_wheel_diameters_span_sojourner_to_perseverance(cat):
    vs = [v for v in generate_variants(cat, n_per_slot=60, seed=0) if v.slot == "wheel"]
    ds = [v.diameter_m for v in vs]
    assert min(ds) < 0.25 and max(ds) > 0.40


def test_catalog_extends_cleanly(cat):
    ext = cat.with_parts(generate_variants(cat, n_per_slot=3, seed=0), "syn0")
    assert len(ext) == len(cat) + 3 * len(SLOTS)
    assert ext.version.endswith("+syn0")
