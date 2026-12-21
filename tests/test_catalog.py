"""F1.2 seed catalog from real rovers."""

import pytest

from rover_sim.catalog.parts import PER_WHEEL_SLOTS, SLOTS, load_catalog

EXPECTED_ROVERS = {"sojourner", "mer", "curiosity", "perseverance", "lunokhod1", "yutu2", "pragyan"}


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


def test_catalog_loads(cat):
    assert len(cat) > 0
    assert cat.version.startswith("v2@")  # phase 10: default catalog is v2


def test_version_stable(cat):
    assert load_catalog().version == cat.version


def test_every_slot_has_three_real_parts(cat):
    for slot in SLOTS:
        assert len(cat.real(slot)) >= 3, slot


def test_all_seed_rovers_present(cat):
    assert set(cat.rovers) == EXPECTED_ROVERS


def test_every_part_cites_source(cat):
    for p in cat.parts:
        assert p.source.strip(), p.id


def test_estimates_are_explained(cat):
    for p in cat.parts:
        if p.estimated:
            assert len(p.notes.strip()) > 10, f"{p.id} estimated without reasoning"


def test_seed_parts_not_synthetic(cat):
    assert not any(p.synthetic for p in cat.parts)


def reconstructed_mass(cat, rover):
    n = cat.get(rover.parts["suspension"]).wheel_count
    total = 0.0
    for slot, pid in rover.parts.items():
        m = cat.get(pid).mass_kg
        total += m * n if slot in PER_WHEEL_SLOTS else m
    return total


@pytest.mark.parametrize("rid", sorted(EXPECTED_ROVERS))
def test_reconstructed_mass_within_20pct(cat, rid):
    rover = cat.rovers[rid]
    m = reconstructed_mass(cat, rover)
    assert abs(m - rover.published_mass_kg) / rover.published_mass_kg <= 0.20, (rid, m)


def test_rovers_reference_real_parts_of_right_slot(cat):
    for r in cat.rovers.values():
        for slot, pid in r.parts.items():
            assert cat.get(pid).slot == slot
