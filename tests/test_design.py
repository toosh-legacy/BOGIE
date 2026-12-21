"""F1.5 design object: encode/decode, hash, dedupe."""

import numpy as np
import pytest
from pydantic import ValidationError

from rover_sim.catalog.design import KNOBS, Design, DesignEncoder, dedupe, random_design
from rover_sim.catalog.parts import SLOTS, load_catalog
from rover_sim.catalog.synthetic import generate_variants


@pytest.fixture(scope="module")
def cat():
    base = load_catalog()
    return base.with_parts(generate_variants(base, n_per_slot=5, seed=0), "syn0")


@pytest.fixture(scope="module")
def enc(cat):
    return DesignEncoder(cat)


def persy(cat, **kw):
    return Design(parts=dict(cat.rovers["perseverance"].parts), **kw)


def test_vector_length(cat, enc):
    n = sum(len(cat.by_slot[s]) for s in SLOTS) + len(KNOBS)
    assert enc.dim == n
    assert enc.encode(persy(cat)).shape == (n,)


def test_encoding_is_one_hot_plus_unit_knobs(cat, enc):
    v = enc.encode(persy(cat, array_tilt_deg=10, drive_speed_frac=0.5))
    for s in SLOTS:
        block = v[enc.slot_slices[s]]
        assert block.sum() == 1 and set(np.unique(block)) <= {0.0, 1.0}
    k = v[enc.knob_slice]
    assert ((k >= 0) & (k <= 1)).all()


def test_round_trip(cat, enc):
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = random_design(cat, rng)
        back = enc.decode(enc.encode(d))
        assert back.parts == d.parts
        assert back.array_tilt_deg == pytest.approx(d.array_tilt_deg, abs=1e-4)
        assert back.drive_speed_frac == pytest.approx(d.drive_speed_frac, abs=1e-6)


def test_decode_soft_vector_takes_argmax(cat, enc):
    v = enc.encode(persy(cat)).astype(float)
    v = v + np.random.default_rng(1).normal(0, 0.1, v.shape)
    v[enc.knob_slice] = 0.5
    d = enc.decode(v)
    assert d.parts == persy(cat).parts


def test_hash_stable_and_sensitive(cat):
    a, b = persy(cat), persy(cat)
    assert a.hash == b.hash and len(a.hash) == 16
    assert persy(cat, array_tilt_deg=11).hash != a.hash
    swapped = dict(a.parts, wheel="wheel_curiosity")
    assert Design(parts=swapped).hash != a.hash


def test_hash_independent_of_dict_order(cat):
    p = dict(cat.rovers["mer"].parts)
    rev = dict(reversed(list(p.items())))
    assert Design(parts=p).hash == Design(parts=rev).hash


def test_dedupe(cat):
    a = persy(cat)
    designs = [a, persy(cat), persy(cat, drive_speed_frac=0.5), a]
    assert len(dedupe(designs)) == 2


def test_knob_bounds_enforced(cat):
    with pytest.raises(ValidationError):
        persy(cat, array_tilt_deg=80)
    with pytest.raises(ValidationError):
        persy(cat, drive_speed_frac=0.0)


def test_random_design_deterministic(cat):
    a = random_design(cat, np.random.default_rng(5))
    b = random_design(cat, np.random.default_rng(5))
    assert a == b
